#!/usr/bin/env python3
"""Lightweight prompt-only Jinja chat template + HF BPE encoder sidecar for qwen38-http.
Never touched during decode or SSE streaming (0% CPU & 0 GIL during generation).
"""
import json
import os
import sys
from collections import OrderedDict
from pathlib import Path

import jinja2
from tokenizers import Tokenizer


def main():
    model_dir = Path(sys.argv[1])
    tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    if hasattr(tok, "compile"):
        tok = tok.compile()
    tpl_src = (model_dir / "chat_template.jinja").read_text(encoding="utf-8")

    def raise_exception(msg: str):
        raise ValueError(msg)

    env = jinja2.Environment(trim_blocks=False, lstrip_blocks=False, keep_trailing_newline=True)
    env.globals["raise_exception"] = raise_exception
    env.filters["tojson"] = lambda v, **kw: json.dumps(v, ensure_ascii=False, **kw)
    template = env.from_string(tpl_src)

    # Exact + <|im_end|>\n Turn-Boundary LRU Tokenizer Cache (100% lossless; <|im_end|> is a special token!)
    # Byte-budgeted per worker (16 MiB) so 262K prompts never bloat heap across 8 workers!
    lru_exact: OrderedDict[str, tuple[list[int], int]] = OrderedDict()
    lru_prefix: OrderedDict[str, tuple[list[int], int]] = OrderedDict()
    LRU_CAP = 64
    LRU_MAX_BYTES = 16 * 1024 * 1024
    exact_bytes = 0
    prefix_bytes = 0

    def _entry_bytes(key: str, ids: list[int]) -> int:
        return len(key) + len(ids) * 8 + 128

    def _put_lru(cache: OrderedDict[str, tuple[list[int], int]], cur_bytes: int, key: str, ids: list[int]) -> int:
        sz = _entry_bytes(key, ids)
        if key in cache:
            cur_bytes -= cache.pop(key)[1]
        cache[key] = (ids, sz)
        cur_bytes += sz
        while len(cache) > LRU_CAP or (len(cache) > 2 and cur_bytes > LRU_MAX_BYTES):
            _, (_, old_sz) = cache.popitem(last=False)
            cur_bytes -= old_sz
        return cur_bytes

    def encode_cached(text: str) -> list[int]:
        nonlocal exact_bytes, prefix_bytes
        hit = lru_exact.get(text)
        if hit is not None:
            lru_exact.move_to_end(text)
            return hit[0]
        # Level 1: Split on the turn boundary right BEFORE the final user turn (penultimate "<|im_end|>\n<|im_start|>")
        # so shared system + prior turns hit 100% even when the user question changes!
        sep = "<|im_end|>\n<|im_start|>"
        sp_last = text.rfind(sep)
        sp_prev = text.rfind(sep, 0, sp_last) if sp_last > 0 else -1
        cut = 0
        if sp_prev > 256:
            cut = sp_prev + len("<|im_end|>\n")
        elif len(text) > 1024:
            # Level 2 (Move 37 R8): Exact BPE pre-tokenizer boundary split at last "\n\n" inside single-user-turn long docs!
            # Mathematically 100% token-exact on Qwen3.8 regex whenever text[cut] not in ('\n', '\r')!
            search_end = sp_last if sp_last > 256 else len(text)
            nn = text.rfind("\n\n", 256, search_end)
            if nn > 256:
                c = nn + 2
                while c < search_end and text[c] in ("\n", "\r"):
                    c += 1
                if c < len(text) and text[c] not in ("\n", "\r"):
                    cut = c
        if cut == 0 and sp_last > 256:
            cut = sp_last + len("<|im_end|>\n")
        if cut > 256:
            pfx = text[:cut]
            sfx = text[cut:]
            phit = lru_prefix.get(pfx)
            if phit is not None:
                lru_prefix.move_to_end(pfx)
                ids = phit[0] + tok.encode(sfx, add_special_tokens=False).ids
            else:
                p_ids = tok.encode(pfx, add_special_tokens=False).ids
                prefix_bytes = _put_lru(lru_prefix, prefix_bytes, pfx, p_ids)
                ids = p_ids + tok.encode(sfx, add_special_tokens=False).ids
        else:
            ids = tok.encode(text, add_special_tokens=False).ids
        exact_bytes = _put_lru(lru_exact, exact_bytes, text, ids)
        return ids

    def _normalize_tool_calls(raw_tcs):
        if not isinstance(raw_tcs, list) or not raw_tcs:
            return None
        norm = []
        for tc in raw_tcs:
            if not isinstance(tc, dict):
                continue
            fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
            name = fn.get("name", "")
            args = fn.get("arguments", {})
            if isinstance(args, str):
                s = args.strip()
                if s:
                    try:
                        parsed = json.loads(s)
                        args = parsed if isinstance(parsed, dict) else {"value": parsed}
                    except Exception:
                        args = {}
                else:
                    args = {}
            elif not isinstance(args, dict):
                args = {}
            norm.append({"type": "function", "function": {"name": name, "arguments": args}})
        return norm or None

    def _resolve_thinking_and_effort(body: dict, ctk: dict, is_anthropic: bool) -> tuple[bool, str]:
        enable_thinking = None
        if is_anthropic:
            thinking_cfg = body.get("thinking")
            if isinstance(thinking_cfg, dict):
                enable_thinking = thinking_cfg.get("type", "enabled") != "disabled"
            elif isinstance(thinking_cfg, bool):
                enable_thinking = thinking_cfg
            elif "enable_thinking" in body:
                enable_thinking = bool(body["enable_thinking"])
        else:
            if "enable_thinking" in ctk:
                enable_thinking = bool(ctk["enable_thinking"])
            elif "enable_thinking" in body:
                enable_thinking = bool(body["enable_thinking"])
            elif isinstance(body.get("thinking"), dict):
                enable_thinking = body["thinking"].get("type", "enabled") != "disabled"
            elif isinstance(body.get("thinking"), bool):
                enable_thinking = body["thinking"]

        raw_effort = None
        if "reasoning_effort" in ctk and ctk["reasoning_effort"] is not None:
            raw_effort = ctk["reasoning_effort"]
        elif "reasoning_effort" in body and body["reasoning_effort"] is not None:
            raw_effort = body["reasoning_effort"]
        elif isinstance(body.get("reasoning"), dict) and body["reasoning"].get("effort") is not None:
            raw_effort = body["reasoning"]["effort"]

        # Match baseline qwen3.8-flash-next (chat_template.jinja): default reasoning_effort = "xhigh"
        reasoning_effort = "xhigh"
        if raw_effort is not None:
            r = str(raw_effort).strip().lower()
            if r in ("none", "off"):
                if enable_thinking is None:
                    enable_thinking = False
            elif r in ("low", "minimal"):
                reasoning_effort = "low"
            elif r == "medium":
                reasoning_effort = "medium"
            elif r in ("high", "xhigh"):
                reasoning_effort = "xhigh"

        if enable_thinking is None:
            enable_thinking = True
        return bool(enable_thinking), reasoning_effort

    sys.stdout.write("READY\n")
    sys.stdout.flush()

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            body = json.loads(line)
            endpoint = body.get("_endpoint", "openai_chat")

            if endpoint == "openai_comp":
                prompt = body.get("prompt", "")
                if isinstance(prompt, list):
                    prompt = prompt[0] if prompt else ""
                ids = encode_cached(str(prompt))
                temp_raw = body.get("temperature")
                temperature = float(0.0 if temp_raw is None else temp_raw)
                top_p_raw = body.get("top_p")
                top_p = float((0.95 if temperature > 0.0 else 1.0) if top_p_raw is None else top_p_raw)
                top_k_raw = body.get("top_k")
                top_k = int((20 if temperature > 0.0 else 0) if top_k_raw is None else top_k_raw)
                min_p = float(body.get("min_p") or 0.0)
                stop = body.get("stop") or []
                if isinstance(stop, str):
                    stop = [stop]
                out = {
                    "ids": ids,
                    "in_thinking": False,
                    "stream": bool(body.get("stream", False)),
                    "max_tokens": int(body.get("max_tokens") or 256),
                    "temperature": temperature,
                    "top_p": top_p,
                    "top_k": top_k,
                    "min_p": min_p,
                    "seed": body.get("seed"),
                    "stop": stop,
                }
                sys.stdout.write(json.dumps(out) + "\n")
                sys.stdout.flush()
                continue

            if endpoint == "anthropic":
                messages = []
                system = body.get("system")
                if system:
                    if isinstance(system, str):
                        messages.append({"role": "system", "content": system})
                    elif isinstance(system, list):
                        messages.append({
                            "role": "system",
                            "content": "\n".join(b.get("text", "") for b in system if isinstance(b, dict)),
                        })
                for m in (body.get("messages") or []):
                    role = m.get("role", "user")
                    c = m.get("content", "")
                    tcs = []
                    tool_results = []
                    if isinstance(c, list):
                        text_parts = []
                        for b in c:
                            if not isinstance(b, dict):
                                continue
                            btype = b.get("type")
                            if btype == "text":
                                text_parts.append(b.get("text", ""))
                            elif btype == "tool_use":
                                tcs.append({
                                    "type": "function",
                                    "function": {"name": b.get("name", ""), "arguments": b.get("input") or {}},
                                })
                            elif btype == "tool_result":
                                tr = b.get("content", "")
                                if isinstance(tr, list):
                                    tr = "\n".join(x.get("text", "") for x in tr if isinstance(x, dict) and x.get("type") == "text")
                                tool_results.append(str(tr))
                        c = "\n".join(text_parts)
                    if tool_results:
                        for tr in tool_results:
                            messages.append({"role": "tool", "content": tr})
                        if c:
                            messages.append({"role": role, "content": c})
                    else:
                        msg_obj = {"role": role, "content": c}
                        if tcs:
                            msg_obj["tool_calls"] = tcs
                        messages.append(msg_obj)

                enable_thinking, reasoning_effort = _resolve_thinking_and_effort(body, {}, is_anthropic=True)
                raw_tools = body.get("tools") or None
                tools = None
                if isinstance(raw_tools, list) and raw_tools:
                    tools = []
                    for t in raw_tools:
                        if isinstance(t, dict) and "name" in t and "input_schema" in t:
                            tools.append({
                                "type": "function",
                                "function": {
                                    "name": t["name"],
                                    "description": t.get("description", ""),
                                    "parameters": t.get("input_schema", {"type": "object", "properties": {}}),
                                },
                            })
                        elif isinstance(t, dict):
                            tools.append(t)
                temp_raw = body.get("temperature")
                temperature = float(0.0 if temp_raw is None else temp_raw)
                top_p_raw = body.get("top_p")
                top_p = float((0.95 if temperature > 0.0 else 1.0) if top_p_raw is None else top_p_raw)
                top_k_raw = body.get("top_k")
                top_k = int((20 if temperature > 0.0 else 0) if top_k_raw is None else top_k_raw)
                min_p = float(body.get("min_p") or 0.0)
                stop = body.get("stop_sequences") or []
                if isinstance(stop, str):
                    stop = [stop]
                max_tokens = int(body.get("max_tokens") or 1024)
            else:
                messages = []
                for m in (body.get("messages") or []):
                    c = m.get("content", "")
                    if c is None:
                        c = ""
                    elif isinstance(c, list):
                        parts = []
                        for p in c:
                            if isinstance(p, str):
                                parts.append(p)
                            elif isinstance(p, dict) and p.get("type") in ("text", "input_text"):
                                parts.append(p.get("text", ""))
                        c = "".join(parts)
                    msg_obj = {"role": m.get("role", "user"), "content": c}
                    if isinstance(m.get("reasoning_content"), str):
                        msg_obj["reasoning_content"] = m["reasoning_content"]
                    tcs = _normalize_tool_calls(m.get("tool_calls"))
                    if tcs:
                        msg_obj["tool_calls"] = tcs
                    messages.append(msg_obj)
                ctk = body.get("chat_template_kwargs") if isinstance(body.get("chat_template_kwargs"), dict) else {}
                enable_thinking, reasoning_effort = _resolve_thinking_and_effort(body, ctk, is_anthropic=False)
                tools = body.get("tools") or None
                temp_raw = body.get("temperature")
                temperature = float(1.0 if temp_raw is None else temp_raw)
                top_p_raw = body.get("top_p")
                top_p = float((0.95 if temperature > 0.0 else 1.0) if top_p_raw is None else top_p_raw)
                top_k_raw = body.get("top_k")
                top_k = int((20 if temperature > 0.0 else 0) if top_k_raw is None else top_k_raw)
                min_p = float(body.get("min_p") or 0.0)
                stop = body.get("stop") or []
                if isinstance(stop, str):
                    stop = [stop]
                max_tokens = int(body.get("max_tokens") or body.get("max_completion_tokens") or 1024)

            rendered = template.render(
                messages=messages,
                add_generation_prompt=True,
                enable_thinking=bool(enable_thinking),
                reasoning_effort=reasoning_effort,
                tools=tools,
            )
            ids = encode_cached(rendered)
            out = {
                "ids": ids,
                "in_thinking": bool(enable_thinking),
                "stream": bool(body.get("stream", False)),
                "max_tokens": max_tokens,
                "temperature": temperature,
                "top_p": top_p,
                "top_k": top_k,
                "min_p": min_p,
                "seed": body.get("seed"),
                "stop": stop,
            }
            sys.stdout.write(json.dumps(out) + "\n")
            sys.stdout.flush()
        except Exception as e:
            sys.stdout.write(json.dumps({"error": str(e)}) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
