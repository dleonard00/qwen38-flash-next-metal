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
    lru_exact: OrderedDict[str, list[int]] = OrderedDict()
    lru_prefix: OrderedDict[str, list[int]] = OrderedDict()
    LRU_CAP = 64

    def encode_cached(text: str) -> list[int]:
        hit = lru_exact.get(text)
        if hit is not None:
            lru_exact.move_to_end(text)
            return hit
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
                ids = phit + tok.encode(sfx, add_special_tokens=False).ids
            else:
                p_ids = tok.encode(pfx, add_special_tokens=False).ids
                lru_prefix[pfx] = p_ids
                if len(lru_prefix) > LRU_CAP:
                    lru_prefix.popitem(last=False)
                ids = p_ids + tok.encode(sfx, add_special_tokens=False).ids
        else:
            ids = tok.encode(text, add_special_tokens=False).ids
        lru_exact[text] = ids
        if len(lru_exact) > LRU_CAP:
            lru_exact.popitem(last=False)
        return ids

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
                    c = m.get("content", "")
                    if isinstance(c, list):
                        c = "\n".join(b.get("text", "") for b in c if isinstance(b, dict) and b.get("type") == "text")
                    messages.append({"role": m.get("role", "user"), "content": c})

                thinking_cfg = body.get("thinking")
                if isinstance(thinking_cfg, dict):
                    enable_thinking = thinking_cfg.get("type", "enabled") != "disabled"
                else:
                    enable_thinking = bool(body.get("enable_thinking", True))
                reasoning_effort = body.get("reasoning_effort", "low")
                if reasoning_effort not in ("low", "medium", "xhigh"):
                    reasoning_effort = "low"
                tools = body.get("tools") or None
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
                    if isinstance(c, list):
                        parts = []
                        for p in c:
                            if isinstance(p, str):
                                parts.append(p)
                            elif isinstance(p, dict) and p.get("type") == "text":
                                parts.append(p.get("text", ""))
                        c = "".join(parts)
                    messages.append({"role": m.get("role", "user"), "content": c})
                ctk = body.get("chat_template_kwargs") or {}
                enable_thinking = ctk.get("enable_thinking", body.get("enable_thinking", True))
                reasoning_effort = ctk.get("reasoning_effort", body.get("reasoning_effort", "low"))
                if reasoning_effort not in ("low", "medium", "xhigh"):
                    reasoning_effort = "low"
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
