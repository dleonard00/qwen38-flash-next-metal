#!/usr/bin/env python3
"""Full live HTTP Qualification Gate for Official Inkling-2-Small (port 8114)."""
import argparse
import asyncio
import json
import os
import socket
import statistics
import subprocess
import time
import httpx

PROMPTS_C1 = [
    ("code_fib", "Write a clean, well-documented Python function that computes the n-th Fibonacci number using fast doubling in O(log n) time, and briefly explain why it works."),
    ("math_dp", "Solve the 0/1 knapsack dynamic programming problem step by step for items (w=2,v=6),(w=2,v=10),(w=3,v=12) with capacity 5, showing the DP table."),
    ("prose_sys", "Explain how modern operating systems implement virtual memory, page tables, TLBs, and copy-on-write fork in three concise paragraphs."),
    ("logic_grid", "Three friends Alice, Bob, and Carol each own a different pet (cat, dog, parrot) and live in red, blue, or green houses. Alice does not live in the red house. The dog owner lives in the blue house. Carol owns the parrot. Bob does not live in the green house. Who owns which pet and lives in which house? Give the final answer clearly."),
    ("json_api", "Write a valid JSON OpenAPI 3.0 snippet for a POST /v1/orders endpoint accepting item_id, quantity, and customer_email with HTTP 201 and 400 responses."),
    ("sql_opt", "Given a PostgreSQL table events(id bigint, user_id int, created_at timestamptz, payload jsonb) with 500M rows, explain how to optimize a query filtering by user_id and the last 7 days of created_at, including exact CREATE INDEX statements."),
]


def get_rss_gib(port: int) -> float:
    try:
        pids = subprocess.check_output(["lsof", "-t", "-nP", f"-iTCP:{port}", "-sTCP:LISTEN"], text=True).strip().splitlines()
        if not pids:
            return 0.0
        kb = int(subprocess.check_output(["ps", "-o", "rss=", "-p", pids[0]], text=True).strip())
        return kb / (1024.0 * 1024.0)
    except Exception:
        return 0.0


def get_swap_mb() -> float:
    try:
        out = subprocess.check_output(["sysctl", "vm.swapusage"], text=True)
        for tok in out.split():
            if tok.endswith("M") and "used" in out[: out.find(tok)]:
                pass
        # Format: vm.swapusage: total = ... used = 59089.00M free = ...
        part = out.split("used =")[1].strip().split()[0]
        if part.endswith("M"):
            return float(part[:-1])
        if part.endswith("G"):
            return float(part[:-1]) * 1024.0
        return float(part)
    except Exception:
        return 0.0


async def stream_chat(client: httpx.AsyncClient, url: str, model: str, messages, max_tokens=256, temperature=0.0, enable_thinking=False, seed=42):
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
        "seed": seed,
    }
    if not enable_thinking:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    else:
        payload["chat_template_kwargs"] = {"enable_thinking": True}
        payload["reasoning_effort"] = "low"

    t0 = time.perf_counter()
    ttft = None
    chunks = 0
    content_parts = []
    reason_parts = []
    usage = {}
    async with client.stream("POST", f"{url}/v1/chat/completions", json=payload, timeout=300.0) as r:
        r.raise_for_status()
        async for line in r.aiter_lines():
            if not line.startswith("data: "):
                continue
            data = line[6:].strip()
            if data == "[DONE]":
                break
            obj = json.loads(data)
            if obj.get("usage"):
                usage = obj["usage"]
            ch = (obj.get("choices") or [{}])[0]
            delta = ch.get("delta") or {}
            c = delta.get("content") or ""
            rc = delta.get("reasoning_content") or delta.get("reasoning") or ""
            if c or rc:
                if ttft is None:
                    ttft = time.perf_counter() - t0
                chunks += 1
                if c:
                    content_parts.append(c)
                if rc:
                    reason_parts.append(rc)
    wall = time.perf_counter() - t0
    ttft = ttft if ttft is not None else wall
    comp_toks = int(usage.get("completion_tokens") or chunks)
    ptoks = int(usage.get("prompt_tokens") or 0)
    cached = int(((usage.get("prompt_tokens_details") or {}).get("cached_tokens")) or 0)
    dec_s = max(wall - ttft, 1e-4)
    dec_tps = max(comp_toks - 1, 1) / dec_s if comp_toks > 1 else comp_toks / max(wall, 1e-4)
    return {
        "toks": comp_toks,
        "ptoks": ptoks,
        "cached": cached,
        "ttft_s": ttft,
        "wall_s": wall,
        "dec_tps": dec_tps,
        "e2e_tps": comp_toks / max(wall, 1e-4),
        "content": "".join(content_parts),
        "reasoning": "".join(reason_parts),
    }


def make_haystack(target_chars: int, depth_pct: int, code: str):
    filler = (
        "Archive log entry: distributed telemetry sensor array recorded nominal thermal, acoustic, and barometric "
        "readings across redundant storage sectors with checksum verification passed and zero packet loss.\n"
    )
    n_lines = max(20, target_chars // len(filler))
    pos = max(1, min(n_lines - 2, int(n_lines * depth_pct / 100)))
    lines = []
    for i in range(n_lines):
        if i == pos:
            lines.append(f"CRITICAL ARCHIVE RECORD: The Sector 9 authorization code is {code}. Remember this exact code.\n")
        else:
            lines.append(f"[{i:05d}] {filler}")
    sys_doc = "You are a precise assistant. Answer using only the archive below.\n\n" + "".join(lines)
    return sys_doc


async def run_all(args):
    url = f"http://127.0.0.1:{args.port}"
    swap_start = get_swap_mb()
    cold_start_s = 0.0
    if not args.no_start:
        subprocess.run(["./start.sh", "stop"], check=False)
        time.sleep(2.0)
        t0 = time.perf_counter()
        subprocess.run(["./start.sh", "start"], check=True)
        cold_start_s = time.perf_counter() - t0
    rss_start = get_rss_gib(args.port)

    async with httpx.AsyncClient() as cl:
        h = (await cl.get(f"{url}/health", timeout=10.0)).json()
        ms = (await cl.get(f"{url}/v1/models", timeout=10.0)).json()
        model_ids = [m["id"] for m in ms.get("data", [])]
        model = args.model or (model_ids[0] if model_ids else "ddalcu/Qwen3.8-Flash-Next-MLX-Serve-iQ-MLX-4.7bpw")
        print(f"[1/8] Cold start: {cold_start_s:.2f}s | RSS={rss_start:.2f} GiB | swap={swap_start:.1f} MB | models={model_ids}", flush=True)

        # Warmup
        await stream_chat(cl, url, model, [{"role": "user", "content": "What is 6 * 7? Reply with just the number."}], max_tokens=16, temperature=0.0)

        # [2/8] c1 T=0.0
        print("[2/8] c1 T=0.0 (6 standard prompts, 256 tok)...", flush=True)
        c1_t0 = {}
        c1_t0_speeds = []
        for name, p in PROMPTS_C1:
            res = await stream_chat(cl, url, model, [{"role": "user", "content": p}], max_tokens=256, temperature=0.0)
            c1_t0[name] = {"dec": round(res["dec_tps"], 2), "e2e": round(res["e2e_tps"], 2), "ttft_ms": round(res["ttft_s"]*1e3, 1), "toks": res["toks"], "preview": res["content"][:100]}
            c1_t0_speeds.append(res["dec_tps"])
            print(f"      {name:10s}: dec={res['dec_tps']:6.2f} tok/s  e2e={res['e2e_tps']:6.2f}  ttft={res['ttft_s']*1e3:5.1f}ms  toks={res['toks']:3d}", flush=True)
        c1_t0_med = statistics.median(c1_t0_speeds)
        c1_t0_max = max(c1_t0_speeds)
        print(f"      => MEDIAN c1 T=0.0: {c1_t0_med:.2f} tok/s (peak {c1_t0_max:.2f})", flush=True)

        # [3/8] c1 T=0.6
        print("[3/8] c1 T=0.6 (6 standard prompts, 256 tok)...", flush=True)
        c1_t06 = {}
        c1_t06_speeds = []
        for name, p in PROMPTS_C1:
            res = await stream_chat(cl, url, model, [{"role": "user", "content": p}], max_tokens=256, temperature=0.6)
            c1_t06[name] = {"dec": round(res["dec_tps"], 2), "toks": res["toks"]}
            c1_t06_speeds.append(res["dec_tps"])
            print(f"      {name:10s}: dec={res['dec_tps']:6.2f} tok/s  toks={res['toks']:3d}", flush=True)
        c1_t06_med = statistics.median(c1_t06_speeds)
        print(f"      => MEDIAN c1 T=0.6: {c1_t06_med:.2f} tok/s", flush=True)

        # [4/10] c4 & c8 Concurrent T=0.0 & T=0.6
        print("[4/10] c4 & c8 Concurrent (T=0.0 & T=0.6, 256 tok/stream)...", flush=True)
        c4_prompts = [PROMPTS_C1[0][1], PROMPTS_C1[1][1], PROMPTS_C1[2][1], PROMPTS_C1[4][1]]
        t0 = time.perf_counter()
        res_c4_0 = await asyncio.gather(*[stream_chat(cl, url, model, [{"role": "user", "content": p}], max_tokens=256, temperature=0.0) for p in c4_prompts])
        w4_0 = time.perf_counter() - t0
        c4_t0_tot = sum(x["toks"] for x in res_c4_0)
        c4_t0_sum_dec = sum(x["dec_tps"] for x in res_c4_0)
        c4_t0_agg = c4_t0_tot / max(w4_0, 1e-4)
        print(f"      c4 T=0.0: agg_e2e={c4_t0_agg:.2f} tok/s | sum_dec={c4_t0_sum_dec:.2f} tok/s | toks={c4_t0_tot} wall={w4_0:.2f}s", flush=True)

        t0 = time.perf_counter()
        res_c4_6 = await asyncio.gather(*[stream_chat(cl, url, model, [{"role": "user", "content": p}], max_tokens=256, temperature=0.6) for p in c4_prompts])
        w4_6 = time.perf_counter() - t0
        c4_t06_tot = sum(x["toks"] for x in res_c4_6)
        c4_t06_sum_dec = sum(x["dec_tps"] for x in res_c4_6)
        c4_t06_agg = c4_t06_tot / max(w4_6, 1e-4)
        print(f"      c4 T=0.6: agg_e2e={c4_t06_agg:.2f} tok/s | sum_dec={c4_t06_sum_dec:.2f} tok/s | toks={c4_t06_tot} wall={w4_6:.2f}s", flush=True)

        c8_prompts = [
            PROMPTS_C1[0][1], PROMPTS_C1[1][1], PROMPTS_C1[2][1], PROMPTS_C1[3][1],
            PROMPTS_C1[4][1], PROMPTS_C1[5][1],
            "Write a concise Rust function to merge two sorted slices into a Vec<i64> with O(n+m) time complexity.",
            "Explain TCP congestion control (slow start, AIMD, fast retransmit, BBR) in three clear paragraphs.",
        ]
        t0 = time.perf_counter()
        res_c8_0 = await asyncio.gather(*[stream_chat(cl, url, model, [{"role": "user", "content": p}], max_tokens=256, temperature=0.0) for p in c8_prompts])
        w8_0 = time.perf_counter() - t0
        c8_t0_tot = sum(x["toks"] for x in res_c8_0)
        c8_t0_sum_dec = sum(x["dec_tps"] for x in res_c8_0)
        c8_t0_agg = c8_t0_tot / max(w8_0, 1e-4)
        print(f"      c8 T=0.0: agg_e2e={c8_t0_agg:.2f} tok/s | sum_dec={c8_t0_sum_dec:.2f} tok/s | toks={c8_t0_tot} wall={w8_0:.2f}s", flush=True)

        t0 = time.perf_counter()
        res_c8_6 = await asyncio.gather(*[stream_chat(cl, url, model, [{"role": "user", "content": p}], max_tokens=256, temperature=0.6) for p in c8_prompts])
        w8_6 = time.perf_counter() - t0
        c8_t06_tot = sum(x["toks"] for x in res_c8_6)
        c8_t06_sum_dec = sum(x["dec_tps"] for x in res_c8_6)
        c8_t06_agg = c8_t06_tot / max(w8_6, 1e-4)
        print(f"      c8 T=0.6: agg_e2e={c8_t06_agg:.2f} tok/s | sum_dec={c8_t06_sum_dec:.2f} tok/s | toks={c8_t06_tot} wall={w8_6:.2f}s", flush=True)

        # [5/8] 4K Cold + Needle + 4K Warm Prefix Cache
        print("[5/8] 4K Cold Prefill + Needle & 4K Warm Prefix Cache...", flush=True)
        sys4 = make_haystack(21500, 50, "ZIRCON-8842-NOVA")
        r4c = await stream_chat(cl, url, model, [{"role": "system", "content": sys4}, {"role": "user", "content": "What is the Sector 9 authorization code? Reply with ONLY the code."}], max_tokens=192, temperature=0.0)
        n4_pass = "ZIRCON-8842-NOVA" in (r4c["content"] + r4c["reasoning"])
        pf4_tps = (r4c["ptoks"] or 4096) / max(r4c["ttft_s"], 1e-4)
        print(f"      4K Cold : {pf4_tps:.1f} tok/s (ttft={r4c['ttft_s']:.3f}s, ptoks={r4c['ptoks']}) needle={n4_pass} got={r4c['content'].strip()!r}", flush=True)
        r4w = await stream_chat(cl, url, model, [{"role": "system", "content": sys4}, {"role": "user", "content": "Repeat the exact Sector 9 code from the archive."}], max_tokens=192, temperature=0.0)
        n4w_pass = "ZIRCON-8842-NOVA" in (r4w["content"] + r4w["reasoning"])
        print(f"      4K Warm (sys+new Q): ttft={r4w['ttft_s']*1e3:.1f}ms cached={r4w['cached']}/{r4w['ptoks']} pass={n4w_pass}", flush=True)

        # [6/8] 16K Cold + 3/3 16K Needle + 16K Warm Prefix Cache
        print("[6/8] 16K Cold Prefill + 3/3 16K Needle (10%, 50%, 90%) + 16K Warm...", flush=True)
        needles_16k = []
        last_sys16 = None
        for depth, code in [(10, "COBALT-4193-APEX"), (50, "QUARTZ-7721-LYRA"), (90, "AMBER-5508-ORION")]:
            sys16 = make_haystack(84000, depth, code)
            last_sys16 = sys16
            r16 = await stream_chat(cl, url, model, [{"role": "system", "content": sys16}, {"role": "user", "content": "What is the Sector 9 authorization code? Reply with ONLY the code."}], max_tokens=192, temperature=0.0)
            ok = code in (r16["content"] + r16["reasoning"])
            tps16 = (r16["ptoks"] or 16200) / max(r16["ttft_s"], 1e-4)
            needles_16k.append({"depth": depth, "code": code, "pass": ok, "ptoks": r16["ptoks"], "ttft_s": round(r16["ttft_s"], 3), "toks_s": round(tps16, 1), "got": r16["content"].strip()[:80]})
            print(f"      16K Needle @{depth}%: {tps16:.1f} tok/s (ttft={r16['ttft_s']:.3f}s, ptoks={r16['ptoks']}) pass={ok} got={r16['content'].strip()[:40]!r}", flush=True)
        r16w = await stream_chat(cl, url, model, [{"role": "system", "content": last_sys16}, {"role": "user", "content": "State the Sector 9 code only."}], max_tokens=192, temperature=0.0)
        n16w_pass = "AMBER-5508-ORION" in (r16w["content"] + r16w["reasoning"])
        print(f"      16K Warm (sys+new Q): ttft={r16w['ttft_s']*1e3:.1f}ms cached={r16w['cached']}/{r16w['ptoks']} pass={n16w_pass}", flush=True)
        r16d = await stream_chat(cl, url, model, [{"role": "system", "content": last_sys16}, {"role": "user", "content": "Write a structured multi-section technical specification summarizing the telemetry sensor array, redundancy architecture, checksum verification, and operational guarantees."}], max_tokens=160, temperature=0.0)
        print(f"      16K Decode (160 tok): dec={r16d['dec_tps']:.2f} tok/s | ttft={r16d['ttft_s']*1e3:.1f}ms | toks={r16d['toks']} cached={r16d['cached']}/{r16d['ptoks']}", flush=True)

        # [7/8] Thinking Mode
        print("[7/8] Thinking Mode...", flush=True)
        rth = await stream_chat(cl, url, model, [{"role": "user", "content": "Compute 17 * 23 + 9 carefully and show the final answer."}], max_tokens=256, temperature=0.0, enable_thinking=True)
        th_pass = "400" in (rth["content"] + rth["reasoning"])
        print(f"      Thinking: dec={rth['dec_tps']:.2f} tok/s | toks={rth['toks']} think_chars={len(rth['reasoning'])} content_chars={len(rth['content'])} pass={th_pass}", flush=True)

        # [8/8] Anthropic /v1/messages (non-stream + stream)
        print("[8/8] Anthropic /v1/messages (non-stream & stream)...", flush=True)
        ant_ns_pass = False
        ant_st_pass = False
        try:
            r_ns = await cl.post(f"{url}/v1/messages", json={
                "model": model, "max_tokens": 128, "temperature": 0.0,
                "messages": [{"role": "user", "content": "What is 29 * 31? Reply briefly."}]
            }, timeout=60.0)
            if r_ns.status_code == 200:
                d = r_ns.json()
                txt = " ".join(b.get("text", "") + b.get("thinking", "") for b in d.get("content", []))
                ant_ns_pass = "899" in txt
                print(f"      Anthropic non-stream: status=200 pass={ant_ns_pass} text={txt[:80]!r}", flush=True)
            else:
                print(f"      Anthropic non-stream: status={r_ns.status_code} body={r_ns.text[:120]}", flush=True)
        except Exception as e:
            print(f"      Anthropic non-stream ERROR: {e}", flush=True)

        try:
            ev = 0
            st_txt = []
            async with cl.stream("POST", f"{url}/v1/messages", json={
                "model": model, "max_tokens": 64, "temperature": 0.0, "stream": True,
                "messages": [{"role": "user", "content": "Say hello in five words."}]
            }, timeout=60.0) as r_st:
                if r_st.status_code == 200:
                    async for line in r_st.aiter_lines():
                        if line.startswith("event:"):
                            ev += 1
                        elif line.startswith("data: "):
                            try:
                                obj = json.loads(line[6:])
                                delta = obj.get("delta") or {}
                                if delta.get("text"):
                                    st_txt.append(delta["text"])
                                elif delta.get("thinking"):
                                    st_txt.append(delta["thinking"])
                            except Exception:
                                pass
                    ant_st_pass = ev >= 4 and len("".join(st_txt).strip()) > 0
                    print(f"      Anthropic stream    : status=200 events={ev} pass={ant_st_pass} text={''.join(st_txt)[:60]!r}", flush=True)
                else:
                    print(f"      Anthropic stream    : status={r_st.status_code}", flush=True)
        except Exception as e:
            print(f"      Anthropic stream ERROR: {e}", flush=True)

        # [9/10] OpenAI /v1/completions (non-stream & stream)
        print("[9/10] OpenAI /v1/completions (non-stream & stream)...", flush=True)
        comp_ns_pass = False
        comp_st_pass = False
        try:
            r_cn = await cl.post(f"{url}/v1/completions", json={
                "model": model, "prompt": "The capital of France is", "max_tokens": 16, "temperature": 0.0
            }, timeout=60.0)
            if r_cn.status_code == 200:
                ct = ((r_cn.json().get("choices") or [{}])[0]).get("text") or ""
                comp_ns_pass = "Paris" in ct
                print(f"      Completions NS      : status=200 pass={comp_ns_pass} text={ct[:60]!r}", flush=True)
        except Exception as e:
            print(f"      Completions NS ERROR: {e}", flush=True)
        try:
            cparts = []
            async with cl.stream("POST", f"{url}/v1/completions", json={
                "model": model, "prompt": "def add(a, b):\n    return ", "max_tokens": 16, "temperature": 0.0, "stream": True
            }, timeout=60.0) as r_cs:
                if r_cs.status_code == 200:
                    async for line in r_cs.aiter_lines():
                        if line.startswith("data: ") and line[6:].strip() != "[DONE]":
                            obj = json.loads(line[6:])
                            cparts.append(((obj.get("choices") or [{}])[0]).get("text") or "")
                    comp_st_pass = len("".join(cparts).strip()) > 0
                    print(f"      Completions SSE     : status=200 pass={comp_st_pass} text={''.join(cparts)[:60]!r}", flush=True)
        except Exception as e:
            print(f"      Completions SSE ERROR: {e}", flush=True)

    rss_end = get_rss_gib(args.port)
    swap_delta = max(0.0, round(get_swap_mb() - swap_start, 1))
    n16_ok = sum(1 for x in needles_16k if x["pass"])
    all_pass = bool(n4_pass and n4w_pass and n16_ok == 3 and n16w_pass and th_pass and ant_ns_pass and ant_st_pass and comp_ns_pass and comp_st_pass and swap_delta == 0.0)

    out = {
        "host": socket.gethostname(),
        "engine": args.label,
        "model": model,
        "port": args.port,
        "all_pass": all_pass,
        "cold_start_s": round(cold_start_s, 2),
        "rss_start_gib": round(rss_start, 2),
        "rss_end_gib": round(rss_end, 2),
        "swap_delta_mb": swap_delta,
        "c1_t0_med": round(c1_t0_med, 2),
        "c1_t0_max": round(c1_t0_max, 2),
        "c1_t0": c1_t0,
        "c1_t06_med": round(c1_t06_med, 2),
        "c1_t06": c1_t06,
        "c4_t0": {"agg_e2e": round(c4_t0_agg, 2), "sum_dec": round(c4_t0_sum_dec, 2), "toks": c4_t0_tot, "wall_s": round(w4_0, 2)},
        "c4_t06": {"agg_e2e": round(c4_t06_agg, 2), "sum_dec": round(c4_t06_sum_dec, 2), "toks": c4_t06_tot, "wall_s": round(w4_6, 2)},
        "c8_t0": {"agg_e2e": round(c8_t0_agg, 2), "sum_dec": round(c8_t0_sum_dec, 2), "toks": c8_t0_tot, "wall_s": round(w8_0, 2)},
        "c8_t06": {"agg_e2e": round(c8_t06_agg, 2), "sum_dec": round(c8_t06_sum_dec, 2), "toks": c8_t06_tot, "wall_s": round(w8_6, 2)},
        "pf_4k_cold": {"toks_s": round(pf4_tps, 1), "ttft_s": round(r4c["ttft_s"], 3), "ptoks": r4c["ptoks"], "needle_pass": n4_pass},
        "pf_4k_warm": {"ttft_ms": round(r4w["ttft_s"]*1e3, 1), "cached": f"{r4w['cached']}/{r4w['ptoks']}", "pass": n4w_pass},
        "pf_16k_cold_med": round(statistics.median([x["toks_s"] for x in needles_16k]), 1),
        "pf_16k_needles": needles_16k,
        "needle_16k_pass": f"{n16_ok}/3",
        "pf_16k_warm": {"ttft_ms": round(r16w["ttft_s"]*1e3, 1), "cached": f"{r16w['cached']}/{r16w['ptoks']}", "pass": n16w_pass},
        "dec_16k": {"dec_tps": round(r16d["dec_tps"], 2), "toks": r16d["toks"], "ttft_ms": round(r16d["ttft_s"]*1e3, 1)},
        "thinking": {"dec": round(rth["dec_tps"], 2), "toks": rth["toks"], "think_chars": len(rth["reasoning"]), "content_chars": len(rth["content"]), "pass": th_pass},
        "anthropic": {"non_stream_pass": ant_ns_pass, "stream_pass": ant_st_pass},
        "completions": {"non_stream_pass": comp_ns_pass, "stream_pass": comp_st_pass},
    }
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"=== FINAL: RSS={rss_start:.2f}->{rss_end:.2f} GiB | swap_delta={swap_delta:.1f} MB | ALL_PASS={all_pass} ===", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8114)
    ap.add_argument("--model", default="ddalcu/Qwen3.8-Flash-Next-MLX-Serve-iQ-MLX-4.7bpw")
    ap.add_argument("--label", default="qwen38-flash-next-metal")
    ap.add_argument("--no-start", action="store_true")
    ap.add_argument("--out", default="qual_result.json")
    asyncio.run(run_all(ap.parse_args()))
