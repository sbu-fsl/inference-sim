#!/usr/bin/env python3
"""Energy of KV restore-versus-recompute policies on public agentic traces with long prompts and KV reuse.

The same four arms as run.py (no-offload, restore, recompute, io_aware), on three public traces instead of KIRA's
synthetic workloads:

  weka           SemiAnalysis Claude Code sessions, cc-traces-weka-062126-256k (Apache-2.0)
  exgentic       Exgentic agent-llm-traces, the SWE-bench sessions (CDLA-Permissive-2.0)
  freeinference  FreeInference agentic trace, one day, main-agent requests (CC-BY-4.0)

Each is fetched at a pinned revision into work/datasets (gitignored; never committed) and sha256-checked, then
converted by BLIS's own `convert weka` / `convert otel` (FreeInference is first reshaped to OTel chat spans: one
span per main-agent request with its provider token counts and gateway times). Every prompt is capped at the
model's 262,144-token context (--max-context-mode truncate: a session keeps its rounds up to the first one over).

    python3 experiments/kv-restore-kira/agentic.py --python <python with pyyaml>
"""
import argparse, hashlib, json, os, statistics, subprocess, sys, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import run  # KIRA runner: overlays, scenarios, energy config, H100 constants

DATA = run.WORK / "datasets"
TRACES = run.WORK / "traces" / "agentic"
MAX_CONTEXT = 262144  # Qwen3-4B-Instruct-2507 max_position_embeddings
# A recorded gap between a session's calls is capped at 60 s: Weka's are uncapped by default and include hours away
# from the keyboard, which would make the GPU's idle draw the whole result.
THINK_CAP = "60s"
HF = "https://huggingface.co/datasets"
SOURCES = {
    "weka": (f"{HF}/semianalysisai/cc-traces-weka-062126-256k/resolve/8fecd2fc56694469f758f0afbbb6335ad3043740/traces.jsonl",
             DATA / "weka" / "traces.jsonl", "e39cd2ff3eba21d4a3664be51da743ac3d2149a1933898cafc7bfeac8147eeef"),
    "freeinference": (f"{HF}/harvardMadsys/freeinference_agentic_trace/resolve/8e19f778bea4574b727df4f3b6f3faf598fa3dd4/"
                      "release/2026-08-02_2026-08-08/traces/2026-08-04.jsonl.zst",
                      DATA / "freeinference" / "2026-08-04.jsonl.zst",
                      "9672cb76de5be056a6d16b02c61e5716ddc9a61d1dcb919d0b0a24d2d236f6f8"),
    # Exgentic/agent-llm-traces @ 70036b93a04e61b0ea2706a68b962f4f26774587, rows with benchmark = 'swebench', in
    # the datasets-server's row order (it serves the dataset's head revision, so the sha256 pins what it served).
    "exgentic": (None, DATA / "exgentic" / "swebench.jsonl",
                 "762ba1f6ae63eb81b0089a547a5c4e2a88db1b149ef7a3810b1f3588880e6ba1"),
}


def fetch(name):
    url, path, sha = SOURCES[name]
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        if url:
            urllib.request.urlretrieve(url, path)
        else:
            exgentic_rows(path)
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    if h.hexdigest() != sha:
        sys.exit(f"{path}: sha256 {h.hexdigest()} is not the pinned {sha}; delete it to refetch")
    return path


def exgentic_rows(path):
    with open(path, "w") as out:
        off = 0
        while True:
            q = urllib.parse.urlencode({"dataset": "Exgentic/agent-llm-traces", "config": "default", "split": "train",
                                        "where": "\"benchmark\"='swebench'", "offset": off, "length": 50})
            d = json.load(urllib.request.urlopen("https://datasets-server.huggingface.co/filter?" + q, timeout=300))
            for r in d["rows"]:
                out.write(json.dumps(r["row"]) + "\n")
            off += len(d["rows"])
            if not d["rows"] or off >= d["num_rows_total"]:
                return


def iso(ms):
    return datetime.fromtimestamp(int(ms) / 1000, timezone.utc).isoformat()


def freeinference_spans(src, dst):
    """One OTel chat span per main-agent request (a subagent's nested session is not replayed, as Weka's)."""
    raw = subprocess.run(["zstd", "-dc", str(src)], check=True, capture_output=True).stdout.decode()
    with open(dst, "w") as out:
        for line in raw.splitlines():
            s = json.loads(line)
            spans = [{"span_id": f"{s['session_id']}-{r['step']}", "trace_id": s["session_id"],
                      "name": f"chat {r['model']}", "start_time": iso(r["start_ms"]),
                      "end_time": iso(r["end_ms"]), "status": {"code": 1},
                      "attributes": {"gen_ai.operation.name": "chat",
                                     "gen_ai.usage.input_tokens": r["provider_tokens"]["prompt"],
                                     "gen_ai.usage.output_tokens": r["provider_tokens"]["completion"]}}
                     for r in s["requests"] if r.get("provider_tokens")]
            if spans:
                out.write(json.dumps({"session_id": s["session_id"], "spans": spans}) + "\n")


def exgentic_spans(src, dst):
    """Each session's spans, tagged with the row's session_id (the converter reads it per span). Message text is
    kept on the first span only: the converter reads the first call's system prompt, and nothing else of it."""
    with open(src) as f, open(dst, "w") as out:
        for line in f:
            row = json.loads(line)
            spans = row["spans"]
            for i, sp in enumerate(spans):
                sp["session_id"] = row["session_id"]
                if i:
                    for k in ("gen_ai.input.messages", "gen_ai.output.messages", "gen_ai.tool.definitions"):
                        sp["attributes"].pop(k, None)
            out.write(json.dumps({"spans": spans}) + "\n")


def convert(name):
    """The workload's TraceV2 stem (written once)."""
    stem = TRACES / name
    if Path(f"{stem}.yaml").exists():
        return stem
    TRACES.mkdir(parents=True, exist_ok=True)
    src = fetch(name)
    cap = ["--max-context", str(MAX_CONTEXT), "--max-context-mode", "truncate", "--max-think-time", THINK_CAP,
           "--trace-output", str(stem)]
    if name == "weka":
        args = ["convert", "weka", "--input", str(src), "--drop-subagents", *cap]
    else:
        spans = TRACES / f"{name}.spans.jsonl"
        (freeinference_spans if name == "freeinference" else exgentic_spans)(src, spans)
        src = spans
        args = ["convert", "otel", "--input", str(src), *cap]
    r = subprocess.run([str(run.WORK / "blis"), *args], capture_output=True, text=True)
    if r.returncode:
        sys.exit(f"convert {name}: {r.stderr[-3000:]}")
    return stem


GPU_UTIL = 0.9  # vLLM's default: the GPU KV cache holds a full-context request
CASES = []  # (workload, DRAM GiB, disk), set in main
ARMS = run.ARMS


def run_one(wl, gib, disk, arm, seed, conc, total, cat, reg, evict="lru", dtype="auto"):
    stem = TRACES / wl
    sc = run.scenario("agentic", GPU_UTIL, 0 if arm == "no-offload" else gib, disk, evict, dtype)
    tag = f"{wl}-{gib}g-{disk}-{arm}-s{seed}" + (f"-{evict}" if evict != "lru" else "") + (f"-{dtype}" if dtype != "auto" else "")
    raw = run.WORK / "raw-agentic"
    raw.mkdir(parents=True, exist_ok=True)
    e = raw / f"{tag}.energy.yaml"
    e.write_text(run.ENERGY.replace("SECONDARY", f"{run.DISK_W[disk] / (run.DISKS[disk][1] / 1e3):.3f}"))
    args = ["replay", "--trace-header", f"{stem}.yaml", "--trace-data", f"{stem}.csv", "--scenario", sc.name,
            "--scenarios", str(sc.parent), "--session-mode", "closed-loop", "--concurrent-sessions", str(conc),
            "--total-sessions", str(total), "--shuffle-corpus", "--seed", str(seed),
            "--energy-config", str(e), "--energy-report", str(raw / f"{tag}.energy.json")]
    if arm not in ("no-offload", "restore"):
        k = raw / f"{tag}.restore.yaml"
        k.write_text(f"policy: {arm}\npeak_tflops: {run.H100['peak_tflops']}\nactive_params_b: {run.H100['active_params_b']}\n")
        args += ["--kv-restore-config", str(k)]
    r = run.blis(args, cat, reg)
    if r.returncode:
        sys.exit(f"{tag}: blis replay failed\n{r.stderr[-3000:]}")
    (raw / f"{tag}.result.json").write_text(r.stdout)
    en = json.loads((raw / f"{tag}.energy.json").read_text())
    rows = json.loads(r.stdout)["request_rows"]
    done = [x for x in rows if x["fate"] == "completed"]
    c, i = en["cluster"], en["instances"][0]
    tiers = i.get("io_bytes_by_tier", {})
    sec = [v for t, v in tiers.items() if t != "cpu"]
    return {"case": f"{wl} {disk[5:].upper().replace('NVME', 'NVMe')} {gib}G", "arm": arm, "seed": seed,
            "evict": evict, "dtype": "bf16" if dtype == "auto" else dtype,
            "requests": len(rows), "completed": len(done), "gpu_j": c["gpu_j"], "io_j": c.get("io_j", 0.0),
            "total_j": c.get("total_j", c["gpu_j"]), "out_tokens_j": c.get("total_j_per_output_token", c["j_per_output_token"]),
            "prefill_tokens": i["prefill_tokens"], "dram_load_gb": tiers.get("cpu", {}).get("load", 0) / 1e9,
            "disk_read_gb": sum(v.get("load", 0) for v in sec) / 1e9,
            "disk_write_gb": sum(v.get("store", 0) for v in sec) / 1e9, "sim_s": en["sim_seconds"],
            "ttft_p50_s": statistics.median(x["ttft_us"] for x in done) / 1e6,
            "e2e_mean_s": statistics.mean(x["e2e_us"] for x in done) / 1e6}


# workload -> (concurrent sessions, sessions replayed): enough live sessions that their KV overflows the GPU cache
# (~460K tokens at GPU_UTIL), so the offload tiers serve the reuse.
LOAD = {"weka": (8, 16), "exgentic": (16, 64), "freeinference": (8, 16)}  # exgentic at 32 live thrashes 32 GiB
DRAM = (32, 128)  # GiB: above the 10 GiB floor; one 262K-token session's KV is ~36 GiB
DISKS = ("ibm1_sata", "ibm1_nvme")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    ap.add_argument("--python", default=sys.executable, help="a python with pyyaml, for derive_graph.py")
    ap.add_argument("--study", choices=("agentic", "eviction-compression"), default="agentic",
                    help="eviction-compression: FIFO vs LRU CPU-tier eviction and fp8 vs bf16 KV, NVMe only, against "
                         "the lru/bf16 rows of results-agentic.json")
    a = ap.parse_args()
    run.WORK.mkdir(exist_ok=True)
    subprocess.run(["go", "build", "-o", str(run.WORK / "blis"), "main.go"], cwd=run.REPO, check=True)
    cat, reg = run.build_overlays(a.python)
    for wl in LOAD:
        print(wl, stats(convert(wl)), file=sys.stderr)
    seeds = range(1, a.seeds + 1)
    if a.study == "agentic":
        jobs = [(wl, gib, disk, arm, s, "lru", "auto") for wl in LOAD for gib in DRAM for disk in DISKS for arm in ARMS
                for s in seeds]
    else:  # FIFO only where the CPU tier is read; fp8 under every arm
        jobs = [(wl, gib, "ibm1_nvme", arm, s, ev, dt) for wl in LOAD for gib in DRAM for s in seeds
                for arm, ev, dt in [(x, "fifo", "auto") for x in ("restore", "io_aware")] + [(x, "lru", "fp8") for x in ARMS]]
    for wl, gib, disk, arm, _, ev, dt in jobs:  # shared scenario files, written before the parallel runs
        run.scenario("agentic", GPU_UTIL, 0 if arm == "no-offload" else gib, disk, ev, dt)
    jobs.sort(key=lambda j: j[0] != "weka")  # longest first
    with ThreadPoolExecutor(a.jobs) as ex:
        res = list(ex.map(lambda j: run_one(*j[:5], *LOAD[j[0]], cat, reg, *j[5:]), jobs))
    if a.study == "agentic":
        (run.HERE / "results-agentic.json").write_text(json.dumps({"load": LOAD, "runs": res}, indent=1) + "\n")
        table(res, [(arm, "lru", "bf16") for arm in ARMS], "results-agentic.md", HEADER)
        return
    base = [dict(r, evict="lru", dtype="bf16") for r in json.loads((run.HERE / "results-agentic.json").read_text())["runs"]
            if "NVMe" in r["case"] and r["seed"] in seeds]
    (run.HERE / "results-eviction-compression.json").write_text(json.dumps({"load": LOAD, "runs": res}, indent=1) + "\n")
    variants = [(arm, ev, dt) for arm in ARMS for ev, dt in (("lru", "bf16"), ("fifo", "bf16"), ("lru", "fp8"))]
    table(base + res, variants, "results-eviction-compression.md", HEADER_EC)


def table(res, variants, out, header):
    keys = ["completed", "requests", "total_j", "gpu_j", "io_j", "out_tokens_j", "prefill_tokens", "dram_load_gb",
            "disk_read_gb", "disk_write_gb", "ttft_p50_s", "e2e_mean_s"]
    lines = ["| case | arm | eviction | KV | completed / requests | total kJ | GPU kJ | I/O kJ | J/output token | prefill Mtok | "
             "DRAM→GPU GB | disk read GB | disk write GB | TTFT p50 s | E2E mean s |",
             "|---|---|---|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|"]
    cases = list(dict.fromkeys(r["case"] for r in res))
    for c in cases:
        for arm, ev, dt in variants:
            rs = [r for r in res if r["case"] == c and r["arm"] == arm and r.get("evict", "lru") == ev
                  and r.get("dtype", "bf16") == dt]
            if not rs:
                continue
            m = {k: statistics.mean(r[k] for r in rs) for k in keys}
            lines.append(f"| {c} | {arm} | {ev} | {dt} | {m['completed']:.0f} / {m['requests']:.0f} | {m['total_j'] / 1e3:.1f} | "
                         f"{m['gpu_j'] / 1e3:.1f} | {m['io_j'] / 1e3:.2f} | {m['out_tokens_j']:.3f} | "
                         f"{m['prefill_tokens'] / 1e6:.2f} | {m['dram_load_gb']:.1f} | {m['disk_read_gb']:.1f} | "
                         f"{m['disk_write_gb']:.1f} | {m['ttft_p50_s']:.2f} | {m['e2e_mean_s']:.2f} |")
    (run.HERE / out).write_text(header + "\n".join(lines) + "\n")
    print("\n".join(lines))


HEADER = """# KV restore policies on public agentic traces: energy and latency

`python3 experiments/kv-restore-kira/agentic.py` (3 Dec 2026, branch kv-restore-policies). Mean over 3 seeds per cell.
Model Qwen3-4B-Instruct-2507 (max_model_len 262,144) on one **H100** (gpu_memory_utilization 0.9, ~460K GPU KV
tokens); energy and disks as in results.md (utilization power model, KIRA's ibm1 SATA and NVMe; I/O J/GB placeholders).

Workloads (fetched at pinned revisions, sha256-checked, never committed; see agentic.py):
- **weka**: SemiAnalysis Claude Code sessions (cc-traces-weka-062126-256k), main agent only (sub-agents dropped).
  8 live sessions, 16 replayed.
- **exgentic**: Exgentic agent-llm-traces, SWE-bench sessions. 16 live, 64 replayed.
- **freeinference**: FreeInference agentic trace, 2026-08-04, main-agent requests. 8 live, 16 replayed.

Each is replayed closed-loop (`--concurrent-sessions`, `--shuffle-corpus`; one seed draws the same sessions for every
arm). Prompts over 262,144 tokens end their session (convert `--max-context-mode truncate`); gaps between a
session's calls are capped at 60 s. Every offload arm runs CPU DRAM (32 or 128 GiB) plus the disk. **DRAM→GPU GB**
is KV loaded into the GPU; **disk read GB** is KV read from disk into DRAM; **disk write GB** is KV written to disk.

Reading the table:
- At 32 GiB, disk read is far above DRAM→GPU for restore (weka NVMe 38x, freeinference NVMe 7x). One weka session's
  KV (up to ~36 GB at 256K tokens) does not fit in 32 GiB DRAM, so the tiering promotion path (a port of vLLM's
  tiering manager.py) evicts chunks it promoted for the same request and reads them again on the next lookup.
- At 128 GiB, restore < io_aware < recompute on every seed of every workload. At 32 GiB that thrash flips it on
  weka: io_aware uses less energy than restore on 5 of 6 weka seeds (and 1 of 3 exgentic SATA seeds), because it
  recomputes instead of reading those chunks back. This is the case the I/O-aware policy is for.
- weka draws 16 of its sessions per seed, so cells swing about ±25% across seeds. Its TTFT p50 is noisy; compare
  arms within a seed, or use the energy columns.

"""


def stats(stem):
    import csv
    rows = list(csv.DictReader(open(f"{stem}.csv")))
    sess = {r["session_id"] for r in rows}
    return {"sessions": len(sess), "requests": len(rows)}




HEADER_EC = """# CPU DRAM eviction (FIFO vs LRU) and KV compression (fp8 vs bf16) on public agentic traces

`python3 experiments/kv-restore-kira/agentic.py --study eviction-compression` (4 Dec 2026, branch kv-restore-policies).
Same model, GPU, workloads, load and energy model as results-agentic.md; NVMe disk only, 32 and 128 GiB DRAM, mean
over 3 seeds per cell (the same sessions per seed in every row). The lru/bf16 rows are results-agentic.md's.

- **eviction**: the CPU DRAM tier's `eviction_policy`. lru is vLLM's; fifo evicts in insertion order and no hit
  refreshes a chunk (vLLM ships no FIFO; BLIS models it as an out-of-tree policy). FIFO runs only under restore and
  io_aware, the arms that read the DRAM tier.
- **KV**: `kv_cache_dtype`. fp8 halves KV bytes per token, so the GPU holds twice the tokens and every DRAM/disk
  transfer carries half the bytes. Its accuracy loss is not modelled.

Reading the table (per-seed changes against the lru/bf16 row of the same seed):
- **Eviction is second order.** FIFO is within ±4% of LRU on 17 of the 18 seed pairs under restore and on most under
  io_aware. Under io_aware at 128 GiB FIFO costs more on every seed (weka +0.3 to +1.6%, exgentic +1.9 to +5.3%,
  freeinference +0.5 to +11.1%), consistent with FIFO evicting a reused prefix's head first. Under restore on weka FIFO is
  0.1 to 2.0% cheaper on all 6 seeds, where both read heavily from disk.
- **fp8 is first order.** It cuts total energy in every cell: 13.5 to 21% (exgentic restore), 33 to 37% (weka
  no-offload), 55 to 56% (weka restore at 32 GiB), up to 72% (freeinference no-offload). Most of it is GPU capacity
  (twice the tokens, so far less prefill), but at near-equal prefill (exgentic restore 32 GiB, 5.11 vs 5.24 Mtok) it
  still costs 18% less, so the kernel prices each step cheaper too.
- With fp8 the offload tiers matter less: on exgentic and freeinference the working set fits on the GPU and every
  arm lands within about 5% of fp8 no-offload. On weka (contexts up to 256K) fp8 plus restore is still best.

"""


if __name__ == "__main__":
    main()
