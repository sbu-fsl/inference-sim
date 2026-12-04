#!/usr/bin/env python3
"""Energy of KV restore-versus-recompute policies on KIRA's workloads.

Replays KIRA's KV-offload workloads (sbu-fsl/KIRA, archive/docs/2026-10-26-performance.md) through BLIS
under four arms and reports energy and latency:

  no-offload  KIRA's "recompute" arm: no offload connector at all
  restore     vLLM's OffloadingConnector as shipped: every CPU/disk hit is loaded (KIRA's "stock" arm)
  recompute   the connector stores, but every hit is recomputed (--kv-restore-config policy: recompute)
  io_aware    the HotStorage '26 I/O-aware split (sbu-fsl/KVC-TierSim simulator/core/policies/io_aware.py)

Workloads, DRAM budgets, disks, engine settings and the GPU KV budget are KIRA's (the generator is
experiments/kv-offload-kira/kira_repro.py's case_trace, unchanged). The model is KIRA's, Qwen3-4B-Instruct-2507.
The GPU is NOT: KIRA ran an RTX A5000 (ibm1) and a Quadro RTX 6000 (ibm2), which this catalog does not carry;
this runs an H100, the GPU whose power model is validated (experiments/energy, utilization model, held-out
power MAPE 13.2% on vLLM 0.32). Absolute numbers are therefore not KIRA's; the comparison between arms is.

    python3 experiments/kv-restore-kira/run.py            # builds blis, the overlays, runs every case
    python3 experiments/kv-restore-kira/run.py --seeds 1  # one seed per case

Third-party data (Qwen's config.json) is fetched at a pinned revision and sha256-checked, never committed.
"""
import argparse, hashlib, json, os, random, statistics, subprocess, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
WORK = HERE / "work"  # gitignored: overlays, scenarios, traces, raw outputs
GIB = 2**30
PASS_GAP_S = 600
MODEL = "qwen3-4b-instruct-2507"
QWEN_CONFIG = ("https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/resolve/cdbee75f17c01a7cc42f958dc650907174af0554/config.json",
               "5beea1a4a34c62782bfb2f911c606741a3bab8f92d80a118fa053c28af12e8ba")
CLASSES = {"agent": (58982, 6554, 256), "chat": (102, 922, 256)}  # prefix, suffix, output tokens (KIRA)
# KIRA's four disk tiers: fio 2 MiB sequential direct I/O, 4 jobs, depth 16, 22 Oct 2026 (KIRA
# archive/docs/2026-10-26-performance.md). MB/s == bytes/us. base latency assumed from the catalog's classes.
DISKS = {
    "ibm1_sata": ("ibm1 Intel SSDSC2KG96 960 GB SATA", 561.0, 512.0, 150.0),
    "ibm1_nvme": ("ibm1 Samsung 970 EVO Plus 500 GB NVMe", 2568.0, 3221.0, 100.0),
    "ibm2_sata": ("ibm2 Crucial MX500 1 TB SATA", 507.0, 518.0, 150.0),
    "ibm2_nvme": ("ibm2 Samsung PM953 960 GB NVMe", 1017.0, 764.0, 100.0),
}
# (label, class, prefixes, sightings, req/s, DRAM GiB, disk, GPU KV tokens) -- KIRA's E32/E33/E1 cases.
# GPU KV tokens: ibm1 95,696 (KIRA batch 1's reported budget), ibm2 4,096 blocks (KIRA's cap).
# DRAM: 10 GiB, the smallest reasonable host budget, so the disk serves the hits; the agent cases also
# run at KIRA's 32 GiB. (KIRA's chat 4 GiB is below that floor and is not run.)
CASES = [(f"{name} {disk[5:].upper().replace('NVME', 'NVMe')} {gib}G", cls, pool, sight, rate, gib, disk, kv)
         for name, cls, pool, sight, rate, dram, dev, kv in [
             ("agent_spill", "agent", 22, 2, 1 / 64, (10, 32), "ibm1", 95696),
             ("agent_hot", "agent", 4, 3, 1 / 64, (10, 32), "ibm1", 95696),
             ("chat", "chat", 150, 2, 0.5, (10,), "ibm2", 65536)]
         for gib in dram for disk in (f"{dev}_sata", f"{dev}_nvme")]
ARMS = ["no-offload", "restore", "recompute", "io_aware"]
H100 = {"peak_tflops": 989.5, "active_params_b": 4.02}  # catalog hardware/h100.yaml TFlopsPeak; Qwen3-4B
# experiments/energy findings/blis-vllm-0.32/h100/gate.json: the utilization model's fitted constants. Its
# "idle_w" is the curve's MFU-0 floor (floor_w); idle_w between steps is the example file's 60 W.
ENERGY = ("model: utilization\nidle_w: 60\npue: 1.0\nutilization: {floor_w: 436.40, max_w: 689.07, mfu_sat: 0.15, "
          "gamma: 0.75, peak_tflops: 989.5, active_params_b: 4.02}\n"
          "io: {host_gpu_j_per_gb: 0.3, secondary_j_per_gb: SECONDARY}\n")
# secondary_j_per_gb per disk: drive active power / its fio read rate (J/GB = W / (GB/s)). Placeholders from
# typical datasheet active power (SATA ~3 W, NVMe ~6 W); calibrate with measured drive power.
DISK_W = {"ibm1_sata": 3.0, "ibm1_nvme": 6.0, "ibm2_sata": 3.0, "ibm2_nvme": 6.0}
# each drive's capacity (KIRA's device table: 960 GB, 500 GB, 1 TB, 960 GB)
DISK_BYTES = {"ibm1_sata": 960 * 10**9, "ibm1_nvme": 500 * 10**9, "ibm2_sata": 10**12, "ibm2_nvme": 960 * 10**9}


def build_overlays(py):
    cat, reg = WORK / "catalog", WORK / "registry"
    mdir = cat / "models" / MODEL
    mdir.mkdir(parents=True, exist_ok=True)
    cfg = mdir / "config.json"
    if not cfg.exists():
        cfg.write_bytes(urllib.request.urlopen(QWEN_CONFIG[0]).read())
    if hashlib.sha256(cfg.read_bytes()).hexdigest() != QWEN_CONFIG[1]:
        cfg.unlink()
        sys.exit(f"{cfg}: sha256 mismatch with {QWEN_CONFIG[0]}")
    (mdir / "model.yaml").write_text(
        f"name: {MODEL}\nsource:\n  provider: huggingface\n  repo: Qwen/Qwen3-4B-Instruct-2507\n"
        "  revision: cdbee75f17c01a7cc42f958dc650907174af0554\n  retrieved: 2026-10-28\nlicence:\n  id: Apache-2.0\n"
        "  evidence: https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/raw/cdbee75f17c01a7cc42f958dc650907174af0554/README.md\n")
    subprocess.run([py, str(REPO / "substrate/catalog/scripts/derive_graph.py"), str(cat), "--model", MODEL],
                   check=True, capture_output=True)
    (cat / "devices").mkdir(exist_ok=True)
    # a device file replaces the catalog's whole: the embedded tiers, then KIRA's disks
    (cat / "devices" / "storage.yaml").write_text((REPO / "substrate/catalog/devices/storage.yaml").read_text() + "".join(
        f"{d}:\n  _comment: \"KIRA {what}; its terms are the overlay's offload_tier_{d}_* entries.\"\n"
        for d, (what, *_r) in DISKS.items()))
    (reg / "coefficients").mkdir(parents=True, exist_ok=True)
    ents = []
    for d, (what, rd, wr, lat) in DISKS.items():
        for name, value, units, why in ((f"offload_tier_{d}_read_rate", rd, "bytes_per_us", "fio sequential read"),
                                        (f"offload_tier_{d}_write_rate", wr, "bytes_per_us", "fio sequential write"),
                                        (f"offload_tier_{d}_base_latency", lat, "us_per_transfer",
                                         "ASSUMED from the catalog class (sata_ssd 150 / nvme_gen3 100 us)")):
            ents.append(f"  - {name}:\n      value: {value}\n      units: {units}\n      method: assumed\n"
                        f"      fitted: false\n      scope: {{hardware: [h100]}}\n      sources:\n"
                        f"        - {{kind: measured_case, cite: \"KIRA archive/docs/2026-10-26-performance.md fio, {what}\", role: primary}}\n"
                        f"      rationale: >\n        {why}, KIRA {what}.\n")
    (reg / "coefficients" / "cost-model-offload-tiers.yaml").write_text(
        "kind: CoefficientSet\nname: cost-model-offload-tiers\ncoefficients:\n" + "".join(ents))
    return cat, reg


def scenario(cls, util, gib, disk, evict="lru", dtype="auto"):
    name = f"kira-{cls}-u{util:.4f}-{gib}g-{disk or 'none'}" + (f"-{evict}" if evict != "lru" else "") + \
        (f"-{dtype}" if dtype != "auto" else "")
    mml = {"agent": 66112, "chat": 8192}.get(cls, 262144)  # KIRA's max-model-len (+256 for the warm round's carried output); else Qwen3-4B's context
    off = ""
    if gib:
        off = (f"offload:\n  connector: OffloadingConnector\n  spec: TieringOffloadingSpec\n  eviction_policy: {evict}\n"
               f"  tiers:\n    - {{tier: cpu_dram, bytes: {gib * GIB}}}\n"
               f"    - {{tier: {disk}, bytes: {DISK_BYTES[disk]}}}\n")
    p = WORK / "scenarios" / f"{name}.yaml"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.exists() or p.write_text(f"""kind: Scenario
name: {name}
engine:
  kind: vllm
model: {MODEL}
coefficients: [cost-model-primitives, cost-model-collectives, cost-model-host-overheads, cost-model-attention, cost-model-recurrent, cost-model-memory, cost-model-offload-tiers]
cluster:
  hardware: h100
  nodes: 1
  gpus_per_node: 1
---
kind: Deployment
name: {name}
pools:
  - role: colocated
    nodes: 1
    parallel: {{tp: 1, pp: 1, dp: 1, enable_expert_parallel: false}}
    engine:
      kv_cache_dtype: {dtype}
      block_size: 16
      max_num_batched_tokens: 2048
      max_num_seqs: 256
      max_model_len: {mml}
      enforce_eager: true  # KIRA serve.sh --enforce-eager
      gpu_memory_utilization: {util}
      enable_prefix_caching: true
{off}""")
    return p


# --- KIRA's workload generator (experiments/kv-offload-kira/kira_repro.py, unchanged) -----------------------
def write_trace(stem, rows, accumulate):
    if Path(f"{stem}.v4.yaml").exists():  # written once, before the parallel runs read it
        return Path(f"{stem}.v4")
    stem.parent.mkdir(parents=True, exist_ok=True)
    Path(f"{stem}.yaml").write_text("trace_version: 3\ntime_unit: microseconds\nmode: real\nwarm_up_requests: 0\n"
                                    "workload_seed: 1\n" + ("session_context_growth: accumulate\n" if accumulate else ""))
    cols = ("request_id,client_id,tenant_id,slo_class,session_id,round_index,prefix_group,prefix_length,"
            "streaming,input_tokens,output_tokens,text_tokens,image_tokens,audio_tokens,video_tokens,"
            "reason_ratio,model,deadline_us,server_input_tokens,arrival_time_us,send_time_us,"
            "first_chunk_time_us,last_chunk_time_us,num_chunks,status,error_message,finish_reason")
    lines = [cols] + [f"{rid},c,,,{s},{rnd},{g},{pre},false,{inp},{out},0,0,0,0,0,,0,0,{int(t * 1e6)},{int(t * 1e6)},0,0,0,ok,,"
                      for rid, (s, rnd, g, pre, inp, out, t) in enumerate(rows)]
    Path(f"{stem}.csv").write_text("\n".join(lines) + "\n")
    return v4(stem)


def v4(stem):
    """The v3 trace converted to the version this build reads (blis convert trace); returns the new stem."""
    out = Path(f"{stem}.v4")
    if not Path(f"{out}.yaml").exists():
        r = subprocess.run([str(WORK / "blis"), "convert", "trace", "--header", f"{stem}.yaml", "--data", f"{stem}.csv",
                            "--trace-output", str(out)], capture_output=True, text=True)
        if r.returncode:
            sys.exit(f"convert {stem}: {r.stderr[-2000:]}")
    return out


def case_trace(name, cls, pool, sightings, rate, seed):
    pre, suf, out = CLASSES[cls]
    rng = random.Random(seed)
    order = [i for i in range(pool) for _ in range(sightings)]
    rng.shuffle(order)
    t, cold = 0.0, []
    for i in order:
        t += rng.expovariate(rate)
        cold.append((i, t))
    warm0 = t + PASS_GAP_S
    rows = [(f"s{k}", 0, f"{name}-p{i}", pre, suf, out, at) for k, (i, at) in enumerate(cold)]
    rows += [(f"s{k}", 1, f"{name}-p{i}", pre, 1, out, warm0 + at) for k, (i, at) in enumerate(cold)]
    return write_trace(WORK / "traces" / f"{name}-r{rate:.5f}-s{seed}", rows, True), warm0
# ------------------------------------------------------------------------------------------------------------


def blis(args, cat, reg):
    return subprocess.run([str(WORK / "blis"), *args, "--catalog-overlay", str(cat), "--registry-overlay", str(reg)],
                          capture_output=True, text=True)


def run_one(case, arm, seed, util, cat, reg):
    label, cls, pool, sightings, rate, gib, disk, _ = case
    stem, warm0 = case_trace(f"{cls}{pool}x{sightings}", cls, pool, sightings, rate, seed)
    sc = scenario(cls, util, 0 if arm == "no-offload" else gib, disk)
    tag = f"{label}-{arm}-s{seed}".replace(" ", "_")
    raw = WORK / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    e = raw / f"{tag}.energy.yaml"
    e.write_text(ENERGY.replace("SECONDARY", f"{DISK_W[disk] / (DISKS[disk][1] / 1e3):.3f}"))
    args = ["replay", "--trace-header", f"{stem}.yaml", "--trace-data", f"{stem}.csv", "--scenario", sc.name,
            "--scenarios", str(sc.parent), "--session-mode", "fixed-accumulate", "--seed", str(seed),
            "--energy-config", str(e), "--energy-report", str(raw / f"{tag}.energy.json")]
    if arm not in ("no-offload", "restore"):
        k = raw / f"{tag}.restore.yaml"
        k.write_text(f"policy: {arm}\npeak_tflops: {H100['peak_tflops']}\nactive_params_b: {H100['active_params_b']}\n")
        args += ["--kv-restore-config", str(k)]
    r = blis(args, cat, reg)
    if r.returncode:
        sys.exit(f"{tag}: blis replay failed\n{r.stderr[-3000:]}")
    (raw / f"{tag}.result.json").write_text(r.stdout)
    en = json.loads((raw / f"{tag}.energy.json").read_text())
    reqs = [{"arrived_at": x["arrival_us"] / 1e6, "ttft_ms": x["ttft_us"] / 1e3, "e2e_ms": x["e2e_us"] / 1e3,
             "fate": x["fate"]} for x in json.loads(r.stdout)["request_rows"]]
    warm = [x for x in reqs if x["arrived_at"] >= warm0]
    assert all(x["fate"] == "completed" for x in reqs), f"{tag}: not every request completed"
    c, i = en["cluster"], en["instances"][0]
    tiers = i.get("io_bytes_by_tier", {})
    disk = [v for t, v in tiers.items() if t != "cpu"]
    return {"case": label, "arm": arm, "seed": seed, "gpu_j": c["gpu_j"], "io_j": c.get("io_j", 0.0),
            "total_j": c.get("total_j", c["gpu_j"]), "out_tokens_j": c.get("total_j_per_output_token", c["j_per_output_token"]),
            "prefill_tokens": i["prefill_tokens"], "io_gb": i.get("io_bytes", 0) / 1e9,
            "dram_load_gb": tiers.get("cpu", {}).get("load", 0) / 1e9,
            "disk_read_gb": sum(v.get("load", 0) for v in disk) / 1e9,
            "disk_write_gb": sum(v.get("store", 0) for v in disk) / 1e9, "sim_s": en["sim_seconds"],
            "warm_ttft_p50_s": statistics.median(x["ttft_ms"] for x in warm) / 1e3,
            "warm_ttft_mean_s": statistics.mean(x["ttft_ms"] for x in warm) / 1e3,
            "e2e_mean_s": statistics.mean(x["e2e_ms"] for x in reqs) / 1e3}


def kv_tokens(cls, util, cat, reg):
    """The GPU KV cache, in tokens, the engine sizes at util (one short request)."""
    stem = write_trace(WORK / "traces" / "probe", [("p", 0, "", 0, 16, 1, 0.0)], False)
    sc = scenario(cls, util, 0, None)
    r = blis(["replay", "--trace-header", f"{stem}.yaml", "--trace-data", f"{stem}.csv", "--scenario", sc.name,
              "--scenarios", str(sc.parent)], cat, reg)
    if r.returncode:
        if "available KV cache memory" in r.stderr:
            return 0  # too small to hold one max_model_len request: vLLM refuses to start
        sys.exit(f"probe {cls} util {util}: {r.stderr[-3000:]}")
    doc = json.loads(r.stdout)
    hits = []

    def walk(o):
        if isinstance(o, dict):
            for k, v in o.items():
                if k == "num_gpu_blocks" and isinstance(v, (int, float)):
                    hits.append(v)
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
    walk(doc)
    if not hits:
        sys.exit("probe: the Result reports no GPU block count")
    return int(hits[0]) * 16


def calibrate_util(cls, target, cat, reg):
    """gpu_memory_utilization whose KV cache is the largest not above target tokens (bisection)."""
    lo, hi = 0.05, 0.95
    for _ in range(14):
        mid = (lo + hi) / 2
        if kv_tokens(cls, round(mid, 4), cat, reg) > target:
            hi = mid
        else:
            lo = mid
    return round(lo, 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    ap.add_argument("--python", default=sys.executable, help="a python with pyyaml, for derive_graph.py")
    a = ap.parse_args()
    WORK.mkdir(exist_ok=True)
    subprocess.run(["go", "build", "-o", str(WORK / "blis"), "main.go"], cwd=REPO, check=True)
    cat, reg = build_overlays(a.python)
    utils = {}
    for case in CASES:
        key = (case[1], case[7])
        if key not in utils:
            utils[key] = calibrate_util(case[1], case[7], cat, reg)
            print(f"{case[1]}: gpu_memory_utilization {utils[key]} -> {kv_tokens(case[1], utils[key], cat, reg)} KV tokens "
                  f"(KIRA {case[7]})", file=sys.stderr)
    jobs = [(c, arm, s, utils[(c[1], c[7])]) for c in CASES for arm in ARMS for s in range(1, a.seeds + 1)]
    for c, arm, s, u in jobs:  # every file the runs share, written here so no two runs write one at once
        case_trace(f"{c[1]}{c[2]}x{c[3]}", c[1], c[2], c[3], c[4], s)
        scenario(c[1], u, 0 if arm == "no-offload" else c[5], c[6])
    with ThreadPoolExecutor(a.jobs) as ex:
        res = list(ex.map(lambda j: run_one(*j, cat, reg), jobs))
    (HERE / "results.json").write_text(json.dumps({"gpu_memory_utilization": {f"{k[0]}": v for k, v in utils.items()},
                                                   "runs": res}, indent=1) + "\n")
    table(res)


def table(res):
    keys = ["total_j", "gpu_j", "io_j", "out_tokens_j", "prefill_tokens", "dram_load_gb", "disk_read_gb",
            "disk_write_gb", "warm_ttft_p50_s", "e2e_mean_s"]
    lines = ["| case | arm | total J | GPU J | I/O J | J/output token | prefill tokens | DRAM→GPU GB | disk read GB | "
             "disk write GB | warm TTFT p50 s | E2E mean s |", "|---|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|"]
    for c in CASES:
        for arm in ARMS:
            rs = [r for r in res if r["case"] == c[0] and r["arm"] == arm]
            mean = {k: statistics.mean(r[k] for r in rs) for k in keys}
            lines.append(f"| {c[0]} | {arm} | {mean['total_j']:.0f} | {mean['gpu_j']:.0f} | {mean['io_j']:.1f} | "
                         f"{mean['out_tokens_j']:.3f} | {mean['prefill_tokens']:.0f} | {mean['dram_load_gb']:.1f} | "
                         f"{mean['disk_read_gb']:.1f} | {mean['disk_write_gb']:.1f} | "
                         f"{mean['warm_ttft_p50_s']:.2f} | {mean['e2e_mean_s']:.2f} |")
    (HERE / "results.md").write_text(RESULTS_HEADER + "\n".join(lines) + "\n")
    print("\n".join(lines))


RESULTS_HEADER = '# KV restore policies on KIRA\'s workloads: energy and latency\n\n`python3 experiments/kv-restore-kira/run.py` (3 Dec 2026, branch kv-restore-policies). Mean over 5 seeds per cell;\nevery request completed in every run. KIRA\'s workloads, disks, engine settings and GPU KV budget (agent 95,648 KV\ntokens vs KIRA\'s 95,696; chat 65,504 vs 65,536) and model (Qwen3-4B-Instruct-2507). **GPU: H100, not KIRA\'s\nA5000/Quadro** (see run.py), so absolute values are not KIRA\'s. Energy: the utilization model with the fitted H100\nconstants of experiments/energy (held-out power MAPE 13.2%). I/O J/GB are placeholders (run.py).\n\n**Storage tier.** Every offload arm runs CPU DRAM plus KIRA\'s disk (case name: SATA or NVMe) as a second tier. DRAM\nis 10 GiB, the smallest reasonable host budget, so the disk serves the hits; the agent cases also run at KIRA\'s\n32 GiB. **DRAM→GPU GB** is the KV loaded into the GPU (every hit passes through DRAM); **disk read GB** is the KV\nread from disk into DRAM to serve those hits; **disk write GB** is the KV written to disk.\n\n- **no-offload**: no connector (KIRA\'s "recompute" arm). **restore**: vLLM\'s connector (KIRA\'s "stock" arm).\n- **recompute** / **io_aware**: the connector with `--kv-restore-config` (the HotStorage \'26 policies).\n\n'


if __name__ == "__main__":
    main()
