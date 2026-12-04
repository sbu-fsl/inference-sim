# KV restore policies on public agentic traces: energy and latency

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

| case | arm | completed / requests | total kJ | GPU kJ | I/O kJ | J/output token | prefill Mtok | DRAM→GPU GB | disk read GB | disk write GB | TTFT p50 s | E2E mean s |
|---|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| weka SATA 32G | no-offload | 1079 / 1080 | 17542.1 | 17542.1 | 0.00 | 14.410 | 132.64 | 0.0 | 0.0 | 0.0 | 139.10 | 203.93 |
| weka SATA 32G | restore | 1079 / 1080 | 16684.1 | 16573.4 | 110.74 | 13.700 | 117.14 | 471.2 | 15016.1 | 5122.0 | 96.15 | 195.80 |
| weka SATA 32G | recompute | 1079 / 1080 | 17609.7 | 17571.5 | 38.19 | 14.463 | 132.76 | 0.0 | 0.0 | 6030.5 | 140.08 | 203.77 |
| weka SATA 32G | io_aware | 1079 / 1080 | 16762.1 | 16717.1 | 45.01 | 13.745 | 114.51 | 1144.9 | 1359.3 | 6026.8 | 110.93 | 193.31 |
| weka NVMe 32G | no-offload | 1079 / 1080 | 17542.1 | 17542.1 | 0.00 | 14.410 | 132.64 | 0.0 | 0.0 | 0.0 | 139.10 | 203.93 |
| weka NVMe 32G | restore | 1079 / 1080 | 16568.9 | 16441.8 | 127.07 | 13.573 | 114.89 | 1221.4 | 46103.6 | 5993.4 | 90.91 | 197.04 |
| weka NVMe 32G | recompute | 1079 / 1080 | 17562.2 | 17542.1 | 20.07 | 14.426 | 132.64 | 0.0 | 0.0 | 6032.4 | 139.11 | 203.93 |
| weka NVMe 32G | io_aware | 1079 / 1080 | 16120.5 | 16080.0 | 40.52 | 13.220 | 99.57 | 3296.4 | 8887.8 | 6028.6 | 93.05 | 189.83 |
| weka SATA 128G | no-offload | 1079 / 1080 | 17542.1 | 17542.1 | 0.00 | 14.410 | 132.64 | 0.0 | 0.0 | 0.0 | 139.10 | 203.93 |
| weka SATA 128G | restore | 1079 / 1080 | 12508.7 | 12410.8 | 97.94 | 10.196 | 56.90 | 3524.3 | 12167.7 | 5514.1 | 12.96 | 159.31 |
| weka SATA 128G | recompute | 1079 / 1080 | 17607.0 | 17571.5 | 35.50 | 14.461 | 132.76 | 0.0 | 0.0 | 6034.2 | 140.08 | 203.77 |
| weka SATA 128G | io_aware | 1079 / 1080 | 15438.5 | 15400.7 | 37.78 | 12.666 | 92.47 | 5680.4 | 136.1 | 6034.2 | 114.20 | 183.13 |
| weka NVMe 128G | no-offload | 1079 / 1080 | 17542.1 | 17542.1 | 0.00 | 14.410 | 132.64 | 0.0 | 0.0 | 0.0 | 139.10 | 203.93 |
| weka NVMe 128G | restore | 1079 / 1080 | 10802.8 | 10753.8 | 49.05 | 8.845 | 43.85 | 11124.5 | 12631.8 | 6034.0 | 54.19 | 127.69 |
| weka NVMe 128G | recompute | 1079 / 1080 | 17559.5 | 17542.1 | 17.33 | 14.424 | 132.64 | 0.0 | 0.0 | 6034.2 | 139.11 | 203.93 |
| weka NVMe 128G | io_aware | 1079 / 1080 | 14722.2 | 14701.3 | 20.92 | 12.069 | 80.61 | 7511.1 | 726.2 | 6034.2 | 108.10 | 175.88 |
| exgentic SATA 32G | no-offload | 2852 / 2852 | 1284.9 | 1284.9 | 0.00 | 2.111 | 13.02 | 0.0 | 0.0 | 0.0 | 0.13 | 6.33 |
| exgentic SATA 32G | restore | 2852 / 2852 | 1216.7 | 1205.0 | 11.64 | 2.000 | 6.06 | 59.4 | 1083.4 | 802.8 | 0.13 | 6.28 |
| exgentic SATA 32G | recompute | 2852 / 2852 | 1290.9 | 1284.9 | 5.97 | 2.121 | 13.02 | 0.0 | 0.0 | 815.1 | 0.13 | 6.33 |
| exgentic SATA 32G | io_aware | 2852 / 2852 | 1250.8 | 1244.5 | 6.29 | 2.055 | 11.30 | 112.9 | 69.2 | 818.4 | 0.14 | 6.06 |
| exgentic NVMe 32G | no-offload | 2852 / 2852 | 1284.9 | 1284.9 | 0.00 | 2.111 | 13.02 | 0.0 | 0.0 | 0.0 | 0.13 | 6.33 |
| exgentic NVMe 32G | restore | 2852 / 2852 | 1121.3 | 1113.3 | 7.99 | 1.843 | 5.24 | 514.0 | 1785.6 | 825.8 | 0.14 | 5.26 |
| exgentic NVMe 32G | recompute | 2852 / 2852 | 1288.7 | 1284.9 | 3.72 | 2.117 | 13.02 | 0.0 | 0.0 | 825.8 | 0.13 | 6.33 |
| exgentic NVMe 32G | io_aware | 2852 / 2852 | 1221.3 | 1217.1 | 4.24 | 2.007 | 9.89 | 279.5 | 253.7 | 825.8 | 0.14 | 5.89 |
| exgentic SATA 128G | no-offload | 2852 / 2852 | 1284.9 | 1284.9 | 0.00 | 2.111 | 13.02 | 0.0 | 0.0 | 0.0 | 0.13 | 6.33 |
| exgentic SATA 128G | restore | 2852 / 2852 | 1082.2 | 1077.2 | 4.95 | 1.779 | 5.16 | 954.5 | 0.0 | 825.8 | 0.14 | 4.87 |
| exgentic SATA 128G | recompute | 2852 / 2852 | 1289.6 | 1284.9 | 4.66 | 2.119 | 13.02 | 0.0 | 0.0 | 825.8 | 0.13 | 6.33 |
| exgentic SATA 128G | io_aware | 2852 / 2852 | 1165.6 | 1160.7 | 4.85 | 1.915 | 7.76 | 631.9 | 0.0 | 825.8 | 0.13 | 5.49 |
| exgentic NVMe 128G | no-offload | 2852 / 2852 | 1284.9 | 1284.9 | 0.00 | 2.111 | 13.02 | 0.0 | 0.0 | 0.0 | 0.13 | 6.33 |
| exgentic NVMe 128G | restore | 2852 / 2852 | 1079.1 | 1076.7 | 2.47 | 1.773 | 5.16 | 963.2 | 0.0 | 825.8 | 0.14 | 4.87 |
| exgentic NVMe 128G | recompute | 2852 / 2852 | 1287.1 | 1284.9 | 2.18 | 2.115 | 13.02 | 0.0 | 0.0 | 825.8 | 0.13 | 6.33 |
| exgentic NVMe 128G | io_aware | 2852 / 2852 | 1140.3 | 1137.9 | 2.39 | 1.874 | 6.99 | 709.2 | 0.0 | 825.8 | 0.14 | 5.34 |
| freeinference SATA 32G | no-offload | 772 / 772 | 4108.9 | 4108.9 | 0.00 | 12.538 | 43.88 | 0.0 | 0.0 | 0.0 | 26.65 | 60.20 |
| freeinference SATA 32G | restore | 772 / 772 | 2799.5 | 2782.3 | 17.22 | 8.688 | 20.45 | 148.4 | 2292.1 | 783.3 | 1.66 | 39.83 |
| freeinference SATA 32G | recompute | 772 / 772 | 4115.9 | 4108.9 | 6.96 | 12.560 | 43.88 | 0.0 | 0.0 | 899.7 | 26.65 | 60.20 |
| freeinference SATA 32G | io_aware | 772 / 772 | 3496.7 | 3487.7 | 8.94 | 10.749 | 30.64 | 588.1 | 430.0 | 899.4 | 9.71 | 48.07 |
| freeinference NVMe 32G | no-offload | 772 / 772 | 4108.9 | 4108.9 | 0.00 | 12.538 | 43.88 | 0.0 | 0.0 | 0.0 | 26.65 | 60.20 |
| freeinference NVMe 32G | restore | 772 / 772 | 2638.6 | 2618.3 | 20.40 | 8.280 | 18.49 | 987.6 | 7094.5 | 894.4 | 2.33 | 37.32 |
| freeinference NVMe 32G | recompute | 772 / 772 | 4113.2 | 4108.9 | 4.29 | 12.551 | 43.88 | 0.0 | 0.0 | 903.3 | 26.65 | 60.20 |
| freeinference NVMe 32G | io_aware | 772 / 772 | 3365.9 | 3358.0 | 7.95 | 10.342 | 26.28 | 1426.8 | 1635.2 | 903.1 | 10.06 | 46.89 |
| freeinference SATA 128G | no-offload | 772 / 772 | 4108.9 | 4108.9 | 0.00 | 12.538 | 43.88 | 0.0 | 0.0 | 0.0 | 26.65 | 60.20 |
| freeinference SATA 128G | restore | 772 / 772 | 1849.5 | 1840.8 | 8.69 | 5.763 | 5.99 | 2930.0 | 506.2 | 903.3 | 0.61 | 23.21 |
| freeinference SATA 128G | recompute | 772 / 772 | 4114.0 | 4108.9 | 5.12 | 12.554 | 43.88 | 0.0 | 0.0 | 903.3 | 26.65 | 60.20 |
| freeinference SATA 128G | io_aware | 772 / 772 | 2816.3 | 2810.2 | 6.15 | 8.694 | 17.92 | 3409.9 | 1.6 | 903.3 | 13.98 | 39.88 |
| freeinference NVMe 128G | no-offload | 772 / 772 | 4108.9 | 4108.9 | 0.00 | 12.538 | 43.88 | 0.0 | 0.0 | 0.0 | 26.65 | 60.20 |
| freeinference NVMe 128G | restore | 772 / 772 | 1760.2 | 1756.5 | 3.77 | 5.518 | 6.00 | 3893.6 | 92.5 | 903.3 | 1.81 | 20.13 |
| freeinference NVMe 128G | recompute | 772 / 772 | 4111.3 | 4108.9 | 2.40 | 12.546 | 43.88 | 0.0 | 0.0 | 903.3 | 26.65 | 60.20 |
| freeinference NVMe 128G | io_aware | 772 / 772 | 2654.5 | 2650.9 | 3.54 | 8.198 | 15.58 | 3760.5 | 8.9 | 903.3 | 11.62 | 37.10 |
