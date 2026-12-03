# KV restore policies on KIRA's workloads: energy and latency

`python3 experiments/kv-restore-kira/run.py` (3 Dec 2026, branch kv-restore-policies). Mean over 5 seeds per cell;
every request completed in every run. KIRA's workloads, disks, engine settings and GPU KV budget (agent 95,648 KV
tokens vs KIRA's 95,696; chat 65,504 vs 65,536) and model (Qwen3-4B-Instruct-2507). **GPU: H100, not KIRA's
A5000/Quadro** (see run.py), so absolute values are not KIRA's. Energy: the utilization model with the fitted H100
constants of experiments/energy (held-out power MAPE 13.2%). I/O J/GB are placeholders (run.py).

**Storage tier.** Every offload arm runs CPU DRAM plus KIRA's disk (case name: SATA or NVMe) as a second tier. DRAM
is 10 GiB, the smallest reasonable host budget, so the disk serves the hits; the agent cases also run at KIRA's
32 GiB. **DRAM→GPU GB** is the KV loaded into the GPU (every hit passes through DRAM); **disk read GB** is the KV
read from disk into DRAM to serve those hits; **disk write GB** is the KV written to disk.

- **no-offload**: no connector (KIRA's "recompute" arm). **restore**: vLLM's connector (KIRA's "stock" arm).
- **recompute** / **io_aware**: the connector with `--kv-restore-config` (the HotStorage '26 policies).

| case | arm | total J | GPU J | I/O J | J/output token | prefill tokens | DRAM→GPU GB | disk read GB | disk write GB | warm TTFT p50 s | E2E mean s |
|---|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| agent_spill SATA 10G | no-offload | 704416 | 704416 | 0.0 | 31.268 | 5542214 | 0.0 | 0.0 | 0.0 | 4.34 | 7.67 |
| agent_spill SATA 10G | restore | 582133 | 577491 | 4642.4 | 25.840 | 1996934 | 525.4 | 587.8 | 237.4 | 17.70 | 18.00 |
| agent_spill SATA 10G | recompute | 708768 | 704416 | 4352.4 | 31.462 | 5542214 | 0.0 | 0.0 | 770.6 | 4.34 | 7.67 |
| agent_spill SATA 10G | io_aware | 706754 | 702362 | 4391.9 | 31.372 | 5301196 | 36.4 | 36.4 | 741.2 | 5.35 | 8.41 |
| agent_spill NVMe 10G | no-offload | 704416 | 704416 | 0.0 | 31.268 | 5542214 | 0.0 | 0.0 | 0.0 | 4.34 | 7.67 |
| agent_spill NVMe 10G | restore | 566093 | 563887 | 2205.3 | 25.128 | 1662956 | 572.0 | 593.5 | 245.6 | 4.24 | 7.54 |
| agent_spill NVMe 10G | recompute | 706588 | 704416 | 2172.1 | 31.365 | 5542214 | 0.0 | 0.0 | 824.0 | 4.34 | 7.67 |
| agent_spill NVMe 10G | io_aware | 690196 | 688037 | 2158.4 | 30.637 | 4518879 | 151.8 | 151.3 | 667.5 | 4.98 | 8.10 |
| agent_spill SATA 32G | no-offload | 704416 | 704416 | 0.0 | 31.268 | 5542214 | 0.0 | 0.0 | 0.0 | 4.34 | 7.67 |
| agent_spill SATA 32G | restore | 567253 | 562711 | 4541.6 | 25.180 | 1597420 | 581.7 | 567.8 | 235.5 | 17.70 | 20.50 |
| agent_spill SATA 32G | recompute | 708900 | 704416 | 4484.0 | 31.467 | 5542214 | 0.0 | 0.0 | 793.9 | 4.34 | 7.67 |
| agent_spill SATA 32G | io_aware | 705933 | 701446 | 4486.2 | 31.336 | 5263513 | 42.0 | 34.5 | 759.5 | 5.35 | 8.36 |
| agent_spill NVMe 32G | no-offload | 704416 | 704416 | 0.0 | 31.268 | 5542214 | 0.0 | 0.0 | 0.0 | 4.34 | 7.67 |
| agent_spill NVMe 32G | restore | 563656 | 561542 | 2113.7 | 25.020 | 1597420 | 581.7 | 564.3 | 235.5 | 4.24 | 7.64 |
| agent_spill NVMe 32G | recompute | 706508 | 704416 | 2092.7 | 31.361 | 5542214 | 0.0 | 0.0 | 793.9 | 4.34 | 7.67 |
| agent_spill NVMe 32G | io_aware | 688387 | 686290 | 2097.4 | 30.557 | 4470364 | 158.9 | 143.4 | 650.5 | 4.98 | 8.03 |
| agent_hot SATA 10G | no-offload | 203337 | 203337 | 0.0 | 33.095 | 1275926 | 0.0 | 0.0 | 0.0 | 4.27 | 6.88 |
| agent_hot SATA 10G | restore | 173603 | 172511 | 1092.4 | 28.256 | 428354 | 123.2 | 146.1 | 48.5 | 17.66 | 16.29 |
| agent_hot SATA 10G | recompute | 204384 | 203337 | 1047.5 | 33.266 | 1275926 | 0.0 | 0.0 | 185.5 | 4.27 | 6.88 |
| agent_hot SATA 10G | io_aware | 203721 | 202679 | 1042.3 | 33.158 | 1215260 | 8.9 | 8.7 | 175.9 | 5.24 | 7.52 |
| agent_hot NVMe 10G | no-offload | 203337 | 203337 | 0.0 | 33.095 | 1275926 | 0.0 | 0.0 | 0.0 | 4.27 | 6.88 |
| agent_hot NVMe 10G | restore | 168522 | 168020 | 502.1 | 27.429 | 329503 | 137.8 | 141.6 | 49.3 | 4.09 | 6.74 |
| agent_hot NVMe 10G | recompute | 203855 | 203337 | 518.7 | 33.180 | 1275926 | 0.0 | 0.0 | 196.8 | 4.27 | 6.88 |
| agent_hot NVMe 10G | io_aware | 199242 | 198746 | 495.9 | 32.429 | 1024492 | 37.1 | 37.1 | 151.1 | 4.85 | 7.24 |
| agent_hot SATA 32G | no-offload | 203337 | 203337 | 0.0 | 33.095 | 1275926 | 0.0 | 0.0 | 0.0 | 4.27 | 6.88 |
| agent_hot SATA 32G | restore | 168807 | 168099 | 707.1 | 27.475 | 317708 | 139.7 | 74.9 | 46.8 | 8.56 | 11.18 |
| agent_hot SATA 32G | recompute | 203885 | 203337 | 548.5 | 33.184 | 1275926 | 0.0 | 0.0 | 97.1 | 4.27 | 6.88 |
| agent_hot SATA 32G | io_aware | 199964 | 199407 | 556.2 | 32.546 | 1069522 | 30.4 | 0.9 | 96.0 | 3.88 | 6.72 |
| agent_hot NVMe 32G | no-offload | 203337 | 203337 | 0.0 | 33.095 | 1275926 | 0.0 | 0.0 | 0.0 | 4.27 | 6.88 |
| agent_hot NVMe 32G | restore | 168048 | 167708 | 339.3 | 27.351 | 317708 | 141.3 | 74.2 | 46.8 | 1.86 | 5.59 |
| agent_hot NVMe 32G | recompute | 203593 | 203337 | 256.0 | 33.137 | 1275926 | 0.0 | 0.0 | 97.1 | 4.27 | 6.88 |
| agent_hot NVMe 32G | io_aware | 192454 | 192177 | 277.4 | 31.324 | 838406 | 64.5 | 5.9 | 92.7 | 3.10 | 6.27 |
| chat SATA 10G | no-offload | 414124 | 414124 | 0.0 | 2.696 | 681762 | 0.0 | 0.0 | 0.0 | 0.07 | 2.14 |
| chat SATA 10G | restore | 414198 | 413576 | 622.3 | 2.697 | 369900 | 46.0 | 45.6 | 54.5 | 0.41 | 2.34 |
| chat SATA 10G | recompute | 414746 | 414124 | 622.1 | 2.700 | 681762 | 0.0 | 0.0 | 100.1 | 0.07 | 2.14 |
| chat SATA 10G | io_aware | 416344 | 415722 | 622.2 | 2.711 | 658684 | 3.4 | 3.2 | 96.9 | 0.14 | 2.18 |
| chat NVMe 10G | no-offload | 414124 | 414124 | 0.0 | 2.696 | 681762 | 0.0 | 0.0 | 0.0 | 0.07 | 2.14 |
| chat NVMe 10G | restore | 415048 | 414427 | 620.6 | 2.702 | 369900 | 46.0 | 45.6 | 54.5 | 0.26 | 2.24 |
| chat NVMe 10G | recompute | 414744 | 414124 | 620.4 | 2.700 | 681762 | 0.0 | 0.0 | 100.1 | 0.07 | 2.14 |
| chat NVMe 10G | io_aware | 416327 | 415707 | 620.5 | 2.710 | 634850 | 6.9 | 6.5 | 93.6 | 0.14 | 2.18 |
