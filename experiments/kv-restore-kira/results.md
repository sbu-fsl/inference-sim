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
| agent_spill SATA 10G | restore | 582125 | 577491 | 4634.7 | 25.840 | 1996934 | 525.4 | 589.5 | 234.3 | 17.70 | 18.06 |
| agent_spill SATA 10G | recompute | 705918 | 704416 | 1502.7 | 31.335 | 5542214 | 0.0 | 0.0 | 235.5 | 4.34 | 7.67 |
| agent_spill SATA 10G | io_aware | 704009 | 702313 | 1695.6 | 31.250 | 5299983 | 36.6 | 36.4 | 235.5 | 5.35 | 8.41 |
| agent_spill NVMe 10G | no-offload | 704416 | 704416 | 0.0 | 31.268 | 5542214 | 0.0 | 0.0 | 0.0 | 4.34 | 7.67 |
| agent_spill NVMe 10G | restore | 564613 | 562442 | 2170.9 | 25.063 | 1623634 | 577.8 | 588.7 | 235.5 | 4.24 | 7.49 |
| agent_spill NVMe 10G | recompute | 705213 | 704416 | 797.5 | 31.304 | 5542214 | 0.0 | 0.0 | 235.5 | 4.34 | 7.67 |
| agent_spill NVMe 10G | io_aware | 689187 | 688037 | 1149.4 | 30.592 | 4518879 | 151.8 | 151.3 | 235.5 | 4.98 | 8.10 |
| agent_spill SATA 32G | no-offload | 704416 | 704416 | 0.0 | 31.268 | 5542214 | 0.0 | 0.0 | 0.0 | 4.34 | 7.67 |
| agent_spill SATA 32G | restore | 567253 | 562711 | 4541.6 | 25.180 | 1597420 | 581.7 | 567.8 | 235.5 | 17.70 | 20.50 |
| agent_spill SATA 32G | recompute | 705914 | 704416 | 1497.9 | 31.335 | 5542214 | 0.0 | 0.0 | 235.5 | 4.34 | 7.67 |
| agent_spill SATA 32G | io_aware | 703131 | 701446 | 1684.4 | 31.211 | 5263513 | 42.0 | 34.5 | 235.5 | 5.35 | 8.36 |
| agent_spill NVMe 32G | no-offload | 704416 | 704416 | 0.0 | 31.268 | 5542214 | 0.0 | 0.0 | 0.0 | 4.34 | 7.67 |
| agent_spill NVMe 32G | restore | 563656 | 561542 | 2113.7 | 25.020 | 1597420 | 581.7 | 564.3 | 235.5 | 4.24 | 7.64 |
| agent_spill NVMe 32G | recompute | 705204 | 704416 | 788.4 | 31.303 | 5542214 | 0.0 | 0.0 | 235.5 | 4.34 | 7.67 |
| agent_spill NVMe 32G | io_aware | 687418 | 686290 | 1128.0 | 30.514 | 4470364 | 158.9 | 143.4 | 235.5 | 4.98 | 8.03 |
| agent_hot SATA 10G | no-offload | 203337 | 203337 | 0.0 | 33.095 | 1275926 | 0.0 | 0.0 | 0.0 | 4.27 | 6.88 |
| agent_hot SATA 10G | restore | 173590 | 172511 | 1079.2 | 28.254 | 428354 | 123.2 | 145.7 | 46.4 | 17.66 | 16.26 |
| agent_hot SATA 10G | recompute | 203646 | 203337 | 309.6 | 33.146 | 1275926 | 0.0 | 0.0 | 46.8 | 4.27 | 6.88 |
| agent_hot SATA 10G | io_aware | 203032 | 202679 | 353.1 | 33.046 | 1215260 | 8.9 | 8.7 | 46.8 | 5.24 | 7.52 |
| agent_hot NVMe 10G | no-offload | 203337 | 203337 | 0.0 | 33.095 | 1275926 | 0.0 | 0.0 | 0.0 | 4.27 | 6.88 |
| agent_hot NVMe 10G | restore | 168113 | 167616 | 496.3 | 27.362 | 317708 | 139.6 | 141.5 | 46.8 | 4.09 | 6.72 |
| agent_hot NVMe 10G | recompute | 203505 | 203337 | 168.5 | 33.123 | 1275926 | 0.0 | 0.0 | 46.8 | 4.27 | 6.88 |
| agent_hot NVMe 10G | io_aware | 198998 | 198746 | 252.5 | 32.389 | 1024492 | 37.1 | 37.1 | 46.8 | 4.85 | 7.24 |
| agent_hot SATA 32G | no-offload | 203337 | 203337 | 0.0 | 33.095 | 1275926 | 0.0 | 0.0 | 0.0 | 4.27 | 6.88 |
| agent_hot SATA 32G | restore | 168807 | 168099 | 707.1 | 27.475 | 317708 | 139.7 | 74.9 | 46.8 | 8.56 | 11.18 |
| agent_hot SATA 32G | recompute | 203616 | 203337 | 279.7 | 33.141 | 1275926 | 0.0 | 0.0 | 46.8 | 4.27 | 6.88 |
| agent_hot SATA 32G | io_aware | 199701 | 199407 | 293.5 | 32.503 | 1069522 | 30.4 | 0.9 | 46.8 | 3.88 | 6.72 |
| agent_hot NVMe 32G | no-offload | 203337 | 203337 | 0.0 | 33.095 | 1275926 | 0.0 | 0.0 | 0.0 | 4.27 | 6.88 |
| agent_hot NVMe 32G | restore | 168048 | 167708 | 339.3 | 27.351 | 317708 | 141.3 | 74.2 | 46.8 | 1.86 | 5.59 |
| agent_hot NVMe 32G | recompute | 203475 | 203337 | 138.6 | 33.118 | 1275926 | 0.0 | 0.0 | 46.8 | 4.27 | 6.88 |
| agent_hot NVMe 32G | io_aware | 192347 | 192177 | 170.3 | 31.306 | 838406 | 64.5 | 5.9 | 46.8 | 3.10 | 6.27 |
| chat SATA 10G | no-offload | 414124 | 414124 | 0.0 | 2.696 | 681762 | 0.0 | 0.0 | 0.0 | 0.07 | 2.14 |
| chat SATA 10G | restore | 414198 | 413576 | 622.3 | 2.697 | 369900 | 46.0 | 45.6 | 54.5 | 0.41 | 2.34 |
| chat SATA 10G | recompute | 414477 | 414124 | 352.5 | 2.698 | 681762 | 0.0 | 0.0 | 54.5 | 0.07 | 2.14 |
| chat SATA 10G | io_aware | 416093 | 415722 | 371.2 | 2.709 | 658684 | 3.4 | 3.2 | 54.5 | 0.14 | 2.18 |
| chat NVMe 10G | no-offload | 414124 | 414124 | 0.0 | 2.696 | 681762 | 0.0 | 0.0 | 0.0 | 0.07 | 2.14 |
| chat NVMe 10G | restore | 415048 | 414427 | 620.6 | 2.702 | 369900 | 46.0 | 45.6 | 54.5 | 0.26 | 2.24 |
| chat NVMe 10G | recompute | 414476 | 414124 | 351.6 | 2.698 | 681762 | 0.0 | 0.0 | 54.5 | 0.07 | 2.14 |
| chat NVMe 10G | io_aware | 416097 | 415707 | 390.0 | 2.709 | 634850 | 6.9 | 6.5 | 54.5 | 0.14 | 2.18 |
