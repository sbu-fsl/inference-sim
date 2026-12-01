# KV restore policies on KIRA's workloads: energy and latency

`python3 experiments/kv-restore-kira/run.py` (30 Nov 2026, branch kv-restore-policies). Mean over 5 seeds per cell;
every request completed in every run. KIRA's workloads, DRAM budgets, disks, engine settings and GPU KV budget
(agent 95,648 KV tokens vs KIRA's 95,696; chat 65,504 vs 65,536) and model (Qwen3-4B-Instruct-2507). **GPU: H100,
not KIRA's A5000/Quadro** (see run.py), so absolute values are not KIRA's. Energy: the utilization model with the
fitted H100 constants of experiments/energy (held-out power MAPE 13.2%). I/O J/GB are placeholders (run.py).

- **no-offload**: no connector (KIRA's "recompute" arm). **restore**: vLLM's connector (KIRA's "stock" arm).
- **recompute** / **io_aware**: the connector with `--kv-restore-config` (the HotStorage '26 policies).

| case | arm | total J | GPU J | I/O J | J/output token | prefill tokens | KV I/O GB | warm TTFT p50 s | E2E mean s |
|---|---|--:|--:|--:|--:|--:|--:|--:|--:|
| agent_spill SATA | no-offload | 704416 | 704416 | 0.0 | 31.268 | 5542214 | 0.0 | 4.34 | 7.67 |
| agent_spill SATA | restore | 567253 | 562711 | 4541.6 | 25.180 | 1597420 | 1620.6 | 17.70 | 20.50 |
| agent_spill SATA | recompute | 708900 | 704416 | 4484.0 | 31.467 | 5542214 | 1587.8 | 4.34 | 7.67 |
| agent_spill SATA | io_aware | 706939 | 702454 | 4484.5 | 31.380 | 5315132 | 1589.7 | 5.29 | 8.33 |
| agent_spill NVMe | no-offload | 704416 | 704416 | 0.0 | 31.268 | 5542214 | 0.0 | 4.34 | 7.67 |
| agent_spill NVMe | restore | 563656 | 561542 | 2113.7 | 25.020 | 1597420 | 1617.1 | 4.24 | 7.64 |
| agent_spill NVMe | recompute | 706508 | 704416 | 2092.7 | 31.361 | 5542214 | 1587.8 | 4.34 | 7.67 |
| agent_spill NVMe | io_aware | 694382 | 692287 | 2094.7 | 30.823 | 4707423 | 1594.5 | 4.88 | 8.02 |
| agent_hot SATA | no-offload | 203337 | 203337 | 0.0 | 33.095 | 1275926 | 0.0 | 4.27 | 6.88 |
| agent_hot SATA | restore | 168807 | 168099 | 707.1 | 27.475 | 317708 | 308.3 | 8.56 | 11.18 |
| agent_hot SATA | recompute | 203885 | 203337 | 548.5 | 33.184 | 1275926 | 194.2 | 4.27 | 6.88 |
| agent_hot SATA | io_aware | 203231 | 202681 | 549.6 | 33.078 | 1218918 | 201.3 | 4.23 | 6.92 |
| agent_hot NVMe | no-offload | 203337 | 203337 | 0.0 | 33.095 | 1275926 | 0.0 | 4.27 | 6.88 |
| agent_hot NVMe | restore | 168048 | 167708 | 339.3 | 27.351 | 317708 | 309.2 | 1.86 | 5.59 |
| agent_hot NVMe | recompute | 203593 | 203337 | 256.0 | 33.137 | 1275926 | 194.2 | 4.27 | 6.88 |
| agent_hot NVMe | io_aware | 200092 | 199828 | 264.2 | 32.567 | 1070271 | 221.1 | 4.01 | 6.74 |
| chat SATA | no-offload | 414124 | 414124 | 0.0 | 2.696 | 681762 | 0.0 | 0.07 | 2.14 |
| chat SATA | restore | 414223 | 413596 | 626.7 | 2.697 | 369900 | 201.6 | 0.41 | 2.34 |
| chat SATA | recompute | 414753 | 414124 | 628.6 | 2.700 | 681762 | 202.2 | 0.07 | 2.14 |
| chat SATA | io_aware | 416414 | 415787 | 626.7 | 2.711 | 658684 | 201.6 | 0.14 | 2.18 |
| chat NVMe | no-offload | 414124 | 414124 | 0.0 | 2.696 | 681762 | 0.0 | 0.07 | 2.14 |
| chat NVMe | restore | 415075 | 414450 | 625.0 | 2.702 | 369900 | 201.6 | 0.26 | 2.24 |
| chat NVMe | recompute | 414751 | 414124 | 626.9 | 2.700 | 681762 | 202.2 | 0.07 | 2.14 |
| chat NVMe | io_aware | 416397 | 415772 | 625.0 | 2.711 | 638879 | 201.6 | 0.14 | 2.18 |
