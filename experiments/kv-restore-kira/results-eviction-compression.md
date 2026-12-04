# CPU DRAM eviction (FIFO vs LRU) and KV compression (fp8 vs bf16) on public agentic traces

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

| case | arm | eviction | KV | completed / requests | total kJ | GPU kJ | I/O kJ | J/output token | prefill Mtok | DRAM→GPU GB | disk read GB | disk write GB | TTFT p50 s | E2E mean s |
|---|---|---|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| weka NVMe 32G | no-offload | lru | bf16 | 1079 / 1080 | 17542.1 | 17542.1 | 0.00 | 14.410 | 132.64 | 0.0 | 0.0 | 0.0 | 139.10 | 203.93 |
| weka NVMe 32G | no-offload | lru | fp8 | 1079 / 1080 | 11346.2 | 11346.2 | 0.00 | 9.303 | 92.64 | 0.0 | 0.0 | 0.0 | 33.73 | 127.23 |
| weka NVMe 32G | restore | lru | bf16 | 1079 / 1080 | 16568.9 | 16441.8 | 127.07 | 13.573 | 114.89 | 1221.4 | 46103.6 | 5993.4 | 90.91 | 197.04 |
| weka NVMe 32G | restore | fifo | bf16 | 1079 / 1080 | 16407.7 | 16281.1 | 126.55 | 13.449 | 113.32 | 1424.0 | 45845.4 | 5983.3 | 91.00 | 193.28 |
| weka NVMe 32G | restore | lru | fp8 | 1079 / 1080 | 7342.7 | 7321.2 | 21.59 | 6.017 | 43.27 | 2451.3 | 5314.1 | 3016.9 | 7.72 | 74.16 |
| weka NVMe 32G | recompute | lru | bf16 | 1079 / 1080 | 17562.2 | 17542.1 | 20.07 | 14.426 | 132.64 | 0.0 | 0.0 | 6032.4 | 139.11 | 203.93 |
| weka NVMe 32G | recompute | lru | fp8 | 1079 / 1080 | 11365.5 | 11356.4 | 9.03 | 9.319 | 92.71 | 0.0 | 0.0 | 3017.1 | 33.82 | 127.33 |
| weka NVMe 32G | io_aware | lru | bf16 | 1079 / 1080 | 16120.5 | 16080.0 | 40.52 | 13.220 | 99.57 | 3296.4 | 8887.8 | 6028.6 | 93.05 | 189.83 |
| weka NVMe 32G | io_aware | fifo | bf16 | 1079 / 1080 | 16005.4 | 15963.1 | 42.22 | 13.118 | 98.74 | 2866.3 | 9591.2 | 6028.4 | 91.69 | 186.47 |
| weka NVMe 32G | io_aware | lru | fp8 | 1079 / 1080 | 9365.6 | 9353.3 | 12.32 | 7.677 | 60.03 | 2091.6 | 1320.2 | 3017.1 | 20.25 | 101.86 |
| weka NVMe 128G | no-offload | lru | bf16 | 1079 / 1080 | 17542.1 | 17542.1 | 0.00 | 14.410 | 132.64 | 0.0 | 0.0 | 0.0 | 139.10 | 203.93 |
| weka NVMe 128G | no-offload | lru | fp8 | 1079 / 1080 | 11346.2 | 11346.2 | 0.00 | 9.303 | 92.64 | 0.0 | 0.0 | 0.0 | 33.73 | 127.23 |
| weka NVMe 128G | restore | lru | bf16 | 1079 / 1080 | 10802.8 | 10753.8 | 49.05 | 8.845 | 43.85 | 11124.5 | 12631.8 | 6034.0 | 54.19 | 127.69 |
| weka NVMe 128G | restore | fifo | bf16 | 1079 / 1080 | 10643.9 | 10598.9 | 45.00 | 8.716 | 42.57 | 11409.2 | 10895.1 | 6031.3 | 50.69 | 123.57 |
| weka NVMe 128G | restore | lru | fp8 | 1079 / 1080 | 7053.3 | 7044.3 | 8.99 | 5.779 | 40.64 | 3296.1 | 20.4 | 3017.1 | 9.17 | 70.13 |
| weka NVMe 128G | recompute | lru | bf16 | 1079 / 1080 | 17559.5 | 17542.1 | 17.33 | 14.424 | 132.64 | 0.0 | 0.0 | 6034.2 | 139.11 | 203.93 |
| weka NVMe 128G | recompute | lru | fp8 | 1079 / 1080 | 11364.4 | 11356.4 | 7.96 | 9.318 | 92.71 | 0.0 | 0.0 | 3017.1 | 33.82 | 127.33 |
| weka NVMe 128G | io_aware | lru | bf16 | 1079 / 1080 | 14722.2 | 14701.3 | 20.92 | 12.069 | 80.61 | 7511.1 | 726.2 | 6034.2 | 108.10 | 175.88 |
| weka NVMe 128G | io_aware | fifo | bf16 | 1079 / 1080 | 14888.5 | 14865.9 | 22.60 | 12.204 | 83.33 | 6932.2 | 1469.7 | 6034.2 | 103.95 | 176.30 |
| weka NVMe 128G | io_aware | lru | fp8 | 1079 / 1080 | 8020.0 | 8011.2 | 8.87 | 6.573 | 47.90 | 2976.4 | 10.4 | 3017.1 | 17.21 | 83.33 |
| exgentic NVMe 32G | no-offload | lru | bf16 | 2852 / 2852 | 1284.9 | 1284.9 | 0.00 | 2.111 | 13.02 | 0.0 | 0.0 | 0.0 | 0.13 | 6.33 |
| exgentic NVMe 32G | no-offload | lru | fp8 | 2852 / 2852 | 920.3 | 920.3 | 0.00 | 1.513 | 5.11 | 0.0 | 0.0 | 0.0 | 0.10 | 3.21 |
| exgentic NVMe 32G | restore | lru | bf16 | 2852 / 2852 | 1121.3 | 1113.3 | 7.99 | 1.843 | 5.24 | 514.0 | 1785.6 | 825.8 | 0.14 | 5.26 |
| exgentic NVMe 32G | restore | fifo | bf16 | 2852 / 2852 | 1096.2 | 1090.2 | 5.97 | 1.801 | 5.22 | 779.5 | 950.3 | 825.8 | 0.14 | 5.01 |
| exgentic NVMe 32G | restore | lru | fp8 | 2852 / 2852 | 923.0 | 921.8 | 1.19 | 1.517 | 5.11 | 0.0 | 0.0 | 412.9 | 0.12 | 3.22 |
| exgentic NVMe 32G | recompute | lru | bf16 | 2852 / 2852 | 1288.7 | 1284.9 | 3.72 | 2.117 | 13.02 | 0.0 | 0.0 | 825.8 | 0.13 | 6.33 |
| exgentic NVMe 32G | recompute | lru | fp8 | 2852 / 2852 | 921.5 | 920.3 | 1.19 | 1.515 | 5.11 | 0.0 | 0.0 | 412.9 | 0.10 | 3.21 |
| exgentic NVMe 32G | io_aware | lru | bf16 | 2852 / 2852 | 1221.3 | 1217.1 | 4.24 | 2.007 | 9.89 | 279.5 | 253.7 | 825.8 | 0.14 | 5.89 |
| exgentic NVMe 32G | io_aware | fifo | bf16 | 2852 / 2852 | 1228.4 | 1224.1 | 4.33 | 2.019 | 10.06 | 269.7 | 269.1 | 825.8 | 0.15 | 5.91 |
| exgentic NVMe 32G | io_aware | lru | fp8 | 2852 / 2852 | 923.7 | 922.5 | 1.19 | 1.518 | 5.11 | 0.0 | 0.0 | 412.9 | 0.11 | 3.22 |
| exgentic NVMe 128G | no-offload | lru | bf16 | 2852 / 2852 | 1284.9 | 1284.9 | 0.00 | 2.111 | 13.02 | 0.0 | 0.0 | 0.0 | 0.13 | 6.33 |
| exgentic NVMe 128G | no-offload | lru | fp8 | 2852 / 2852 | 920.3 | 920.3 | 0.00 | 1.513 | 5.11 | 0.0 | 0.0 | 0.0 | 0.10 | 3.21 |
| exgentic NVMe 128G | restore | lru | bf16 | 2852 / 2852 | 1079.1 | 1076.7 | 2.47 | 1.773 | 5.16 | 963.2 | 0.0 | 825.8 | 0.14 | 4.87 |
| exgentic NVMe 128G | restore | fifo | bf16 | 2852 / 2852 | 1079.6 | 1077.0 | 2.66 | 1.774 | 5.16 | 923.2 | 73.0 | 825.8 | 0.14 | 4.88 |
| exgentic NVMe 128G | restore | lru | fp8 | 2852 / 2852 | 922.9 | 921.8 | 1.09 | 1.517 | 5.11 | 0.0 | 0.0 | 412.9 | 0.12 | 3.22 |
| exgentic NVMe 128G | recompute | lru | bf16 | 2852 / 2852 | 1287.1 | 1284.9 | 2.18 | 2.115 | 13.02 | 0.0 | 0.0 | 825.8 | 0.13 | 6.33 |
| exgentic NVMe 128G | recompute | lru | fp8 | 2852 / 2852 | 921.4 | 920.3 | 1.09 | 1.514 | 5.11 | 0.0 | 0.0 | 412.9 | 0.10 | 3.21 |
| exgentic NVMe 128G | io_aware | lru | bf16 | 2852 / 2852 | 1140.3 | 1137.9 | 2.39 | 1.874 | 6.99 | 709.2 | 0.0 | 825.8 | 0.14 | 5.34 |
| exgentic NVMe 128G | io_aware | fifo | bf16 | 2852 / 2852 | 1180.1 | 1177.7 | 2.46 | 1.939 | 8.30 | 572.4 | 22.6 | 825.8 | 0.14 | 5.64 |
| exgentic NVMe 128G | io_aware | lru | fp8 | 2852 / 2852 | 923.6 | 922.5 | 1.09 | 1.518 | 5.11 | 0.0 | 0.0 | 412.9 | 0.11 | 3.22 |
| freeinference NVMe 32G | no-offload | lru | bf16 | 772 / 772 | 4108.9 | 4108.9 | 0.00 | 12.538 | 43.88 | 0.0 | 0.0 | 0.0 | 26.65 | 60.20 |
| freeinference NVMe 32G | no-offload | lru | fp8 | 772 / 772 | 1411.7 | 1411.7 | 0.00 | 4.407 | 6.77 | 0.0 | 0.0 | 0.0 | 0.20 | 13.82 |
| freeinference NVMe 32G | restore | lru | bf16 | 772 / 772 | 2638.6 | 2618.3 | 20.40 | 8.280 | 18.49 | 987.6 | 7094.5 | 894.4 | 2.33 | 37.32 |
| freeinference NVMe 32G | restore | fifo | bf16 | 772 / 772 | 2627.9 | 2606.8 | 21.12 | 8.216 | 18.39 | 926.4 | 7452.1 | 899.4 | 2.08 | 36.24 |
| freeinference NVMe 32G | restore | lru | fp8 | 772 / 772 | 1346.9 | 1344.9 | 1.92 | 4.226 | 5.88 | 58.7 | 193.0 | 451.6 | 0.21 | 12.55 |
| freeinference NVMe 32G | recompute | lru | bf16 | 772 / 772 | 4113.2 | 4108.9 | 4.29 | 12.551 | 43.88 | 0.0 | 0.0 | 903.3 | 26.65 | 60.20 |
| freeinference NVMe 32G | recompute | lru | fp8 | 772 / 772 | 1413.1 | 1411.7 | 1.47 | 4.412 | 6.77 | 0.0 | 0.0 | 451.6 | 0.20 | 13.82 |
| freeinference NVMe 32G | io_aware | lru | bf16 | 772 / 772 | 3365.9 | 3358.0 | 7.95 | 10.342 | 26.28 | 1426.8 | 1635.2 | 903.1 | 10.06 | 46.89 |
| freeinference NVMe 32G | io_aware | fifo | bf16 | 772 / 772 | 3419.5 | 3411.2 | 8.30 | 10.535 | 28.14 | 1223.1 | 1741.4 | 903.3 | 11.86 | 49.42 |
| freeinference NVMe 32G | io_aware | lru | fp8 | 772 / 772 | 1371.6 | 1370.1 | 1.51 | 4.295 | 6.23 | 27.8 | 24.7 | 451.6 | 0.21 | 13.02 |
| freeinference NVMe 128G | no-offload | lru | bf16 | 772 / 772 | 4108.9 | 4108.9 | 0.00 | 12.538 | 43.88 | 0.0 | 0.0 | 0.0 | 26.65 | 60.20 |
| freeinference NVMe 128G | no-offload | lru | fp8 | 772 / 772 | 1411.7 | 1411.7 | 0.00 | 4.407 | 6.77 | 0.0 | 0.0 | 0.0 | 0.20 | 13.82 |
| freeinference NVMe 128G | restore | lru | bf16 | 772 / 772 | 1760.2 | 1756.5 | 3.77 | 5.518 | 6.00 | 3893.6 | 92.5 | 903.3 | 1.81 | 20.13 |
| freeinference NVMe 128G | restore | fifo | bf16 | 772 / 772 | 1759.3 | 1754.8 | 4.51 | 5.513 | 6.00 | 3787.3 | 416.4 | 903.3 | 1.65 | 20.15 |
| freeinference NVMe 128G | restore | lru | fp8 | 772 / 772 | 1340.8 | 1339.6 | 1.21 | 4.210 | 5.88 | 69.1 | 0.0 | 451.6 | 0.21 | 12.44 |
| freeinference NVMe 128G | recompute | lru | bf16 | 772 / 772 | 4111.3 | 4108.9 | 2.40 | 12.546 | 43.88 | 0.0 | 0.0 | 903.3 | 26.65 | 60.20 |
| freeinference NVMe 128G | recompute | lru | fp8 | 772 / 772 | 1412.9 | 1411.7 | 1.19 | 4.411 | 6.77 | 0.0 | 0.0 | 451.6 | 0.20 | 13.82 |
| freeinference NVMe 128G | io_aware | lru | bf16 | 772 / 772 | 2654.5 | 2650.9 | 3.54 | 8.198 | 15.58 | 3760.5 | 8.9 | 903.3 | 11.62 | 37.10 |
| freeinference NVMe 128G | io_aware | fifo | bf16 | 772 / 772 | 2849.2 | 2845.4 | 3.77 | 8.749 | 18.42 | 3267.8 | 124.6 | 903.3 | 12.34 | 40.20 |
| freeinference NVMe 128G | io_aware | lru | fp8 | 772 / 772 | 1354.5 | 1353.3 | 1.21 | 4.248 | 6.02 | 60.2 | 0.0 | 451.6 | 0.22 | 12.73 |
