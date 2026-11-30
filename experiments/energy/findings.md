# Energy model findings

Ground truth: ML.ENERGY leaderboard, `lm-arena-chat`, H100 SXM, vLLM, BF16, steady state
([ml-energy/leaderboard@2bdd007](https://github.com/ml-energy/leaderboard/tree/2bdd0070186956688e1f842dc28077980fe64013/public/data/models)).
There are 36 configurations. 11 are for calibration (Llama-3.1-8B). 25 are held out
(Qwen3-14B, Llama-3.1-70B TP4, Qwen3-30B-A3B). Prompt length is 512 tokens unless stated.
`python3 experiments/energy/run.py gate` regenerates every number in this file.

- Study 1: inference-sim `29f783c7`, blis-latency-kernel v0.3.0 adapter. This base exposes
  per-resource busy time, so models A and B are both scored.
- Study 2: this branch, blis-vllm 0.32 engine. A and the baselines only (B needs a
  per-resource breakdown the engine does not expose).

## Selection (held-out)

| Regime | Model | Fitted params | Power MAPE (study 1) | Power MAPE (study 2) | J/token MAPE (study 2) | Rank ρ (study 2) |
|---|---|---|---|---|---|---|
| Zero-shot | TDP 700 W | 0 | 35.8% | 35.8% | 73.6% | 0.998 |
| Zero-shot | A utilization | 0 | 39.7% | 39.1% | 39.5% | 0.993 |
| Zero-shot | B resource-share | 0 | 22.8% | n/a | n/a | n/a |
| Calibrated | Constant mean power | 1 | 22.4% | 22.4% | 56.0% | 0.998 |
| **Calibrated** | **A utilization** | 4 | **13.1%** | **13.2%** | 46.1% | 0.998 |
| Calibrated | B resource-share | 3 | 33.3% | n/a | n/a | n/a |
| Post-hoc | B, weights bounded to 0–1000 W | 3 | 12.6% | n/a | n/a | n/a |

The gate was fixed before any prediction:
- the lowest calibrated held-out power MAPE wins;
- within 2 points, fewer parameters wins;
- the winner must beat both baselines.

Result: **A wins on both bases.** The post-hoc row reaches 12.6% only with W_sm at the 1000 W
bound, which is above the 700 W TDP, so it does not change the verdict.

## Fitted constants (model A, H100)

| Parameter | Zero-shot (Vidur-Energy) | Study 1 | Study 2 |
|---|---|---|---|
| P_floor (W) | 60 | 444 | 436 |
| P_max (W) | 700 | 689 | 689 |
| MFU_sat | 0.45 | 0.15 | 0.15 |
| γ | 0.7 | 0.80 | 0.75 |

The fitted P_floor is the power of an active GPU at near-zero MFU. Idle gaps between steps use
a separate `idle_w` of 60 W.

## Error decomposition (study 2)

| Quantity | MAPE |
|---|---|
| A power (held-out) | 13.2% |
| Simulated ITL vs measured | 24.6% |
| Simulated output throughput vs measured | 19.1% |
| A J/token (held-out) | 46.1% |

J/token = power ÷ throughput, so most of the J/token error comes from step time, not power.

| Prompt length | Power MAPE | J/token MAPE |
|---|---|---|
| 256 | 13.0% | 31.0% |
| 512 | 13.2% | 46.1% |
| 1024 | 13.4% | 80.5% |

±20% on each fitted A parameter changes mean held-out J/token by:

| Parameter | Change |
|---|---|
| P_floor | ±8.7% |
| P_max | ±11.3% |
| MFU_sat | +1.6% / −1.2% |
| γ | +2.3% / −1.7% |

## Experiments with model A (study 2)

E3, over-provisioning: Llama-3.1-8B, 4,000 chat requests at 20 req/s, PUE 1.2, 400 gCO2/kWh.

| Instances | Avg W/GPU | J/request | Facility Wh | gCO2 | Idle share | p99 TTFT |
|---|---|---|---|---|---|---|
| 1 | 645 | 33.7 | 45.0 | 18.0 | 0.0% | 688 ms |
| 2 | 564 | 58.3 | 77.7 | 31.1 | 0.0% | 277 ms |
| 4 | 507 | 104.6 | 139.5 | 55.8 | 0.1% | 214 ms |
| 8 | 474 | 194.9 | 259.9 | 103.9 | 0.2% | 210 ms |

E2, workload shape: Llama-3.1-8B, 1×H100, 2 req/s, 1,000 requests.

| Prompt / response | Avg W/GPU | J/request | J/output token | Energy in steps with prefill |
|---|---|---|---|---|
| 128 / 512 | 489 | 247.5 | 0.483 | 3.4% |
| 512 / 512 | 492 | 249.3 | 0.487 | 5.4% |
| 512 / 2048 | 574 | 302.9 | 0.148 | 5.8% |
| 2048 / 256 | 484 | 243.8 | 0.953 | 12.7% |
| 4096 / 64 | 398 | 200.0 | 3.125 | 29.6% |
| 8192 / 128 | 526 | 265.0 | 2.070 | 48.5% |

E4, parallelism: Llama-3.1-70B, burst of 1,024 requests (512 in / 384 out), max_num_seqs 256.

| Layout | Avg W/GPU | J/output token | J/request | Mean ITL | p99 TTFT |
|---|---|---|---|---|---|
| TP2 (2 GPUs) | 568 | 1.835 | 704.7 | 60.6 ms | 617 s |
| TP4 (4 GPUs) | 688 | 0.734 | 281.9 | 63.6 ms | 88 s |
| TP8 (8 GPUs) | 686 | 1.006 | 386.4 | 42.4 ms | 62 s |

## Different GPUs: H100 vs B200 (study 2)

ML.ENERGY publishes measurements for two GPUs, H100 SXM and B200. The same four catalog
models were run on both (H100: 36 points, B200: 40 points; Llama-3.1-70B is TP4 on H100 and
TP2 on B200). B200 zero-shot constants are the H100 ones scaled by TDP (1000 W / 700 W),
because Vidur-Energy publishes H100 only. Peak BF16 is taken from the catalog (2250 TFLOPS).
Every regime calibrates on Llama-3.1-8B of that GPU and scores the other three models.

| Regime | Model | H100 MAPE | H100 MdAPE | H100 MAE | B200 MAPE | B200 MdAPE | B200 MAE |
|---|---|---|---|---|---|---|---|
| Zero-shot | TDP | 35.8% | 33.3% | 175 W | 26.2% | 19.4% | 187 W |
| Zero-shot | A (Vidur-Energy constants) | 39.1% | 32.5% | 188 W | 44.1% | 44.3% | 343 W |
| Calibrated | Constant mean | 22.4% | 19.9% | 106 W | 25.5% | 29.0% | 221 W |
| Calibrated | **A** | **13.2%** | **12.3%** | **70 W** | 24.2% | 24.0% | 212 W |
| **Unseen GPU** | **A fitted on the other GPU, TDP-scaled** | 23.8% | 26.2% | 144 W | **19.9%** | **10.5%** | **127 W** |

The unseen-GPU row is scored on all points of the target GPU, since none of them was fitted.

| Quantity | H100 | B200 |
|---|---|---|
| Simulated ITL error | 24.6% | 34.2% |
| Simulated throughput error | 19.1% | 37.9% |
| Calibrated A J/token MAPE (held-out) | 46.1% | 31.1% |
| Rank ρ of configurations by J/token (calibrated A) | 0.998 | 0.986 |
| Mean TDP / measured power | 1.36× | 1.26× |

Per-model held-out error, calibrated A:

| Model | H100 | B200 |
|---|---|---|
| Llama-3.1-8B (calibration) | 0.3% | 8.1% |
| Qwen3-14B | 12.3% | 25.4% |
| Llama-3.1-70B | 17.2% | 35.7% |
| Qwen3-30B-A3B | 4.9% | 13.6% |

Why B200 is worse:
- The B200 calibration data is not monotone. Llama-3.1-8B power is 639, 667, 576, 616, **449**, 540,
  576, 600 and 691 W from batch 8 to 2048. At batch 128, ML.ENERGY's own throughput falls
  (5589 → 4570 tok/s) and ITL triples (9.0 → 26.7 ms), which points to a change in how vLLM runs
  that step. BLIS does not model that change.
- So the B200 fit is non-physical: floor 669 W is above max 577 W, and γ and MFU_sat sit on the
  grid edges (1.5 and 0.05). Calibrated A beats the constant baseline by only 1.3 points.
- The H100 fit, scaled by TDP, predicts B200 better than the B200 fit does (19.9% vs 24.2% MAPE,
  10.5% vs 24.0% MdAPE). The reverse (B200 fit on H100) is poor (23.8%), because it carries the
  bad B200 shape.
- The latency kernel is also less accurate on B200 (ITL error 34% vs 25%).

## Comparison with published results

These use different datasets, GPUs and methods, so they show scale only; they are not a
head-to-head benchmark. Our power MAPE is over the measured steady-state window, so it equals
the energy error for that window.

| Work | Method | GPUs | Metric | Their result | Ours (same metric) |
|---|---|---|---|---|---|
| WattGPU [8] | XGBoost on public specs, trained on measured power of 8 GPUs | V100, T4, A100, A30, L40S, L4, H100 NVL, H200 NVL | MdAPE, server, unseen GPU | 13.5% | 10.5% (H100 → B200), 26.2% (B200 → H100) |
| WattGPU [8] | same | same | MdAPE, server, unseen LLM | 6.7% | 12.3% (H100), 24.0% (B200) |
| WattGPU [8] | plain TDP baseline | same | MdAPE, server | 190.1% | 33.3% (H100), 19.4% (B200) |
| WattGPU [8] | load-scaled TDP, best ρ | same | MdAPE, server | 26.0% | 19.9% / 29.0% (constant mean, H100 / B200) |
| Wilkins et al. [3] | GMM power states trained on measured traces per config | 8×A100, 8×H100 | median energy error | < 5% for most configs | 12.3% (H100), 24.0% (B200), MdAPE |
| ML.ENERGY [4] | measurement | H100, B200 | TDP overestimate | up to 4.1× | 1.36× (H100), 1.26× (B200), mean over saturated points |
| Vidur-Energy [1] | MFU curve, hand-set constants | A100, H100 (simulated) | validation | none reported | 39.1% (H100), 44.1% (B200) with its constants |

Reading this table:
- On an unseen GPU, a TDP-scaled H100 fit is in WattGPU's range (10.5% vs 13.5% MdAPE), with
  far less training data (11 points from one model and one GPU, against measured data from 8 GPUs and 42 LLMs).
- On unseen models it is about 2× worse than WattGPU and Wilkins et al. Both learn from much
  more measured data, and Wilkins et al. also use the measured timing, which BLIS has to simulate.
- Our TDP baseline errors are smaller than the published ones because ML.ENERGY's points are
  saturated steady states, where GPUs run close to TDP. WattGPU's and ML.ENERGY's worst cases
  include low-load runs.
- Vidur-Energy's published constants, used as is, are the least accurate option on both GPUs.

The Wang 2026 *Energy Internet* paper (MFU-baseline comparison) could not be accessed (HTTP 403),
so it is not included.

## References

1. Özcan et al., *Quantifying the Energy Consumption and Carbon Emissions of LLM Inference via Simulations*, arXiv:2507.11417, 2025.
3. Wilkins, Kazhamiaka, Rajagopal, *From Servers to Sites: Compositional Power Trace Generation of LLM Inference*, arXiv:2603.18383, 2026 (Table: Llama-3.1-70B, A100, TP4/TP8).
4. Chung et al., *The ML.ENERGY Benchmark*, NeurIPS 2025 D&B, arXiv:2505.06371.
8. Fadel Argerich, Fürst, Patiño-Martínez, *WattGPU: Predicting Inference Power and Latency on Unseen GPUs and LLMs*, arXiv:2607.02391, 2026 (Table 3, server scenario).
