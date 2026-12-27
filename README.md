# LLM Inference Optimisation Lab

A benchmark harness, and the measurements made with it, showing how serving choices change the throughput,
latency, cost and energy of LLM inference. The choices covered are batch size, precision, serving engine, prefix
caching and multi-GPU layout. Measurements were made on one NVIDIA H100 SXM (vLLM, SGLang and TensorRT-LLM
serving Qwen3-8B) and on NVIDIA T4s.

Every number here traces back to a record in `results/runs.jsonl` and the raw per-request and power files
in `results/raw/`. Anything not measured is labelled "not measured".

## Headline results (1× H100 SXM, Qwen3-8B)

| Setup | Throughput | Cost per 1M output tokens | Energy per token |
|---|---:|---:|---:|
| vLLM, BF16, 1 request at a time | 146 tok/s | USD 8.36 | 3.12 J |
| vLLM, BF16, 256 concurrent requests | 12,398 tok/s | USD 0.098 | 0.054 J |
| vLLM, FP8, 256 concurrent requests | 16,432 tok/s | USD 0.074 | 0.0395 J |

On the same GPU, batching and FP8 together cut the cost per token **113×** (85× from batching, 1.33× from FP8).
Cost assumes USD 4.39/h (RunPod Secure Cloud) with the GPU busy for the whole hour.

## Findings

| Finding | Evidence |
|---|---|
| [Batching is the biggest lever](docs/findings.md#f1): with FP8, 74× throughput and 47× less energy per token from 1 to 256 requests, while power rose only 1.6× | H100, T4 |
| [FP8 adds 33–53% on H100](docs/findings.md#f2) at every load; AWQ-INT4 on T4 helps a single user (~3.5×) but not a full GPU (+2%) | H100, T4 |
| [AWQ-INT4 fails the accuracy gate](docs/findings.md#f12): 80.2% on GSM8K against 84.1% for FP16, where 99% of FP16 is required | T4 |
| [vLLM and SGLang are within about 0.5%](docs/findings.md#f3) at 256 requests; precision and batch size matter far more than the engine | H100 |
| [TensorRT-LLM 1.2.1 halves at 256 requests](docs/findings.md#f4) with default settings: CUDA graphs are captured only up to batch 128, and the GPU is busy 43% of the time | H100 |
| [Prefix caching doubles throughput](docs/findings.md#f5) with a shared 1,024-token prompt: TTFT p50 152 s → 9.4 s, energy per token halved | T4 |
| [KV-cache becomes the limit only with long prompts](docs/findings.md#f6): 44% full with short chat prompts at 256 requests, 94–98% with long ones | T4 |
| [Tensor parallel beats replicas until the GPU is compute-bound](docs/findings.md#f7): 2.3× faster for one user, 14% slower at 256 requests | 2× T4 |
| [The H100 is 12–29× faster than a T4 but only 3× more energy-efficient](docs/findings.md#f8); both run at their power cap under full load | T4, H100 |
| [A busy H100 is a flat load just under its 700 W limit](docs/findings.md#f10): going from 256 to 64 requests saves 6% of power and costs 48% of throughput | H100, T4 |
| [Under random arrivals, a T4 serves half its peak rate on time](docs/findings.md#f11): past 1.5 requests/s, throughput keeps rising while requests served within the latency target collapse | T4 |
| [An offline job of long documents is mostly reading](docs/findings.md#f13): 85% of its time goes to steps that process prompts, so output tok/s says little about it | T4 |
| [Embeddings gain only 12% from concurrency](docs/findings.md#f14): one 504-token chunk already keeps the GPU 89% busy, and more requests mostly queue | T4 |

## What is measured

- **Workload:** ShareGPT prompts, exactly 256 output tokens per request (`temperature=0`, `ignore_eos`), sent at a
  fixed number of concurrent requests (1 to 256), or at random times at a fixed average rate. Warm-up requests are
  excluded. A batch job of 256 long documents and an embedding model are measured separately.
- **Accuracy:** GSM8K (1,319 questions) through the same server, with each quantised model held to 99% of its
  reference. Measured on the T4 so far.
- **Goodput:** with random arrivals, the requests per second that meet a latency target (first token within 2 s, at
  most 100 ms per token after it).
- **Throughput:** output tokens per second over the whole run.
- **Latency:** time to first token (TTFT, p50 and p99) and time per output token (ITL, or TPOT on H100).
- **Energy:** GPU power from NVML sampled every 100 ms, integrated over the run and divided by output tokens.
  It is cross-checked against NVML's own energy counter (median difference −0.8% over 90 H100 runs).
- **Power profile:** for every run, the median and p95 of 1-second mean power, the highest single reading, the
  share of samples at the power limit and the SM clock (`make profiles`).
- **Hardware state:** GPU utilisation, SM clock, temperature and throttle reasons with every power sample.
- **Repeatability:** 3 repeats per level with fresh prompts. A level is rerun if the repeats differ by more
  than 5% (coefficient of variation).

Details and the reasons behind each choice are in [docs/methodology.md](docs/methodology.md).

## Capacity planning

`make plan` turns the measured runs into a plan: how many GPUs a demand needs within a latency target, and what that
fleet draws and costs. For 100 requests per second of chat traffic (about 240 tokens in, 256 out), with TTFT ≤ 2 s
and TPOT ≤ 100 ms for 99% of requests:

| Setup (vLLM on H100) | GPUs | Load | Power (p95) | Tokens per kWh | Cost per 1M output tokens |
|---|---:|---:|---:|---:|---:|
| Qwen3-8B FP8 | 2 | 78% | 1.37 kW | 91.1M | USD 0.095 |
| Qwen3-8B BF16 | 3 | 69% | 2.09 kW | 66.1M | USD 0.143 |

These rest on closed-loop runs; the H100 has not been measured under random arrivals, so allow headroom
(`--max-load`, [F11](docs/findings.md#f11)). Tokens per kWh is at the
measured load level, and cost includes the idle share of the fleet. The command prints the run ids behind every row;
the rules are in [methodology D-018](docs/methodology.md).

## Environment

| | H100 runs | T4 runs |
|---|---|---|
| GPU | 1× H100 SXM 80 GB (RunPod) | 1× or 2× Tesla T4 16 GB, PCIe (Kaggle) |
| Driver / CUDA | 595.112.07 / 13.0 | 580.178.04 / 13.0 |
| Engines | vLLM 0.33.0, SGLang 0.5.23, TensorRT-LLM 1.2.1 | vLLM 0.33.0 |
| Models | `Qwen/Qwen3-8B` (BF16), `nvidia/Qwen3-8B-FP8`, `Qwen/Qwen2.5-3B-Instruct` (FP16) | `Qwen/Qwen2.5-3B-Instruct` (FP16 and AWQ-INT4), `Qwen/Qwen3-Embedding-0.6B` (FP16) |

Model revisions and exact commands are in [docs/recipes.md](docs/recipes.md).

## Reproduce

```bash
make setup                                                # on a GPU box (Kaggle T4 or RunPod)
make env                                                  # GPU, driver, CUDA, runtime versions
make test                                                 # unit tests, no GPU needed
make smoke EXP=configs/experiments/t4_qwen3b_fp16.yaml    # plumbing check
make bench EXP=configs/experiments/t4_qwen3b_fp16.yaml    # full sweep → results/runs.jsonl
make accuracy EXP=configs/experiments/t4_qwen3b_awq.yaml  # GSM8K through the same server → results/accuracy.jsonl
make gate                                                 # each experiment against its accuracy reference
make profiles                                             # power profile of every run, no GPU needed
make plan RPS=100 ARGS="--gpu H100 --model Qwen3-8B"      # GPUs, power, energy and cost for a demand, no GPU needed
```

On Kaggle, `notebooks/kaggle_driver.ipynb` runs the same make targets. On a rented H100, `scripts/h100_session.sh` runs
a whole session unattended within a time and cost limit; `--list` shows its steps and `--dry-run` tries it on a T4
([methodology D-019](docs/methodology.md)).

## Repository layout

- `src/infer_lab/`: server launcher, load generator, metrics, NVML power sampler, power profiles, capacity
  planner, run schema
- `configs/experiments/`: one YAML file per experiment
- `scripts/h100_session.sh`: one unattended H100 session, with a budget
- `results/runs.jsonl`: one record per measured run; `results/raw/` holds per-request and power CSVs;
  `results/profiles.jsonl` holds one power profile per run and `results/accuracy.jsonl` one record per GSM8K run
- `docs/findings.md`: what the measurements showed, with evidence
- `docs/recipes.md`: which configuration to run for which goal, with commands and expected numbers
- `docs/methodology.md`: how and why things are measured the way they are
- `tests/`: unit tests for the load generator, metrics, power integration and capacity planner

## Limitations

- One H100 in one session; multi-GPU results are on T4s over PCIe only.
- Accuracy was measured on one task (GSM8K) and only for the T4 models. FP8 on the H100 has not been checked.
- The TensorRT-LLM CUDA-graph fix is prepared but not yet measured.
- Energy covers the GPU board only, not the host, power supply losses or cooling.
- Random arrivals, as in production, are measured on one T4 only. Every H100 number is closed-loop, with a fixed
  number of requests in flight.
- In the runs so far a single-process load generator limits latency resolution above about 20,000 tok/s. Poisson runs
  can now split the load over several processes; closed-loop runs cannot.
