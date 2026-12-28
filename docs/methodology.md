# Methodology

How the benchmarks are run and why. Each entry records a choice and the reason for it. Results are in
[findings.md](findings.md).

## D-001 Environment pinning without Docker on Kaggle
Kaggle notebooks cannot run Docker. On Kaggle we install from `requirements-kaggle.txt`, verify the
server works on T4, then `make freeze` writes `env/lock-kaggle.txt`. That lock file is the source of truth.
On RunPod (H100) each engine gets its own `uv` environment, because their PyTorch versions conflict;
`scripts/h100_session.sh` creates them and writes one `env/lock-h100-<engine>.txt` each (D-019).

## D-002 Models
T4 (16 GB, no BF16, no FP8): `Qwen/Qwen2.5-3B-Instruct` in FP16 plus the official `-AWQ` checkpoint.
These checkpoints are ungated (no HF token needed), and 3B FP16 weights leave room for KV-cache on one T4.
H100: `Qwen/Qwen3-8B` (BF16) and `nvidia/Qwen3-8B-FP8` (D-011), both ungated (checked 2026-11-18), plus
`Qwen/Qwen2.5-3B-Instruct` FP16 once on vLLM as the bridge to the T4 numbers (same model and workload).

## D-003 Controlled workload
Requests use `/v1/completions` with raw text (no chat template), `temperature=0`, `ignore_eos=true` and
a fixed `max_tokens`. Every runtime and precision therefore generates exactly the same number of tokens,
so throughput differences come from the system and not from answer length. ShareGPT supplies realistic
prompt lengths. Fixed-length synthetic prompts cover the long-context case.

## D-004 One runs.jsonl line per repeat
Each repeat is its own record, tagged with `experiment` and `repeat_idx`, and mean ± std is computed at
report time. If the repeats' tokens/s CV exceeds `max_cv` (5%), the level is re-run once. The rejected
set stays in the log with `notes: discarded`, so nothing measured is silently dropped.
Fields added to the original schema: `experiment`, `repeat_idx`, `model_revision`.

## D-005 Fresh prompts for every warm-up and repeat
Re-sending the same prompts would let prefix caching serve later repeats from cache. Long-context prompts
start with a unique header for the same reason. Prefix caching gets its own experiment with a
deliberately shared prefix.

## D-006 Requests per concurrency level
`max(min_requests, requests_per_slot × concurrency)`, defaults 32 and 4. With too few requests the run
is mostly ramp-up and ramp-down rather than steady state at the target concurrency.

## D-007 Throughput definition
`tokens_per_s = successful output tokens / wall time of the whole load run` (first send → last finish).
This is the system's output rate, not the per-user streaming speed (that is 1000 / ITL).

## D-008 ITL is measured per streamed chunk
ITL is the gap between consecutive SSE chunks. vLLM and SGLang usually send one token per chunk. When a
runtime batches tokens per chunk, ITL becomes per-chunk; check `output_tokens / len(chunk_times_s)` in
the raw CSV before comparing runtimes.

## D-009 Energy
A background thread samples NVML power every 100 ms, and energy is the trapezoid integral per GPU,
summed over the GPUs the experiment uses. The integral is cross-checked against NVML's own cumulative
energy counter, and both values go in `env.json`. What one NVML power reading covers depends on the GPU
(D-014), and runs of a few seconds are the least accurate ([findings F9](findings.md#f9)). `vram_gb` is peak
usage *including* the runtime's up-front KV-cache reservation (vLLM pre-allocates most of the memory), so it is
not "memory the model needs".
Each sample also records the SM clock, temperature and NVML's clock-event (throttle) reasons. Kaggle does
not allow locking clocks (`nvidia-smi -lgc` is refused), so the clock state is recorded instead of fixed.

## D-010 AWQ kernel selection
For `awq-int4` we pass only `--dtype float16` and let the runtime read the checkpoint's quantization
config. It then picks the fastest AWQ kernel the GPU supports, which differs between T4 and H100. The
server log records which kernel was chosen.

## D-011 FP8 on H100: one ModelOpt checkpoint for all engines, FP8 KV-cache everywhere
Qwen's own `Qwen/Qwen3-8B-FP8` uses block-wise FP8 (128×128 weight blocks). TensorRT-LLM 1.2.1's support
matrix lists Qwen-3 with per-tensor FP8 but not block-scaling FP8, so that checkpoint could fail or fall back
on one engine only. `nvidia/Qwen3-8B-FP8` (ModelOpt 0.35, per-tensor W8A8 with static scales, FP8 KV scales,
`lm_head` kept in BF16) is supported by all three, so every engine loads the same weights and the FP8
comparison is about engines, not quantization recipes.
No `--quantization` flag is passed; each engine reads `quant_method: modelopt` from the checkpoint. The KV-cache
dtype is set explicitly to FP8 on every engine (vLLM `--kv-cache-dtype fp8`, SGLang `fp8_e4m3`, TRT-LLM
`kv_cache_config.dtype: fp8`), because the engines' defaults differ. "fp8" in results therefore means FP8
weights, activations and KV-cache; the BF16 runs keep a BF16 KV-cache.
TensorRT-LLM's prefix caching is KV block reuse, which is on by default; `prefix_caching: false` turns it off
through `--extra_llm_api_options`, as for the other engines. Other engine defaults (memory fraction, CUDA graph
batch sizes, scheduler) stay as shipped and are read from each server log ([findings F9](findings.md#f9)).

## D-012 Load generator
A semaphore keeps exactly `concurrency` requests in flight, so the server sees a steady number of users
instead of one burst. Experiments that set `request_rates` send at random times instead (D-015). The arrival
time of each streamed chunk is recorded before the JSON is parsed, so client work is not counted as server
latency. A stream with no text or no usage chunk counts as a failure rather than a fast zero-token success. If
no request succeeds, every metric is `None` ("not measured"), never 0.

## D-013 TPOT for latency per token above ~20k tok/s
At H100 throughput one Python client reading 256 streams falls behind and reads chunks in bursts, so the gap
between chunks (ITL, D-008) can read as 0 ms. H100 results therefore report TPOT = (end − first chunk) ÷
(output tokens − 1) per request, taking the median, which does not depend on when each chunk was read.
Throughput is cross-checked against the server's own counters ([findings F9](findings.md#f9)). Runs recorded after
2026-12-09 store TPOT p50 and p99 in `runs.jsonl` (`tpot_p50_ms`, `tpot_p99_ms`); for earlier runs it was computed
from `requests.csv`.

## D-014 Power profiles
`make profiles` (`src/infer_lab/profile.py`) turns each run's `power.csv` into one line of
`results/profiles.jsonl` without re-running anything ([findings F10](findings.md#f10)).
- **What one reading is.** [`nvmlDeviceGetPowerUsage`](https://nvidia.github.io/cuda-python/cuda-bindings/latest/module/generated/cuda.bindings.nvml.device_get_power_usage.html)
  returns power averaged over 1 s on Ampere and newer GPUs except GA100, and instantaneous power on older ones.
  Each H100 sample, taken every 100 ms, is therefore already an average over about a second, while a T4
  (Turing) sample is instantaneous. [Yang et al.](https://arxiv.org/abs/2312.02741) also found that on A100 and
  H100 only 25% of the runtime is sampled for power.
- **1-s means.** Per sampling tick, power is summed over the run's GPUs and averaged into full 1-s bins from the
  first sample; the partial last second is dropped. The level and spread are the median and p95 of these bins.
  The highest single reading is kept as `peak_reading_w`.
- **Limiter share.** The percentage of samples whose clock-event reasons include the SW power cap bit (0x4), and
  separately thermal slowdown (0x20, 0x40). `None` for the first T4 runs, which did not record reasons.
- **Drain.** Seconds from the last sample at 90% of the median or more to the end of the run.
- **Energy check.** Recomputing the trapezoid from `power.csv` reproduces `energy_trapz_j` in `env.json` exactly
  for all 240 runs; `trapz_vs_counter_pct` compares it with NVML's energy counter.
- **Recorded from now on:** a 10-s idle window before each concurrency level (`idle-c<N>.csv` next to the runs,
  read as `idle_w`), NVML's energy counter with every sample (`energy_mj`), and each GPU's enforced power limit
  (`power_limit_w` in `env.json`).
- **Not derivable from the runs so far:** the ramp from idle. Each run started right after the previous one, so
  its first second mixes the tail of the previous load with the new one.

## D-015 Open-loop load and SLO goodput
Closed-loop load (D-012) measures a server with N users who each wait for a reply before sending again. Capacity
planning asks something else: how many requests per second one GPU can take while users still get fast replies. An
experiment that sets `request_rates` instead of `concurrency` sends requests at random times whether or not earlier
ones have finished, so a server that falls behind builds a queue, as it would in production.
- **Arrival times.** For n requests at rate λ, the send times are n uniform draws over [0, n/λ), sorted
  (`poisson_arrivals` in `loadgen.py`). This is a Poisson process conditioned on n arrivals in that window: the gaps
  are as irregular as exponential gaps, but every repeat offers exactly λ requests per second. With independent
  exponential gaps, the realised rate of 300 requests would vary by about ±6% (1/√300) between repeats. The draws
  are seeded with `dataset.seed`, so a rerun sends at the same times.
- **No client-side limit.** Nothing limits requests in flight and the connection pool is unbounded, so all waiting
  happens in the server and shows in TTFT. `requests.csv` records when each request was due (`scheduled_s`) next to
  when it left (`start_s`), and the runner warns when a request leaves more than 50 ms late.
- **Requests per rate.** `min_requests` (300) per repeat and 3 repeats, so a p99 rests on the 3 slowest requests of
  a repeat and on 9 across the level. Wall time (D-007) starts at the beginning of the schedule; the CV gate (D-004)
  applies as for closed loop. Run ids and idle files label these levels `q<rate>` (`idle-q1.5.csv`).
- **SLO.** A request meets the SLO when it succeeds with TTFT ≤ 2 s and TPOT ≤ 100 ms, the server-scenario limits
  that [MLPerf Inference 5.1](https://mlcommons.org/2025/09/small-llm-inference-5-1/) sets for Llama 3.1 8B. The
  limits are the experiment's `slo` block and are stored with every run (`slo_ttft_ms`, `slo_tpot_ms`).
- **Attainment and goodput.** `slo_attainment_pct` is the share of all requests sent, failures included, that met
  the SLO. `goodput_req_per_s` is how many met it per second of wall time, as in vLLM's benchmark (`--goodput`).
  Both are recorded for closed-loop runs too.
- **SLO capacity**, computed at report time: the highest tested rate at which the repeats' mean attainment is at
  least 99%, and separately at least 90%, the target [DistServe](https://arxiv.org/abs/2401.09670) uses.
- **Known limits.** In the T4 baseline at one request, TTFT grew by about 0.83 ms per prompt token, so prompts above
  about 2,400 tokens, 1.5% of the ShareGPT prompts used, miss 2 s even on an idle server; 99% attainment proved out
  of reach on a T4 at any tested rate ([findings F11](findings.md#f11)). At H100 rates 300 requests arrive within seconds, so H100 sweeps set
  `min_arrival_s: 45`, which sends as many requests as that takes and keeps the arrival window long compared with a
  request's lifetime.

## D-016 Workload templates: batch and embeddings
How much one GPU can serve, and at what energy, depends on what the traffic is, so every experiment names its template
(`workload`): chat (ShareGPT, the default), RAG (long prompts), agentic (a long prefix shared by every request), batch
or embeddings. Runs recorded before 2026-12-19 have no `workload`; their `features` name the dataset when it was not
ShareGPT.
- **Batch.** An offline job: the level is the job size and every request is sent at once, so the server batches them
  as it likes. There is no latency target and no SLO is recorded; what counts is tokens per second and energy per
  token over the whole job, including the tail where the last requests finish. The T4 job is 256 synthetic documents
  of about 1,000 tokens, each answered in 128 tokens, so most of the work is prefill, while the chat baseline (about 250
  tokens in, 256 out) is mostly decode. Requests go through the same HTTP server as every other workload rather than
  vLLM's offline `LLM.generate`, so the measurement path is the same.
- **Embeddings.** `Qwen/Qwen3-Embedding-0.6B` through `/v1/embeddings`, served by vLLM as a pooling model
  (`--runner pooling --convert embed`), one 512-token chunk per request. Embedding is prefill only: there is no first
  token and no time per output token, so these runs record request latency, input tokens per second and energy per
  input token (`joules_per_input_token`), and the CV gate (D-004) compares input tokens per second. The token count is
  the server's (`usage.prompt_tokens`), which includes the end-of-text token it appends. The checkpoint is BF16, which
  a T4 runs in FP16, so a reply containing NaN or infinity counts as a failed request.
- **Prompt length.** Until 2026-12-27 the synthetic prompts came out about 2% short, because tokens merged where copies
  of the filler text were joined. The batch documents were 1,006 tokens, not 1,024, and the embedding chunks 504, not
  512. The embedding records are right, since they use the server's count. The batch records keep the 1,024 they were
  written with, so their `input_len` and `input_tokens_per_s` are 1.8% too high; output tokens, latency and energy are
  not affected. New runs send the exact length.
- **Recorded for every run from now on:** `workload`, latency from sending a request to the end of its reply
  (`e2e_p50_ms`, `e2e_p99_ms`) and `input_tokens_per_s`.

## D-017 Accuracy gate
A cheaper precision is only useful if the answers stay right. `make accuracy EXP=…` serves the experiment as for a
benchmark and runs [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) 0.4.13 against it.
- **Task.** GSM8K, 1,319 grade-school maths questions, as lm-eval defines it: 5 worked examples in each prompt and
  greedy decoding. Prompts are raw text with no chat template, as in D-003. A reply may run to 1,024 tokens instead of
  lm-eval's default 256, and is right if the number it gives as its answer equals the reference answer: the number
  after the last `####`, else in the last `\boxed{}`, else the last number (`final_number`). Each run appends a line
  to `results/accuracy.jsonl` with the result of every question; lm-eval's own log is kept, compressed, in
  `results/raw/`.
- **Why not lm-eval's defaults.** A first check of 16 questions on FP16 scored 6% with `strict-match`, which accepts
  only a number after `####`, and 50% with `flexible-extract`, which takes the last number in the reply. Only 1 of the
  16 replies used `####`, despite the examples; others gave the answer as `\boxed{18}`, and at 256 tokens some
  solutions stopped before the answer. With 1,024 tokens `flexible-extract` gave 69%, but still marked "needs to pay
  `\boxed{64}` dollars for the 16 glasses" as 16. The length and the scoring rule were settled on those 16 FP16
  questions, before the result of any full run or of AWQ was seen. Both lm-eval scores are still recorded.
- **Gate.** An experiment names the experiment it is held to (`accuracy_reference`; AWQ-INT4 is held to FP16). It
  passes if its accuracy is at least 99% of the reference's, the target
  [MLPerf Inference](https://github.com/mlcommons/inference_policies/blob/master/inference_rules.adoc) sets against
  FP16 or FP32 references, GSM8K included. The comparison uses the reference's first full run, and only if both runs
  sent the same prompts (`prompts_sha`).
- **Paired test.** Both runs answer the same questions, so `make gate` counts the questions only one of them got right
  and applies an exact McNemar test, with a 95% interval for the difference. At 84% accuracy the gate's margin is 0.8
  points, about 11 questions, so GSM8K can confirm a loss of several points but not a pass or a narrow fail. As in MLPerf, the gate
  applies to the measured accuracy; the test says whether the difference is more than chance.
- **Run-to-run noise.** Greedy decoding is not bit-exact across batches: which requests share a batch changes the
  arithmetic slightly and can flip an answer. lm-eval keeps 64 requests in flight in every run, and the reference is
  run twice; the answers that change between those two runs are the noise to compare the candidate's changes with. On
  the T4 no reply changed ([findings F12](findings.md#f12)).
- **Scored after the run.** The three runs of 2026-12-26 used the code before `final_number`, so their `accuracy_pct` and
  `correct` were recomputed from the saved replies; `notes` says so, and what the runs recorded at the time is
  `flexible_accuracy_pct`.

## D-018 Capacity plan
`make plan RPS=…` (`src/infer_lab/plan.py`) answers how many GPUs a demand needs, and what they draw and cost, using
only recorded runs. Nothing is interpolated between load levels or carried over to another model, GPU or request
length, and every row cites its run ids.
- **Load level.** For each setup (GPU, engine, model, precision, layout, features) it takes the highest tested level
  at which the repeats' mean SLO attainment reaches the target, 99% by default. Attainment is recomputed from each
  run's `requests.csv`, so any TTFT and TPOT limits can be asked of runs that recorded no SLO. Discarded repeats
  (D-004) are not used. Batch and embeddings have no SLO, so their highest throughput counts.
- **Enough requests.** A level counts only if its repeats sent at least 3 ÷ (1 − target) requests in total: 300 for
  99%, 30 for 90%. By the rule of three, that many requests without a miss put the true miss rate below 1% (or 10%)
  with 95% confidence. Without this rule, 64 requests on a T4 that happened to include no long prompt read as 100%
  attainment, at a level whose siblings with more prompts miss 99%.
- **Closed or open loop.** Once a setup has Poisson runs (D-015), only those are used, and capacity is the offered
  rate. Until then capacity is the closed-loop request rate, which can be off in either direction: on a T4 at 90%
  attainment closed loop gave 1.33 requests/s and random arrivals 1.5, from a coarse grid of levels in both
  ([findings F11](findings.md#f11)). The output says which one was used, and `--max-load 0.7` plans each GPU at 70%.
- **GPUs.** Demand ÷ (capacity × max load), rounded up to whole units; a TP=2 or DP=2 unit is two GPUs.
- **Power.** GPUs × the p95 of 1-s power (D-014) at that level, a level to provision for. GPU boards only.
- **Energy.** Tokens per kWh = 3.6 × 10⁶ ÷ J per token, at the measured level. A fleet running below that level is
  less efficient, because batches are smaller (F1); the load column shows how far below it is.
- **Cost.** Price per GPU-hour × GPUs ÷ tokens demanded, so rounding up and headroom are paid for. The H100 price is
  the USD 4.39 of the recorded pod, not the 3.99 behind `cost_usd` ([findings F9](findings.md#f9)); GPUs without a
  price show none unless `--usd-per-hour` gives one.
- **Accuracy.** The result of the accuracy gate (D-017) for the setup, or "not measured".

## D-019 One unattended H100 session
A rented GPU bills while someone reads a log or types the next command, so `scripts/h100_session.sh` runs the whole
session: environments, model downloads, a smoke run, then the measurements in order of value, so that running out of
time costs the least. `--list` prints the steps with their time estimates and limits.
- **Money.** The clock starts with the pod, not with the script. A step starts only if its estimate still fits in the
  budget, and `timeout` ends it at its limit or at the end of the budget (USD 15 at 4.39/h: 205 minutes). The script
  cannot stop the billing; it ends by saying so.
- **Failure.** Setup, download and smoke stop the session if they fail. A failed or timed-out measurement does not
  stop the others. After every step any server left on the GPU is stopped and everything new is packed into one
  archive. Starting the script again skips finished steps.
- **More than one client process.** At high rates one Python process reads replies late, and in an open loop that
  counts against the server. Against a stand-in server that sends 48,640 tok/s, on a laptop, one process measured a
  median TTFT of 106 ms and four measured 11 ms; at 24,320 tok/s both measured 10 ms. The H100 Poisson sweeps
  therefore split one schedule over four processes (`client_processes`), which works because `perf_counter()` reads
  one clock for the whole machine. Power samples are cut to the time from the start of the schedule to the last reply.
- **Prompts.** ShareGPT has 56,713 usable prompts for Qwen (a first human turn of 4 to 3,840 tokens). A long sweep
  would exceed that if it also set prompts aside for re-runs, so in Poisson runs without prefix caching a re-run level
  (D-004) may reuse earlier prompts.
- **Dry run.** `--dry-run` takes the same path on a Kaggle T4 with small experiments, plus one step that must hit its
  time limit, to show that the GPU is freed. Its results go to `results/smoke/`, never to `results/runs.jsonl`.
  The first one took 39 minutes. The server cut off at its time limit was gone 10 seconds later, both engines
  installed, and one schedule split over four processes gave the F11 result at 1 request/s: 249 tok/s and 95.4% within
  the SLO, against 248 and 95.4% from one process. It also showed the accuracy gate ending as "ok" with nothing to
  compare, so `--report` now fails in that case. The T4 cannot test TRT-LLM itself, only its installation.
