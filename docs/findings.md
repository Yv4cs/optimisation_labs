# Findings

What the measurements showed, with the evidence and the explanation. Every number comes from
`results/runs.jsonl`, the per-run files in `results/raw/`, or the server logs of those runs. Values are means
over 3 accepted repeats unless noted. How things were measured is in [methodology.md](methodology.md);
which configuration to run for which goal is in [recipes.md](recipes.md).

| # | Finding | Hardware |
|---|---|---|
| [F1](#f1) | Batching is the biggest lever: 74× throughput, 47× less energy per token | H100, T4 |
| [F2](#f2) | FP8 adds 33–53% on H100; INT4 on T4 helps one user only | H100, T4 |
| [F3](#f3) | vLLM and SGLang are within a few percent of each other | H100 |
| [F4](#f4) | TensorRT-LLM halves at 256 users with default CUDA graph sizes | H100 |
| [F5](#f5) | Prefix caching doubles throughput when prompts share a long prefix | T4 |
| [F6](#f6) | KV-cache is the limit only with long prompts | T4 |
| [F7](#f7) | On two GPUs, tensor parallel wins until the GPU is compute-bound | 2× T4 |
| [F8](#f8) | T4 to H100: 12–29× faster, only 3× less energy per token | T4, H100 |
| [F9](#f9) | Measurement lessons | all |
| [F10](#f10) | Power profiles: a busy H100 is a flat load at its 700 W limit; batch size is a poor power knob | H100, T4 |
| [F11](#f11) | Under random arrivals a T4 serves half its peak rate on time; past that, goodput collapses while tok/s rises | T4 |
| [F12](#f12) | AWQ-INT4 fails the accuracy gate: 80.2% on GSM8K against 84.1% for FP16 | T4 |
| [F13](#f13) | An offline job of long documents spends 85% of its time on steps that read prompts | T4 |
| [F14](#f14) | Embeddings gain 12% from concurrency, against 42× for chat: the server reads four chunks at a time | T4 |

---

<a id="f1"></a>
## F1. Batching is the biggest lever

On one H100 with Qwen3-8B FP8 on vLLM, going from 1 to 256 concurrent requests raised throughput 74× and cut
energy per token 47×, while power rose only 1.6×.

| Concurrency | Throughput (tok/s) | Per-request speed (tok/s, 1000/TPOT) | TTFT p50 | Power | J/token |
|---:|---:|---:|---:|---:|---:|
| 1 | 223 | 227 | 16 ms | 416 W | 1.866 |
| 16 | 3,044 | 204 | 76 ms | 460 W | 0.150 |
| 64 | 9,146 | 163 | 198 ms | 541 W | 0.059 |
| 256 | 16,432 | 79 | 687 ms | 649 W | 0.0395 |

**Why.** Each decode step reads every weight from memory once, whether it serves 1 request or 256. At batch 1
the step is memory-bound and the compute units mostly wait. Batching spreads the same weight read over more
tokens, so output grows much faster than power.

**Trade-off.** Each request gets slower (227 → 79 tok/s) and waits longer for its first token (16 → 687 ms).
The right concurrency is set by the latency target, not by peak throughput.

**Same shape on a T4** (Qwen2.5-3B FP16): 18.9 → 792 tok/s from c=1 to c=256, and 3.461 → 0.082 J/token (42×).
The T4 drew 64–66 W at every level, because it sits at its 70 W cap even at batch 1.

**Cost.** At USD 4.39/h, cost per million output tokens on the H100 falls from USD 8.36 (BF16, c=1) to 0.098
(BF16, c=256) and 0.074 (FP8, c=256): 113× in total, about 85× from batching and 1.33× from FP8.

---

<a id="f2"></a>
## F2. Precision: FP8 helps at every load on H100; INT4 on T4 helps one user only

**H100, Qwen3-8B, vLLM, FP8 vs BF16** (FP8 weights, activations and KV-cache; see methodology D-011):

| Concurrency | BF16 tok/s | FP8 tok/s | Gain | BF16 J/token | FP8 J/token |
|---:|---:|---:|---:|---:|---:|
| 1 | 145.8 | 222.6 | +53% | 3.117 | 1.866 |
| 16 | 2,034 | 3,044 | +50% | 0.248 | 0.150 |
| 64 | 6,483 | 9,146 | +41% | 0.099 | 0.059 |
| 256 | 12,398 | 16,432 | +33% | 0.054 | 0.0395 |

**T4, Qwen2.5-3B, AWQ-INT4 vs FP16:** about 3.5× faster per token at c=1 (12.6 ms vs 42–47 ms on the same card
in the same session) but only +2% at c=256 (809.9 vs 792.0 tok/s).

**Why they differ.** At batch 1 both halve or quarter the bytes read per token, so both help. At high load the
step is compute-bound. Hopper has FP8 tensor cores, so FP8 also speeds up the math. The T4 has no INT4 tensor
path for AWQ: the weights are dequantised inside the kernel, so the byte saving stops mattering.

**Accuracy.** The INT4 checkpoint loses about 4 points on GSM8K and fails the accuracy gate (F12). FP8 against BF16 is
not measured; run an eval before shipping it.

---

<a id="f3"></a>
## F3. Engines: vLLM and SGLang are within a few percent of each other

| Concurrency | vLLM BF16 | SGLang BF16 | TRT-LLM BF16 | vLLM FP8 | SGLang FP8 | TRT-LLM FP8 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 (tok/s) | 145.8 | 150.4 | 139.6 | 222.6 | 214.6 | 222.1 |
| 16 | 2,034 | 2,034 | 1,860 | 3,044 | 2,851 | 3,045 |
| 64 | 6,483 | 6,441 | 5,960 | 9,146 | 8,989 | 8,991 |
| 256 | 12,398 | 12,333 | **8,882** | 16,432 | 16,361 | **8,530** |

vLLM and SGLang agree within 4% everywhere except FP8 at c=16 (vLLM +6.8%), and within about 0.5% at c=256, which is
inside the repeat-to-repeat variation.

**Why.** For a dense model with plain decoding, all three engines run similar kernels (FlashAttention-class
attention, cuBLAS/CUTLASS GEMMs, CUDA graphs) close to the hardware limit. Precision and batch size change the
work per token by much more than the engine does. Choose an engine on features and operations, and check its
defaults (F4).

---

<a id="f4"></a>
## F4. TensorRT-LLM halves at 256 users with default CUDA graph sizes

**Observation.** TensorRT-LLM 1.2.1 matched vLLM up to c=64 (FP8: 8,991 vs 9,146 tok/s). At c=256 it fell to
8,530 tok/s, below its own c=64 and half of vLLM's 16,432. The GPU was busy only 43% of the time (BF16: 71%),
drew 375–385 W against 649 W for vLLM, and ran at its maximum SM clock of 1,980 MHz. It was idle, not throttled.

**Diagnosis.**
- *Queueing or KV-cache admission:* ruled out. TTFT p50 was 0.5–0.9 s.
- *Single-process detokenisation:* ruled out. Re-running with `--num_postprocess_workers 8` gave 8,561 tok/s.
- *CUDA graphs not covering the batch:* most likely. The server log shows `Creating CUDA graph instances for 34
  batch sizes`, covering 1–32, 64 and 128, with `enable_padding=False`. A decode batch near 256 has no graph,
  so each step launches its kernels one by one from the CPU and the GPU waits between them. vLLM captures
  graphs up to 512.

**Fix, prepared but not yet run:**
```yaml
cuda_graph_config:
  max_batch_size: 256
  enable_padding: true
```
Until it is measured, TensorRT-LLM's c=256 numbers are "defaults, untuned", not its capability.

**Note.** Energy per token hides this (0.044 vs 0.039 J/token), because an idle GPU draws less power. Cost per
token does not: USD 0.143 vs 0.074 per million tokens, because the GPU is paid for by the hour.

---

<a id="f5"></a>
## F5. Prefix caching doubles throughput when prompts share a long prefix

Workload: every prompt is the same 1,024-token block followed by a different ShareGPT question (about 1,220
prompt tokens in total). T4, Qwen2.5-3B FP16, vLLM. The two runs are identical except for prefix caching.

| Concurrency | tok/s off → on | TTFT p50 off → on | TTFT p99 off → on | J/token off → on |
|---:|---:|---:|---:|---:|
| 16 | 171.2 → 254.9 | 3.4 → 1.7 s | 10.0 → 4.4 s | 0.383 → 0.266 |
| 64 | 225.6 → 399.0 | 4.5 → 3.9 s | 44.2 → 14.1 s | 0.286 → 0.169 |
| 256 | 214.9 → 442.9 | 152.5 → 9.4 s | 244.1 → 53.3 s | 0.300 → 0.151 |

**Why.** With caching off, each request re-processes the shared 1,024 tokens and stores its own copy in the
KV-cache. At c=256 the cache was 94–98% full, only 125–150 requests could run, and the rest waited
(`Waiting: 106–128 reqs` in the log). With caching on, the shared block is computed and stored once: the cache
hit rate was 81–84%, all 256 requests ran, and almost no prefill was left in steady state.

**Trade-off.** Per-token latency at c=256 rose from 257 to 387 ms, because every step now decodes 256 requests
instead of about 130.

**Caveat.** The two runs were in different Kaggle sessions. Batch-1 numbers vary between sessions (F9), but at
c ≥ 16 the effects (2× throughput, 16× TTFT p50) are far larger than any session-to-session noise measured.

---

<a id="f6"></a>
## F6. KV-cache is the limit only with long prompts

**Sizing.** Qwen2.5-3B uses about 36 KB of KV-cache per token (2 × 36 layers × 2 KV heads × 128 dims × 2 bytes).
The T4's pool was 184,496–194,160 tokens depending on the session. Read it from the server log
(`GPU KV cache size`): it also changes with flags (206,560 with `--enforce-eager`, 296,288 with AWQ,
557,248 with TP=2).

- **Short chat prompts (about 220 tokens):** KV usage peaked at 44% at c=256, with 0 requests waiting.
  The limit was compute under the 70 W power cap.
- **Long shared prompts, caching off (about 1,220 tokens):** 194,160 ÷ (1,220 + 256) ≈ 131 requests fit, which
  matches the 125–150 running in the log. Half the users queued and TTFT p50 reached 152 s (F5).

**Rule.** Maximum concurrent requests ≈ KV pool tokens ÷ (prompt + output tokens).

**Tail TTFT at low load is prefill, not queueing.** At c=1, TTFT tracked prompt length with r = 0.967, at about
0.83 ms per prompt token on a T4 (a 3,486-token prompt took 3.7 s). A p99 TTFT target needs a maximum prompt
length to go with it.

---

<a id="f7"></a>
## F7. On two GPUs, tensor parallel wins until the GPU is compute-bound

Two T4s over PCIe, Qwen2.5-3B FP16. TP=2 splits each layer across both cards. DP=2 runs two independent copies
with requests alternated between them.

| Concurrency | TP=2 tok/s | DP=2 tok/s | TP per-token latency | DP per-token latency | TP J/token | DP J/token |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | **61.0** | 27.0 | 15.8 ms | 32.4 ms | 2.191 | 3.656 |
| 16 | **549.9** | 380.6 | 23.6 ms | 34.0 ms | 0.246 | 0.347 |
| 64 | **1,044.1** | 838.3 | 43.9 ms | 52.6 ms | 0.129 | 0.158 |
| 256 | 1,178.5 | **1,376.0** | 145.3 ms | 114.4 ms | 0.114 | **0.095** |

**Why.** At low load each step is memory-bound, and TP halves the weights each card reads. The all-reduce
carries one 2,048-wide vector per request twice per layer, which even PCIe handles cheaply. At c=256 the step is
compute-bound: TP pays for synchronising every layer, while DP's replicas never coordinate. DP scaled almost
perfectly, matching two single cards at half the load each within 3–8%.

**Recommendation.** TP for latency-sensitive serving; replicas for bulk throughput and lowest energy at full
load. The crossover lies between c=64 and c=256 (not measured in between).

---

<a id="f8"></a>
## F8. T4 to H100: 12–29× faster, only 3× less energy per token

Same model (Qwen2.5-3B FP16), workload and engine (vLLM 0.33.0) on both GPUs.

| Concurrency | T4 tok/s | H100 tok/s | Speed-up | T4 J/token | H100 J/token |
|---:|---:|---:|---:|---:|---:|
| 1 | 18.9 | 273.5 | 8–14× | 3.461 | 1.419 |
| 16 | 339.3 | 4,039.7 | 11.9× | 0.194 | 0.107 |
| 64 | 619.7 | 12,622.3 | 20.4× | 0.104 | 0.042 |
| 256 | 792.0 | 22,972.4 | 29× | 0.082 | 0.027 |

(The c=1 range reflects the T4's session-to-session variation at batch 1; see F9.)

**Why the energy gain is smaller.** The H100 draws about 10× the power (about 390–610 W against 65 W here), so
energy per token improves 2.4–3× while speed improves 12–29×. The gap in speed grows with load because the T4
flattens after c≈64 under its power cap, while the H100 is still scaling at 256.

**Both GPUs hit their power limit.** At c=256 the H100 BF16 runs report NVML's "SW power cap" reason in almost
every sample, at about 692 W, with the SM clock down to 1,635–1,680 MHz (maximum 1,980). FP8 serves 33% more
tokens per second at 665 W, keeps about 1,965 MHz and is at the limit in 62% of samples. Power profiles of every run are in F10.

---

<a id="f9"></a>
## F9. Measurement lessons

- **Record the hardware state, because you cannot fix it on cloud GPUs.** Two identical T4 smoke runs gave 13.1
  and 19.0 tok/s. Clocks cannot be locked on Kaggle (`nvidia-smi -lgc` is refused), so every 100 ms sample now
  records SM clock, temperature and NVML throttle reasons. Across 143,223 T4 samples the reason was "SW power
  cap" in 136,205 and none in the rest, with no thermal throttling: the T4 is power-limited, and the clock it
  can afford depends on how power-hungry the current kernels are.
- **The same model of GPU is not the same performance.** Two T4s in one machine, same request, same session:
  41.9–47.1 ms per token on GPU 0 against 27.3–27.8 ms on GPU 1, both at the 70 W cap. Each run now records the
  GPU UUID, and single-GPU comparisons are made within one session on one card.
- **Batch-1 latency with CUDA graphs is the least reproducible number.** The same config gave 51.9, 42–47 and
  28.7 ms per token in three sessions, while c ≥ 2 and eager mode stayed within a few percent. An apparent
  "two users get faster tokens than one" effect disappeared in a controlled same-session re-run.
- **Workload variance between repeats.** With 32 fresh prompts per repeat, one repeat averaged 48 prompt tokens
  and another 450, and throughput followed. Hence at least `4 × concurrency` requests per level and a 5% CV gate
  on every level (methodology D-004, D-006).
- **The client can become the bottleneck.** Above about 20,000 tok/s, one Python client reading 256 streams fell
  behind and measured inter-token latency as 0.0 ms. H100 results therefore use TPOT = (end − first token) ÷
  (tokens − 1), which does not depend on when chunks are read, and throughput is cross-checked against the
  server's own counters. A multi-process load generator is the real fix (not done).
- **The engine's resolved config is the benchmark, not the flags passed.** vLLM on T4 silently chose a Triton
  attention backend (FlashAttention 2 needs sm_80+), chunked prefill and CUDA graphs. TensorRT-LLM's default
  graph sizes caused F4. Each server log is kept with the results.
- **Check that every engine supports the same checkpoint.** Qwen's own FP8 release uses block-wise scaling,
  which TensorRT-LLM 1.2.1 does not list for Qwen-3. All engines therefore load NVIDIA's per-tensor
  `nvidia/Qwen3-8B-FP8`, with the KV-cache dtype set explicitly (methodology D-011).
- **A lock file is evidence only if it contains what it locks.** On the H100, `pip freeze` in `uv` venvs fell
  back to the system pip, so all three per-engine lock files described the same environment. They were dropped.
  The engine versions are in each run's `env.json`, written from inside the venv.
- **Read the price from the running machine.** The H100 was planned at USD 3.99/h, but the console showed 4.39.
  The `cost_usd` field in `results/runs.jsonl` uses 3.99 (multiply by 1.10). All cost figures in the docs use
  4.39. Ratios between setups are unaffected.
- **A power reading means different things on different GPUs.** NVML returns a 1-s average on Ampere and newer
  GPUs except GA100, and an instantaneous value on older ones. The highest single reading in a run was typically
  3% above the highest 1-s mean on the H100, but 23% (up to 45%) on the T4. At 16–64 requests the H100 also
  reported the power limiter in 16–43% of samples while its 1-s power was 440–657 W, most likely because the
  limiter acts on peaks too short to show in a 1-s average. Power profiles therefore use 1-s means on every GPU
  (methodology D-014).
- **Short runs need the energy counter.** The trapezoid over the readings and NVML's own energy counter agree
  within 1.8% on the 192 runs of 15 s or more, but differ by up to 5.4% on the 36 runs under 10 s, most likely
  because a 1-s average lags a change in load and the counter's window is slightly longer than the samples'.
  Every sample now also records the counter.

---

<a id="f10"></a>
## F10. Power profiles: a busy H100 is a flat load at its power limit

A power profile describes a run the way the power supply sees it: the level the GPUs settle at, how far power
swings, and how often the GPU's own power limiter is active. `make profiles` derives one for every run from the
NVML samples already recorded, using 1-second means (methodology D-014), and writes `results/profiles.jsonl`.
"At limit" is the share of samples in which NVML reports the SW power cap. The H100 SXM's specified limit is
700 W; the enforced limit was not recorded in these runs and is recorded from now on. Values are means over the
accepted repeats, except the highest reading, which is the highest in any repeat. The 1-s median is the level
during the run; the mean power in F1 also covers the start and the tail of each run, so it is a little lower.

| H100, Qwen3-8B | Requests | tok/s | 1-s median | 1-s p95 | Highest reading | At limit | SM clock |
|---|---:|---:|---:|---:|---:|---:|---:|
| vLLM BF16 | 1 | 146 | 455 W | 461 W | 486 W | 3% | 1,980 MHz |
| vLLM BF16 | 16 | 2,034 | 508 W | 526 W | 556 W | 23% | 1,980 MHz |
| vLLM BF16 | 64 | 6,483 | 649 W | 662 W | 692 W | 27% | 1,980 MHz |
| vLLM BF16 | 256 | 12,398 | 692 W | 696 W | 730 W | 98% | 1,670 MHz |
| SGLang BF16 | 256 | 12,333 | 692 W | 695 W | 718 W | 99% | 1,640 MHz |
| vLLM FP8 | 256 | 16,432 | 665 W | 686 W | 705 W | 62% | 1,965 MHz |
| TensorRT-LLM FP8, default CUDA graphs | 256 | 8,530 | 347 W | 568 W | 694 W | 18% | 1,980 MHz |

**Saturated means flat.** At 256 requests vLLM and SGLang both hold 692 W, with the 1-s p95 within 1% of the
median. The limiter is active in 98–99% of samples and pulls the SM clock from 1,980 to 1,640–1,670 MHz: the GPU
is limited by power, not by batch size. For capacity planning, a busy H100 serving this model is a steady load
just under its 700 W limit: 1-s means stay below 698 W, and single readings reach 730 W (board only; host and
cooling are not measured).

**Batch size is a poor power knob.** Going from 256 to 64 requests saves 6% of power (692 → 649 W) and loses 48%
of throughput; going to 16 saves 26% and loses 84%. Each percent of power saved this way costs 3–8% of output.
Lowering the power limit itself is the knob to measure next.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/f10-power-vs-throughput-dark.svg">
  <img src="img/f10-power-vs-throughput-light.svg" width="720" alt="Throughput against GPU power for vLLM FP8 and BF16 on one H100 at 1, 16, 64 and 256 concurrent requests. Throughput rises from 146–223 to 12,398–16,432 tok/s while power rises from 416–455 W to 665–692 W, just under the 700 W limit.">
</picture>

**A misconfigured engine is spiky, not frugal.** TensorRT-LLM with its default CUDA-graph sizes (F4) sits near
350 W while decoding and rises to about 500–630 W (1-s means) each time a new wave of requests is prefilled. The
waves come from the workload: every request generates exactly 256 tokens, so the 256 in flight finish at about
the same time and are replaced at once. The request log shows four waves about 7.5 s apart, matching the four
peaks. vLLM's run has the same four waves, about 3.9 s apart, but its decode already runs near the limit, so they
do not show. TensorRT-LLM takes 1.9× as long, yet its highest reading (694 W) is almost as high as vLLM's
(705 W). Power is provisioned for the peak, so here the same provisioned power buys half the output.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/f10-power-over-time-dark.svg">
  <img src="img/f10-power-over-time-light.svg" width="720" alt="GPU power in 1-second means over one run of 1,024 requests at 256 concurrency, Qwen3-8B FP8 on one H100. vLLM stays at 650–690 W for most of its 16-second run. TensorRT-LLM with default CUDA graphs runs for 31 seconds, mostly near 350 W, with four peaks of 500–630 W.">
</picture>

**The T4 is at its limit at every load.** Every single-T4 run held 64.5–69.5 W (1-s median) from 1 to 256
requests, with the limiter active in 99% or more of the samples where it was recorded, and median SM clocks of
510–1,425 MHz (maximum 1,590). On a T4, more batching costs no extra power (F1).

**Replicas finish unevenly.** With two independent replicas on two T4s (DP=2, F7) at 256 requests, one GPU ran
out of work and sat idle for the last 0.4, 5.5 and 14.6 s of the three 3-minute repeats while the other was
still serving. Throughput ranked the same way: 1,443, 1,370 and 1,315 tok/s. DP=2's repeats spread twice as
widely as TP=2's (CV 4.6% against 2.2%); with tensor parallel both GPUs always finished together.

**Not measured yet:** H100 idle power, the ramp from idle (each run started right after the previous one), host and
cooling power, and a power-limit sweep. Idle power and power under random arrivals on a T4 are in F11.

---

<a id="f11"></a>
## F11. Under random arrivals, a T4 serves half its peak rate within the latency target

F1 to F10 hold a fixed number of requests in flight. Here requests arrive at random at a set average rate, as from
independent users, and each must meet the SLO: first token within 2 s and TPOT of 100 ms or less (methodology D-015).
T4, Qwen2.5-3B FP16, vLLM, 3 repeats of 300 requests per rate. No request failed.

| Requests/s offered | tok/s | Met SLO | Repeats (%) | Met SLO per second | TTFT p50 | TPOT p50 | J/token |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.5 | 126 | 96.2% | 95.0 / 96.7 / 97.0 | 0.47 | 126 ms | 36 ms | 0.527 |
| 1 | 248 | 95.4% | 97.7 / 95.7 / 93.0 | 0.92 | 158 ms | 46 ms | 0.268 |
| 1.5 | 363 | 90.4% | 89.7 / 86.0 / 95.7 | **1.28** | 198 ms | 68 ms | 0.181 |
| 2 | 466 | 64.8% | 93.7 / 35.0 / 65.7 | 1.17 | 284 ms | 94 ms | 0.141 |
| 2.5 | 533 | 16.4% | 12.3 / 6.7 / 30.3 | 0.34 | 481 ms | 167 ms | 0.122 |
| 3 | 612 | 8.6% | 0.0 / 20.3 / 5.3 | 0.21 | 473 ms | 157 ms | 0.106 |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/f11-goodput-dark.svg">
  <img src="img/f11-goodput-light.svg" width="720" alt="Requests per second completed and requests per second that met the SLO, against the rate offered, on one T4. Completed requests rise from 0.49 to 2.39 per second. Requests that met the SLO rise to 1.28 per second at 1.5 offered, then fall to 0.21 at 3.">
</picture>

**Capacity.** At least 90% of requests met the SLO up to 1.5 requests/s, about half of the 3.1/s this setup completes
with 256 requests in flight (F1). The margin is thin: two of the three repeats at 1.5 were below 90%. At 1
request/s every repeat was at 93% or more. No tested rate reached 99%.

**Throughput and energy point the wrong way.** Past 1.5 requests/s, tokens per second keep rising and energy per token
keeps falling, while fewer users get a reply on time. At 3 requests/s the GPU looks its best, at 612 tok/s and 0.106
J/token, and serves 0.21 requests/s within the SLO, a sixth of what it manages at 1.5.

**Why it collapses instead of levelling off.** Every decode step serves all requests in flight, so TPOT grows with
their number. Pooled over all rates, 2% of requests exceeded 100 ms per token when 20 to 40 were in flight during
their decode, 22% at 40 to 60, and 85% at 60 to 80. From 2 requests/s the number in flight tends to grow for as long
as requests keep arriving (at 2.5, from about 40 in the first third of a run to about 125 in the last), and once it
passes about 60 nearly everyone is late.

**Why 99% is out of reach.** At 0.5 and 1 request/s every miss was a slow first token. All 35 prompts above 2,400
tokens missed, about 2% of requests, because reading them alone takes a T4 more than 2 s (F6). Of the other 40
misses, 38 overlapped another request's prefill of more than 1,000 tokens. Meeting 99% needs a limit on prompt length
or a looser TTFT target, not a lower rate.

**Closed-loop runs do not predict this rate.** With 16 requests in flight the same setup completed 1.33 requests/s and
92% met the SLO; with 32, 1.77 requests/s and 56%. Random arrivals at 1.5 gave 90%, and at 2, 65%. Closed loop was the
harsher test here, most likely because every request generates exactly 256 tokens, so requests that start together
finish together and their replacements queue for prefill as a group (the waves in F10).

**Power.** The GPU drew 65–67 W (1-s median) at every rate, so energy per token depends only on how many requests share
that power: 5× less at 3 requests/s than at 0.5. With the server up and no requests it drew 30–34 W, the first idle
reading in these results.

**Limits.** One T4 in one session. Attainment near the edge varies widely between repeats (35% to 94% at 2 requests/s)
while tok/s varies by 2%, so the CV gate does not catch it. At 2 requests/s and above the queue was mostly still
growing when a run ended, so a longer run would score lower. The run ids are the `q` levels of
`t4-qwen2.5-3b-fp16-vllm-poisson` in `results/runs.jsonl`.

---

<a id="f12"></a>
## F12. AWQ-INT4 fails the accuracy gate

GSM8K, 1,319 questions, 5 examples per prompt, greedy decoding, on the same T4 vLLM setups as the speed runs. An
experiment passes with at least 99% of its reference's accuracy (methodology D-017).

| Qwen2.5-3B on T4 | Right answers | Accuracy | Gate |
|---|---:|---:|---|
| FP16 (reference, both runs) | 1,109 of 1,319 | 84.1% | |
| AWQ-INT4 | 1,058 of 1,319 | 80.2% | **Fail**, needs 83.2% |

**The loss is more than chance.** Only FP16 got 117 of the questions right, and only AWQ 66 (exact McNemar p = 0.0002).
The 95% interval for the difference is −5.9 to −1.9 points, and the gate allows −0.8. Run-to-run noise does not
explain it: the two FP16 runs, on separately started servers, gave the same text for all 1,319 questions.

**What it means for F2.** At c=1, INT4 trades about 4 points on this task for 3.5× the speed. At c=256 it gains 2% in
throughput, which does not justify the loss.

**The scoring rule matters as much as the precision.** The same replies under three rules:

| Rule | FP16 | AWQ-INT4 | Gate |
|---|---:|---:|---|
| Stated answer: after `####`, else in `\boxed{}`, else the last number (used here) | 84.1% | 80.2% | Fail |
| lm-eval `flexible-extract`: the last number in the reply | 79.3% | 77.7% | Fail, but p = 0.17 |
| lm-eval `strict-match`: only a number after `####` | 11.8% | 16.8% | Pass |

- `strict-match` mostly measures format. AWQ follows the `####` of the examples more often (273 replies against 201),
  so it looks better there.
- `flexible-extract` marks right answers wrong when the reply names another number after the answer, or writes it as
  `64.00`. That cost FP16 63 questions and AWQ 33, which hid part of the gap.
- The rule used here was fixed on 16 FP16 questions before these results were seen, and the runs were then scored from
  their saved replies. Reading every reply marked wrong that has neither `####` nor `\boxed{}` found three right answers
  misread, one from FP16 and two from AWQ. Counting them would give 84.2% and 80.4%, still a fail. The rule was left
  as it was.

**Limits.** One task (grade-school maths), one 3B model and one published checkpoint (`Qwen/Qwen2.5-3B-Instruct-AWQ`).
Other tasks may lose more or less. FP8 on the H100 has not been tested. The records are in `results/accuracy.jsonl`.

---

<a id="f13"></a>
## F13. An offline job of long documents spends most of its time reading

The batch template (methodology D-016): 256 synthetic documents of 1,006 tokens sent at once, 128 tokens out for each,
as in summarising. T4, Qwen2.5-3B FP16, vLLM, 3 repeats, no failed request. The chat runs at 256 requests in flight
(F1) use the same model and server settings.

| | Batch job | Chat, c=256 |
|---|---:|---:|
| Tokens in / out per request | 1,006 / 128 | 221 / 256 |
| Requests/s | 1.37 | 3.09 |
| Output tok/s | 175 | 792 |
| Input + output tok/s | 1,553 | 1,475 |
| Power | 63.6 W | 64.6 W |
| J per output token | 0.363 | 0.082 |
| J per request | 46.5 | 20.9 |

**Output tokens per second misleads across workloads.** By that number the batch job is 4.5× slower and costs 4.4× the
energy. Counting input tokens too, the GPU handles about as many tokens per second at the same power; most of them
are read, not written. Compare offline jobs by documents: 256 take 187 s, about 4,900 an hour and 77,000 per kWh of
GPU energy.

**Where the time goes.** 136 of the job's 296 steps lasted over 0.6 s (median 1.18 s), and they took 158 of the
187 s. Those are the steps that also read new prompts, about two documents each, because vLLM reads at most 2,048 tokens
per step by default on a T4. The other steps only write, at a median of 0.15 s. So a faster prefill would shorten this
job, and faster decoding would do little.

**The KV-cache fills here too.** At 1,134 tokens per request the 194,160-token pool holds about 171 full requests (F6).
The log shows up to 182 running, at 99.6% usage, and about 75 waiting until the first ones finish. The last document
got its first token after 169 s, which matters only if someone is waiting for it.

**Repeatability.** The three repeats differ by 0.1% in tok/s: every request has the same length and all arrive at once,
so the server does the same work each time.

**Limits.** One job size and one document length, on one T4. The documents are synthetic, and prefix caching was off.
The run ids are the `t4-qwen2.5-3b-fp16-vllm-batch` lines of `results/runs.jsonl`. Those lines give 1,024 input tokens
and 1.8% too many input tokens per second: the documents were 1,006 tokens long (methodology D-016).

---

<a id="f14"></a>
## F14. Embeddings gain little from concurrency

An embedding model reads a text and returns one vector; nothing is generated. `Qwen/Qwen3-Embedding-0.6B` in FP16 on a
T4, vLLM, one chunk of 504 tokens per request (methodology D-016), 3 repeats per level. All 5,376 requests returned a
finite vector.

| Requests in flight | Chunks/s | Input tok/s | Latency p50 | Latency p99 | Power | J per chunk |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 12.4 | 6,271 | 0.08 s | 0.08 s | 65.9 W | 5.29 |
| 16 | 14.0 | 7,040 | 1.16 s | 1.24 s | 66.9 W | 4.79 |
| 64 | 13.8 | 6,953 | 4.62 s | 4.78 s | 66.8 W | 4.83 |
| 256 | 14.0 | 7,051 | 18.1 s | 18.5 s | 67.0 W | 4.79 |

**Concurrency buys 12%.** For chat on the same card, 256 requests in flight gave about 42× the throughput of one (F1).
Here one request already keeps the GPU 89% busy at its power limit. Generating a token reads every weight for one
token of work, so sharing that read among many requests pays; reading a chunk already shares it among 504 tokens.

**The server reads four chunks at a time.** From 16 in flight, replies come back in groups of four, 0.29 s apart. By
default vLLM 0.33.0 schedules at most 2,048 tokens per step on a GPU of this size, and a fifth chunk does not fit. One
chunk alone takes 0.08 s, so a group of four saves about 10% per chunk. A larger `--max-num-batched-tokens` was not
tested; with the GPU already at its power limit, a large gain is unlikely.

**More requests in flight only wait longer.** Past the first group they sit in the server's queue, so latency grows in
step with their number while throughput stays flat. For indexing, 16 in flight is enough. For search queries, where
someone is waiting, keep the number in flight low.

**In practice.** One T4 embeds about 50,000 chunks of this size an hour. A million chunks take about 20 hours and
1.3 kWh of GPU energy.

**Limits.** One model, one chunk length and one T4. No level between 1 and 16 was tested. Retrieval quality was not
checked, including any effect of running this BF16 checkpoint in FP16. The run ids are the
`t4-qwen3-embedding-0.6b-fp16-vllm` lines of `results/runs.jsonl`.
