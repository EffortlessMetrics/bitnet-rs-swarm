# M3 MacBook Air BitNet Resident Scorecard

Run all five BitNet cases on an M3 MacBook Air and compare each answer
and generated token ID with the committed CPU/NEON reference. The command
loads the cached Microsoft 2B model and strict tokenizer once. Each prompt
gets a fresh KV cache.

## Run and score in one command

From the repository root on the M3 Air, build the release CLI once if
you do not already have it.

```bash
cargo build --release --locked -p bitnet-cli --no-default-features --features cpu,full-cli
```

```bash
target/release/bitnet mac m3-resident-run
```

The command prints the checked scorecard and the path to a new directory
under `target/m3-resident/`. It writes `answer.json`, individual case files
in `answer-runs/`, `scorecard.json` and `scorecard.md`. Use `--json` for
the scorecard alone on standard output. Progress goes to standard error.
An error returns a nonzero exit code. Treat any partial run as diagnostic.

The command reads local files only. It checks the M3 Air host, the
[corpus](../../ci/quality/bitnet-answer-corpus.yaml) and the cold reference
before inference. The cache paths appear in the manual command below.
Override either path with `--model PATH` or `--tokenizer PATH` if needed.
Use the original GGUF filename and matching SHA-256 values.
The two committed text references accept Git checkouts with LF or CRLF
line endings. Model, tokenizer and local answer digests use the exact file bytes.

**What a pass means** The five answers meet their individual rules and
match the frozen reference exactly. For example, `yes_no_water` accepts
either a yes or a no prefix. Its recorded answer is `No. N/A`. A pass on
this corpus shows reproducibility and cannot establish factual accuracy.

### Compare prompt prefill

Use a new directory for each run. The command refuses to reuse an
existing directory, so a failed run cannot inherit an earlier scorecard.

```bash
target/release/bitnet mac m3-resident-run --prefill sequential --output-dir target/m3-resident-sequential
target/release/bitnet mac m3-resident-run --output-dir target/m3-resident-batched
```

The default batches up to 32 prompt tokens per forward call. Both modes
reserve the last prompt token to begin greedy decoding. Compare
`prefill.forward_calls`, `timing.resident.prefill_ms.total`,
`timing.resident.time_to_first_token_ms.mean` and
`timing.resident_full_corpus_wall_ms` across the two scorecards. The
percentage shown in each report uses the historical **cold** comparator.
It does not measure the difference between the two prefill modes.

## Review an existing run offline

From the repository root, substitute the run directory printed above.
The renderer reads receipts only and works without the model or tokenizer.
Resident answers and scorecards with schema `1.1.0` require the prefill
mode and forward counts. Earlier `1.0.0` receipts remain readable and
display the mode as unrecorded. The checker rejects a new receipt with
missing evidence even if every prefill field was removed.

```bash
target/release/bitnet mac m3-resident-scorecard --resident-receipt target/m3-resident-batched/answer.json
target/release/bitnet mac receipts-check target/m3-bitnet-resident-scorecard.json --json
```

## Manual sequential path

For the original `M3MBA-038` flow, only the first command runs inference.
Stop on any error so an earlier receipt cannot be mistaken for a new result.

```bash
cargo run --release --locked -p bitnet-cli --no-default-features --features cpu,full-cli -- \
  answer-corpus --device apple-m3-air-cpu-neon \
  --model ~/Library/Caches/bitnet-rs/models/microsoft-bitnet-2b-i2s/ggml-model-i2_s.gguf \
  --tokenizer ~/Library/Caches/bitnet-rs/tokenizers/microsoft-bitnet-2b/04c3b9ad9361b824064a1f25ea60a8be9599b127/tokenizer.json \
  --resident-session \
  --fail-on-quality --json-out target/m3-bitnet-resident-answer.json

target/release/bitnet mac receipts-check \
  target/m3-bitnet-resident-answer.json --json

target/release/bitnet mac m3-resident-scorecard \
  --resident-receipt target/m3-bitnet-resident-answer.json

target/release/bitnet mac receipts-check \
  target/m3-bitnet-resident-scorecard.json --json

cat target/m3-bitnet-resident-scorecard.md
```

If the release binary and resident receipt are already available, start
with the first `receipts-check`.
The renderer verifies the committed [cold receipt](../../ci/hardware/apple-silicon-macbook/2026-05-12/m3-air/microsoft-2b-bitnet-local-answer.json)
by SHA-256. It checks the model, tokenizer, prompts, answers, generated token
IDs, load counts, KV cache isolation and timings before writing the scorecard.
Both the JSON and Markdown identify each source receipt by path and SHA-256.
Use the Markdown to inspect individual answers and timings. The JSON also
contains the exact generated token IDs and both sets of per-case timings.

The standalone scorecard check verifies the recorded comparison, answer
text and ordered token IDs without opening paths supplied by the scorecard.
To check a new measurement, regenerate the scorecard from that run's receipt.

## Original measured comparison

The [M3MBA-035 run](apple-silicon-macbook-m3-air-bitnet-resident-answer-corpus.md)
passed all five answer gates and matched the cold baseline on every answer
and all 14 generated token IDs. It used one model load, one tokenizer load,
a fresh KV cache for each case and `fallback=false`. The table records that
run. A new local run will report its own timings.

| Metric | Committed cold baseline | Resident run |
| --- | ---: | ---: |
| Full process/corpus wall | 82.901 s | 61.436 s |
| Model load total | 28.737 s | 8.950 s |
| Tokenizer load total | 1.087 s | 0.201 s |
| Prefill total | 43.014 s | 42.766 s |
| Prefill mean | 8.603 s | 8.553 s |
| Mean time to first token | 9.400 s | 9.258 s |
| Mean steady decode | 1.471 tok/s | 1.475 tok/s |

The cold process wall time comes from the M3MBA-035 report. The original
resident run used 21.465 s less wall time (25.9% reduction, 1.349× speedup).
The scorecard computes the reduction relative to 82.901 s and divides that
baseline by the measured resident time to get the speedup. It reports peak
memory as unavailable because the answer-corpus receipt omits it.

## Measured prefill comparison

[PR #1959](https://github.com/EffortlessMetrics/bitnet-rs-swarm/pull/1959)
tested the default batched mode against the sequential control with the commands
above. The historical cold run is a separate comparison.

We ran the same CPU/NEON release binary four times on the M3 MacBook Air
(`Mac15,13`, 16 GiB, macOS 27.0.1). We reversed the order for the second pair.
Each process loaded the model and strict tokenizer once, created a fresh KV
cache per prompt and recorded `fallback=false`. All five answers, prompt IDs and
14 generated token IDs matched the cold reference in every run.

For the same 69 prefix tokens, batching reduced prefill forward calls from **69
to 5** and packed-weight extractions across the full corpus from **17,430 to
3,990**. Both modes processed 17,430 projection rows.

Each column shows the median of two runs per mode. Change is relative to
sequential prefill. A negative percentage means less time. Process CPU time adds
user and kernel time. Process wall time includes startup, inference and report
generation.

| Metric | Sequential | Batched | Change |
| --- | ---: | ---: | ---: |
| Prefill total (s) | 251.517 | 247.895 | -1.4% |
| Mean time to first token (s) | 54.896 | 54.853 | -0.1% |
| Resident corpus wall (s) | 347.033 | 370.682 | +6.8% |
| Process CPU time (s) | 142.696 | 133.680 | -6.3% |
| End-to-end process wall (s) | 347.939 | 371.657 | +6.8% |
| Model load (s) | 33.178 | 47.437 | +43.0% |

| Run | Mode | Prefill (s) | Mean first token (s) | Corpus wall (s) | Process CPU (s) |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | sequential | 235.186 | 51.372 | 324.122 | 135.911 |
| 2 | batched | 202.294 | 44.677 | 305.271 | 123.439 |
| 3 | batched | 293.496 | 65.029 | 436.093 | 143.922 |
| 4 | sequential | 267.848 | 58.419 | 369.943 | 149.482 |

| Case | Sequential prefill (s) | Batched prefill (s) | Sequential first token (s) | Batched first token (s) |
| --- | ---: | ---: | ---: | ---: |
| `math_2_plus_2` | 68.018 | 66.814 | 73.052 | 72.006 |
| `capital_france` | 70.143 | 63.216 | 74.799 | 68.769 |
| `repeat_colors` | 40.580 | 37.904 | 44.991 | 43.574 |
| `say_ok` | 29.084 | 32.227 | 33.891 | 37.355 |
| `yes_no_water` | 43.691 | 47.734 | 47.745 | 52.564 |

Batching used less process CPU time in both pairs. It finished sooner in the
first pair and later in the second. Model loading alone varied from 28.0 to 58.2
seconds before prefill started.

Other work kept the machine busy. The one-minute system load at the run
boundaries ranged from 120.3 to 330.8. The Mac was on AC power. The system
reported no thermal warnings at those checks. Both batched runs saved the same
number of forward calls. The timing variation under load prevents a general
speedup claim.

Tested commit
[`46298a4e3`](https://github.com/EffortlessMetrics/bitnet-rs-swarm/commit/46298a4e3087aa6a0110ca7965c4d9ec5f4f686d).

Release binary SHA-256
`93479ae554fcec5fc064d698ec77e1daa9e700322791aad4a9c50148a7200f40`.

## Friction and next target

Use a release build and cached artifacts for a fresh run. The resident
producer records its Cargo profile family for the session and each case.
The scorecard rejects debug builds and inconsistent profile records. For
older receipts that omit all profile fields, the scorecard marks the profile
as unrecorded. The suggested run command uses the standard cache paths.
Setup and build durations remain unmeasured.

The original resident run identified **prompt prefill latency** as the next
target. Prefill took 42.766 s, or 81.8% of measured case-generation time,
while steady decode barely changed.
Repeat the paired comparison on an idle host using aggregate and per-case
`timing.prefill_ms` and `timing.first_token_ms`. Keep the device, model, tokenizer, ordered
prompts, greedy answers, token IDs, load counts and KV isolation fixed.

These measurements apply only to the exact M3 Air CPU/NEON profile.
M4, broader Apple Silicon, Metal, MPSGraph, Neural Engine, QK256 acceleration,
chat, serve and server performance remain outside this comparison.
