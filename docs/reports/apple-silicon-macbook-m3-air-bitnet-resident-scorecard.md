# M3 MacBook Air BitNet Resident Scorecard

Use `bitnet mac m3-resident-scorecard` to check a local M3 Air CPU/NEON
run against the committed five-case corpus (`M3MBA-038`).

## Operator path

From the repository root on the M3 Air, use the accepted local GGUF and
external tokenizer. Adjust the two paths if your cache lives elsewhere.
Only the first command runs inference. The remaining commands read local
receipts and need no model download. Stop on any error so an earlier
receipt cannot be mistaken for a new result.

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

## Friction and next target

Use a release build and cached artifacts for a fresh run. The resident
producer records its Cargo profile family for the session and each case.
The scorecard rejects debug builds and inconsistent profile records. For
older receipts that omit all profile fields, the scorecard marks the profile
as unrecorded. The suggested run command uses the standard cache paths.
Setup and build durations remain unmeasured.

The next target is **prompt prefill latency**. Resident prefill took 42.766 s,
or 81.8% of measured case-generation time, while steady decode barely changed.
Compare aggregate and per-case `timing.prefill_ms` and `timing.first_token_ms`
against the resident receipt. Keep the device, model, tokenizer, ordered
prompts, greedy answers, token IDs, load counts and KV isolation fixed.

These measurements apply only to the exact M3 Air CPU/NEON profile.
M4, broader Apple Silicon, Metal, MPSGraph, Neural Engine, QK256 acceleration,
chat, serve and server performance remain outside this comparison.
