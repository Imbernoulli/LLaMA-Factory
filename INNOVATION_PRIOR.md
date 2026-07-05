# Innovation-Prior patch to LLaMA-Factory

This branch (`feat/per-turn-loss-mask`) adds **two optional per-example metadata fields** to the
sharegpt data format so that several different kinds of SFT data can be mixed and trained in **one
run** with a single `qwen3` (thinking) config. Both are fully backward compatible — data without
these fields trains exactly as upstream.

## What changed

Files: `src/llamafactory/data/converter.py`, `src/llamafactory/data/processor/supervised.py`
Tests: `tests/data/processor/test_loss_mask.py`, `tests/data/processor/test_enable_thinking.py`

### 1. Per-turn `loss` flag  (a `"loss": false` on any sharegpt turn)

```json
{"from": "function_call", "value": "...folded turn, think block removed entirely...", "loss": false}
```

The turn stays in the context but is **excluded from the loss**. This is finer-grained than
`mask_history` (which can only train *all* turns or *only the last* turn).

> **Convention:** remove the `<think>...</think>` block *entirely* from folded (`loss:false`)
> turns. The processor renders such turns **without** any think block (see fix 2 below), matching
> what the official Qwen3/Qwen3.5 chat templates show the model at inference time.

**Why.** We fold multi-turn data so the model learns to derive the *current* round against a
reasoning-stripped history: the prior rounds are kept as context with their `<think>` emptied, and
the current round (which in agentic data has **several** tool-call turns) is trained in full. That
requires "train all of the current round's turns, but not the folded history" — which neither
`mask_history` setting can express. The per-turn flag does exactly that.

- Converter emits `_loss_mask` (one bool per assistant turn).
- `SupervisedDatasetProcessor` masks the target of any turn flagged `loss:false`; it takes
  precedence over `mask_history` and, like it, builds the sequence back-to-front so the trained
  (usually later) turns survive cutoff truncation.

### 2. Per-example `enable_thinking` flag  (a top-level `"enable_thinking": false`)

```json
{"enable_thinking": false, "conversations": [ ... plain answers, no real <think> ... ]}
```

Overrides the reasoning template's thinking mode **for that example only**.

**Why.** Some distillation data is **non-reasoning** (e.g. Qwen run in non-thinking mode): its
assistant turns carry an *empty* `<think></think>`. Under a thinking template that empty think
would be emitted into the **response** and trained — teaching the model to open a think block and
immediately close it (no reasoning). With `enable_thinking:false` the empty think is emitted into
the **prompt** instead (never the loss), so reasoning and non-reasoning examples train safely in the
**same** run. (Verified: such examples train **zero** `<think>` tokens.)

- Converter emits `_enable_thinking` (-1 default / 0 off / 1 on).
- `SupervisedDatasetProcessor` temporarily overrides `template.enable_thinking` around
  `encode_multiturn` (restored afterwards, never leaks to the next example).

## Register the datasets (fill in your paths)

`data/dataset_info.json` already has two stub entries — **set their `file_name`** to where your
`.jsonl` files live (absolute path, or copy the files into `data/` and use the bare name):

```jsonc
"innovation_sft":     { "file_name": "<FILL: path to innovation_sft.jsonl>", ... },
"innovation_maintain": { "file_name": "<FILL: path to maintain_sft.jsonl>",    ... }
```

## Train everything in ONE mixed run

```yaml
dataset: innovation_sft,innovation_maintain   # both, mixed in a single training
template: qwen3                              # or qwen3_5
mask_history: false                          # per-turn `loss` flags do the folding
# enable_thinking stays default (true); the non-reasoning rows carry
# "enable_thinking": false per example and override it themselves.
```

The per-turn `loss` (folding) and per-example `enable_thinking` (reasoning vs not) are baked into
the data, so a single global config trains all of it correctly together.

## Fixes (2026-07)

Two bugs found by auditing the branch against the real training files:

1. **`loss: null` must mean "train"** (`converter.py`). A jsonl that mixes flagged and unflagged
   examples gets ONE unified pyarrow message struct, so the absent `loss` key materializes as
   `None` on every unflagged message (or, depending on the datasets version and which kind of
   example lands in the first arrow block, the load crashes outright with a schema-cast error).
   `bool(None)` is `False`, which silently masked EVERY turn of every unflagged example — those
   examples trained with zero loss and no warning. Absent and `None` are now both treated as
   `True`. **Belt-and-braces on the data side:** write an explicit `"loss": true` on every
   assistant turn of a file that uses the flag anywhere, so the schema is uniform and the load
   can never depend on row order or datasets version.

2. **Folded turns no longer get an empty think injected** (`template.py`, `supervised.py`).
   `ReasoningTemplate` injects `<think>\n\n</think>\n\n` into any assistant turn that carries no
   think words — so deleting the empty think from folded history in the DATA was a token-level
   no-op: the template put it right back at encode time, conditioning the model on empty-think
   history blocks that never occur at inference (official Qwen3/Qwen3.5 templates strip history
   thoughts entirely). The loss mask is now forwarded to `encode_multiturn`, and `loss:false`
   turns render **without** any think block. Trained targets are unchanged.

Regression tests: `test_loss_none_treated_as_train`, `test_folded_turn_renders_without_empty_think`.

## Run the tests

```bash
pytest tests/data/processor/test_loss_mask.py tests/data/processor/test_enable_thinking.py
```
