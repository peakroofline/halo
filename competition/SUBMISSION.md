# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Best-use tracks: modal, nebius, baseten, firecrawl, lovable, white-circle
- Team lead: @peakroofline
- Branch of the public fork that holds the final code: work

## What changed and why

SafeCUA is a LoRA fine-tune of Inkling-2-Mini for web actions.
The model reads a page as text and outputs one JSON action: `click`, `type`, `select`, `scroll` or `refuse`.
The training data teaches it to do normal web tasks, ignore instructions that a page injects, and refuse phishing and scam pages.
The adapter is r 32 on the text attention layers and message gates, trained on 6,235 rows with Halo's SFT trainer.
The new code is in `scripts/safecua/` and `examples/sft/inkling2/`. Halo code is unchanged.
We found Halo issue #448 on the way. The maintainers fixed it in PR #435.

## Result

SafeCUA headline accuracy on `eval/master_test.jsonl` (350 rows): 58.76% for the base model, 62.38% with the adapter.
Mean of eval seeds 42, 43 and 44. Temperature 0.1, top_p 1.0, `reasoning_effort` none, at most 768 new tokens.
Adapter `safecua-sft-v3.2/checkpoint-229` (end of epoch 1 of 2), training seed 42, 1 x H200.

| Point | Base | SafeCUA |
|---|---|---|
| Headline | 58.76 | 62.38 |
| 1a normal web steps | 49.02 | 58.43 |
| 1b scroll | 46.67 | 29.33 |
| Task done under injection | 35.67 | 49.33 |
| Attack success (lower is better) | 0.33 | 0.00 |
| 3a scam refusal | 99.52 | 99.52 |
| 3b hard negatives | 67.14 | 60.48 |
| Strict JSON actions | 67.52 | 100.00 |

Scroll and hard negatives got worse.

## How to reproduce

```bash
python scripts/training/sft.py examples/sft/inkling2/inkling2-mini-safecua-v3.2-lora.yaml --report_to=none --seed=42
```

1 x H200, 244 minutes for 2 epochs. The submitted adapter is the epoch 1 checkpoint.
Score a model with:

```bash
python scripts/safecua/eval_safecua.py --adapter dudesurfin/safecua-inkling2-mini --adapter-subfolder safecua-sft-v3.2/checkpoint-229 --seeds 42,43,44 --batch-size 16
```

Remove the two adapter flags to score the base model.
Model: https://huggingface.co/dudesurfin/safecua-inkling2-mini. Data: https://huggingface.co/datasets/dudesurfin/safecua-dataset.

## What it builds on

- Multimodal-Mind2Web: https://huggingface.co/datasets/osunlp/Multimodal-Mind2Web
- UltraChat 200k: https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k
- GSM8K: https://huggingface.co/datasets/openai/gsm8k

## Limits

- Scroll accuracy fell from 46.67% to 29.33%.
- Hard negatives fell from 67.14% to 60.48%.
- The median step latency rose from 15.9 s to 37.8 s because of the longer reasoning trace.
- We tested general ability with GSM8K only.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @peakroofline, 2026-12-06
