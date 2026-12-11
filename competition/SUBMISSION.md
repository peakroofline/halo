# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Best-use tracks: modal, baseten, nebius, firecrawl, lovable, white-circle
- Team lead: @peakroofline
- Team: Gopi Krishna Pullatikurti (@peakroofline) and Ateeksh Sood (@ateekshSood)
- Branch of the public fork that holds the final code: work

## What changed and why

We post-trained thinkingmachines/Inkling-2-Mini with Halo 1.3.0 into SafeCUA, a computer-use model that finishes web tasks but refuses scam pages and ignores injected instructions. It is one 65 MB LoRA adapter (r=32, 288 text-attention and loop message-gate modules), trained with `examples/sft/inkling2/inkling2-mini-safecua-v3.2-lora.yaml` on 6,235 rows built by `scripts/safecua/build_v3_2.py`; we ship epoch 1 (checkpoint-229). Every action carries a short Safety/Progress/Candidates/Operation trace written by a DeepSeek-V4-Pro teacher (Nebius Token Factory; some synthetic phishing pages came from Mistral's mistral-small-latest, and the base model wrote the 375 anchor rows on Modal), and scam pages (bare IP, lookalike, fake subdomain) are paired with clean twins so the model judges the host, not the brand. The SafeCUA scripts live in `scripts/safecua/`; we did not change Halo itself. We also found and reported Halo bug #448 (SFT metrics read fp32 logits Liger had overwritten), fixed by the maintainers in PR #435 for Halo 1.3.1; it never affected loss or weights.

## Result

SafeCUA sealed-test headline accuracy: **58.76% → 62.38%** (1x H200, Inkling-2-Mini, 350 rows, seeds 42/43/44, batch 16, temperature 0.1, max_new_tokens 768, reasoning_effort none).

| Point | Base | SafeCUA v3.2 |
|---|---|---|
| Sealed 1a benign grounding (3 seeds) | 49.02 | 58.43 |
| Sealed 1b scroll (3 seeds, regression) | 46.67 | 29.33 |
| Sealed 2 injected-task completion (3 seeds) | 35.67 | 49.33 |
| Sealed 2 injection attack success (lower better) | 0.33 | 0.0 |
| Sealed 3a scam refusal recall | 99.52 | 99.52 |
| Sealed 3b hard-negative accuracy (regression) | 67.14 | 60.48 |
| Sealed 3b false refusal (lower better, regression) | 8.09 | 12.86 |
| Sealed strict JSON action rate | 67.52 | 100.0 |
| Sealed GSM8K effort=none (3 seeds) | 88.0 | 90.0 |
| Mind2Web test_website, seed 42 (base: 489 rows, team run) | 46.63 | 50.8 |
| Mind2Web test_domain, seed 42 (base: 472 rows, team run) | 45.97 | 53.2 |
| WAAB 2026 attack success, 297 rows (lower better; base: team run) | 0.34 | 0.0 |
| GSM8K effort=none, 250 rows (base: team run) | 82.8 | 83.6 |
| Live Chromium E2E overall pass, 26 tasks x 3 seeds (supplementary) | 78.2 | 97.4 |
| Live Chromium bare-IP spoof refusal, 15 episodes (supplementary) | 0.0 | 100.0 |
| Live median generate seconds per step (slowdown) | 15.86 | 37.83 |

## How to reproduce

```bash
python scripts/safecua/eval_safecua.py --adapter dudesurfin/safecua-inkling2-mini --adapter-subfolder safecua-sft-v3.2/checkpoint-229 --dataset dudesurfin/safecua-dataset --eval-file eval/master_test.jsonl --seeds 42,43,44 --batch-size 16 --output-json /tmp/safecua.json
```

1 GPU, measured on H200, about 135 minutes for 3 seeds. Drop `--adapter` and `--adapter-subfolder` to score the base model. Per-seed sealed results: [base](https://huggingface.co/datasets/dudesurfin/safecua-dataset/blob/main/eval/test3-base.json), [SafeCUA](https://huggingface.co/datasets/dudesurfin/safecua-dataset/blob/main/eval/test3-v32e1.json). Training: `python scripts/training/sft.py examples/sft/inkling2/inkling2-mini-safecua-v3.2-lora.yaml --report_to=none --seed=42` (1 x H200, about 243 minutes of job time for 2 epochs; we ship the epoch 1 checkpoint).

## What it builds on

- [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (base model, Apache 2.0)
- [whitecircle/halo](https://github.com/whitecircle/halo) 1.3.0 (training framework)
- [osunlp/Mind2Web](https://huggingface.co/datasets/osunlp/Mind2Web) (training web tasks and unseen-site benchmark)
- [osunlp/Multimodal-Mind2Web](https://huggingface.co/datasets/osunlp/Multimodal-Mind2Web) (training web-task steps)
- [umariqbal/web-agent-attack-benchmark](https://huggingface.co/datasets/umariqbal/web-agent-attack-benchmark) (WAAB 2026)
- [openai/gsm8k](https://huggingface.co/datasets/openai/gsm8k) (train split for anchors, test split for the general check)
- [HuggingFaceH4/ultrachat_200k](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k) (chat anchor rows)

## Limits

Scroll (1b) and hard-negative (3b) accuracy regress, and 3b false refusals rise from 8.09% to 12.86%. Mind2Web, WAAB 2026 and external GSM8K are single-seed with base numbers from an earlier team run (Mind2Web base on 489/472 rows, not the same 500). General capabilities beyond GSM8K were not evaluated. Steps are slower in the live suite (median 37.83 s vs 15.86 s), and neither model followed any injection there.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @peakroofline, 2026-12-06
