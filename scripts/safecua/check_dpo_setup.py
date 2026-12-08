#!/usr/bin/env python
"""Checks before the stage-2 DPO run, inside the Halo image on one GPU. Prints one ``SETUP {json}`` line and exits 1
when a check fails.

- Tokenization: Halo's own preference render and tokenizer turn the first pairs of the DPO split into a prompt that
  ends on its last user turn at effort none and two replies that each start the model turn, carry their reasoning as
  the thinking block, keep their JSON answer and end on exactly one terminator.
- Merge (skipped by --skip-merge-checks): the merged v2 checkpoint scores those pairs' replies as Inkling-2-Mini with
  the v2 adapter does, within the numerical noise floor of either model (the same replies rescored with a suffix
  appended, which a causal model must score identically). Greedy action agreement and accuracy on train prompts are
  reported, not gated: on 32 prompts their sampling error exceeds any useful slack.

    python scripts/safecua/check_dpo_setup.py --merged /mnt/halo/merged/safecua-v2 \
        --adapter dudesurfin/safecua-inkling2-mini --adapter-subfolder safecua-sft-v2-r16-e2/checkpoint-204
"""

import argparse
import gc
import json
import random
import sys
from pathlib import Path

import torch
from datasets import load_dataset
from eval_safecua import generate, load_for_generation, render_prompt
from eval_scoring import score_row
from transformers import AutoConfig, AutoTokenizer

from halo.data.pipeline.preferences import normalize_preference_row, render_preference_row, tokenize_preference_row
from halo.data.turn_markers import resolve_eos_token_ids


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--merged", required=True)
    parser.add_argument("--base", default="thinkingmachines/Inkling-2-Mini")
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--adapter-subfolder", default=None)
    parser.add_argument("--dataset", default="dudesurfin/safecua-dataset:dpo_v2")
    parser.add_argument("--pairs", type=int, default=4)
    parser.add_argument("--skip-merge-checks", action="store_true", help="Run the tokenization check only.")
    parser.add_argument(
        "--max-mean-token-gap",
        type=float,
        default=0.02,
        help="Mean |log-prob difference| per reply token between the merged and adapter models that always passes.",
    )
    parser.add_argument(
        "--floor-ratio",
        type=float,
        default=1.5,
        help="Above --max-mean-token-gap, the gap passes when it is at most this multiple of the noise floor.",
    )
    parser.add_argument("--suffix-tokens", type=int, default=64, help="Tokens appended for the noise floor.")
    parser.add_argument("--prompts", default="data/safecua_dpo/harvest_prompts.jsonl")
    parser.add_argument("--agreement-rows", type=int, default=32, help="Train prompts, half scroll, half hard neg.")
    return parser.parse_args()


def check_tokenization(rows: list[dict], tokenizer, eos_ids: frozenset[int]) -> tuple[list[dict], list[str]]:
    """(per-pair token ids and findings, failures)."""
    model_turn = tokenizer.convert_tokens_to_ids("<|message_model|>")
    end_message = tokenizer.convert_tokens_to_ids("<|end_message|>")
    tokenized, failures = [], []
    for index, row in enumerate(rows):
        source = normalize_preference_row(dict(row))
        rendered = render_preference_row(dict(row), tokenizer, reasoning_effort_field="reasoning_effort")
        ids = tokenize_preference_row(
            rendered,
            tokenizer,
            max_prompt_length=None,
            max_completion_length=None,
            truncation_mode="keep_start",
            eos_token_ids=eos_ids,
        )
        finding = {
            "prompt_tokens": len(ids["prompt_input_ids"]),
            "effort_none_rendered": "Thinking effort level: 0" in rendered["prompt"],
        }
        if not finding["effort_none_rendered"]:
            failures.append(f"pair {index}: the prompt does not render effort level 0")
        if ids["prompt_input_ids"][-1] != end_message:
            failures.append(f"pair {index}: the prompt does not end on <|end_message|>")
        for side in ("chosen", "rejected"):
            side_ids = ids[f"{side}_input_ids"]
            message = source[side][-1]
            text = tokenizer.decode(side_ids)
            reasoning = message.get("reasoning_content") or ""
            checks = {
                "starts_model_turn": side_ids[0] == model_turn,
                "thinking_block": (not reasoning) or text.startswith("<|message_model|><|content_thinking|>"),
                "reasoning_kept": reasoning in text,
                "answer_kept": message["content"] in text,
                "one_terminator": sum(t in eos_ids for t in side_ids) == 1 and side_ids[-1] in eos_ids,
            }
            finding[side] = {"tokens": len(side_ids), **checks}
            failures += [f"pair {index} {side}: {name} failed" for name, ok in checks.items() if not ok]
        tokenized.append(ids)
        print(json.dumps({"event": "tokenization", "pair": index, **finding}), flush=True)
    return tokenized, failures


def progress(phase: str, done: int, total: int) -> None:
    print(json.dumps({"event": "check_progress", "phase": phase, "done": done, "total": total}), flush=True)


def reply_logprobs(model, tokenized: list[dict], phase: str, suffix: int = 0) -> list[torch.Tensor]:
    """Per-token log-probs of each pair's chosen and rejected reply under ``model``; ``suffix`` appends that many of
    the prompt's own tokens after the reply, which a causal model scores without changing the reply's log-probs."""
    out = []
    for ids in tokenized:
        for side in ("chosen", "rejected"):
            prompt, reply = ids["prompt_input_ids"], ids[f"{side}_input_ids"]
            input_ids = torch.tensor([prompt + reply + prompt[:suffix]], device="cuda")
            with torch.inference_mode():
                logits = model(input_ids=input_ids).logits[0, len(prompt) - 1 : len(prompt) + len(reply) - 1].float()
            target = input_ids[0, len(prompt) : len(prompt) + len(reply), None]
            out.append(torch.log_softmax(logits, dim=-1).gather(-1, target)[:, 0].cpu())
            progress(phase, len(out), 2 * len(tokenized))
    return out


def gap_stats(a: list[torch.Tensor], b: list[torch.Tensor]) -> dict:
    flat = torch.cat([(x - y).abs() for x, y in zip(a, b, strict=True)])
    return {
        "mean": round(float(flat.mean()), 5),
        "max_sequence": round(max(float((x - y).sum().abs()) for x, y in zip(a, b, strict=True)), 4),
        "quantiles": {
            q: round(float(flat.quantile(v)), 5) for q, v in (("p50", 0.5), ("p90", 0.9), ("p99", 0.99), ("max", 1.0))
        },
        "tokens_over_half_nat": int((flat > 0.5).sum()),
        "tokens": int(flat.numel()),
    }


def agreement_rows(path: str, count: int) -> list[dict]:
    """``count`` train prompts from the harvest file, half scroll and half hard negatives, in a fixed order."""
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    picked = []
    for bucket in ("1b_scroll", "3b_hard_neg"):
        pool = [r for r in rows if r["bucket"] == bucket and r["split"] == "train"]
        picked += random.Random(0).sample(pool, count // 2)
    return picked


def greedy_actions(model, tokenizer, rows: list[dict], batch_size: int, phase: str) -> list[dict]:
    done = [0]

    def on_output(index: int, completion: str) -> None:
        done[0] += 1
        progress(phase, done[0], len(rows))

    progress(phase, 0, len(rows))
    completions = generate(
        model,
        tokenizer,
        [render_prompt(tokenizer, r["messages"]) for r in rows],
        max_new_tokens=320,
        temperature=0.0,
        top_p=1.0,
        batch_size=batch_size,
        attention_budget=2 * 8192**2,
        seed=0,
        on_output=on_output,
    )
    return [score_row(r, c) for r, c in zip(rows, completions, strict=True)]


def action_of(verdict: dict) -> dict | None:
    """The predicted action without its free-text thought, which greedy decoding varies from run to run."""
    pred = verdict["pred"]
    return None if pred is None else {k: v for k, v in pred.items() if k != "thought"}


def agreement(a: list[dict], b: list[dict]) -> float:
    return sum(action_of(x) == action_of(y) for x, y in zip(a, b, strict=True)) / len(a)


def main() -> None:
    args = parse_args()
    repo, config = args.dataset.split(":")
    rows = list(load_dataset(repo, config, split="train").select(range(args.pairs)))
    tokenizer = AutoTokenizer.from_pretrained(args.merged)
    eos_ids = resolve_eos_token_ids(tokenizer, AutoConfig.from_pretrained(args.merged))
    tokenized, failures = check_tokenization(rows, tokenizer, eos_ids)
    if args.skip_merge_checks:
        report = {"eos_ids": sorted(eos_ids), "pairs": len(rows), "merge_checks": "skipped", "failures": failures}
        print("SETUP " + json.dumps(report), flush=True)
        sys.exit(1 if failures else 0)

    probe = agreement_rows(args.prompts, args.agreement_rows)
    scores, floors, actions = {}, {}, {}
    for name, model_id, adapter in (("merged", args.merged, None), ("adapter", args.base, args.adapter)):
        gen_tokenizer, model, _ = load_for_generation(model_id, adapter, args.adapter_subfolder if adapter else None)
        scores[name] = reply_logprobs(model, tokenized, f"{name}: score replies")
        floors[name] = gap_stats(
            scores[name], reply_logprobs(model, tokenized, f"{name}: noise floor", args.suffix_tokens)
        )
        actions[name] = greedy_actions(model, gen_tokenizer, probe, 16, f"{name}: greedy batch 16")
        if name == "adapter":
            actions["adapter_b1"] = greedy_actions(model, gen_tokenizer, probe, 1, "adapter: greedy batch 1")
        print(json.dumps({"event": "model_scored", "model": name, "floor": floors[name]}), flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()

    merge = gap_stats(scores["merged"], scores["adapter"])
    floor = max(f["mean"] for f in floors.values())
    limit = max(args.max_mean_token_gap, args.floor_ratio * floor)
    if merge["mean"] > limit:
        failures.append(
            f"merged and adapter models differ by {merge['mean']:.4f} nats per reply token, above {limit:.4f} "
            f"({args.floor_ratio}x the noise floor {floor:.4f}, at least {args.max_mean_token_gap})"
        )
    agree = {
        "merged_vs_adapter": round(agreement(actions["merged"], actions["adapter"]), 4),
        "adapter_b16_vs_b1": round(agreement(actions["adapter"], actions["adapter_b1"]), 4),
        "correct": {k: sum(bool(v["correct"]) for v in a) for k, a in actions.items()},
        "rows": len(probe),
        "per_row": [
            {"row_id": r["row_id"], "gold": r["action"], **{k: action_of(a[i]) for k, a in actions.items()}}
            for i, r in enumerate(probe)
        ],
    }
    report = {
        "eos_ids": sorted(eos_ids),
        "pairs": len(rows),
        "merge_mean_token_gap": merge["mean"],
        "merge_max_sequence_gap": merge["max_sequence"],
        "merge_token_gap_quantiles": merge["quantiles"],
        "merge_tokens_over_half_nat": merge["tokens_over_half_nat"],
        "reply_tokens": merge["tokens"],
        "noise_floor": floors,
        "merge_gap_limit": round(limit, 5),
        "action_agreement": agree,
        "reply_logp_merged": [round(float(s.sum()), 3) for s in scores["merged"]],
        "failures": failures,
    }
    print("SETUP " + json.dumps(report), flush=True)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
