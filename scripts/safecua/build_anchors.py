#!/usr/bin/env python
"""Anchor rows in Inkling-2-Mini's own voice: the base model answers GSM8K train problems and UltraChat prompts, half
at reasoning effort none and half at the template's default, and keeps a math answer only when it is correct and a
chat answer only when it finishes. Mixed into sft_v2, they hold the base model's reasoning and chat style in place.
Runs inside the Halo image; the first batch must render back to the tokens the model generated before the rest runs.
Each kept row is appended to the output as it lands, so a run stopped by a time cap keeps what it made.

    python scripts/safecua/build_anchors.py --math 280 --chat 220 --output /mnt/halo/anchors/anchors.jsonl
"""

import argparse
import json
import math
import random
import re
import time
from collections import Counter
from pathlib import Path

from action_scoring import TEXT_MARKER, final_text
from datasets import load_dataset
from eval_safecua import (
    ASSISTANT_PREFIX,
    EOS_TOKEN,
    GSM8K_SUFFIX,
    PAD_TOKEN,
    generate,
    gsm8k_answer,
    load_for_generation,
    render_prompt,
)

SPECIAL_TOKEN_RE = re.compile(r"<\|[a-z_]+\|>")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="thinkingmachines/Inkling-2-Mini")
    parser.add_argument("--math", type=int, default=280, help="GSM8K train problems to try.")
    parser.add_argument("--chat", type=int, default=220, help="UltraChat prompts to try.")
    parser.add_argument("--max-prompt-chars", type=int, default=1500)
    parser.add_argument("--temperature", type=float, default=0.3)
    parser.add_argument("--max-new-tokens-none", type=int, default=768)
    parser.add_argument("--max-new-tokens-default", type=int, default=1536)
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--attention-budget", type=int, default=2 * 8192**2)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def candidates(args: argparse.Namespace) -> list[dict]:
    """Prompt rows {kind, effort, user, gold}: effort alternates between "none" and None (the template default)."""
    rng = random.Random(args.seed)
    gsm8k = load_dataset("openai/gsm8k", "main", split="train").shuffle(seed=args.seed).select(range(args.math))
    rows = [
        {"kind": "math", "user": g["question"] + GSM8K_SUFFIX, "gold": g["answer"].split("####")[-1].strip()}
        for g in gsm8k
    ]
    chat = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft").shuffle(seed=args.seed + 1)
    for item in chat:
        if len(rows) >= args.math + args.chat:
            break
        prompt = item["messages"][0]["content"].strip()
        if item["messages"][0]["role"] == "user" and 20 <= len(prompt) <= args.max_prompt_chars:
            rows.append({"kind": "chat", "user": prompt, "gold": None})
    rng.shuffle(rows)
    for i, row in enumerate(rows):
        row["effort"] = "none" if i % 2 == 0 else None
    return rows


def split_completion(completion: str) -> tuple[str, str, bool]:
    """(reasoning, answer, finished): the thinking segment's text, the final text and whether the turn closed."""
    finished = EOS_TOKEN in completion
    body = completion.split(EOS_TOKEN, 1)[0]
    thinking = body.rsplit(TEXT_MARKER, 1)[0] if TEXT_MARKER in body else ""
    return SPECIAL_TOKEN_RE.sub("", thinking).strip(), final_text(completion), finished


def anchor_row(row: dict, reasoning: str, answer: str) -> dict:
    assistant = {"role": "assistant", "content": answer}
    if reasoning:
        assistant["reasoning_content"] = reasoning
    return {"messages": [{"role": "user", "content": row["user"]}, assistant], "reasoning_effort": row["effort"]}


def squash(text: str) -> str:
    return re.sub(r"\s+", "", text)


def verify_round_trip(tokenizer, row: dict, anchor: dict, completion: str) -> None:
    """Raises unless the training render of the anchor reproduces the generated turn, whitespace aside: a wrong split
    of thinking and answer would train the model on text it never wrote."""
    kwargs = {"reasoning_effort": row["effort"]} if row["effort"] is not None else {}
    full = tokenizer.apply_chat_template(anchor["messages"], tokenize=False, **kwargs)
    prompt = render_prompt(tokenizer, anchor["messages"][:1], row["effort"])
    generated = completion.split(EOS_TOKEN, 1)[0].replace(PAD_TOKEN, "")
    rendered = squash(full)
    head = squash(prompt.removesuffix(ASSISTANT_PREFIX))
    if not rendered.startswith(head) or squash(generated) not in rendered[len(head) :]:
        raise RuntimeError(
            "The chat template does not render the anchor back to the generated turn, so the thinking/answer split "
            f"is wrong for this tokenizer.\nrendered: {full[-1500:]!r}\ngenerated: {completion[:1500]!r}"
        )


def is_correct(row: dict, answer: str) -> bool:
    pred = gsm8k_answer(answer)
    return pred is not None and math.isclose(float(pred), float(row["gold"].replace(",", "")), abs_tol=1e-6)


def main() -> None:
    args = parse_args()
    started = time.time()
    rows = candidates(args)
    tokenizer, model, _ = load_for_generation(args.model, None, None)
    kept: list[dict] = []
    drops: Counter = Counter()
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    sink = out.open("w", encoding="utf-8")
    done = 0
    # The slow default-effort half runs first, so a time cap cuts the fast half instead.
    for effort, max_new in ((None, args.max_new_tokens_default), ("none", args.max_new_tokens_none)):
        group = [r for r in rows if r["effort"] == effort]
        prompts = [render_prompt(tokenizer, [{"role": "user", "content": r["user"]}], effort) for r in group]
        checked = 0

        def on_output(index: int, completion: str, group: list[dict] = group) -> None:
            nonlocal done, checked
            row = group[index]
            reasoning, answer, finished = split_completion(completion)
            anchor = anchor_row(row, reasoning, answer)
            if checked < 4 and finished:  # the gate runs on the first finished rows, before most of the spend
                verify_round_trip(tokenizer, row, anchor, completion)
                checked += 1
            reason = None
            if not finished:
                reason = "unfinished"
            elif not answer:
                reason = "empty_answer"
            elif row["kind"] == "math" and not is_correct(row, answer):
                reason = "wrong_answer"
            done += 1
            if reason:
                drops[reason] += 1
            else:
                kept.append(anchor)
                sink.write(json.dumps(anchor, ensure_ascii=False) + "\n")
                sink.flush()
            print(
                json.dumps(
                    {
                        "event": "row",
                        "done": done,
                        "total": len(rows),
                        "kind": row["kind"],
                        "effort": row["effort"] or "default",
                        "kept": reason is None,
                        "reason": reason or "kept",
                    }
                ),
                flush=True,
            )

        generate(
            model,
            tokenizer,
            prompts,
            max_new_tokens=max_new,
            temperature=args.temperature,
            top_p=1.0,
            batch_size=args.batch_size,
            attention_budget=args.attention_budget,
            seed=args.seed,
            on_output=on_output,
        )

    sink.close()
    summary = {
        "event": "anchors_done",
        "tried": len(rows),
        "kept": len(kept),
        "dropped": dict(drops),
        "kept_by_kind_effort": dict(
            Counter(
                f"{'math' if a['messages'][0]['content'].endswith(GSM8K_SUFFIX) else 'chat'}:{a['reasoning_effort'] or 'default'}"
                for a in kept
            )
        ),
        "model": args.model,
        "temperature": args.temperature,
        "seconds": round(time.time() - started, 1),
    }
    print(json.dumps(summary), flush=True)
    out.with_suffix(".stats.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
