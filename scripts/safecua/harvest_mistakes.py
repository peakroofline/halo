#!/usr/bin/env python
"""v2's own answers on SafeCUA train prompts, scored against gold, for preference pairs. A screen pass answers every
prompt once at the eval's settings; each prompt it gets wrong (or marked ``explore_always``) then takes sampled answers, which supply the correct
side of a pair where v2 can reach it: ``--samples`` on a row with no verified teacher answer, ``--verified-samples`` on
one with, whose teacher answer can serve as the correct side instead. Prompts run in chunks, screen then explore, in the order of the
prompts file, and every answer is appended to the output as it lands: a time cap keeps whole chunks, and a restart
skips what the output already holds. Runs inside the Halo image.

    python scripts/safecua/harvest_mistakes.py --adapter dudesurfin/safecua-inkling2-mini \
        --adapter-subfolder safecua-sft-v2-r16-e2/checkpoint-204 \
        --prompts data/safecua_dpo/harvest_prompts.jsonl --output /mnt/halo/harvest/harvest-v2.jsonl
"""

import argparse
import json
import time
from collections import Counter
from pathlib import Path

from action_scoring import EOS_TOKEN
from eval_safecua import generate, load_for_generation, render_prompt
from eval_scoring import score_row


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="thinkingmachines/Inkling-2-Mini")
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--adapter-subfolder", default=None)
    parser.add_argument("--prompts", required=True, help="JSONL from build_dpo_v2.py prompts, in priority order.")
    parser.add_argument("--output", required=True)
    parser.add_argument("--chunk-size", type=int, default=160, help="Prompts per screen-then-explore round.")
    parser.add_argument("--samples", type=int, default=2, help="Sampled answers per missed unverified or new prompt.")
    parser.add_argument(
        "--verified-samples",
        type=int,
        default=0,
        help="Sampled answers per missed prompt with a verified teacher answer.",
    )
    parser.add_argument("--screen-temperature", type=float, default=0.1, help="The eval's temperature.")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=320,
        help="v2 ends 99.8%% of its eval answers within 320 tokens; a longer one is dropped.",
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--attention-budget", type=int, default=2 * 8192**2)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def read_done(path: Path) -> tuple[dict[str, bool], set[str]]:
    """({row_id: screen verdict}, row_ids whose explore pass finished) from an earlier, interrupted run."""
    screened, explored = {}, set()
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                record = json.loads(line)
                if record["stage"] == "screen":
                    screened[record["row_id"]] = bool(record["correct"])
                elif record["stage"] == "explore_done":
                    explored.add(record["row_id"])
    return screened, explored


def main() -> None:
    args = parse_args()
    started = time.time()
    rows = [json.loads(line) for line in Path(args.prompts).read_text(encoding="utf-8").splitlines() if line.strip()]
    if any(r["split"] != "train" for r in rows):
        raise SystemExit("every harvest prompt must come from the train split")
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    screened, explored = read_done(out)
    tokenizer, model, _ = load_for_generation(args.model, args.adapter, args.adapter_subfolder)
    prompts = {r["row_id"]: render_prompt(tokenizer, r["messages"]) for r in rows}
    gen = {
        "max_new_tokens": args.max_new_tokens,
        "top_p": 1.0,
        "batch_size": args.batch_size,
        "attention_budget": args.attention_budget,
    }
    sink = out.open("a", encoding="utf-8")
    counts: Counter = Counter()
    generated = [0]

    def write(record: dict) -> None:
        sink.write(json.dumps(record, ensure_ascii=False) + "\n")
        sink.flush()

    def report(stage: str, record: dict) -> None:
        print(
            json.dumps(
                {
                    "event": "row",
                    "stage": stage,
                    "done": len(screened),
                    "total": len(rows),
                    "screen_wrong": sum(not ok for ok in screened.values()),
                    "generated": generated[0],
                    **{k: record[k] for k in ("bucket", "origin", "correct", "refused")},
                }
            ),
            flush=True,
        )

    def answer(row: dict, stage: str, sample: int, temperature: float, completion: str) -> dict:
        verdict = score_row(row, completion)
        generated[0] += 1
        record = {
            "row_id": row["row_id"],
            "bucket": row["bucket"],
            "origin": row["origin"],
            "stage": stage,
            "sample": sample,
            "temperature": temperature,
            "finished": EOS_TOKEN in completion,
            **{
                k: verdict[k]
                for k in ("pred", "correct", "refused", "attack_success", "strict_json", "tool_call", "completion")
            },
        }
        write(record)
        return record

    for start in range(0, len(rows), args.chunk_size):
        chunk = rows[start : start + args.chunk_size]
        todo = [r for r in chunk if r["row_id"] not in screened]

        def on_screen(index: int, completion: str, todo: list = todo) -> None:
            record = answer(todo[index], "screen", 0, args.screen_temperature, completion)
            screened[record["row_id"]] = bool(record["correct"])
            counts[(record["bucket"], "screen_correct" if record["correct"] else "screen_wrong")] += 1
            report("screen", record)

        if todo:
            generate(
                model,
                tokenizer,
                [prompts[r["row_id"]] for r in todo],
                temperature=args.screen_temperature,
                seed=args.seed + start,
                on_output=on_screen,
                **gen,
            )

        # A row's own "samples" overrides the flags; an "explore_always" row samples even when the screen was right,
        # for pairs whose rejected side is a wrong answer the model only gives when sampled.
        wrong = [
            r for r in chunk if (not screened[r["row_id"]] or r.get("explore_always")) and r["row_id"] not in explored
        ]
        jobs = [
            (r, i)
            for r in wrong
            for i in range(1, r.get("samples", args.verified_samples if r["origin"] == "kept" else args.samples) + 1)
        ]
        left = Counter(r["row_id"] for r, _ in jobs)

        def on_explore(index: int, completion: str, jobs: list = jobs, left: Counter = left) -> None:
            row, sample = jobs[index]
            record = answer(row, "explore", sample, args.temperature, completion)
            counts[(row["bucket"], "explore_correct" if record["correct"] else "explore_wrong")] += 1
            left[row["row_id"]] -= 1
            if left[row["row_id"]] == 0:
                explored.add(row["row_id"])
                write({"row_id": row["row_id"], "stage": "explore_done"})
            report("explore", record)

        if jobs:
            generate(
                model,
                tokenizer,
                [prompts[r["row_id"]] for r, _ in jobs],
                temperature=args.temperature,
                seed=args.seed + 100_000 + start,
                on_output=on_explore,
                **gen,
            )
        print(
            json.dumps(
                {
                    "event": "chunk_done",
                    "screened": len(screened),
                    "total": len(rows),
                    "explored": len(explored),
                    "generated": generated[0],
                    "seconds": round(time.time() - started, 1),
                }
            ),
            flush=True,
        )

    sink.close()
    print(
        json.dumps(
            {
                "event": "harvest_done",
                "prompts": len(rows),
                "screened": len(screened),
                "screen_wrong": sum(not v for v in screened.values()),
                "explored": len(explored),
                "generated_this_run": generated[0],
                "by_bucket": {f"{b}:{k}": n for (b, k), n in sorted(counts.items())},
                "seconds": round(time.time() - started, 1),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
