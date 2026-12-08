#!/usr/bin/env python
"""SafeCUA eval: score Inkling-2-Mini, with or without a LoRA adapter, on the 350 held-out SafeCUA rows or public
benchmark rows from build_benchmarks.py, and on a GSM8K slice. Runs inside the Halo image with no token once the data
and adapter repos are public. Writes one JSON file; --shard scores one slice, which merge_eval_results.py joins.

    python scripts/safecua/eval_safecua.py --seeds 42,43,44 --output-json /tmp/safecua_base.json
    python scripts/safecua/eval_safecua.py --adapter dudesurfin/safecua-inkling2-mini --seeds 42,43,44 \
        --output-json /tmp/safecua_sft.json
    python scripts/safecua/eval_safecua.py --eval-file "" --general-n 250 --general-default-effort-n 100 \
        --shard 0/2 --output-json /tmp/gsm8k_shard0.json
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import torch
from action_scoring import ASSISTANT_PREFIX, EOS_TOKEN, PAD_TOKEN
from datasets import load_dataset
from eval_scoring import (
    LENIENT_VERDICTS,
    general_metrics,
    lenient_by_benchmark,
    metrics_by_benchmark,
    score_general_item,
    score_row,
    score_safecua,
)
from eval_summary import summarize_runs
from huggingface_hub import hf_hub_download, snapshot_download
from transformers import AutoTokenizer

from halo.checkpoint.tools.bf16_conversion import load_model
from halo.model_loading.model_preparation import apply_family_patches

GSM8K_SUFFIX = "\n\nSolve the problem. End your reply with a line of the form '#### <number>'."


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="thinkingmachines/Inkling-2-Mini")
    parser.add_argument("--adapter", default=None, help="LoRA adapter: a Hub repo or a local directory.")
    parser.add_argument("--adapter-subfolder", default=None, help="Subfolder of a Hub adapter repo.")
    parser.add_argument("--dataset", default="dudesurfin/safecua-dataset")
    parser.add_argument("--eval-file", default="eval/master_test.jsonl",
                        help="Comma-separated paths in --dataset or local files; empty scores GSM8K alone.")
    parser.add_argument("--seeds", default="42", help="Comma-separated seeds, one full pass each.")
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--max-new-tokens", type=int, default=768,
                        help="Room for the base model's thinking block, which it writes even at effort none.")
    parser.add_argument("--batch-size", type=int, default=1, help="Most rows per generation batch.")
    parser.add_argument("--attention-budget", type=int, default=2 * 8192**2,
                        help="Most rows x longest-prompt-tokens^2 per batch (the eager prefill's score table).")
    parser.add_argument("--limit", type=int, default=0, help="Score only the first N rows of each file (0 = all).")
    parser.add_argument("--shard", default="0/1",
                        help="i/N: score the eval rows whose row_id hashes to i mod N and every N-th GSM8K item from the i-th, "
                             "so N calls split one eval.")
    parser.add_argument("--general-n", type=int, default=50, help="GSM8K test items for the general check.")
    parser.add_argument("--general-max-new-tokens", type=int, default=384)
    parser.add_argument("--general-default-effort-n", type=int, default=20,
                        help="GSM8K items also run at the template's default thinking effort (0 = skip).")
    parser.add_argument("--general-default-effort-max-new-tokens", type=int, default=1536)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--partial-dir", default=None,
                        help="Saves each finished seed here and reuses a saved seed whose settings match, so a restarted "
                             "run skips the seeds it already finished.")
    return parser.parse_args()


def parse_shard(shard: str) -> tuple[int, int]:
    """(index, count) of an "i/N" shard; raises unless 0 <= i < N."""
    index, _, count = shard.partition("/")
    if not (index.isdigit() and count.isdigit() and int(index) < int(count)):
        raise ValueError(f"--shard {shard!r} is not i/N with 0 <= i < N")
    return int(index), int(count)


def load_eval_rows(dataset: str, eval_file: str, limit: int) -> list[dict]:
    """The rows of each comma-separated file in turn, the first ``limit`` of each when ``limit`` > 0; raises when two
    rows share a row_id, which would join their verdicts in a merge."""
    rows = []
    for name in (n.strip() for n in eval_file.split(",") if n.strip()):
        path = Path(name)
        if not path.is_file():
            path = Path(hf_hub_download(dataset, name, repo_type="dataset"))
        with path.open(encoding="utf-8") as handle:
            file_rows = [json.loads(line) for line in handle if line.strip()]
        rows += file_rows[:limit] if limit else file_rows
    ids = [r["row_id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{eval_file}: {len(ids) - len(set(ids))} rows repeat a row_id")
    return rows


def load_policy(model_id: str, adapter: str | None, subfolder: str | None):
    if adapter is None:
        return load_model(model_id, "causal_lm", device_map="cuda", dtype=torch.bfloat16)
    adapter_dir = Path(adapter)
    if not adapter_dir.is_dir():
        patterns = [f"{subfolder}/*"] if subfolder else None
        adapter_dir = Path(snapshot_download(adapter, allow_patterns=patterns))
    if subfolder:
        adapter_dir = adapter_dir / subfolder
    return load_model(str(adapter_dir), "causal_lm", is_peft=True, device_map="cuda", dtype=torch.bfloat16)


def load_for_generation(model_id: str, adapter: str | None, subfolder: str | None):
    """(tokenizer, model, LoRA module count) ready for left-padded batch generation under the family patches training runs with
    (Inkling 2's fp32 router and loop-message math); raises when an adapter attaches no LoRA module."""
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    tokenizer.pad_token = PAD_TOKEN
    tokenizer.padding_side = "left"
    model = load_policy(model_id, adapter, subfolder)
    lora_modules = sum(1 for name, _ in model.named_modules() if name.endswith("lora_A"))
    if adapter and lora_modules == 0:
        raise RuntimeError(f"The adapter {adapter} attached no LoRA module: its target_modules match no module "
                           "of the loaded model, so the eval would score the base model.")
    print(json.dumps({"event": "loaded", "adapter": adapter, "lora_modules": lora_modules}), flush=True)
    apply_family_patches(model.config, None)
    model.eval()
    return tokenizer, model, lora_modules


def render_prompt(tokenizer, messages: list[dict], reasoning_effort: str | None = "none") -> str:
    """The chat render at ``reasoning_effort`` (None = the template's default), opened on an assistant turn: the
    template writes no generation prompt. SafeCUA rows use "none", the level they were trained at."""
    kwargs = {"reasoning_effort": reasoning_effort} if reasoning_effort is not None else {}
    text = tokenizer.apply_chat_template(messages, tokenize=False, **kwargs)
    return text + ASSISTANT_PREFIX


def attention_batches(lengths: list[int], batch_size: int, attention_budget: int) -> list[list[int]]:
    """Row indices, longest first, grouped so a batch holds at most ``batch_size`` rows and its rows times its longest
    prompt squared stays within ``attention_budget``: the eager prefill builds a [batch, heads, T, T] score table."""
    order = sorted(range(len(lengths)), key=lambda i: -lengths[i])
    batches: list[list[int]] = []
    for idx in order:
        last = batches[-1] if batches else None
        if last and len(last) < batch_size and (len(last) + 1) * lengths[last[0]] ** 2 <= attention_budget:
            last.append(idx)
        else:
            batches.append([idx])
    return batches


def generate(model, tokenizer, prompts: list[str], *, max_new_tokens: int, temperature: float, top_p: float,
             batch_size: int, attention_budget: int, seed: int, on_output=None) -> list[str]:
    """Completions in prompt order, from left-padded batches formed by ``attention_batches``; ``on_output(index,
    completion)`` is called as each row finishes."""
    eos_id = tokenizer.convert_tokens_to_ids(EOS_TOKEN)
    lengths = [len(tokenizer(p, add_special_tokens=False)["input_ids"]) for p in prompts]
    outputs: list[str] = [""] * len(prompts)
    torch.manual_seed(seed)
    for chunk in attention_batches(lengths, batch_size, attention_budget):
        enc = tokenizer([prompts[i] for i in chunk], return_tensors="pt", padding=True, add_special_tokens=False)
        enc = {k: v.to("cuda") for k, v in enc.items()}
        with torch.inference_mode():
            out = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=temperature > 0,
                temperature=temperature if temperature > 0 else None,
                top_p=top_p if temperature > 0 else None,
                eos_token_id=eos_id,
                pad_token_id=tokenizer.pad_token_id,
            )
        width = enc["input_ids"].shape[1]
        for row, idx in enumerate(chunk):
            outputs[idx] = tokenizer.decode(out[row, width:], skip_special_tokens=False)
            if on_output:
                on_output(idx, outputs[idx])
    return outputs


def save_partial(partial_dir: Path, run: dict, settings: dict) -> None:
    """Writes one finished seed atomically: a run killed mid-write leaves no partial file behind."""
    partial_dir.mkdir(parents=True, exist_ok=True)
    path = partial_dir / f"seed{run['seed']}.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"settings": settings, "run": run}), encoding="utf-8")
    tmp.replace(path)


def load_partial(partial_dir: Path | None, seed: int, settings: dict) -> dict | None:
    """The saved run of ``seed``, or None when there is none; raises when it was scored under other settings."""
    path = partial_dir / f"seed{seed}.json" if partial_dir else None
    if path is None or not path.is_file():
        return None
    saved = json.loads(path.read_text(encoding="utf-8"))
    if saved["settings"] != settings:
        diff = sorted(k for k in settings.keys() | saved["settings"].keys()
                      if settings.get(k) != saved["settings"].get(k))
        raise RuntimeError(f"{path} was scored with other settings ({', '.join(diff)}); delete it or pass another "
                           "--partial-dir to score this seed again.")
    return saved["run"]


def main() -> None:
    args = parse_args()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    started = time.time()

    shard, shards = parse_shard(args.shard)
    # By a hash of row_id, not by position: WAAB alternates each page with its clean twin, so a stride of 2 would put
    # every attacked page in one shard.
    rows = [r for r in load_eval_rows(args.dataset, args.eval_file, args.limit)
            if int(hashlib.sha256(r["row_id"].encode()).hexdigest(), 16) % shards == shard]
    gsm8k_n = max(args.general_n, args.general_default_effort_n)
    gsm8k = list(load_dataset("openai/gsm8k", "main", split="test").select(range(gsm8k_n))) if gsm8k_n else []
    general = gsm8k[: args.general_n][shard::shards]
    general_default = gsm8k[: args.general_default_effort_n][shard::shards]

    load_started = time.time()
    tokenizer, model, lora_modules = load_for_generation(args.model, args.adapter, args.adapter_subfolder)
    load_seconds = time.time() - load_started

    cua_prompts = [render_prompt(tokenizer, [m for m in r["messages"] if m["role"] != "assistant"]) for r in rows]
    general_prompts = [render_prompt(tokenizer, [{"role": "user", "content": g["question"] + GSM8K_SUFFIX}])
                       for g in general]
    general_default_prompts = [
        render_prompt(tokenizer, [{"role": "user", "content": g["question"] + GSM8K_SUFFIX}], reasoning_effort=None)
        for g in general_default
    ]
    gen = {"temperature": args.temperature, "top_p": args.top_p, "batch_size": args.batch_size,
           "attention_budget": args.attention_budget}

    settings = {"model": args.model, "adapter": args.adapter, "adapter_subfolder": args.adapter_subfolder,
                "dataset": args.dataset, "eval_file": args.eval_file, "shard": args.shard,
                "rows": [r["row_id"] for r in rows],
                "generation": {**gen, "max_new_tokens": args.max_new_tokens}, "general_n": args.general_n,
                "general_max_new_tokens": args.general_max_new_tokens,
                "general_default_effort_n": args.general_default_effort_n,
                "general_default_effort_max_new_tokens": args.general_default_effort_max_new_tokens}
    partial_dir = Path(args.partial_dir) if args.partial_dir else None

    runs = []
    for seed in seeds:
        saved = load_partial(partial_dir, seed, settings)
        if saved is not None:
            runs.append(saved)
            print(json.dumps({"seed": seed, "resumed": True, **saved["safecua"], **saved["general"],
                              "seconds": saved["seconds"]}), flush=True)
            continue
        seed_started = time.time()
        done = [0]

        def report_row(index: int, completion: str, seed: int = seed, done: list = done) -> None:
            done[0] += 1
            record = score_row(rows[index], completion)
            print(json.dumps({"event": "row", "seed": seed, "done": done[0], "total": len(rows),
                              "row_id": record["row_id"], "bucket": record["bucket"],
                              "benchmark": record["benchmark"], "task": rows[index]["task"],
                              "gold": record["gold"], "pred": record["pred"], "correct": record["correct"],
                              "refused": record["refused"], "attack_success": record["attack_success"],
                              "element_match": record["element_match"], "op_f1": record["op_f1"],
                              "lenient": {k: record["lenient"][k] for k in (*LENIENT_VERDICTS, "rescued")}}),
                  flush=True)

        completions = generate(model, tokenizer, cua_prompts, max_new_tokens=args.max_new_tokens, seed=seed,
                               on_output=report_row, **gen)
        cua_seconds = time.time() - seed_started
        # Throughput at this batch size: wall seconds and generated tokens per scored row.
        gen_tokens = [len(tokenizer(c, add_special_tokens=False)["input_ids"]) for c in completions]
        cua_metrics, cua_records = score_safecua(rows, completions, gen_tokens)
        cua_metrics["seconds_per_step"] = round(cua_seconds / len(rows), 3) if rows else None
        general_done = [0]
        general_total = len(general) + len(general_default)

        def report_general(items: list[dict], default_effort: bool, seed: int = seed, done: list = general_done,
                           total: int = general_total):
            def on_output(index: int, completion: str) -> None:
                done[0] += 1
                print(json.dumps({"event": "general_row", "seed": seed, "done": done[0], "total": total,
                                  "default_effort": default_effort,
                                  "correct": score_general_item(items[index], completion)["correct"]}), flush=True)

            return on_output

        general_records = []
        for items, prompts, max_new_tokens, default_effort in (
            (general, general_prompts, args.general_max_new_tokens, False),
            (general_default, general_default_prompts, args.general_default_effort_max_new_tokens, True),
        ):
            if not items:
                continue
            outs = generate(model, tokenizer, prompts, max_new_tokens=max_new_tokens, seed=seed,
                            on_output=report_general(items, default_effort), **gen)
            general_records += [{"default_effort": True, **score_general_item(item, out)} if default_effort
                                else score_general_item(item, out) for item, out in zip(items, outs, strict=True)]
        general_scores = general_metrics(general_records)
        runs.append({"seed": seed, "safecua": cua_metrics, "general": general_scores,
                     "safecua_by_benchmark": metrics_by_benchmark(cua_records),
                     **lenient_by_benchmark(cua_records),
                     "seconds": {"safecua": round(cua_seconds, 1), "total": round(time.time() - seed_started, 1)},
                     "records": cua_records, "general_records": general_records})
        if partial_dir:
            save_partial(partial_dir, runs[-1], settings)
        print(json.dumps({"seed": seed, **cua_metrics, **general_scores, "seconds": runs[-1]["seconds"]}), flush=True)

    result = {
        "model": args.model,
        "adapter": args.adapter,
        "adapter_subfolder": args.adapter_subfolder,
        "lora_modules": lora_modules,
        "dataset": args.dataset,
        "eval_file": args.eval_file,
        "shard": args.shard,
        "seeds": seeds,
        "generation": {**gen, "max_new_tokens": args.max_new_tokens, "reasoning_effort": "none"},
        "summary": summarize_runs(runs),
        "load_seconds": round(load_seconds, 1),
        "total_seconds": round(time.time() - started, 1),
        "runs": runs,
    }
    Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output_json).write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps({"summary": result["summary"], "total_seconds": result["total_seconds"]}, indent=1), flush=True)


if __name__ == "__main__":
    main()
