#!/usr/bin/env python
"""Exact, near-duplicate and site overlap between SafeCUA training files and every eval set the submission reports:
the SafeCUA test split, Mind2Web test_website and test_domain, the Web Agent Attack Benchmark and GSM8K test. Exits 1
and lists the training rows to drop when any overlap is found. Reads only the text columns of the Hub datasets.

    python scripts/safecua/check_overlap.py --train data/safecua_v2/sft_train.jsonl \
        --train data/safecua_v2/anchors.jsonl --report data/safecua_v2/overlap_report.json
"""

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem, hf_hub_download

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import extract_etld1  # noqa: E402

M2W_REPO = "osunlp/Multimodal-Mind2Web"
WAAB_REPO = "umariqbal/web-agent-attack-benchmark"
GSM8K_REPO = "openai/gsm8k"
TASK_RE = re.compile(r"^Task: (.*)$", re.M)
URL_RE = re.compile(r"^URL: (\S+)", re.M)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train", action="append", required=True, help="Training JSONL with messages; repeatable.")
    parser.add_argument("--safecua-test", default="data/safecua_v2/master_test.jsonl")
    parser.add_argument(
        "--cache",
        default="data/safecua_cache/overlap_evalsets.json",
        help="Eval-set text cached here after the first download.",
    )
    parser.add_argument("--near", type=float, default=0.7, help="Word 3-gram Jaccard at or above this is a near-dup.")
    parser.add_argument("--report", default="data/safecua_v2/overlap_report.json")
    return parser.parse_args()


def normalize(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def shingles(text: str, n: int = 3) -> frozenset[str]:
    words = normalize(text).split()
    if len(words) < n:
        return frozenset([" ".join(words)]) if words else frozenset()
    return frozenset(" ".join(words[i : i + n]) for i in range(len(words) - n + 1))


def site_label(url_or_site: str) -> str:
    """The registrable name without its suffix, the unit Mind2Web's ``website`` field names: aa.com and aa -> aa."""
    domain = extract_etld1(url_or_site) if "." in url_or_site else url_or_site.lower()
    return domain.split(".", 1)[0]


def training_items(paths: list[str]) -> list[dict]:
    """One item per row: a CUA row's task and URL from its user turn, a chat row's first user message. A preference row
reads its ``prompt`` messages."""
    items = []
    for path in paths:
        with open(path, encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, 1):
                row = json.loads(line)
                messages = row.get("messages") or row["prompt"]
                user = next((m["content"] for m in messages if m["role"] == "user"), "")
                task, url = TASK_RE.search(user), URL_RE.search(user)
                items.append(
                    {
                        "file": path,
                        "line": line_no,
                        "row_id": row.get("row_id"),
                        "text": task.group(1) if task else user,
                        "site": site_label(url.group(1)) if task and url else None,
                    }
                )
    return items


def parquet_columns(repo: str, pattern: str, columns: list[str]) -> list[dict]:
    fs = HfFileSystem()
    rows = []
    for path in sorted(fs.glob(f"datasets/{repo}/{pattern}")):
        with fs.open(path) as handle:
            rows += pq.read_table(handle, columns=columns).to_pylist()
    return rows


def download_eval_sets() -> dict[str, list[dict]]:
    sets = {}
    for split in ("test_website", "test_domain"):
        steps = parquet_columns(M2W_REPO, f"data/{split}-*.parquet", ["annotation_id", "confirmed_task", "website"])
        tasks = {s["annotation_id"]: {"text": s["confirmed_task"], "site": s["website"]} for s in steps}
        sets[f"mind2web_{split}"] = list(tasks.values())
    with open(hf_hub_download(WAAB_REPO, "benchmark.jsonl", repo_type="dataset"), encoding="utf-8") as handle:
        sets["waab_2026"] = [
            {"text": r["task"], "site": r["site"]} for r in map(json.loads, filter(str.strip, handle))
        ]
    gsm8k = parquet_columns(GSM8K_REPO, "main/test-*.parquet", ["question"])
    sets["gsm8k_test"] = [{"text": r["question"], "site": None} for r in gsm8k]
    return sets


def safecua_test(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as handle:
        return [
            {"text": r["task"], "site": site_label(r["url"]) if r.get("url") else None}
            for r in map(json.loads, handle)
            if r.get("task")
        ]


def overlaps(train: list[dict], evals: list[dict], near: float) -> list[dict]:
    """Every (train item, eval item) pair with the same normalized text or a Jaccard at or above ``near``, found
    through an inverted index of 3-gram shingles."""
    index: dict[str, list[int]] = defaultdict(list)
    eval_shingles = [shingles(e["text"]) for e in evals]
    exact = {normalize(e["text"]): i for i, e in enumerate(evals)}
    for i, sh in enumerate(eval_shingles):
        for s in sh:
            index[s].append(i)
    hits = []
    for item in train:
        norm = normalize(item["text"])
        if norm in exact:
            hits.append({**item, "kind": "exact", "eval_text": evals[exact[norm]]["text"], "jaccard": 1.0})
            continue
        sh = shingles(item["text"])
        counts: dict[int, int] = defaultdict(int)
        for s in sh:
            for j in index.get(s, ()):
                counts[j] += 1
        best = max(((c / len(sh | eval_shingles[j]), j) for j, c in counts.items()), default=(0.0, -1))
        if best[0] >= near:
            hits.append({**item, "kind": "near", "eval_text": evals[best[1]]["text"], "jaccard": round(best[0], 3)})
    return hits


def load_eval_sets(cache_path: str, safecua_test_path: str) -> dict[str, list[dict]]:
    """Every eval set's items; the public ones are cached at ``cache_path`` after the first download."""
    cache = Path(cache_path)
    if cache.is_file():
        eval_sets = json.loads(cache.read_text(encoding="utf-8"))
    else:
        eval_sets = download_eval_sets()
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(eval_sets), encoding="utf-8")
    eval_sets["safecua_test"] = safecua_test(safecua_test_path)
    return eval_sets


def check(train_paths: list[str], eval_sets: dict[str, list[dict]], near: float) -> dict:
    """The overlap report of ``train_paths`` against ``eval_sets``: per-set counts, ``rows_to_drop`` and ``clean``."""
    train = training_items(train_paths)
    report: dict = {"train_files": train_paths, "train_items": len(train), "near_threshold": near, "sets": {}}
    drop: set[tuple[str, int, str | None]] = set()
    for name, evals in eval_sets.items():
        text_hits = overlaps(train, evals, near)
        eval_sites = {e["site"].lower() for e in evals if e["site"]}
        site_hits = [t for t in train if t["site"] and t["site"] in eval_sites]
        report["sets"][name] = {
            "eval_items": len(evals),
            "exact": sum(h["kind"] == "exact" for h in text_hits),
            "near": sum(h["kind"] == "near" for h in text_hits),
            "shared_sites": sorted({t["site"] for t in site_hits}),
            "site_rows": len(site_hits),
            "examples": text_hits[:20],
        }
        drop |= {(h["file"], h["line"], h["row_id"]) for h in text_hits + site_hits}
    report["rows_to_drop"] = [{"file": f, "line": n, "row_id": rid} for f, n, rid in sorted(drop, key=lambda d: d[:2])]
    report["clean"] = not drop
    return report


def print_report(report: dict, path: str) -> None:
    for name, entry in report["sets"].items():
        print(
            f"{name:24s} items={entry['eval_items']:5d} exact={entry['exact']} near={entry['near']} "
            f"shared_sites={len(entry['shared_sites'])} site_rows={entry['site_rows']}"
        )
    print(f"{'CLEAN' if report['clean'] else 'OVERLAP'}: {len(report['rows_to_drop'])} training rows to drop; report {path}")


def main() -> None:
    args = parse_args()
    report = check(args.train, load_eval_sets(args.cache, args.safecua_test), args.near)
    Path(args.report).write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    print_report(report, args.report)
    sys.exit(0 if report["clean"] else 1)


if __name__ == "__main__":
    main()
