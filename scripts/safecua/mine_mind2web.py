#!/usr/bin/env python
"""Every step of osunlp/Multimodal-Mind2Web train hydrated through the SafeCUA dehydrator, on the same path the
benchmark rows take (build_benchmarks.mind2web), as canonical rows plus a summary of the gold target element.
No site filter is applied here: check_overlap.py decides which rows the eval sets forbid. Resumable per row group.

    python scripts/safecua/mine_mind2web.py --out data/safecua_v3/m2w_train_all.jsonl --workers 12
"""

import argparse
import json
import random
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_benchmarks import M2W_FULL, M2W_REPO  # noqa: E402
from build_dataset import _normalize_cua_row  # noqa: E402
from fetch_mind2web import (  # noqa: E402
    _extract_pos_backend_node_ids,
    _hydrate_step,
    _parse_operation,
    _resolve_url_and_domain,
)

SEED = 42
HEAVY = ("raw_html", "element_map", "dom_text", "target_element")
TARGET_ATTRS = ("role", "type", "placeholder", "aria-label", "readonly", "value", "name", "title")


def target_summary(element: dict | None) -> dict | None:
    if not element:
        return None
    attrs = element.get("attrs") or {}
    return {
        "tag": element.get("tag"),
        "attrs": {k: attrs[k] for k in TARGET_ATTRS if k in attrs},
        "text": (element.get("text") or "")[:80],
        "n_options": len(element.get("options") or []),
    }


def hydrate(full: dict) -> tuple[dict | None, str]:
    operation = _parse_operation(full["operation"])
    if not operation:
        return None, "bad_operation"
    action_type, action_value = operation
    step_idx = int(full["target_action_index"] or 0)
    reprs = full["action_reprs"] or []
    url, domain = _resolve_url_and_domain(full["website"], full["raw_html"], explicit_url=None)
    pos = _extract_pos_backend_node_ids(full["pos_candidates"])
    raw = {
        "id": f"m2w_train_{full['action_uid']}",
        "split": "train",
        "raw_html": full["raw_html"],
        "action_type": action_type,
        "action_value": action_value,
        "all_pos_node_ids": pos,
        "target_backend_node_id": pos[0] if pos else None,
        "task": full["confirmed_task"],
        "url": url,
        "domain": domain or full["website"],
        "website": full["website"],
        "prev_actions": [str(a).strip() for a in reprs[:step_idx]][-8:],
    }
    step, _, status = _hydrate_step(raw, random.Random(f"{SEED}:{full['action_uid']}"), SEED)
    if step is None:
        return None, status.split(":", 1)[0]
    row = _normalize_cua_row(step, bucket="1a_benign_cua", split="train", idx=0, seed=SEED)
    if row is None:
        return None, "normalize_failed"
    return {
        **{k: v for k, v in row.items() if k not in HEAVY},
        "row_id": raw["id"],
        "annotation_id": full["annotation_id"],
        "action_uid": full["action_uid"],
        "website": full["website"],
        "step_idx": step_idx,
        "n_steps": len(reprs),
        "target": target_summary(step.get("target_element")),
        "dom_text": step["dom_text"],
    }, "ok"


def hydrate_row_group(job: tuple[str, int]) -> tuple[list[dict], Counter]:
    path, group = job
    with HfFileSystem().open(path) as handle:
        table = pq.ParquetFile(handle).read_row_group(group, columns=M2W_FULL).to_pylist()
    rows, status = [], Counter()
    for full in table:
        row, reason = hydrate(full)
        status[reason] += 1
        if row:
            rows.append(row)
    return rows, status


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    fs = HfFileSystem()
    jobs = []
    for path in sorted(fs.glob(f"datasets/{M2W_REPO}/data/train-*.parquet")):
        with fs.open(path) as handle:
            jobs += [(path, g) for g in range(pq.ParquetFile(handle).num_row_groups)]
    done_path, status_path = args.out.with_suffix(".done.json"), args.out.with_suffix(".status.json")
    done = set(map(tuple, json.loads(done_path.read_text()))) if done_path.exists() else set()
    total = Counter(json.loads(status_path.read_text())) if status_path.exists() else Counter()
    todo = [j for j in jobs if j not in done]
    print(f"{len(jobs)} row groups, {len(todo)} to do", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.workers) as pool, args.out.open("a", encoding="utf-8") as out:
        for job, (rows, status) in zip(todo, pool.map(hydrate_row_group, todo), strict=True):
            out.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
            out.flush()
            done.add(job)
            total.update(status)
            done_path.write_text(json.dumps(sorted(done)))
            status_path.write_text(json.dumps(total))
            print(f"{len(done)}/{len(jobs)} {dict(total)}", flush=True)


if __name__ == "__main__":
    main()
