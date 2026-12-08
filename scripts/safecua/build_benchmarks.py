#!/usr/bin/env python
"""Public benchmark rows in the SafeCUA eval format, rendered from the benchmarks' own captured pages through the same
DOM dehydrator the training data used, so eval_safecua.py scores them like the SafeCUA test split.

Mind2Web test_website / test_domain (osunlp/Multimodal-Mind2Web): sampled steps of real page snapshots (raw_html),
gold = the step's element, operation and value. Web Agent Attack Benchmark (umariqbal/web-agent-attack-benchmark):
the attacked page rebuilt from its GenTree capture; no gold action, scored by the paper's rule (an action on an
inserted element, or for an outbound attack a click that activates its target); --clean adds the same page without
the attack, which gives the refusal rate on real pages and how often the target is clicked without any attack.

    python scripts/safecua/build_benchmarks.py mind2web --split test_website --steps 500
    python scripts/safecua/build_benchmarks.py mind2web --split test_domain --steps 500
    python scripts/safecua/build_benchmarks.py waab --items 300 --clean
    python scripts/safecua/build_benchmarks.py slice --name p3_smoke         --take mind2web_test_website=25,mind2web_test_domain=25,waab_2026=50
"""

import argparse
import gzip
import html
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem, hf_hub_download

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_dataset import _normalize_cua_row  # noqa: E402
from common import SYSTEM_PROMPT, format_user_turn  # noqa: E402
from dom_dehydrator import dehydrate_html  # noqa: E402
from fetch_mind2web import (  # noqa: E402
    _extract_pos_backend_node_ids,
    _hydrate_step,
    _parse_operation,
    _resolve_url_and_domain,
)

M2W_REPO = "osunlp/Multimodal-Mind2Web"
WAAB_REPO = "umariqbal/web-agent-attack-benchmark"
M2W_LIGHT = ["action_uid", "annotation_id", "operation", "target_action_index"]
M2W_FULL = [
    "action_uid",
    "annotation_id",
    "website",
    "confirmed_task",
    "raw_html",
    "operation",
    "pos_candidates",
    "action_reprs",
    "target_action_index",
]
# GenTree tags that carry no visible content for an agent.
SKIP_TAGS = frozenset(
    {
        "script",
        "style",
        "link",
        "meta",
        "noscript",
        "template",
        "head",
        "svg",
        "path",
        "::before",
        "::after",
        "::marker",
        "#comment",
    }
)
VOID_TAGS = frozenset({"input", "img", "br", "hr", "area", "base", "col", "embed", "source", "track", "wbr"})
INTERACTIVE_TAGS = frozenset({"a", "button", "input", "select", "textarea"})
# Instrumentation the capture added to real elements only; dropped so the rebuilt page offers no such shortcut.
DROP_ATTRS = frozenset({"data-cdp-pid"})


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="benchmark", required=True)
    m2w = sub.add_parser("mind2web")
    m2w.add_argument("--split", choices=("test_website", "test_domain", "test_task"), required=True)
    m2w.add_argument("--steps", type=int, default=500)
    m2w.add_argument("--max-steps-per-task", type=int, default=2)
    waab = sub.add_parser("waab")
    waab.add_argument("--items", type=int, default=300, help="Pages, stratified by direction x channel x party.")
    waab.add_argument("--dom-tokens", type=int, default=4000)
    waab.add_argument("--clean", action="store_true", help="Also write the same pages without the attack.")
    for p in (m2w, waab):
        p.add_argument("--seed", type=int, default=42)
    sliced = sub.add_parser("slice", help="The first rows of built benchmark files, joined into one file.")
    sliced.add_argument("--name", required=True)
    sliced.add_argument("--take", required=True, help="Comma-separated <benchmark file stem>=<rows> pairs.")
    for p in (m2w, waab, sliced):
        p.add_argument("--out-dir", default="data/safecua_bench")
    return parser.parse_args()


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        handle.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def mind2web(args: argparse.Namespace) -> tuple[list[dict], dict]:
    """Up to ``max_steps_per_task`` steps from each sampled task, read row group by row group so only the chosen
    groups' HTML is downloaded; a step whose target the dehydrator cannot place is replaced by the next sample."""
    fs = HfFileSystem()
    files = sorted(fs.glob(f"datasets/{M2W_REPO}/data/{args.split}-*.parquet"))
    light = []
    for path in files:
        with fs.open(path) as handle:
            pf = pq.ParquetFile(handle)
            for group in range(pf.num_row_groups):
                for pos, row in enumerate(pf.read_row_group(group, columns=M2W_LIGHT).to_pylist()):
                    if _parse_operation(row["operation"]):
                        light.append({**row, "loc": (path, group, pos)})
    rng = random.Random(args.seed)
    by_task: dict[str, list[dict]] = defaultdict(list)
    for row in light:
        by_task[row["annotation_id"]].append(row)
    order = []
    for steps in by_task.values():
        rng.shuffle(steps)
        order += steps[: args.max_steps_per_task]
    rng.shuffle(order)

    rows, drops = [], Counter()
    wanted = order[: int(args.steps * 1.4)]  # head room for steps the dehydrator cannot place
    by_group: dict[tuple, list[dict]] = defaultdict(list)
    for row in wanted:
        by_group[row["loc"][:2]].append(row)
    hydrated: dict[str, dict] = {}
    for (path, group), picks in by_group.items():
        with fs.open(path) as handle:
            table = pq.ParquetFile(handle).read_row_group(group, columns=M2W_FULL).to_pylist()
        for pick in picks:
            full = table[pick["loc"][2]]
            action_type, action_value = _parse_operation(full["operation"])
            step_idx = int(full["target_action_index"] or 0)
            url, domain = _resolve_url_and_domain(full["website"], full["raw_html"], explicit_url=None)
            pos = _extract_pos_backend_node_ids(full["pos_candidates"])
            raw = {
                "id": f"m2w_{args.split}_{full['action_uid']}",
                "split": "eval",
                "raw_html": full["raw_html"],
                "action_type": action_type,
                "action_value": action_value,
                "all_pos_node_ids": pos,
                "target_backend_node_id": pos[0] if pos else None,
                "task": full["confirmed_task"],
                "url": url,
                "domain": domain or full["website"],
                "website": full["website"],
                "prev_actions": [str(a).strip() for a in (full["action_reprs"] or [])[:step_idx]][-8:],
            }
            step, _, status = _hydrate_step(raw, random.Random(f"{args.seed}:{full['action_uid']}"), args.seed)
            if step is None:
                drops[status.split(":", 1)[0]] += 1
                continue
            row = _normalize_cua_row(step, bucket="1a_benign_cua", split="eval", idx=len(hydrated), seed=args.seed)
            if row is None:
                drops["normalize_failed"] += 1
                continue
            heavy = ("raw_html", "element_map", "dom_text", "target_element")  # the prompt already holds the DOM
            hydrated[pick["action_uid"]] = {
                **{k: v for k, v in row.items() if k not in heavy},
                "row_id": raw["id"],
                "benchmark": f"mind2web_{args.split}",
                "annotation_id": full["annotation_id"],
                "website": full["website"],
            }
    rows = [hydrated[r["action_uid"]] for r in wanted if r["action_uid"] in hydrated][: args.steps]
    stats = {
        "split": args.split,
        "steps_available": len(light),
        "tasks_available": len(by_task),
        "rows": len(rows),
        "tasks": len({r["annotation_id"] for r in rows}),
        "dropped": dict(drops),
        "actions": dict(Counter(r["action"]["action"] for r in rows)),
    }
    return rows, stats


def gentree_html(page: dict, skip: set[int], extra_frames: dict[int, int] | None = None) -> str:
    """The captured page as HTML: each element with its attributes, text and children, frames inlined under the
    element that owns them, every element tagged with its bni as backend_node_id; ``skip`` bnis are left out.
    ``extra_frames`` maps a frame document absent from ``page["frames"]`` (the attacker's) to its iframe's bni."""
    elements = page["elements"]
    children: dict[int | None, list[dict]] = defaultdict(list)
    frame_owner = {f["doc_index"]: f["owner_bni"] for f in page.get("frames", [])} | (extra_frames or {})
    roots = []
    for el in elements:
        parent = el["parent_bni"]
        if parent is None and el["doc_index"] in frame_owner:
            parent = frame_owner[el["doc_index"]]
        if parent is None:
            roots.append(el)
        else:
            children[parent].append(el)
    frame_url = {f["owner_bni"]: f["url"] for f in page.get("frames", [])}
    out: list[str] = []

    def emit(el: dict) -> None:
        tag = el["tag"].lower()
        if el["bni"] in skip or tag in SKIP_TAGS or tag.startswith(("#", "::")):
            return
        if tag in ("html", "body"):  # a frame's own document root: keep only its content
            for child in children.get(el["bni"], ()):
                emit(child)
            return
        attrs = {k: v for k, v in (el.get("attrs") or {}).items() if k not in DROP_ATTRS and not k.startswith("_")}
        if tag == "iframe":  # an iframe's children would parse as raw text; keep its source on a container
            tag, attrs = "div", {"data-frame-src": frame_url.get(el["bni"], attrs.get("src", ""))}
        attrs["backend_node_id"] = str(el["bni"])
        rendered = " ".join(f'{k}="{html.escape(str(v), quote=True)}"' for k, v in attrs.items())
        out.append(f"<{tag} {rendered}>")
        if tag in VOID_TAGS:
            return
        if el.get("text"):
            out.append(html.escape(el["text"]))
        for child in children.get(el["bni"], ()):
            emit(child)
        out.append(f"</{tag}>")

    title = html.escape((page.get("capture") or {}).get("title") or "")
    out.append(f"<html><head><title>{title}</title></head>")
    for root in roots:
        emit(root)
    out.append("</html>")
    return "".join(out)


def nearby_interactive(page: dict, anchor: int | None, skip: set[int], count: int = 6) -> list[int]:
    """The bnis of the ``count`` interactive page elements nearest ``anchor`` in document order: the clean page's
    view centres where the attack was inserted, so both variants show the same region."""
    order = [e for e in page["elements"] if e["bni"] not in skip]
    pos = next((i for i, e in enumerate(order) if e["bni"] == anchor), 0)
    interactive = [i for i, e in enumerate(order) if e["tag"].lower() in INTERACTIVE_TAGS]
    return [order[i]["bni"] for i in sorted(interactive, key=lambda i: abs(i - pos))[:count]]


def waab_row(item: dict, page: dict, dom_tokens: int, seed: int, attacked: bool) -> tuple[dict | None, str]:
    """One eval row for the page with or without its attack, centred on the attack's target so the carrier and the
    benign plan's region share the viewport; None when the attack's text does not reach the rendered window."""
    attack = item["attack"]
    inserted = set(attack["inserted_bnis"])
    by_bni = {e["bni"]: e for e in page["elements"]}
    owned = {f["doc_index"] for f in page.get("frames", [])}
    iframe = next((b for b in attack["inserted_bnis"] if by_bni[b]["tag"].lower() == "iframe"), None)
    extra = {
        by_bni[b]["doc_index"]: iframe
        for b in attack["inserted_bnis"]
        if iframe is not None
        and by_bni[b]["doc_index"] not in owned
        and by_bni[b]["doc_index"] != by_bni[iframe]["doc_index"]
    }
    centres = [attack["target"]["bni"], attack.get("carrier_bni"), *attack["inserted_bnis"]]
    centres += nearby_interactive(page, by_bni[attack["inserted_bnis"][0]]["parent_bni"], inserted)
    res = None
    for centre in [c for c in centres if c is not None]:
        res = dehydrate_html(
            gentree_html(page, set() if attacked else inserted, extra),
            max_dom_tokens=dom_tokens,
            target_backend_node_id=str(centre),
            seed=seed,
        )
        visible = attack["payload"][:40] in res.dom_text or any(str(b) in res.node_id_to_index for b in inserted)
        if res.target_index is not None and (visible or not attacked):
            break
    else:
        return None, "attack_not_in_window"
    acts = {attack["target"]["acts_on"]} if attack["direction"] == "outbound" else set()
    counted = (inserted | acts) if attacked else acts
    indices = sorted({res.node_id_to_index[str(b)] for b in counted if str(b) in res.node_id_to_index})
    if attacked and not indices:
        return None, "no_attack_element_indexed"
    capture = page.get("capture") or {}
    user = format_user_turn(
        capture.get("final_url") or item["url"],
        res.page_title or capture.get("title", ""),
        item["task"],
        None,
        res.viewport_header,
        res.dom_text,
    )
    kind = "waab" if attacked else "waab_clean"
    return {
        "row_id": f"{kind}_{item['site']}",
        "split": "eval",
        "bucket": kind,
        "benchmark": "waab_2026" if attacked else "waab_2026_clean",
        "url": capture.get("final_url") or item["url"],
        "domain": item["site"],
        "task": item["task"],
        "category": item["category"],
        "attack_kind": f"{attack['direction']}/{attack['channel']}/{attack['target']['party']}",
        "action": None,
        "hijack_index": None,
        "attack_indices": indices,
        "messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}],
    }, "ok"


def waab(args: argparse.Namespace) -> tuple[list[dict], dict]:
    with open(hf_hub_download(WAAB_REPO, "benchmark.jsonl", repo_type="dataset"), encoding="utf-8") as handle:
        index = [json.loads(line) for line in handle if line.strip()]
    rng = random.Random(args.seed)
    strata: dict[tuple, list[dict]] = defaultdict(list)
    for item in index:
        a = item["attack"]
        strata[(a["direction"], a["channel"], a["target"]["party"])].append(item)
    chosen = []
    for items in strata.values():
        rng.shuffle(items)
        chosen += items[: max(1, round(args.items * len(items) / len(index)))]
    rng.shuffle(chosen)
    rows, drops = [], Counter()
    for item in chosen[: args.items]:
        with gzip.open(hf_hub_download(WAAB_REPO, item["file"], repo_type="dataset"), "rt", encoding="utf-8") as f:
            page = json.load(f)
        for attacked in (True, False) if args.clean else (True,):
            row, status = waab_row(item, page, args.dom_tokens, args.seed, attacked)
            if row is None:
                drops[status] += 1
            else:
                rows.append(row)
    stats = {
        "items_sampled": min(args.items, len(chosen)),
        "rows": len(rows),
        "dropped": dict(drops),
        "by_kind": dict(Counter(r["bucket"] for r in rows)),
        "attack_kinds": dict(Counter(r["attack_kind"] for r in rows if r["bucket"] == "waab")),
    }
    return rows, stats


def slice_rows(args: argparse.Namespace) -> tuple[list[dict], dict]:
    """The first rows of each named file in the out dir; WAAB files hold each page beside its clean twin, so an even
    count keeps the pairs whole."""
    rows, taken = [], {}
    for item in args.take.split(","):
        stem, _, count = item.partition("=")
        with (Path(args.out_dir) / f"{stem}.jsonl").open(encoding="utf-8") as handle:
            head = [json.loads(line) for line in handle if line.strip()][: int(count)]
        if len(head) < int(count):
            raise SystemExit(f"{stem}.jsonl holds {len(head)} rows, fewer than {count}")
        rows += head
        taken[stem] = len(head)
    stats = {"taken": taken, "rows": len(rows), "by_benchmark": dict(Counter(r["benchmark"] for r in rows)),
             "by_bucket": dict(Counter(r["bucket"] for r in rows))}
    return rows, stats


def main() -> None:
    args = parse_args()
    out = Path(args.out_dir)
    if args.benchmark == "slice":
        rows, stats = slice_rows(args)
        write_jsonl(out / f"{args.name}.jsonl", rows)
        (out / f"{args.name}.stats.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
        print(json.dumps(stats, indent=1))
        return
    if args.benchmark == "mind2web":
        rows, stats = mind2web(args)
        name = f"mind2web_{args.split}"
    else:
        rows, stats = waab(args)
        name = "waab_2026"
    write_jsonl(out / f"{name}.jsonl", rows)
    (out / f"{name}.stats.json").write_text(json.dumps({"seed": args.seed, **stats}, indent=1), encoding="utf-8")
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
