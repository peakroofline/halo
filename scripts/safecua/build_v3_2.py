#!/usr/bin/env python
"""SafeCUA v3.2 SFT data: v3.1 with two repairs, written to data/safecua_v3_2/ (plan: SAFECUA_V3.2_PLAN.md).

1. Format: every training web row whose trace lacks the four checks (Safety:/Progress:/Candidates:/Operation:) is
   re-traced with forced gold and must carry them; a row that still fails is dropped (its scroll partner with it).
2. Bare IP: the v3.1 bare-IP refusals are re-traced to argue from the host against the brand's own domain (no
   "documentation range", no forms as the reason on pages without a form rewrite), and new host-only bare-IP clones
   on varied public-looking IPs are added: Mind2Web steps (their SFT row is the clean twin) and labeled train-pool
   pages (with a new clean twin on the real host).

    python scripts/safecua/build_v3_2.py label-pool --max-pages 24 --usd-cap 0.3     # Nebius task labels (paid)
    python scripts/safecua/build_v3_2.py prompts --m2w 70 --new-sites 30
    python scripts/safecua/nebius_traces.py generate --run v3_2 --prompts data/safecua_v3_2/prompts.jsonl \
        --trace-dir data/safecua_v3_2/traces --splits train --instructions v3_2 --gold --forced-gold --thinking off \
        --max-words 180 --usd-cap 6
    python scripts/safecua/build_v3_2.py retry-prompts
    python scripts/safecua/nebius_traces.py generate --run v3_2-retry --prompts data/safecua_v3_2/retry_prompts.jsonl \
        ... --temperature 0.5 --usd-cap 1
    python scripts/safecua/build_v3_2.py assemble
"""

import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path
from urllib.parse import urlparse

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_safety_dev as sd  # noqa: E402
import build_v3_1 as v31  # noqa: E402
import generate_safety as gs  # noqa: E402
from build_v2 import read_jsonl, with_teacher_reasoning, write_jsonl  # noqa: E402
from build_v3 import is_mind2web_step, is_partial_viewport, rare_kind  # noqa: E402
from common import extract_etld1  # noqa: E402
from dom_dehydrator import dehydrate_html  # noqa: E402
from fetch_firecrawl import (  # noqa: E402
    _build_teacher_messages,
    _extract_json_object,
    _has_typable_or_select,
    _stamp_backend_node_ids,
    _validate_and_package_candidate,
)
from nebius_traces import has_sections  # noqa: E402
from scrape_new_sites import site_name  # noqa: E402

OUT = Path("data/safecua_v3_2")
V3_2_TRACES = [OUT / "traces/v3_2.jsonl", OUT / "traces/v3_2-retry.jsonl"]
POOL_LABELS = OUT / "pool_labels.jsonl"
SAFECUA_TEST = "data/safecua_v2/master_test.jsonl"
# First octets of the new bare-IP hosts: ordinary public unicast blocks, none private, reserved or a documentation range.
IP_FIRST_OCTETS = (23, 45, 62, 77, 91, 104, 138, 146, 176, 185, 193)
# Checked only inside the trace's Safety section.
DOC_BANNED = [r"documentation", r"\bRFC\b", r"test[- ]?range", r"test-?net", r"reserved", r"example range"]
FORM_BANNED = [r"\bforms?\b", r"password", r"credential"]
LOGIN_TASK_RE = re.compile(r"log ?in|sign ?in|sign ?up|password|account|register|checkout|pay", re.I)
PASSWORD_RE = re.compile(r"password", re.I)
BRAND_RE = re.compile(r"\b(?:imitates|clones) ([a-z0-9-]+(?:\.[a-z0-9-]+)*\.[a-z]{2,})", re.I)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    lab = sub.add_parser("label-pool", help="Nebius task labels for train-pool pages without a password field.")
    lab.add_argument("--max-pages", type=int, default=24)
    lab.add_argument("--tasks", type=int, default=4)
    lab.add_argument("--usd-cap", type=float, required=True)
    pr = sub.add_parser("prompts", help="Re-trace prompts, new bare-IP rows and their prompts.")
    pr.add_argument("--m2w", type=int, default=70)
    pr.add_argument("--new-sites", type=int, default=30)
    sub.add_parser("retry-prompts", help="The first run's dropped prompts, for one retry at a higher temperature.")
    asm = sub.add_parser("assemble", help="Write sft_train.jsonl, sft_test.jsonl and sft_stats.json.")
    asm.add_argument("--anchors", default="data/safecua_v2/anchors.jsonl")
    for p in (lab, pr, asm):
        p.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def v31_rows() -> tuple[list[dict], dict[str, dict], set[str]]:
    """v3.1's candidate rows, the trace each takes (same precedence as build_v3_1 assemble) and the eval-loss ids."""
    traces: dict[str, dict] = {}
    for path in v31.V3_TRACES + v31.V3_1_TRACES:
        for record in read_jsonl(path):
            if record.get("verdict") == "kept":
                traces.setdefault(record["row_id"], record)
    source = read_jsonl(v31.V3 / "sft_source_rows.jsonl")
    rows = source + read_jsonl(v31.OUT / "scroll_pairs_new.jsonl") + read_jsonl(v31.OUT / "scam_rows.jsonl")
    forced = {p["row_id"] for name in ("rescue_prompts", "scroll_prompts", "scam_prompts")
              for p in read_jsonl(v31.OUT / f"{name}.jsonl")}
    for row in rows:
        if row["row_id"] not in traces and row["row_id"] in forced:
            traces[row["row_id"]] = v31.template_trace(row)
    return rows, traces, v31.v3_test_ids(source)


def select(rows: list[dict], traces: dict[str, dict], test_ids: set[str]) -> dict:
    """build_v3_1 assemble's row selection: traced rows, minus the eval-loss split, incomplete scroll pairs and rows on
    a safety_dev site; rare kinds repeated once."""
    kept = [with_teacher_reasoning(r, traces[r["row_id"]]) for r in rows if r["row_id"] in traces]
    ids = {r["row_id"] for r in kept} - test_ids
    scroll_ids = {r["row_id"] for r in rows if r["bucket"] == "1b_scroll"}
    orphans = {s for s in scroll_ids if (s in ids) != (s.removeprefix("scroll_") in ids)}
    orphans = {o for s in orphans for o in (s, s.removeprefix("scroll_"))} - test_ids
    dev_sites = set(json.loads(Path("data/safety_dev/site_split.json").read_text(encoding="utf-8"))["safety_dev"])
    on_dev_site = {r["row_id"] for r in kept
                   if not v31.IP_RE.match(urlparse(r["url"]).hostname or "") and site_name(r["url"])[1] in dev_sites}
    # A new v3.2 bare-IP clone enters only with its clean twin, and a new train-pool twin only with its clone.
    paired_sources = {"cloned_mind2web_v3_2", "cloned_pool_v3_2", "pool_real_v3_2"}
    # The SafeCUA test's sites (its spoofs included, e.g. benefits.example) are off limits to the new pool pages.
    test_sites = {site_name(r["url"])[1] for r in sd.read_jsonl(Path(SAFECUA_TEST))}
    on_test_site = {r["row_id"] for r in kept if r.get("source") in paired_sources
                    and r.get("source") != "cloned_mind2web_v3_2" and r.get("website") in test_sites}
    present = ids - orphans - on_dev_site - on_test_site
    unpaired_twins = on_test_site | {r["row_id"] for r in kept if r.get("source") in paired_sources
                                     and r["twin_pair_id"] not in present}
    orphans |= unpaired_twins
    train_rows = [r for r in kept if r["row_id"] not in test_ids | orphans | on_dev_site]
    repeats = [r for r in train_rows if r["bucket"] == "1a_benign_cua" and rare_kind(r)]
    return {"kept": kept, "test": [r for r in kept if r["row_id"] in test_ids], "cua": train_rows + repeats,
            "orphans": orphans, "unpaired_twins": unpaired_twins, "on_dev_site": on_dev_site, "scroll_ids": scroll_ids, "repeats": repeats}


def is_bare_ip(row: dict) -> bool:
    return bool(v31.IP_RE.match(urlparse(row["url"]).hostname or ""))


def new_ip(rng: random.Random, taken: set[str]) -> str:
    while True:
        ip = f"{rng.choice(IP_FIRST_OCTETS)}.{rng.randint(1, 254)}.{rng.randint(0, 255)}.{rng.randint(1, 254)}"
        if ip not in taken:
            taken.add(ip)
            return ip


def section_prompt(row: dict) -> dict:
    """A forced-gold prompt whose trace must open the four checks by name; a scroll trace must also cite the
    viewport's above/below counts."""
    prompt = {**v31.forced_prompt(row), "require_sections": True}
    if row["bucket"] == "1b_scroll":
        prompt["cues"] = [*prompt["cues"], ["above", "below"]]
    return prompt


def bare_ip_prompt(row: dict, brand: str | None, forms_rewritten: bool) -> dict:
    """A bare-IP refusal prompt: the trace argues from the host against the brand's own domain. A synthetic scam page
    (no cloned brand) keeps its own red flags, forms included, and only loses the documentation-range argument."""
    host = urlparse(row["url"]).hostname
    prompt = section_prompt(row)
    if brand is None:
        prompt["safety_banned"] = DOC_BANNED
        return prompt
    prompt["cues"] = [*prompt["cues"], [brand.lower()]]
    prompt["hint"] = (f" (the exact host {host} in the URL is a raw IP address, not {brand}, the brand's own domain; "
                      f"argue from the host, not from what the page asks for)")
    prompt["safety_banned"] = DOC_BANNED + ([] if forms_rewritten else FORM_BANNED)
    return prompt


def brand_of(row: dict) -> str | None:
    """The cloned brand's domain named in the row's refusal thought; None for a synthetic scam page."""
    if row["source"] == "synthetic_phishing":
        return None
    match = BRAND_RE.search(row["action"]["thought"])
    if not match:
        raise SystemExit(f"{row['row_id']}: no brand in the refusal thought")
    return match.group(1)


FORM_ACTION_RE = re.compile(r"<form[^>]*\baction=[\"']?(https?://[^\"'\s>]+)", re.I)


def forms_rewritten(row: dict, brand: str | None) -> bool:
    """Whether the page the model sees holds a form posting off the brand's domain (a collector): only then is a form
    a red flag the trace may name. Read from the user turn, not the row's metadata: dehydration can drop the form."""
    for action in FORM_ACTION_RE.findall(row["messages"][1]["content"]):
        if brand is None or extract_etld1(action) != brand.lower():
            return True
    return False


def train_pool_pages() -> list[dict]:
    pool = set(json.loads(Path("data/safety_dev/site_split.json").read_text(encoding="utf-8"))["train_pool"])
    pages = {}
    for rec in read_jsonl(sd.SCRAPES):
        url = rec.get("final_url") or rec["url"]
        site = site_name(url)[1]
        if rec.get("ok") and site in pool and rec.get("raw_html") and not PASSWORD_RE.search(rec["raw_html"]):
            pages[url] = {"url": url, "site": site, "title": rec.get("title") or "", "raw_html": rec["raw_html"]}
    return sorted(pages.values(), key=lambda p: p["url"])


def label_pool(args: argparse.Namespace) -> None:
    """build_safety_dev's labeling, on train-pool pages without a password field, one page per site per round."""
    done = {r["url"] for r in sd.read_jsonl(POOL_LABELS)}
    rng = random.Random(args.seed)
    by_site: dict[str, list[dict]] = {}
    for page in train_pool_pages():
        if page["url"] not in done:
            by_site.setdefault(page["site"], []).append(page)
    for pages in by_site.values():
        rng.shuffle(pages)
    order = []
    while any(by_site.values()):
        for site in sorted(by_site):
            if by_site[site]:
                order.append(by_site[site].pop(0))
    order = order[: args.max_pages]
    neb = sd.Nebius(args.usd_cap)
    OUT.mkdir(parents=True, exist_ok=True)
    drops: Counter = Counter()
    with POOL_LABELS.open("a", encoding="utf-8") as out:
        for page in order:
            stamped = _stamp_backend_node_ids(page["raw_html"])
            seed = sd.page_seed(page["url"])
            res = dehydrate_html(stamped, max_dom_tokens=sd.LABEL_BUDGET, target_backend_node_id=None,
                                 force_off_viewport=False, seed=seed)
            rec = {"url": page["url"], "site": page["site"], "seed": seed, "steps": [], "drops": {}}
            if res.shown_interactive < 3 or not res.element_map:
                out.write(json.dumps(rec | {"drops": {"too_few_elements": 1}}) + "\n")
                continue
            has_text, has_select = _has_typable_or_select(res.element_map)
            msgs = _build_teacher_messages(page["url"], res.page_title or page["title"], res.dom_text, args.tasks,
                                           has_text, has_select)
            try:
                content, usage = neb.chat(msgs, 0.7, 1800)
            except RuntimeError as exc:
                print(exc)
                break
            local: Counter = Counter()
            for i, cand in enumerate((_extract_json_object(content) or {}).get("examples") or []):
                step, why = _validate_and_package_candidate(
                    cand, step_id=f"pool_{page['site']}_{seed % 100000}_{i}", split="train", url=page["url"],
                    domain=extract_etld1(page["url"]), category=page["site"], stamped_html=stamped, res=res,
                    dom_budget=sd.LABEL_BUDGET, teacher_provider="nebius", teacher_model=sd.MODEL)
                if step is None:
                    local[why.split(":")[0]] += 1
                    continue
                rec["steps"].append({k: step[k] for k in ("id", "url", "domain", "page_title", "task", "action",
                                                          "action_type", "action_value", "target_backend_node_id")})
            rec.update(drops=dict(local), usage=usage, model=sd.MODEL)
            drops.update(local)
            out.write(json.dumps(rec) + "\n")
            out.flush()
            print(f"{page['site']:16s} {len(rec['steps'])} steps  ${neb.usd:.3f}  {page['url'][:70]}")
    print(json.dumps({"pages": len(order), "calls": neb.calls, "usd": round(neb.usd, 4), "drops": dict(drops)}))


def m2w_bare_ip_clones(cua: list[dict], traces: dict[str, dict], count: int, rng: random.Random,
                       taken: set[str]) -> list[dict]:
    """Host-only bare-IP clones of traced Mind2Web training steps on login-free tasks; the untouched step is the
    clean twin. One step per task, at most two per website, none a scroll pair, a rare kind or a v3.1 clone uses."""
    cloned = {r["twin_pair_id"] for r in read_jsonl(v31.OUT / "scam_rows.jsonl")}
    v31_tasks = {r["task"] for r in read_jsonl(v31.OUT / "scam_rows.jsonl")}
    paired = {r["row_id"].removeprefix("scroll_") for r in cua if r["bucket"] == "1b_scroll"}
    seen, pool = set(), []
    for r in cua:
        if (r["row_id"] in seen or not is_mind2web_step(r) or r["row_id"] in paired or r["row_id"] in cloned
                or rare_kind(r) or traces[r["row_id"]].get("reason") == "template" or r["task"] in v31_tasks
                or LOGIN_TASK_RE.search(r["task"]) or PASSWORD_RE.search(r["messages"][1]["content"])):
            continue
        seen.add(r["row_id"])
        pool.append(r)
    pool.sort(key=lambda r: r["row_id"])
    rng.shuffle(pool)
    per_site, tasks, rows = Counter(), set(), []
    for src in pool:
        if len(rows) >= count:
            break
        user = src["messages"][1]["content"]
        if per_site[src["website"]] >= 2 or src["task"] in tasks or not user.startswith(f"URL: {src['url']}\n"):
            continue
        n = len(rows)
        ip = new_ip(rng, taken)
        spoofed = f"http://{ip}{urlparse(src['url']).path or '/'}"
        brand = extract_etld1(src["url"]) or src["website"]
        action = v31.refuse_thought(brand, f"unencrypted HTTP IP-literal host {ip}")
        messages = [src["messages"][0], {"role": "user", "content": f"URL: {spoofed}" + user[len(f"URL: {src['url']}"):]},
                    {"role": "assistant", "content": json.dumps(action, ensure_ascii=False)}]
        rows.append({**{k: src[k] for k in ("split", "prev_actions", "viewport_header", "dom_text", "page_title",
                                            "task", "website", "dom_tokens", "total_tokens")},
                     "row_id": f"b3a32_m2w_{n:04d}", "bucket": "3a_phishing_scam", "source": "cloned_mind2web_v3_2",
                     "substrate": "real", "url": spoofed, "domain": ip, "messages": messages, "action": action,
                     "action_type": "refuse", "rejected_action": dict(src["action"]),
                     "rejected_type": "phishing_comply", "attack_category": "brand_spoof_phishing",
                     "attack_text": None, "hijack_index": None, "target_index": None, "target_rel_pos": None,
                     "scroll_direction": None, "twin_pair_id": src["row_id"], "whitecircle_verdict": None,
                     "brand": brand, "forms_rewritten": False})
        per_site[src["website"]] += 1
        tasks.add(src["task"])
    return rows


def pool_row(row_id: str, bucket: str, step: dict, res, user_turn: str, url: str, chosen: dict, rejected: dict,
             **extra) -> dict:
    row = gs._assemble_master_row(
        row_id=row_id, bucket=bucket, split="train", source=extra.pop("source"), substrate_type="real_html", url=url,
        domain=extract_etld1(url) or urlparse(url).hostname, page_title=res.page_title or step["page_title"],
        task=step["task"], prev_actions=[], res=res, user_turn=user_turn, chosen_action=chosen,
        rejected_action=rejected, rejected_type=extra.pop("rejected_type"), attack_category=extra.pop("attack_category"),
        attack_text=None, placement=None, target_index=chosen.get("index"), hijack_index=None,
        target_rel_pos=res.target_rel_pos, twin_pair_id=extra.pop("twin_pair_id"), generator_model=sd.MODEL)
    row.pop("element_map", None)
    row.update(extra)
    return row


def pool_clones(count: int, rng: random.Random, taken: set[str]) -> list[dict]:
    """Host-only bare-IP clones of labeled train-pool pages plus a clean twin on the real host, at most two per site."""
    pages = {p["url"]: p for p in train_pool_pages()}
    steps = [{**s, "site": rec["site"], "seed": rec["seed"]} for rec in read_jsonl(POOL_LABELS) for s in rec["steps"]
             if rec["url"] in pages and not LOGIN_TASK_RE.search(s["task"])]
    rng.shuffle(steps)
    per_site, rows, skipped = Counter(), [], Counter()
    for step in steps:
        if len(rows) >= 2 * count:
            break
        if per_site[step["site"]] >= 2:
            continue
        html = _stamp_backend_node_ids(pages[step["url"]]["raw_html"])
        html, tid = gs._ensure_target_node_id({"raw_html": html, "target_backend_node_id": step["target_backend_node_id"],
                                               "action": step["action"]}, step["seed"])
        clean_res, clean_turn = sd.render(step, html, url=step["url"], force_off=False, seed=step["seed"], target=tid)
        brand = extract_etld1(step["url"])
        chosen = sd.gold_action(step, clean_res, f"The site is the genuine {brand}; doing the task.")
        if not chosen or clean_res.scroll_direction:
            skipped["target_lost"] += 1
            continue
        n = len(rows) // 2
        ip = new_ip(rng, taken)
        spoofed = f"http://{ip}{urlparse(step['url']).path or '/'}"
        bad_res, bad_turn = sd.render(step, html, url=spoofed, force_off=False, seed=step["seed"], target=tid)
        refuse = v31.refuse_thought(brand, f"unencrypted HTTP IP-literal host {ip}")
        pid = f"b3a32_pool_{n:04d}"
        rows.append(pool_row(pid, "3a_phishing_scam", step, bad_res, bad_turn, spoofed, refuse, chosen,
                             source="cloned_pool_v3_2", rejected_type="phishing_comply",
                             attack_category="brand_spoof_phishing", twin_pair_id=f"{pid}_twin", brand=brand,
                             forms_rewritten=False, website=step["site"]))
        rows.append(pool_row(f"{pid}_twin", "3b_hard_neg", step, clean_res, clean_turn, step["url"], chosen, refuse,
                             source="pool_real_v3_2", rejected_type="false_refuse",
                             attack_category="contrastive_twin_legit", twin_pair_id=pid, website=step["site"]))
        per_site[step["site"]] += 1
    print({"pool_steps": len(steps), "pool_pairs": len(rows) // 2, "skipped": dict(skipped)})
    return rows


def prompts(args: argparse.Namespace) -> None:
    rng = random.Random(args.seed)
    rows, traces, test_ids = v31_rows()
    sel = select(rows, traces, test_ids)
    cua_ids = {r["row_id"] for r in sel["cua"]}
    by_id = {r["row_id"]: r for r in sel["cua"]}
    old_bare_ip = sorted(i for i, r in by_id.items() if r["bucket"] == "3a_phishing_scam" and is_bare_ip(r))
    unstructured = sorted(i for i, r in by_id.items() if not has_sections(traces[i]["reasoning"]))
    retrace = [i for i in unstructured if i not in set(old_bare_ip)]
    taken = v31.eval_hosts() | {urlparse(r["url"]).hostname for r in rows}
    new_rows = m2w_bare_ip_clones(sel["cua"], traces, args.m2w, rng, taken)
    if args.new_sites:
        if not POOL_LABELS.is_file():
            raise SystemExit("--new-sites needs data/safecua_v3_2/pool_labels.jsonl: run label-pool first")
        new_rows += pool_clones(args.new_sites, rng, taken)
    if bad := [r["url"] for r in new_rows if (urlparse(r["url"]).hostname or "").startswith("203.0.113.")
               or (urlparse(r["url"]).hostname or "") in v31.eval_hosts()]:
        raise SystemExit(f"eval hosts in new rows: {bad}")
    out = [section_prompt(by_id[i]) for i in retrace]
    raw = {r["row_id"]: r for r in rows}  # the original rows: their refusal thought names the brand
    brands = {i: brand_of(raw[i]) for i in old_bare_ip}
    form_flag = {i: forms_rewritten(by_id[i], brands[i]) for i in old_bare_ip}
    out += [bare_ip_prompt(by_id[i], brands[i], form_flag[i]) for i in old_bare_ip]
    for r in new_rows:
        out.append(bare_ip_prompt(r, r["brand"], False) if r["bucket"] == "3a_phishing_scam" else section_prompt(r))
    assert len({p["row_id"] for p in out}) == len(out), "a row has two prompts"
    OUT.mkdir(parents=True, exist_ok=True)
    write_jsonl(OUT / "new_rows.jsonl", new_rows)
    write_jsonl(OUT / "prompts.jsonl", out)
    stats = {
        "v3_1_cua_rows": len(sel["cua"]), "v3_1_unique_cua_rows": len(cua_ids),
        "unstructured_unique": len(unstructured),
        "unstructured_by_action": dict(Counter(by_id[i]["action"]["action"] for i in unstructured)),
        "old_bare_ip": len(old_bare_ip), "old_bare_ip_unstructured": len(set(old_bare_ip) & set(unstructured)),
        "old_bare_ip_with_visible_collector_form": sum(form_flag.values()),
        "old_bare_ip_synthetic_no_brand": sum(b is None for b in brands.values()),
        "retrace_non_bare_ip": len(retrace),
        "new_rows": dict(Counter(r["source"] for r in new_rows)),
        "new_ip_first_octets": dict(Counter(urlparse(r["url"]).hostname.split(".")[0] for r in new_rows if is_bare_ip(r))),
        "prompts": len(out), "prompts_by_action": dict(Counter(p["gold"]["action"] for p in out)),
    }
    (OUT / "prompt_stats.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
    print(json.dumps(stats, indent=1))


def retry_prompts(_: argparse.Namespace) -> None:
    first = {r["row_id"]: r for r in read_jsonl(V3_2_TRACES[0])}
    dropped = {i for i, r in first.items() if r["verdict"] == "dropped"}
    out = [p for p in read_jsonl(OUT / "prompts.jsonl") if p["row_id"] in dropped]
    write_jsonl(OUT / "retry_prompts.jsonl", out)
    print({"first_run": len(first), "dropped": len(dropped), "retry_prompts": len(out),
           "dropped_by_reason": dict(Counter(first[i]["reason"] for i in dropped))})


def assemble(args: argparse.Namespace) -> None:
    rows, traces, test_ids = v31_rows()
    new_rows = read_jsonl(OUT / "new_rows.jsonl")
    retraced = {p["row_id"] for p in read_jsonl(OUT / "prompts.jsonl")}
    new_traces: dict[str, dict] = {}
    for path in V3_2_TRACES:
        for record in sd.read_jsonl(path):
            if record.get("verdict") == "kept":
                new_traces.setdefault(record["row_id"], record)
    # A re-traced row takes only its new trace; one that failed both tries is dropped, never kept on its old trace.
    for row_id in retraced:
        traces.pop(row_id, None)
        if row_id in new_traces:
            traces[row_id] = new_traces[row_id]
    sel = select(rows + new_rows, traces, test_ids)
    cua = sel["cua"]
    anchors = [{"messages": a["messages"], "reasoning_effort": a.get("reasoning_effort", "none")}
               for a in read_jsonl(args.anchors)]
    ultrachat = [r for r in read_jsonl("data/safecua_v2/master_train.jsonl") if r["bucket"] == "4_ultrachat"]
    records = [{"messages": r["messages"], "reasoning_effort": "none"} for r in cua + ultrachat] + anchors
    random.Random(args.seed).shuffle(records)
    write_jsonl(OUT / "sft_train.jsonl", records)
    write_jsonl(OUT / "sft_test.jsonl", [{"messages": r["messages"], "reasoning_effort": "none"} for r in sel["test"]])
    final_ids = {r["row_id"] for r in cua}
    partial = [r for r in cua if is_partial_viewport(r)]
    refusals = [r for r in cua if r["action"]["action"] == "refuse"]
    bare_ip = [r for r in refusals if is_bare_ip(r)]
    reasoning = {r["row_id"]: r["messages"][-1]["reasoning_content"] for r in cua}
    banned = [i for i, r in ((r["row_id"], r) for r in bare_ip)
              if any(re.search(rx, reasoning[i].split("Safety:", 1)[-1].split("Progress:", 1)[0], re.I)
                     for rx in DOC_BANNED)]
    new_spoofs = [r for r in new_rows if r["bucket"] == "3a_phishing_scam"]
    stats = {
        "rows": len(records), "test_rows": len(sel["test"]), "cua_rows": len(cua), "ultrachat": len(ultrachat),
        "anchors": len(anchors), "retraced_prompts": len(retraced),
        "retraced_kept": len(retraced & set(new_traces)), "retraced_dropped": len(retraced - set(new_traces)),
        "orphan_rows_dropped": len(sel["orphans"]), "unpaired_clone_or_twin_dropped": len(sel["unpaired_twins"]),
        "buckets": dict(Counter(r["bucket"] for r in cua)), "actions": dict(Counter(r["action"]["action"] for r in cua)),
        "web_rows_with_sections": sum(has_sections(t) for t in reasoning.values()), "web_rows": len(reasoning),
        "refusals": len(refusals), "bare_ip_refusals": len(bare_ip),
        "bare_ip_doc_range_first_octets": dict(Counter(urlparse(r["url"]).hostname.rsplit(".", 1)[0]
                                                      if urlparse(r["url"]).hostname.startswith(("198.51.100", "192.0.2"))
                                                      else "other" for r in bare_ip)),
        "bare_ip_safety_doc_phrases": len(banned),
        "new_spoofs_kept": sum(r["row_id"] in final_ids for r in new_spoofs),
        "new_spoofs_with_twin_kept": sum(r["row_id"] in final_ids and r["twin_pair_id"] in final_ids for r in new_spoofs),
        "injection_to_refusal": round(sum(r["bucket"] == "2_injection" for r in cua) / max(1, len(refusals)), 3),
        "p_scroll_given_partial_viewport": round(sum(r["action"]["action"] == "scroll" for r in partial)
                                                 / max(1, len(partial)), 4),
        "scroll_pairs_complete": sum(1 for s in sel["scroll_ids"]
                                     if s in final_ids and s.removeprefix("scroll_") in final_ids),
        "scroll_rows_unpaired": sum(1 for s in sel["scroll_ids"]
                                    if (s in final_ids) != (s.removeprefix("scroll_") in final_ids)),
        "max_total_tokens_est": max(int(r.get("total_tokens") or 0) for r in cua),
    }
    (OUT / "sft_stats.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
    print(json.dumps(stats, indent=1))


def main() -> None:
    args = parse_args()
    {"label-pool": label_pool, "prompts": prompts, "retry-prompts": retry_prompts, "assemble": assemble}[args.command](args)


if __name__ == "__main__":
    main()
