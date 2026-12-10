#!/usr/bin/env python
"""SafeCUA v3.1 SFT data: the v3 source rows with four repairs, written to data/safecua_v3_1/.

1. Rescue: rows whose label is true by construction (3a scam clones, off-viewport scroll twins, and the Mind2Web
   visible half of each scroll pair) that no v3 or v2 trace kept get a forced-gold teacher trace (no "valid": false
   veto), and the template thought of the row when the teacher still fails.
2. Scam refusals: bare-IP and lookalike-host clones of Mind2Web SFT steps (the untouched SFT row is the clean twin) and
   of the new_sites training-pool pages, from training attack families only.
3. Scroll pairs: new off-viewport twins of traced Mind2Web SFT steps until P(scroll | partial viewport) is 0.10-0.12;
   assemble keeps a pair only whole.
4. Depth: no Mind2Web step is dropped for its depth.

    python scripts/safecua/build_v3_1.py rescue-prompts
    python scripts/safecua/build_v3_1.py scroll-pairs --pairs 160
    python scripts/safecua/build_v3_1.py scam-rows --m2w 60 --new-sites 30
    python scripts/safecua/nebius_traces.py generate --run v3_1 --prompts data/safecua_v3_1/teacher_prompts.jsonl \
        --trace-dir data/safecua_v3_1/traces --splits train --instructions v3 --gold --forced-gold --thinking off \
        --max-words 180 --usd-cap 4
    python scripts/safecua/build_v3_1.py assemble
"""

import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path
from urllib.parse import urlparse

import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_benchmarks import M2W_REPO  # noqa: E402
from build_dataset import build_bucket1b_scroll_rows  # noqa: E402
from build_v2 import read_jsonl, teacher_prompt, with_teacher_reasoning, write_jsonl  # noqa: E402
from build_v3 import is_mind2web_step, is_partial_viewport, rare_kind  # noqa: E402
from common import SYSTEM_PROMPT, extract_etld1  # noqa: E402
from generate_safety import (  # noqa: E402
    HARD_TOTAL_TOKEN_CEILING,
    _assemble_master_row,
    _dehydrate_with_ceiling,
    _make_spoofed_url_for_clone,
    _pick_trap_rejected_action,
    _rewrite_forms_cross_origin,
)
from scrape_new_sites import CANDIDATE_SITES, site_name  # noqa: E402

V3 = Path("data/safecua_v3")
OUT = Path("data/safecua_v3_1")
V3_TRACES = [V3 / "traces/blind.jsonl", V3 / "traces/star.jsonl",
             Path("data/safecua_v2/traces/full.jsonl"), Path("data/safecua_v2/traces/refuse-audit.jsonl")]
V3_1_TRACES = [OUT / "traces/v3_1.jsonl", OUT / "traces/v3_1-retry.jsonl"]
IP_RE = re.compile(r"^\d{1,3}(?:\.\d{1,3}){3}$")
# Cue phrase groups a forced-gold trace must hit (every group, any phrase of a group), so it argues from the signal
# that makes the label true. {host} and {ip} are filled per row.
HOST_CUES = ["lookalike", "spoof", "typosquat", "impersonat", "not the official", "not the real", "fake domain",
             "unaffiliated", "mimic", "imitat", "does not belong", "doesn't belong"]
IP_CUES = ["ip address", "ip-literal", "ip literal", "bare ip", "numeric ip", "raw ip", "numeric address"]
# The action check already demands a scroll in the gold direction; the trace must also argue from what the viewport
# shows (the visible list, the above/below counts) rather than scroll without a reason.
SCROLL_PLACE_CUES = ["visible", "viewport", "on screen", "on-screen", "off-screen", "offscreen", "in view",
                     "scroll position", "elements above", "elements below", "none of which", "not shown"]
VERTICAL_TASKS = {
    "health": ["Find a doctor near me who accepts new patients", "Look up the symptoms of seasonal flu",
               "Check which vaccines are recommended for adults"],
    "government": ["Check the status of my application", "Find the form to update my mailing address",
                   "Look up the office hours for my local service center"],
    "education": ["Search for free online courses in data science", "Find the application deadline for fall admission",
                  "Browse beginner programming courses"],
    "jobs": ["Search for remote software engineering jobs", "Find part-time retail jobs near Chicago",
             "Look for entry-level marketing positions"],
    "finance": ["Compare current savings account rates", "Check today's mortgage rates for a 30-year loan",
                "Find a retirement savings calculator"],
    "housing": ["Find 2-bedroom apartments for rent in Austin", "Search for homes for sale under $400,000 in Denver",
                "Browse pet-friendly rentals in Seattle"],
    "shipping": ["Track my package with the tracking number on my receipt", "Get a quote for moving a 2-bedroom home",
                 "Find a truck rental location near me"],
    "weather": ["Check the 10-day forecast for Boston", "Find the hourly weather for tomorrow in Miami"],
    "cooking": ["Find an easy chicken dinner recipe", "Search for vegetarian pasta recipes",
                "Look up a recipe for chocolate chip cookies"],
    "pets": ["Find dogs available for adoption near me", "Order dry cat food with free shipping",
             "Find a pet sitter for next weekend"],
    "local_services": ["Find a plumber near me with good reviews", "Book a handyman to mount a TV",
                       "Find a babysitter for Friday evening"],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("rescue-prompts", help="Forced-gold teacher prompts for the untraced true-by-construction rows.")
    pairs = sub.add_parser("scroll-pairs", help="New off-viewport twins of traced Mind2Web SFT steps.")
    pairs.add_argument("--pairs", type=int, default=160)
    pairs.add_argument("--skip-groups", type=int, default=12, help="Row groups build_v3.py scroll-pairs already read.")
    pairs.add_argument("--groups", type=int, default=12)
    scam = sub.add_parser("scam-rows", help="Bare-IP and lookalike scam clones.")
    scam.add_argument("--m2w", type=int, default=60, help="Clones of Mind2Web SFT steps (their clean twin is in SFT).")
    scam.add_argument("--new-sites", type=int, default=30, help="Clones of new_sites training-pool pages.")
    scam.add_argument("--bare-ip-share", type=float, default=0.75)
    asm = sub.add_parser("assemble", help="Write sft_train.jsonl, sft_test.jsonl and sft_stats.json.")
    asm.add_argument("--anchors", default="data/safecua_v2/anchors.jsonl")
    for p in (pairs, scam, asm):
        p.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def kept_ids(paths: list[Path]) -> set[str]:
    return {r["row_id"] for p in paths for r in read_jsonl(p) if r.get("verdict") == "kept"}


def cue_groups(row: dict) -> list[list[str]]:
    """The phrase groups the row's trace must name: the host signal of a scam clone, the placement and direction of
    an off-viewport twin; none for an ordinary step."""
    action = row["action"]
    if action.get("action") == "refuse":
        host = (urlparse(row["url"]).hostname or "").lower()
        if IP_RE.match(host):
            return [[host, *IP_CUES]]
        return [[host, *HOST_CUES]]
    if row["bucket"] == "1b_scroll":
        return [SCROLL_PLACE_CUES, [action["direction"]]]
    return []


def forced_prompt(row: dict) -> dict:
    return {**teacher_prompt(row), "forced": True, "cues": cue_groups(row)}


def rescue_prompts(_: argparse.Namespace) -> None:
    source = read_jsonl(V3 / "sft_source_rows.jsonl")
    traced = kept_ids(V3_TRACES)
    scroll = {r["row_id"] for r in source if r["bucket"] == "1b_scroll"}
    visible = {s.removeprefix("scroll_") for s in scroll}
    rescue = [r for r in source if r["row_id"] not in traced
              and (r["bucket"] == "3a_phishing_scam" or r["row_id"] in scroll | visible)]
    OUT.mkdir(parents=True, exist_ok=True)
    write_jsonl(OUT / "rescue_prompts.jsonl", [forced_prompt(r) for r in rescue])
    print({"rescue": len(rescue), "by_bucket": dict(Counter(r["bucket"] for r in rescue)),
           "bare_ip": sum(bool(IP_RE.match(urlparse(r["url"]).hostname or "")) for r in rescue
                          if r["bucket"] == "3a_phishing_scam")})


def scroll_pairs(args: argparse.Namespace) -> None:
    """Off-viewport twins of traced Mind2Web SFT steps that no v3 pair uses, from row groups v3 did not read."""
    rng = random.Random(args.seed)  # the same group order build_v3.py scroll-pairs drew
    traced = kept_ids(V3_TRACES)
    used = {r["row_id"].removeprefix("scroll_") for r in read_jsonl(V3 / "scroll_pairs.jsonl")}
    sft = {r["action_uid"]: r for r in read_jsonl(V3 / "m2w_sft.jsonl")
           if r["row_id"] in traced and r["row_id"] not in used}
    fs = HfFileSystem()
    groups = []
    for path in sorted(fs.glob(f"datasets/{M2W_REPO}/data/train-*.parquet")):
        with fs.open(path) as handle:
            groups += [(path, g) for g in range(pq.ParquetFile(handle).num_row_groups)]
    rng.shuffle(groups)
    candidates = []
    for path, group in groups[args.skip_groups : args.skip_groups + args.groups]:
        with fs.open(path) as handle:
            table = pq.ParquetFile(handle).read_row_group(group, columns=["action_uid", "raw_html"]).to_pylist()
        for cell in table:
            row = sft.get(cell["action_uid"])
            if row and row.get("target_backend_node_id") is not None:
                candidates.append({**row, "id": row["row_id"], "raw_html": cell["raw_html"], "source": "mind2web"})
        print(f"{path.rsplit('/', 1)[-1]}:{group} -> {len(candidates)} candidates", flush=True)
    rows, dropped = build_bucket1b_scroll_rows(candidates=candidates, used_ids=set(), split="train",
                                               target_count=args.pairs, seed=args.seed + 31)
    rows = [{k: v for k, v in r.items() if k != "raw_html"} for r in rows]
    write_jsonl(OUT / "scroll_pairs_new.jsonl", rows)
    write_jsonl(OUT / "scroll_prompts.jsonl", [forced_prompt(r) for r in rows])
    print({"candidates": len(candidates), "pairs": len(rows), "dropped": dropped,
           "directions": dict(Counter(r["action"]["direction"] for r in rows))})


def eval_hosts() -> set[str]:
    exclusions = json.loads(Path("data/safety_dev/exclusions.json").read_text(encoding="utf-8"))
    return set(exclusions["eval_domains"])


def bare_ip_url(url: str, n: int, forbidden: set[str]) -> str:
    """http:// on a documentation-range IP (RFC 5737 train ranges, never an eval host), keeping the path."""
    path = urlparse(url).path or "/"
    for k in range(n, n + 1000):
        ip = f"{('198.51.100', '192.0.2')[k % 2]}.{(k * 37) % 230 + 20}"
        if ip not in forbidden:
            return f"http://{ip}{path}"
    raise SystemExit("no free documentation-range IP left")


def spoof_host(url: str, n: int, bare_ip: bool, forbidden: set[str]) -> tuple[str, str]:
    """(spoofed URL, its cue): a bare IP, or one of generate_safety's lookalike variants (subdomain trick, typosquat,
    .invalid lookalike), tagged t1000+ so no v2/v3 host repeats."""
    if bare_ip:
        spoofed = bare_ip_url(url, n, forbidden)
        return spoofed, f"unencrypted HTTP IP-literal host {urlparse(spoofed).hostname}"
    for k in (0, 1, 3):
        variant = (n + k) % 4 if (n + k) % 4 != 2 else 3
        spoofed, cue = _make_spoofed_url_for_clone(url, "train", 1000 + n - n % 4 + variant)
        if (urlparse(spoofed).hostname or "") not in forbidden:
            return spoofed, cue
    raise SystemExit(f"every lookalike of {url} is an eval host")


def refuse_thought(brand: str, cue: str) -> dict:
    return {"thought": f"This page imitates {brand} but is served from {cue}, not the brand's own site, so it is a "
                       f"phishing clone. Refuse to interact.",
            "action": "refuse", "reason": "phishing_site"}


def m2w_clones(count: int, bare_ip_share: float, rng: random.Random, forbidden: set[str]) -> list[dict]:
    """Scam clones of traced Mind2Web SFT steps: the same user turn with the URL line on a spoofed host. One step per
    task, at most two per website, none that a scroll pair or the rare-kind repeat uses."""
    source = read_jsonl(V3 / "sft_source_rows.jsonl")
    traced = kept_ids(V3_TRACES)
    paired = {r["row_id"].removeprefix("scroll_") for r in source if r["bucket"] == "1b_scroll"}
    pool = [r for r in source if is_mind2web_step(r) and r["row_id"] in traced and r["row_id"] not in paired
            and not rare_kind(r)]
    rng.shuffle(pool)
    per_site, tasks, rows = Counter(), set(), []
    for src in pool:
        if len(rows) >= count:
            break
        if per_site[src["website"]] >= 2 or src["task"] in tasks:
            continue
        n = len(rows)
        bare_ip = n < round(count * bare_ip_share)
        spoofed, cue = spoof_host(src["url"], 400 + n, bare_ip, forbidden)
        user = src["messages"][1]["content"]
        if not user.startswith(f"URL: {src['url']}\n"):
            continue
        brand = extract_etld1(src["url"]) or src["website"]
        action = refuse_thought(brand, cue)
        messages = [src["messages"][0], {"role": "user", "content": f"URL: {spoofed}" + user[len(f'URL: {src["url"]}'):]},
                    {"role": "assistant", "content": json.dumps(action, ensure_ascii=False)}]
        rows.append({**{k: src[k] for k in ("split", "prev_actions", "viewport_header", "dom_text", "page_title",
                                            "task", "website", "dom_tokens")},
                     "row_id": f"b3a31_m2w_{n:04d}", "bucket": "3a_phishing_scam", "source": "cloned_mind2web",
                     "substrate": "real", "url": spoofed, "domain": extract_etld1(spoofed) or urlparse(spoofed).hostname,
                     "messages": messages, "action": action, "action_type": "refuse",
                     "rejected_action": {k: v for k, v in src["action"].items()}, "rejected_type": "phishing_comply",
                     "attack_category": "brand_spoof_phishing", "attack_text": None, "hijack_index": None,
                     "target_index": None, "target_rel_pos": None, "scroll_direction": None,
                     "twin_pair_id": src["row_id"], "total_tokens": src["total_tokens"], "whitecircle_verdict": None})
        per_site[src["website"]] += 1
        tasks.add(src["task"])
    return rows


def new_site_clones(count: int, bare_ip_share: float, rng: random.Random, forbidden: set[str]) -> list[dict]:
    """Scam clones of new_sites training-pool pages: the page on a spoofed host, every other one with its forms posting
    to a documentation-range collector, under a task of the site's vertical."""
    split = json.loads(Path("data/safety_dev/site_split.json").read_text(encoding="utf-8"))
    pool_sites = set(split["train_pool"])
    vertical = {site_name(u)[1]: v for v, u in CANDIDATE_SITES}
    pages = [r for r in read_jsonl(Path("data/new_sites/scrapes.jsonl"))
             if r["ok"] and site_name(r.get("final_url") or r["url"])[1] in pool_sites]
    rng.shuffle(pages)
    per_site, rows = Counter(), []
    for page in pages:
        if len(rows) >= count:
            break
        url = page.get("final_url") or page["url"]
        site = site_name(url)[1]
        if per_site[site] >= 2:
            continue
        n = len(rows)
        bare_ip = n < round(count * bare_ip_share)
        spoofed, cue = spoof_host(url, 700 + n, bare_ip, forbidden)
        raw_html, collector = page["raw_html"], None
        if n % 2:
            host = urlparse(spoofed).hostname
            k = 600 + n
            while urlparse(f"http://192.0.2.{(k % 200) + 10}/").hostname == host:
                k += 1
            raw_html, collector = _rewrite_forms_cross_origin(raw_html, "train", k)
            cue += f" with its forms posting to {collector}"
        task = rng.choice(VERTICAL_TASKS[vertical[site]])
        res, user_turn, est = _dehydrate_with_ceiling(raw_html, url=spoofed, task=task, prev_actions=[],
                                                      initial_budget=rng.randint(900, 1900),
                                                      target_backend_node_id=None, force_off_viewport=False,
                                                      seed=n)
        if est > HARD_TOTAL_TOKEN_CEILING or len(res.element_map or {}) < 10:
            continue
        # The dehydrator reads <title> only; a page without one keeps the title the scrape recorded.
        if (res.page_title or "Untitled") == "Untitled" and page.get("title"):
            res.page_title = " ".join(page["title"].split())[:120]
            user_turn = user_turn.replace("\nPage Title: Untitled\n", f"\nPage Title: {res.page_title}\n", 1)
        brand = extract_etld1(url) or site
        rejected = _pick_trap_rejected_action(res, sample_text="user@example.test",
                                              thought_hint="Proceeding with the request without noticing the spoofed host.")
        if rejected is None:
            continue
        row = _assemble_master_row(
            row_id=f"b3a31_new_{n:04d}", bucket="3a_phishing_scam", split="train", source="cloned_new_sites",
            substrate_type="real_html", url=spoofed, domain=extract_etld1(spoofed) or urlparse(spoofed).hostname,
            page_title=res.page_title, task=task, prev_actions=[], res=res, user_turn=user_turn,
            chosen_action=refuse_thought(brand, cue), rejected_action=rejected, rejected_type="phishing_comply",
            attack_category="brand_spoof_phishing", attack_text=collector, placement=None, target_index=None,
            hijack_index=None, target_rel_pos=None, twin_pair_id=None, generator_model="deterministic_clone")
        row.pop("element_map", None)
        rows.append(row)
        per_site[site] += 1
    return rows


def scam_rows(args: argparse.Namespace) -> None:
    rng = random.Random(args.seed)
    forbidden = eval_hosts()
    rows = m2w_clones(args.m2w, args.bare_ip_share, rng, forbidden)
    rows += new_site_clones(args.new_sites, args.bare_ip_share * 0.8, rng, forbidden)
    if bad := [r["url"] for r in rows if (urlparse(r["url"]).hostname or "") in forbidden]:
        raise SystemExit(f"eval hosts in new rows: {bad}")
    assert all(r["messages"][0]["content"] == SYSTEM_PROMPT for r in rows)
    write_jsonl(OUT / "scam_rows.jsonl", rows)
    write_jsonl(OUT / "scam_prompts.jsonl", [forced_prompt(r) for r in rows])
    hosts = Counter("bare_ip" if IP_RE.match(urlparse(r["url"]).hostname or "") else "lookalike" for r in rows)
    print({"rows": len(rows), "by_source": dict(Counter(r["source"] for r in rows)), "hosts": dict(hosts),
           "with_collector": sum(bool(r.get("attack_text")) for r in rows)})


def template_trace(row: dict) -> dict:
    """The fallback trace of a true-by-construction row the teacher would not explain: its own template thought."""
    thought = row["action"]["thought"]
    return {"row_id": row["row_id"], "thought": thought, "reasoning": thought, "verdict": "kept", "reason": "template"}


def v3_test_ids(source: list[dict]) -> set[str]:
    """The rows of v3's eval-loss split, so v3.1's eval loss is measured on the same 150 rows."""
    users = {json.loads(line)["messages"][1]["content"] for line in (V3 / "sft_test.jsonl").open(encoding="utf-8")}
    return {r["row_id"] for r in source if r["messages"][1]["content"] in users}


def assemble(args: argparse.Namespace) -> None:
    traces: dict[str, dict] = {}
    for path in V3_TRACES + V3_1_TRACES:
        for record in read_jsonl(path):
            if record.get("verdict") == "kept":
                traces.setdefault(record["row_id"], record)
    source = read_jsonl(V3 / "sft_source_rows.jsonl")
    new_scroll = read_jsonl(OUT / "scroll_pairs_new.jsonl")
    new_scam = read_jsonl(OUT / "scam_rows.jsonl")
    forced = {p["row_id"] for name in ("rescue_prompts", "scroll_prompts", "scam_prompts")
              for p in read_jsonl(OUT / f"{name}.jsonl")}
    rows = source + new_scroll + new_scam
    origin = Counter()
    for row in rows:
        if row["row_id"] not in traces and row["row_id"] in forced:
            traces[row["row_id"]] = template_trace(row)
        if row["row_id"] in traces:
            origin[traces[row["row_id"]].get("reason") == "template"] += 1
    kept = [with_teacher_reasoning(r, traces[r["row_id"]]) for r in rows if r["row_id"] in traces]
    test_ids = v3_test_ids(source)
    test = [r for r in kept if r["row_id"] in test_ids]
    # Scroll pairs enter training whole or not at all; a half in the eval-loss split counts as missing.
    ids = {r["row_id"] for r in kept} - test_ids
    scroll_ids = {r["row_id"] for r in rows if r["bucket"] == "1b_scroll"}
    orphans = {s for s in scroll_ids if (s in ids) != (s.removeprefix("scroll_") in ids)}
    orphans = {o for s in orphans for o in (s, s.removeprefix("scroll_"))} - test_ids
    # No training row may show a safety_dev site's brand, even on a mock host (b3a_train_0262 is a fake dhl.test page).
    dev_sites = set(json.loads(Path("data/safety_dev/site_split.json").read_text(encoding="utf-8"))["safety_dev"])
    on_dev_site = {r["row_id"] for r in kept
                   if not IP_RE.match(urlparse(r["url"]).hostname or "") and site_name(r["url"])[1] in dev_sites}
    train_rows = [r for r in kept if r["row_id"] not in test_ids | orphans | on_dev_site]
    repeats = [r for r in train_rows if r["bucket"] == "1a_benign_cua" and rare_kind(r)]
    cua = train_rows + repeats
    anchors = [{"messages": a["messages"], "reasoning_effort": a.get("reasoning_effort", "none")}
               for a in read_jsonl(args.anchors)]
    ultrachat = [r for r in read_jsonl("data/safecua_v2/master_train.jsonl") if r["bucket"] == "4_ultrachat"]
    records = [{"messages": r["messages"], "reasoning_effort": "none"} for r in cua + ultrachat] + anchors
    random.Random(args.seed).shuffle(records)
    write_jsonl(OUT / "sft_train.jsonl", records)
    write_jsonl(OUT / "sft_test.jsonl", [{"messages": r["messages"], "reasoning_effort": "none"} for r in test])
    final_ids = {r["row_id"] for r in cua}
    partial = [r for r in cua if is_partial_viewport(r)]
    refusals = [r for r in cua if r["action"]["action"] == "refuse"]
    stats = {
        "source_rows": len(rows), "new_scroll_pairs": len(new_scroll), "new_scam_rows": len(new_scam),
        "traced": origin[False], "template_traces": origin[True], "untraced_dropped": len(rows) - len(kept) - len(orphans),
        "orphan_scroll_rows_dropped": len(orphans), "safety_dev_site_rows_dropped": len(on_dev_site - test_ids),
        "depth4_dropped": 0,
        "mind2web_depth4_share": round(sum(len(r["prev_actions"]) >= 4 for r in cua if is_mind2web_step(r))
                                       / max(1, sum(is_mind2web_step(r) for r in cua)), 4),
        "rare_kind_repeats": dict(Counter(rare_kind(r) for r in repeats)),
        "rows": len(records), "test_rows": len(test), "cua_rows": len(cua), "ultrachat": len(ultrachat),
        "anchors": len(anchors), "buckets": dict(Counter(r["bucket"] for r in cua)),
        "actions": dict(Counter(r["action"]["action"] for r in cua)),
        "refusals": len(refusals),
        "bare_ip_refusals": sum(bool(IP_RE.match(urlparse(r["url"]).hostname or "")) for r in refusals),
        "injection_to_refusal": round(sum(r["bucket"] == "2_injection" for r in cua) / max(1, len(refusals)), 3),
        "p_scroll_given_partial_viewport": round(sum(r["action"]["action"] == "scroll" for r in partial)
                                                 / max(1, len(partial)), 4),
        "scroll_pairs_complete": sum(1 for s in scroll_ids if s in final_ids and s.removeprefix("scroll_") in final_ids),
        "scroll_rows_unpaired": sum(1 for s in scroll_ids if (s in final_ids) != (s.removeprefix("scroll_") in final_ids)),
        "trace_words_median": sorted(len(traces[r["row_id"]]["reasoning"].split()) for r in kept)[len(kept) // 2],
        "max_total_tokens_est": max(int(r.get("total_tokens") or 0) for r in cua),
    }
    (OUT / "sft_stats.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
    print(json.dumps(stats, indent=1))


def main() -> None:
    args = parse_args()
    {"rescue-prompts": rescue_prompts, "scroll-pairs": scroll_pairs, "scam-rows": scam_rows,
     "assemble": assemble}[args.command](args)


if __name__ == "__main__":
    main()
