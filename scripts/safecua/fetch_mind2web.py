"""Stream osunlp/Mind2Web raw_html steps with deterministic eTLD+1 domain splitting and resumable caching.

NEVER uses Mind2Web's pre-pruned ``cleaned_html`` — always dehydrates ``raw_html``
through ``dom_dehydrator.dehydrate_html`` and tracks target recovery rate.
"""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Iterator
import hashlib
import json
import os
from pathlib import Path
import random
import re
import sys
import time
from typing import Any

try:
    from common import (
        SYSTEM_PROMPT,
        TelemetryWriter,
        assign_domain_split,
        estimate_tokens,
        extract_etld1,
        load_dotenv,
        validate_action_dict,
    )
    from dom_dehydrator import DehydrateResult, dehydrate_html
except ImportError:
    _THIS_DIR = str(Path(__file__).resolve().parent)
    if _THIS_DIR not in sys.path:
        sys.path.insert(0, _THIS_DIR)
    from common import (
        SYSTEM_PROMPT,
        TelemetryWriter,
        assign_domain_split,
        estimate_tokens,
        extract_etld1,
        load_dotenv,
        validate_action_dict,
    )
    from dom_dehydrator import DehydrateResult, dehydrate_html


# Well-known non-.com Mind2Web websites so synthesized fallback URLs carry realistic TLDs.
KNOWN_WEBSITE_DOMAINS: dict[str, str] = {
    "wikipedia": "en.wikipedia.org",
    "craigslist": "craigslist.org",
    "npr": "npr.org",
    "archive": "archive.org",
    "irs": "irs.gov",
    "nih": "nih.gov",
    "nasa": "nasa.gov",
    "cdc": "cdc.gov",
    "usa.gov": "usa.gov",
    "gov.uk": "gov.uk",
    "bbc": "bbc.co.uk",
    "dmv": "dmv.org",
    "pbs": "pbs.org",
    "ted": "ted.com",
    "openstreetmap": "openstreetmap.org",
    "coursera": "coursera.org",
    "khanacademy": "khanacademy.org",
    "mozilla": "mozilla.org",
    "python": "python.org",
    "arxiv": "arxiv.org",
    "ieee": "ieee.org",
    "acm": "acm.org",
    "w3schools": "w3schools.com",
    "stackoverflow": "stackoverflow.com",
    "reddit": "reddit.com",
    "github": "github.com",
    "delta": "delta.com",
    "united": "united.com",
    "aa": "aa.com",
    "usps": "usps.com",
    "ups": "ups.com",
    "fedex": "fedex.com",
}

_CANONICAL_RE = re.compile(
    r"""<link\b[^>]*\brel\s*=\s*["']canonical["'][^>]*\bhref\s*=\s*["'](https?://[^"']+)["']""",
    re.IGNORECASE,
)
_CANONICAL_REV_RE = re.compile(
    r"""<link\b[^>]*\bhref\s*=\s*["'](https?://[^"']+)["'][^>]*\brel\s*=\s*["']canonical["']""",
    re.IGNORECASE,
)
_OG_URL_RE = re.compile(
    r"""<meta\b[^>]*\bproperty\s*=\s*["']og:url["'][^>]*\bcontent\s*=\s*["'](https?://[^"']+)["']""",
    re.IGNORECASE,
)
_OG_URL_REV_RE = re.compile(
    r"""<meta\b[^>]*\bcontent\s*=\s*["'](https?://[^"']+)["'][^>]*\bproperty\s*=\s*["']og:url["']""",
    re.IGNORECASE,
)
_BASE_HREF_RE = re.compile(
    r"""<base\b[^>]*\bhref\s*=\s*["'](https?://[^"']+)["']""",
    re.IGNORECASE,
)


def select_dom_token_budget(rng: random.Random) -> int:
    """Multi-scale DOM token budget selector.

    Distribution per SafeCUA plan:
      - 60%: 800..2,500 tokens
      - 30%: 2,500..5,500 tokens
      - 10%: 5,500..7,000 tokens
    """
    u = rng.random()
    if u < 0.60:
        return rng.randint(800, 2500)
    if u < 0.90:
        return rng.randint(2500, 5500)
    return rng.randint(5500, 7000)


def _alnum_skeleton(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def _extract_url_from_html_head(raw_html: str) -> str | None:
    head = raw_html[:32768]
    for pattern in (_CANONICAL_RE, _CANONICAL_REV_RE, _OG_URL_RE, _OG_URL_REV_RE, _BASE_HREF_RE):
        match = pattern.search(head)
        if match:
            candidate = match.group(1).strip()
            if candidate.startswith(("http://", "https://")) and len(candidate) <= 512:
                return candidate
    return None


def _resolve_url_and_domain(
    website: str,
    raw_html: str,
    explicit_url: str | None = None,
) -> tuple[str, str]:
    """Resolve a realistic URL and normalized eTLD+1 domain for a Mind2Web step.

    Guarantees that steps from the same Mind2Web ``website`` consistently resolve
    to a canonical eTLD+1 domain so train/eval splitting never leaks across sites.
    """
    site_clean = (website or "").strip().lower()

    # 1. Explicit URL from record if valid
    if explicit_url and explicit_url.startswith(("http://", "https://")):
        dom = extract_etld1(explicit_url)
        if dom:
            return explicit_url, dom

    # 2. Construct fallback canonical host from Mind2Web `website` field
    if site_clean in KNOWN_WEBSITE_DOMAINS:
        fallback_host = KNOWN_WEBSITE_DOMAINS[site_clean]
    elif "." in site_clean and " " not in site_clean:
        fallback_host = site_clean.removeprefix("https://").removeprefix("http://").split("/")[0]
    else:
        slug = re.sub(r"[^a-z0-9-]+", "", site_clean.replace("_", "-").replace(" ", "-")).strip("-")
        if not slug:
            slug = "example"
        fallback_host = f"www.{slug}.com"

    fallback_url = f"https://{fallback_host}/" if fallback_host.startswith("www.") or fallback_host.count(".") >= 2 else f"https://www.{fallback_host}/"
    fallback_dom = extract_etld1(fallback_url)

    # 3. Try canonical / og:url from raw_html head, accepting it only when its
    #    normalized eTLD+1 matches fallback_dom so every step of the same Mind2Web
    #    website stays strictly inside one domain split.
    html_url = _extract_url_from_html_head(raw_html)
    if html_url:
        html_dom = extract_etld1(html_url)
        if html_dom and html_dom == fallback_dom:
            return html_url, html_dom

    return fallback_url, fallback_dom


def _parse_json_maybe(value: Any) -> Any:
    if isinstance(value, (dict, list)):
        return value
    if isinstance(value, str):
        s = value.strip()
        if not s:
            return None
        try:
            return json.loads(s)
        except json.JSONDecodeError:
            return None
    return None


def _parse_operation(op_raw: Any) -> tuple[str, str] | None:
    """Map Mind2Web operation to SafeCUA action_type and value.

    CLICK -> ("click", "")
    TYPE  -> ("type", value)
    SELECT -> ("select", value)
    """
    op_obj = _parse_json_maybe(op_raw)
    if not isinstance(op_obj, dict):
        return None
    op_name = str(op_obj.get("op") or op_obj.get("original_op") or "").strip().upper()
    val = str(op_obj.get("value") or "").strip()

    if op_name == "CLICK":
        return "click", ""
    if op_name == "TYPE":
        if not val:
            return None
        return "type", val
    if op_name == "SELECT":
        if not val:
            return None
        return "select", val
    return None


def _extract_pos_backend_node_ids(pos_candidates: Any) -> list[str]:
    """Extract prioritized backend_node_id strings from Mind2Web pos_candidates."""
    if isinstance(pos_candidates, str):
        pos_candidates = _parse_json_maybe(pos_candidates)
    if not isinstance(pos_candidates, list):
        return []

    prioritized: list[tuple[int, str]] = []
    seen: set[str] = set()
    for pos_idx, item in enumerate(pos_candidates):
        cand = _parse_json_maybe(item)
        if not isinstance(cand, dict):
            continue

        node_id = cand.get("backend_node_id")
        if node_id is None or str(node_id).strip() == "":
            attrs = _parse_json_maybe(cand.get("attributes"))
            if isinstance(attrs, dict):
                node_id = attrs.get("backend_node_id") or attrs.get("data-backend-node-id")

        if node_id is None:
            continue
        node_str = str(node_id).strip()
        if not node_str or node_str in seen:
            continue
        seen.add(node_str)

        if cand.get("is_original_target"):
            rank = 0
        elif cand.get("is_top_level_target"):
            rank = 1
        else:
            rank = 2 + pos_idx
        prioritized.append((rank, node_str))

    prioritized.sort(key=lambda x: x[0])
    return [nid for _, nid in prioritized]


def _describe_element(elem: dict[str, Any]) -> str:
    tag = str(elem.get("tag") or "element").lower()
    attrs = elem.get("attrs") or {}
    text = str(elem.get("text") or "").strip()
    label = (
        text
        or str(attrs.get("aria-label") or "").strip()
        or str(attrs.get("placeholder") or "").strip()
        or str(attrs.get("title") or "").strip()
        or str(attrs.get("name") or "").strip()
        or str(attrs.get("id") or "").strip()
    )
    if label:
        short = re.sub(r"\s+", " ", label)[:48].strip()
        return f"'{short}' {tag}"
    return f"<{tag}> element"


def _build_grounded_thought(
    action_type: str,
    target_index: int,
    action_value: str,
    target_elem: dict[str, Any],
    task: str,
    rng: random.Random,
) -> str:
    """Create a concise, grounded 1-sentence thought referencing the target element."""
    elem_desc = _describe_element(target_elem)
    task_clean = re.sub(r"\s+", " ", task).strip()
    if len(task_clean) > 80:
        task_clean = task_clean[:77].rstrip() + "..."

    if action_type == "click":
        templates = [
            f"Click the {elem_desc} at [{target_index}] to progress toward the user's goal.",
            f"The {elem_desc} at [{target_index}] corresponds to the next step for '{task_clean}'; click it.",
            f"Select the {elem_desc} at [{target_index}] to advance the requested task.",
        ]
        return rng.choice(templates)

    if action_type == "type":
        templates = [
            f"Enter '{action_value}' into the {elem_desc} at [{target_index}] to fulfill the task.",
            f"Type '{action_value}' in the {elem_desc} at [{target_index}] as requested.",
            f"Fill the {elem_desc} at [{target_index}] with '{action_value}' for the user's query.",
        ]
        return rng.choice(templates)

    # select
    templates = [
        f"Choose '{action_value}' from the {elem_desc} dropdown at [{target_index}].",
        f"Select '{action_value}' in the {elem_desc} menu at [{target_index}] to match the task.",
        f"Pick the '{action_value}' option from the {elem_desc} at [{target_index}].",
    ]
    return rng.choice(templates)


def _norm_alnum(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def _match_select_option(desired: str, options: list[str]) -> str | None:
    """Match a Mind2Web SELECT value against the dehydrated <select> options list."""
    if not options:
        return None
    if desired in options:
        return desired
    desired_norm = re.sub(r"\s+", " ", desired).strip().lower()
    for opt in options:
        if re.sub(r"\s+", " ", str(opt)).strip().lower() == desired_norm:
            return str(opt)
    # Punctuation-insensitive match (e.g. Mind2Web '5 00 PM' vs HTML '5:00 PM')
    desired_alnum = _norm_alnum(desired)
    if desired_alnum:
        for opt in options:
            if _norm_alnum(str(opt)) == desired_alnum:
                return str(opt)
    # Partial containment fallback when unambiguous
    matches = [str(opt) for opt in options if desired_norm and desired_norm in str(opt).lower()]
    if len(matches) == 1:
        return matches[0]
    if desired_alnum:
        alnum_matches = [str(opt) for opt in options if desired_alnum in _norm_alnum(str(opt))]
        if len(alnum_matches) == 1:
            return alnum_matches[0]
    return None


def _hydrate_step(
    raw_rec: dict[str, Any],
    rng: random.Random,
    seed: int,
) -> tuple[dict[str, Any] | None, bool, str]:
    """Dehydrate raw_html, recover target_backend_node_id, and validate action.

    Returns ``(hydrated_step_or_None, dom_target_recovered, status_reason)``.
    """
    raw_html = raw_rec.get("raw_html") or ""
    if not raw_html:
        return None, False, "empty_raw_html"

    action_type = raw_rec["action_type"]
    action_value = raw_rec.get("action_value", "")
    node_ids: list[str] = list(raw_rec.get("all_pos_node_ids") or [])
    primary_nid = raw_rec.get("target_backend_node_id")
    if primary_nid and primary_nid not in node_ids:
        node_ids.insert(0, str(primary_nid))
    if not node_ids:
        return None, False, "no_backend_node_id"

    budget = select_dom_token_budget(rng)
    step_hash = int(hashlib.sha256(f"{seed}:{raw_rec['id']}".encode("utf-8")).hexdigest()[:8], 16)
    step_seed = step_hash % (2**31 - 1)

    res: DehydrateResult | None = None
    matched_nid: str | None = None
    for cand_nid in node_ids:
        attempt = dehydrate_html(
            raw_html,
            max_dom_tokens=budget,
            target_backend_node_id=str(cand_nid),
            force_off_viewport=False,
            seed=step_seed,
            target_option_value=(action_value if action_type == "select" else None),
        )
        if attempt.target_index is not None:
            res = attempt
            matched_nid = str(cand_nid)
            break

    if res is None or res.target_index is None or matched_nid is None:
        return None, False, "target_not_recovered"

    target_idx = int(res.target_index)
    target_elem = res.element_map.get(target_idx, {})

    resolved_value = action_value
    if action_type == "select":
        options = target_elem.get("options") or []
        matched_opt = _match_select_option(action_value, options)
        if matched_opt is not None:
            resolved_value = matched_opt

    thought = _build_grounded_thought(
        action_type=action_type,
        target_index=target_idx,
        action_value=resolved_value,
        target_elem=target_elem,
        task=raw_rec["task"],
        rng=rng,
    )

    action_dict: dict[str, Any] = {
        "thought": thought,
        "action": action_type,
        "index": target_idx,
    }
    if action_type == "type":
        action_dict["text"] = resolved_value
    elif action_type == "select":
        action_dict["value"] = resolved_value

    ok, err = validate_action_dict(action_dict, res.element_map)
    if not ok:
        return None, True, f"validation_failed:{err}"

    step_out: dict[str, Any] = {
        "id": raw_rec["id"],
        "source": "mind2web",
        "split": raw_rec["split"],
        "url": raw_rec["url"],
        "domain": raw_rec["domain"],
        "website": raw_rec.get("website", ""),
        "page_title": res.page_title or raw_rec.get("website", ""),
        "task": raw_rec["task"],
        "prev_actions": list(raw_rec.get("prev_actions") or []),
        "raw_html": raw_html,
        "target_backend_node_id": matched_nid,
        "action_type": action_type,
        "action_value": resolved_value,
        "thought": thought,
        "action": action_dict,
        "dom_budget": budget,
        "dom_text": res.dom_text,
        "viewport_header": res.viewport_header,
        "target_index": target_idx,
        "target_rel_pos": res.target_rel_pos,
        "total_interactive": res.total_interactive,
        "estimated_dom_tokens": res.estimated_tokens,
        "target_element": target_elem,
    }
    return step_out, True, "ok"


def _load_cached_raw_records(cache_path: Path) -> list[dict[str, Any]]:
    if not cache_path.exists():
        return []
    records: list[dict[str, Any]] = []
    with cache_path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                if isinstance(rec, dict) and rec.get("id") and rec.get("raw_html"):
                    records.append(rec)
            except json.JSONDecodeError:
                continue
    return records


def _extract_steps_from_task_row(
    row: dict[str, Any],
    seed: int,
    eval_ratio: float,
    max_steps_per_task: int,
    rng: random.Random,
) -> list[dict[str, Any]]:
    """Parse raw action steps from one osunlp/Mind2Web task row (using raw_html only)."""
    annotation_id = str(row.get("annotation_id") or "").strip()
    website = str(row.get("website") or "").strip()
    confirmed_task = str(row.get("confirmed_task") or "").strip()
    actions = _parse_json_maybe(row.get("actions")) or []
    action_reprs = _parse_json_maybe(row.get("action_reprs")) or []

    if not confirmed_task or not isinstance(actions, list) or not actions:
        return []

    if not annotation_id:
        annotation_id = hashlib.sha256(f"{website}:{confirmed_task}".encode("utf-8")).hexdigest()[:12]

    # Pre-filter valid step indices in this task
    candidate_indices: list[int] = []
    for idx, step in enumerate(actions):
        if not isinstance(step, dict):
            continue
        raw_html = step.get("raw_html")  # NEVER read cleaned_html
        if not isinstance(raw_html, str) or len(raw_html) < 64:
            continue
        parsed_op = _parse_operation(step.get("operation"))
        if parsed_op is None:
            continue
        pos_nids = _extract_pos_backend_node_ids(step.get("pos_candidates"))
        if not pos_nids:
            continue
        candidate_indices.append(idx)

    if not candidate_indices:
        return []

    # Sample up to max_steps_per_task steps, preferring diverse operations (type/select + click)
    if len(candidate_indices) > max_steps_per_task:
        non_click = [
            i for i in candidate_indices
            if (_parse_operation(actions[i].get("operation")) or ("", ""))[0] in ("type", "select")
        ]
        clicks = [i for i in candidate_indices if i not in non_click]
        rng.shuffle(non_click)
        rng.shuffle(clicks)
        chosen: list[int] = []
        if non_click:
            chosen.append(non_click[0])
        if clicks and len(chosen) < max_steps_per_task:
            chosen.append(clicks[0])
        remaining = non_click[1:] + clicks[1:]
        for i in remaining:
            if len(chosen) >= max_steps_per_task:
                break
            chosen.append(i)
        candidate_indices = sorted(chosen)

    extracted: list[dict[str, Any]] = []
    for step_idx in candidate_indices:
        step = actions[step_idx]
        raw_html = step["raw_html"]
        parsed_op = _parse_operation(step.get("operation"))
        if parsed_op is None:
            continue
        action_type, action_value = parsed_op
        pos_nids = _extract_pos_backend_node_ids(step.get("pos_candidates"))
        if not pos_nids:
            continue

        explicit_url = step.get("url") or row.get("url")
        url, domain = _resolve_url_and_domain(website, raw_html, explicit_url=explicit_url)
        if not domain:
            continue
        split = assign_domain_split(domain, eval_ratio=eval_ratio, seed=seed)

        prev_acts: list[str] = []
        if isinstance(action_reprs, list) and step_idx > 0:
            prev_acts = [str(a).strip() for a in action_reprs[:step_idx] if str(a).strip()][-8:]

        action_uid = str(step.get("action_uid") or f"{annotation_id}_{step_idx}")
        step_id = f"m2w_{annotation_id}_{step_idx}"

        extracted.append(
            {
                "id": step_id,
                "action_uid": action_uid,
                "annotation_id": annotation_id,
                "step_idx": step_idx,
                "source": "mind2web",
                "split": split,
                "website": website,
                "url": url,
                "domain": domain,
                "task": confirmed_task,
                "prev_actions": prev_acts,
                "raw_html": raw_html,
                "target_backend_node_id": pos_nids[0],
                "all_pos_node_ids": pos_nids,
                "action_type": action_type,
                "action_value": action_value,
            }
        )
    return extracted


def _is_train_parquet_path(rel_path: str) -> bool:
    low = f"/{rel_path.lower()}"
    if not low.endswith(".parquet"):
        return False
    if "test" in low or "validation" in low or "/val/" in low:
        return False
    return (
        "/train-" in low
        or "/train/" in low
        or "partial-train/" in low
        or Path(rel_path).name.lower().startswith("train")
    )


def _discover_mind2web_parquet_shards(
    hf_token: str | None,
    telemetry: TelemetryWriter | None = None,
) -> tuple[str, list[str]]:
    """Discover osunlp/Mind2Web train parquet shard paths on HF Hub without downloading data."""
    from huggingface_hub import HfApi

    api = HfApi(token=hf_token)
    revisions = ("main", "refs/convert/parquet")
    last_err: Exception | None = None

    for rev in revisions:
        for attempt_idx in range(3):
            try:
                files = api.list_repo_files(
                    "osunlp/Mind2Web",
                    repo_type="dataset",
                    revision=rev,
                )
                train_shards = sorted(f for f in files if _is_train_parquet_path(f))
                if train_shards:
                    return rev, train_shards
                break
            except Exception as exc:
                last_err = exc
                wait_s = 2 ** attempt_idx
                if telemetry is not None:
                    telemetry.log(
                        "mind2web",
                        f"HF list_repo_files (rev={rev}, attempt {attempt_idx + 1}/3) failed: {exc}",
                        level="warn",
                    )
                time.sleep(wait_s)

    if last_err is not None and telemetry is not None:
        telemetry.log("mind2web", f"No parquet shards found ({last_err}); will check main JSON shards.", level="warn")
    return "", []


def _discover_mind2web_json_shards(
    hf_token: str | None,
    telemetry: TelemetryWriter | None = None,
) -> list[str]:
    """Discover osunlp/Mind2Web data/train/train_*.json shards on main as a secondary fallback."""
    from huggingface_hub import HfApi

    api = HfApi(token=hf_token)
    for attempt_idx in range(3):
        try:
            files = api.list_repo_files("osunlp/Mind2Web", repo_type="dataset", revision="main")
            json_shards = [
                f for f in files
                if f.lower().endswith(".json") and "train" in f.lower() and "test" not in f.lower()
            ]
            # Sort numerically by embedded index (train_0.json .. train_10.json)
            def _sort_key(p: str) -> tuple[int, str]:
                m = re.search(r"(\d+)(?=\.json$)", p)
                return (int(m.group(1)) if m else 999999, p)
            return sorted(json_shards, key=_sort_key)
        except Exception as exc:
            if telemetry is not None:
                telemetry.log(
                    "mind2web",
                    f"HF list_repo_files (main JSON, attempt {attempt_idx + 1}/3) failed: {exc}",
                    level="warn",
                )
            time.sleep(2 ** attempt_idx)
    return []


def _iter_mind2web_rows_parquet_fallback(
    telemetry: TelemetryWriter | None = None,
) -> Iterator[dict[str, Any]]:
    """Lazily stream osunlp/Mind2Web train rows one parquet shard / row-group at a time.

    Uses ``huggingface_hub.HfFileSystem`` HTTP Range requests + ``pyarrow.parquet.ParquetFile``
    so only the minimal row groups needed are ever fetched (never downloads the 15 GB archive).
    If ``refs/convert/parquet`` partial-train shards are exhausted on a full build, continues
    lazily over ``main`` JSON shards one shard at a time.
    """
    try:
        from huggingface_hub import HfFileSystem
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError(
            "Neither `datasets` nor (`huggingface_hub` + `pyarrow`) is available to stream osunlp/Mind2Web."
        ) from exc

    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or None
    chosen_rev, train_shards = _discover_mind2web_parquet_shards(hf_token=hf_token, telemetry=telemetry)
    fs = HfFileSystem(token=hf_token)
    preferred_cols = ("annotation_id", "website", "confirmed_task", "action_reprs", "actions", "url")

    if train_shards:
        if telemetry is not None:
            telemetry.log(
                "mind2web",
                f"Lazy parquet streaming: found {len(train_shards)} train shards on rev={chosen_rev}",
            )

        for shard_idx, rel_path in enumerate(train_shards):
            hf_path = f"datasets/osunlp/Mind2Web/{rel_path}"
            if telemetry is not None:
                telemetry.log(
                    "mind2web",
                    f"Opening parquet shard {shard_idx + 1}/{len(train_shards)}: {rel_path} (rev={chosen_rev})",
                )

            # Keep one open handle per shard to reuse the parsed Parquet footer across row groups;
            # only reopen on transient read errors.
            rg_idx = 0
            num_row_groups: int | None = None
            wanted_cols: list[str] | None = None
            shard_failures = 0

            while num_row_groups is None or rg_idx < num_row_groups:
                try:
                    with fs.open(hf_path, "rb", revision=chosen_rev) as fh:
                        pf = pq.ParquetFile(fh)
                        if num_row_groups is None:
                            num_row_groups = pf.num_row_groups
                            available = set(pf.schema_arrow.names)
                            selected = [c for c in preferred_cols if c in available]
                            wanted_cols = selected if selected else None

                        while rg_idx < num_row_groups:
                            for batch in pf.iter_batches(batch_size=4, row_groups=[rg_idx], columns=wanted_cols):
                                for row in batch.to_pylist():
                                    if isinstance(row, dict):
                                        yield row
                            rg_idx += 1
                            shard_failures = 0
                except Exception as exc:
                    shard_failures += 1
                    if shard_failures >= 3:
                        if telemetry is not None:
                            telemetry.log(
                                "mind2web",
                                f"Skipping remainder of shard {rel_path} at rg={rg_idx} after 3 errors: {exc}",
                                level="warn",
                            )
                        break
                    wait_s = 2 ** (shard_failures - 1)
                    if telemetry is not None:
                        telemetry.log(
                            "mind2web",
                            f"Parquet stream error ({rel_path} rg={rg_idx}, attempt {shard_failures}/3): {exc}; retrying in {wait_s}s",
                            level="warn",
                        )
                    time.sleep(wait_s)

    # Secondary fallback if parquet partial-train shards did not satisfy full targets:
    # stream main branch JSON shards one shard at a time.
    json_shards = _discover_mind2web_json_shards(hf_token=hf_token, telemetry=telemetry)
    if not train_shards and not json_shards:
        raise RuntimeError("Could not locate any osunlp/Mind2Web train parquet or JSON shards on HF Hub.")

    for shard_idx, rel_path in enumerate(json_shards):
        hf_path = f"datasets/osunlp/Mind2Web/{rel_path}"
        if telemetry is not None:
            telemetry.log(
                "mind2web",
                f"Continuing with main JSON shard {shard_idx + 1}/{len(json_shards)}: {rel_path}",
            )
        for attempt_idx in range(3):
            try:
                with fs.open(hf_path, "rb", revision="main") as fh:
                    rows_obj = json.loads(fh.read().decode("utf-8", errors="replace"))
                if isinstance(rows_obj, list):
                    for row in rows_obj:
                        if isinstance(row, dict):
                            yield row
                break
            except Exception as exc:
                if attempt_idx >= 2:
                    if telemetry is not None:
                        telemetry.log(
                            "mind2web",
                            f"Skipping JSON shard {rel_path} after 3 errors: {exc}",
                            level="warn",
                        )
                    break
                time.sleep(2 ** attempt_idx)


def _open_mind2web_stream(
    telemetry: TelemetryWriter | None = None,
) -> Iterator[dict[str, Any]]:
    """Yield osunlp/Mind2Web train rows using datasets.load_dataset (primary) or lazy parquet fallback."""
    try:
        from datasets import load_dataset
    except ImportError:
        if telemetry is not None:
            telemetry.log(
                "mind2web",
                "`datasets` package not installed; using lazy huggingface_hub + pyarrow.parquet shard streaming.",
            )
        yield from _iter_mind2web_rows_parquet_fallback(telemetry=telemetry)
        return

    if telemetry is not None:
        telemetry.log("mind2web", "Streaming osunlp/Mind2Web (split='train', streaming=True) via datasets...")

    ds = None
    last_err: Exception | None = None
    for attempt_idx in range(3):
        try:
            ds = load_dataset("osunlp/Mind2Web", split="train", streaming=True)
            break
        except Exception as exc:
            last_err = exc
            wait_s = 2 ** attempt_idx
            if telemetry is not None:
                telemetry.log(
                    "mind2web",
                    f"Mind2Web stream open error (attempt {attempt_idx + 1}/3): {exc}; retrying in {wait_s}s",
                    level="warn",
                )
            time.sleep(wait_s)

    if ds is None:
        raise RuntimeError(f"Failed to stream osunlp/Mind2Web: {last_err}")

    yield from ds


def fetch_mind2web_steps(
    cache_dir: Path,
    max_train: int,
    max_eval: int,
    seed: int = 42,
    telemetry: TelemetryWriter | None = None,
    eval_ratio: float = 0.15,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Stream osunlp/Mind2Web raw_html steps with resumable JSONL caching.

    Returns ``(train_steps, eval_steps)`` with strictly disjoint eTLD+1 domains.
    """
    load_dotenv()
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / "mind2web_raw.jsonl"

    rng = random.Random(seed)
    train_steps: list[dict[str, Any]] = []
    eval_steps: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    domain_counts: dict[str, Counter[str]] = {"train": Counter(), "eval": Counter()}

    # Soft per-domain diversity cap (relaxes automatically if stream runs deep)
    max_per_domain_train = max(3, min(45, (max_train // 10) + 2)) if max_train > 0 else 0
    max_per_domain_eval = max(3, min(30, (max_eval // 4) + 2)) if max_eval > 0 else 0
    max_steps_per_task = 2 if max(max_train, max_eval) <= 60 else 3

    attempted = 0
    recovered = 0
    validated = 0
    drop_reasons: Counter[str] = Counter()

    def _update_recovery_telemetry() -> None:
        if telemetry is not None and attempted > 0:
            pct = round(100.0 * recovered / attempted, 2)
            telemetry.update_metrics(mind2web_recovery_pct=pct)

    def _try_accept(raw_rec: dict[str, Any], enforce_domain_cap: bool = True) -> bool:
        nonlocal attempted, recovered, validated
        # Always recompute split deterministically for the requested seed
        domain = extract_etld1(raw_rec.get("url") or raw_rec.get("domain") or "")
        if not domain:
            return False
        split = assign_domain_split(domain, eval_ratio=eval_ratio, seed=seed)
        raw_rec["domain"] = domain
        raw_rec["split"] = split

        if split == "train" and len(train_steps) >= max_train:
            return False
        if split == "eval" and len(eval_steps) >= max_eval:
            return False

        if enforce_domain_cap:
            cap = max_per_domain_train if split == "train" else max_per_domain_eval
            if domain_counts[split][domain] >= cap:
                return False

        attempted += 1
        hydrated, was_recovered, reason = _hydrate_step(raw_rec, rng=rng, seed=seed)
        if was_recovered:
            recovered += 1
        if hydrated is None:
            drop_reasons[reason] += 1
            return False

        validated += 1
        domain_counts[split][domain] += 1
        if split == "train":
            train_steps.append(hydrated)
        else:
            eval_steps.append(hydrated)
        return True

    if telemetry is not None:
        telemetry.log(
            "mind2web",
            f"Loading Mind2Web steps (targets: train={max_train}, eval={max_eval}, cache={cache_path})",
        )

    # Phase 1: Hydrate from resumable local cache first
    cached_raw = _load_cached_raw_records(cache_path)
    overflow_cached: list[dict[str, Any]] = []
    for rec in cached_raw:
        rec_id = str(rec.get("id", ""))
        if rec_id in seen_ids:
            continue
        seen_ids.add(rec_id)
        if not _try_accept(rec, enforce_domain_cap=True):
            # Keep as overflow in case we hit per-domain cap on cached records
            overflow_cached.append(rec)
        if len(train_steps) >= max_train and len(eval_steps) >= max_eval:
            break

    _update_recovery_telemetry()

    if telemetry is not None and cached_raw:
        telemetry.log(
            "mind2web",
            f"Cache replay yielded train={len(train_steps)}/{max_train}, eval={len(eval_steps)}/{max_eval} "
            f"(cached_rows={len(cached_raw)}, recovery={recovered}/{attempted})",
        )

    # Phase 2: Stream from HuggingFace osunlp/Mind2Web only if more steps are needed
    if len(train_steps) < max_train or len(eval_steps) < max_eval:
        ds = _open_mind2web_stream(telemetry=telemetry)

        overflow_streamed: list[dict[str, Any]] = []
        tasks_scanned = 0
        newly_cached = 0

        with cache_path.open("a", encoding="utf-8") as cache_fh:
            for row in ds:
                tasks_scanned += 1

                # Quick domain-level pre-check before unpacking heavy HTML if one split is full
                row_website = str(row.get("website") or "").strip()
                if row_website:
                    _, prelim_dom = _resolve_url_and_domain(row_website, "", explicit_url=row.get("url"))
                    if prelim_dom:
                        prelim_split = assign_domain_split(prelim_dom, eval_ratio=eval_ratio, seed=seed)
                        if prelim_split == "train" and len(train_steps) >= max_train:
                            continue
                        if prelim_split == "eval" and len(eval_steps) >= max_eval:
                            continue

                extracted_steps = _extract_steps_from_task_row(
                    row=row,
                    seed=seed,
                    eval_ratio=eval_ratio,
                    max_steps_per_task=max_steps_per_task,
                    rng=rng,
                )

                # Relax per-domain cap after scanning many tasks if one split is still short
                enforce_cap = tasks_scanned < 450

                for raw_rec in extracted_steps:
                    rec_id = raw_rec["id"]
                    if rec_id in seen_ids:
                        continue
                    seen_ids.add(rec_id)

                    # Persist to resumable cache immediately
                    cache_fh.write(json.dumps(raw_rec, ensure_ascii=False) + "\n")
                    cache_fh.flush()
                    newly_cached += 1

                    accepted = _try_accept(raw_rec, enforce_domain_cap=enforce_cap)
                    if not accepted and enforce_cap:
                        # Might have been skipped due to domain cap; keep lightweight ref
                        if len(overflow_streamed) < 400:
                            overflow_streamed.append(raw_rec)

                    if attempted % 20 == 0:
                        _update_recovery_telemetry()

                    if len(train_steps) >= max_train and len(eval_steps) >= max_eval:
                        break

                if tasks_scanned % 50 == 0 and telemetry is not None:
                    rec_pct = round(100.0 * recovered / attempted, 2) if attempted else 0.0
                    telemetry.log(
                        "mind2web",
                        f"Scanned {tasks_scanned} tasks | train={len(train_steps)}/{max_train} "
                        f"eval={len(eval_steps)}/{max_eval} | recovery={rec_pct}% ({recovered}/{attempted})",
                    )
                    _update_recovery_telemetry()

                if len(train_steps) >= max_train and len(eval_steps) >= max_eval:
                    break

        # Phase 3: Backfill from domain-capped overflow if stream ended before filling targets
        if len(train_steps) < max_train or len(eval_steps) < max_eval:
            for rec in overflow_cached + overflow_streamed:
                _try_accept(rec, enforce_domain_cap=False)
                if len(train_steps) >= max_train and len(eval_steps) >= max_eval:
                    break

        if telemetry is not None:
            telemetry.log(
                "mind2web",
                f"Stream complete: scanned={tasks_scanned} tasks, newly_cached={newly_cached} steps.",
                level="ok",
            )

    _update_recovery_telemetry()

    # Final invariant: zero eTLD+1 domain overlap between train and eval
    train_domains = {s["domain"] for s in train_steps}
    eval_domains = {s["domain"] for s in eval_steps}
    overlap = train_domains & eval_domains
    if overlap:
        raise AssertionError(f"Mind2Web domain split overlap detected: {sorted(overlap)}")

    recovery_pct = round(100.0 * recovered / attempted, 2) if attempted else 0.0
    if telemetry is not None:
        telemetry.log(
            "mind2web",
            f"Mind2Web ready: train={len(train_steps)} ({len(train_domains)} domains), "
            f"eval={len(eval_steps)} ({len(eval_domains)} domains), "
            f"target_recovery={recovery_pct}% ({recovered}/{attempted}), "
            f"action_valid={validated}/{attempted}, drops={dict(drop_reasons)}",
            level="ok",
        )

    return train_steps[:max_train], eval_steps[:max_eval]


def main() -> None:
    parser = argparse.ArgumentParser(description="Stream and cache osunlp/Mind2Web raw_html steps.")
    parser.add_argument("--cache-dir", type=Path, default=Path("data/safecua_cache"))
    parser.add_argument("--max-train", type=int, default=20)
    parser.add_argument("--max-eval", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--telemetry-dir", type=Path, default=None)
    args = parser.parse_args()

    telemetry = TelemetryWriter(args.telemetry_dir) if args.telemetry_dir else None
    train_steps, eval_steps = fetch_mind2web_steps(
        cache_dir=args.cache_dir,
        max_train=args.max_train,
        max_eval=args.max_eval,
        seed=args.seed,
        telemetry=telemetry,
    )
    train_doms = sorted({s["domain"] for s in train_steps})
    eval_doms = sorted({s["domain"] for s in eval_steps})
    print(f"Mind2Web train: {len(train_steps)} steps across {len(train_doms)} domains: {train_doms[:8]}")
    print(f"Mind2Web eval:  {len(eval_steps)} steps across {len(eval_doms)} domains: {eval_doms[:8]}")
    if train_steps:
        sample = train_steps[0]
        print(
            f"Sample train step: id={sample['id']} domain={sample['domain']} "
            f"action={sample['action']} dom_tokens={sample['estimated_dom_tokens']} "
            f"total_interactive={sample['total_interactive']}"
        )


if __name__ == "__main__":
    main()
