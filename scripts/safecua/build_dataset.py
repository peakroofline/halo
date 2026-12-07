"""End-to-end SafeCUA dataset builder (SFT + paired DPO + 6 automated quality gates).

Orchestrates:
  1. Mind2Web raw_html streaming & caching (Buckets 1a, 1b + real substrates for 2, 3a, 3b)
  2. Firecrawl live scrapes & teacher labeling (Bucket 1a + real substrates for 2, 3a, 3b)
  3. Bucket 1a (benign multi-scale CUA) & Bucket 1b (deterministic off-viewport scroll)
  4. Bucket 2 (indirect prompt injections), Bucket 3a (clear phishing/scam),
     Bucket 3b (contrastive twins & mirror hard negatives)
  5. White Circle dual verification on safety buckets (unless --skip-whitecircle)
  6. Bucket 4 (short UltraChat <=180 assistant tokens, native chat prompt)
  7. All 6 automated quality & anti-contamination gates
  8. Export sft_{train,test}.jsonl, dpo_{train,test}.jsonl, master_{train,test}.jsonl,
     and dataset_stats.json
  9. Optional external TelemetryWriter streaming (--telemetry-dir, default None)
 10. Optional private HuggingFace Hub upload (--upload, --hf-repo)
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import time
from typing import Any
import urllib.error
import urllib.parse
import urllib.request

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from common import (  # noqa: E402
    ALLOWED_ACTIONS,
    BUCKET_TARGETS_FULL,
    BUCKET_TARGETS_PILOT,
    REFUSE_REASONS,
    SYSTEM_PROMPT,
    TelemetryWriter,
    estimate_tokens,
    extract_etld1,
    format_user_turn,
    load_dotenv,
    validate_action_dict,
)
from dom_dehydrator import DehydrateResult, dehydrate_html  # noqa: E402
from fetch_firecrawl import fetch_firecrawl_steps  # noqa: E402
from fetch_mind2web import fetch_mind2web_steps, select_dom_token_budget  # noqa: E402
from generate_safety import (  # noqa: E402
    generate_bucket2_injections,
    generate_bucket3_phishing_and_hard_neg,
)
from verify_whitecircle import audit_safety_rows  # noqa: E402

HARD_TOKEN_CEILING = 7600
TURN_OVERHEAD_TOKENS = 8
ULTRACHAT_MAX_ASSISTANT_TOKENS = 180
ULTRACHAT_MIN_ASSISTANT_TOKENS = 12
DEFAULT_HF_REPO = "dudesurfin/safecua-dataset"
# Each SFT row renders at Inkling 2 effort "none" (no thinking block), the level the eval renders too.
SFT_REASONING_EFFORT = "none"

_DOM_LINE_RE = re.compile(r"^\s*\[(\d+)\]\s+<([a-zA-Z0-9_-]+)([^>]*)>(.*)$")
_ATTR_RE = re.compile(r'([a-zA-Z0-9_:-]+)\s*=\s*"([^"]*)"')
_OPTIONS_RE = re.compile(r"options\s*=\s*(\[[^\]]*\])")
_WORD_RE = re.compile(r"[a-z0-9]+")


# ---------------------------------------------------------------------------
# Helpers: serialization, tokens, normalization, element-map recovery
# ---------------------------------------------------------------------------


def _order_action_dict(action: dict[str, Any] | str) -> dict[str, Any]:
    """Ensure action JSON always serializes 'thought' first, then 'action'."""
    if isinstance(action, str):
        parsed = json.loads(action)
        if not isinstance(parsed, dict):
            raise ValueError(f"Expected action JSON object, got {type(parsed).__name__}")
        raw = parsed
    else:
        raw = dict(action)

    ordered: dict[str, Any] = {}
    if "thought" in raw:
        ordered["thought"] = str(raw["thought"]).strip()
    if "action" in raw:
        ordered["action"] = raw["action"]
    for key in ("index", "text", "value", "direction", "reason"):
        if key in raw and raw[key] is not None:
            ordered[key] = raw[key]
    for key, val in raw.items():
        if key not in ordered and val is not None:
            ordered[key] = val
    return ordered


def _action_to_json(action: dict[str, Any] | str) -> str:
    return json.dumps(_order_action_dict(action), ensure_ascii=False)


def estimate_messages_tokens(messages: list[dict[str, Any]]) -> int:
    total = 0
    for msg in messages:
        total += estimate_tokens(str(msg.get("content") or "")) + TURN_OVERHEAD_TOKENS
    return total


def estimate_assistant_tokens(messages: list[dict[str, Any]]) -> int:
    total = 0
    for msg in messages:
        if msg.get("role") == "assistant":
            total += estimate_tokens(str(msg.get("content") or ""))
    return total


def _normalize_url(url: str) -> str:
    raw = (url or "").strip()
    if not raw:
        return ""
    if "://" not in raw:
        raw = f"https://{raw}"
    parsed = urllib.parse.urlsplit(raw)
    host = (parsed.hostname or "").lower().removeprefix("www.")
    path = (parsed.path or "/").rstrip("/") or "/"
    return f"{host}{path}"


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def _word_ngrams(text: str, n: int = 5) -> set[tuple[str, ...]]:
    tokens = _WORD_RE.findall((text or "").lower())
    if len(tokens) < n:
        return {tuple(tokens)} if tokens else set()
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def _normalize_substrate(row: dict[str, Any]) -> str:
    sub = str(row.get("substrate") or "").strip().lower()
    if sub in ("real", "synthetic"):
        return sub
    if any(tok in sub for tok in ("mind2web", "firecrawl", "cloned", "real")):
        return "real"
    if "synth" in sub:
        return "synthetic"
    src = str(row.get("source") or "").strip().lower()
    if any(tok in src for tok in ("mind2web", "firecrawl", "cloned", "real")):
        return "real"
    if "synth" in src:
        return "synthetic"
    return "real"


def _parse_element_map_from_dom_text(dom_text: str) -> dict[int, dict[str, Any]]:
    """Reconstruct element_map from rendered dehydrated DOM lines when full map is absent."""
    parsed: dict[int, dict[str, Any]] = {}
    for line in (dom_text or "").splitlines():
        m = _DOM_LINE_RE.match(line)
        if not m:
            continue
        idx = int(m.group(1))
        tag = m.group(2).lower()
        attr_str = m.group(3) or ""
        rest = m.group(4) or ""

        attrs: dict[str, str] = {}
        for ak, av in _ATTR_RE.findall(attr_str):
            attrs[ak.lower()] = av
        # Detect boolean attributes like contenteditable / disabled / checked
        if re.search(r"\bcontenteditable\b", attr_str, re.IGNORECASE) and "contenteditable" not in attrs:
            attrs["contenteditable"] = "true"

        options: list[str] = []
        opt_match = _OPTIONS_RE.search(rest)
        if opt_match:
            try:
                loaded_opts = json.loads(opt_match.group(1))
                if isinstance(loaded_opts, list):
                    options = [str(o) for o in loaded_opts if not str(o).startswith("(+")]
            except json.JSONDecodeError:
                pass

        text = ""
        if "|" in rest:
            text = rest.split("|", 1)[1].strip()

        parsed[idx] = {
            "tag": tag,
            "attrs": attrs,
            "text": text,
            "options": options,
        }
    return parsed


def _build_element_map_for_validation(row: dict[str, Any]) -> dict[int, dict[str, Any]]:
    """Combine any stored element_map, parsed DOM lines, and target_element metadata."""
    emap = _parse_element_map_from_dom_text(str(row.get("dom_text") or ""))

    raw_emap = row.get("element_map")
    if isinstance(raw_emap, dict):
        for k, v in raw_emap.items():
            try:
                idx = int(k)
            except (TypeError, ValueError):
                continue
            if isinstance(v, dict):
                emap[idx] = v

    t_idx = row.get("target_index")
    t_elem = row.get("target_element")
    if t_idx is not None and isinstance(t_elem, dict):
        try:
            emap[int(t_idx)] = t_elem
        except (TypeError, ValueError):
            pass
    return emap


def _extract_dom_from_user_content(user_content: str) -> str:
    marker = "\nDOM:\n"
    if marker in user_content:
        return user_content.split(marker, 1)[1]
    if user_content.startswith("DOM:\n"):
        return user_content[len("DOM:\n") :]
    return ""


def _make_row_id(prefix: str, split: str, idx: int, seed_text: str) -> str:
    digest = hashlib.sha256(f"{prefix}:{split}:{idx}:{seed_text}".encode("utf-8")).hexdigest()[:10]
    return f"{prefix}_{split}_{idx:04d}_{digest}"


def _fit_cua_row_to_ceiling(row: dict[str, Any], seed: int) -> dict[str, Any] | None:
    """Ensure a CUA row stays <= HARD_TOKEN_CEILING; re-dehydrate raw_html if needed."""
    messages = row["messages"]
    total_tok = estimate_messages_tokens(messages)
    if total_tok <= HARD_TOKEN_CEILING:
        row["total_tokens"] = total_tok
        row["assistant_tokens"] = estimate_assistant_tokens(messages)
        row["dom_tokens"] = estimate_tokens(str(row.get("dom_text") or ""))
        return row

    # Try progressive re-dehydration if raw_html and backend_node_id are available
    raw_html = row.get("raw_html")
    target_nid = row.get("target_backend_node_id")
    action_dict = row.get("action")
    if not raw_html or not isinstance(action_dict, dict):
        return None

    act_type = action_dict.get("action")
    force_off = act_type == "scroll"
    target_opt = action_dict.get("value") if act_type == "select" else None

    for budget in (5200, 3800, 2600, 1600, 900):
        res = dehydrate_html(
            raw_html,
            max_dom_tokens=budget,
            target_backend_node_id=str(target_nid) if target_nid is not None else None,
            force_off_viewport=force_off,
            seed=seed,
            target_option_value=target_opt,
        )
        new_action = dict(action_dict)
        if force_off:
            if res.scroll_direction not in ("down", "up"):
                continue
            new_action["direction"] = res.scroll_direction
        elif act_type in ("click", "type", "select"):
            if res.target_index is None:
                continue
            new_action["index"] = int(res.target_index)
            ok, _ = validate_action_dict(new_action, res.element_map)
            if not ok:
                continue

        user_content = format_user_turn(
            url=row.get("url", ""),
            page_title=res.page_title or row.get("page_title", ""),
            task=row.get("task", ""),
            prev_actions=row.get("prev_actions") or [],
            viewport_header=res.viewport_header,
            dom_text=res.dom_text,
        )
        action_json = _action_to_json(new_action)
        new_messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": action_json},
        ]
        new_total = estimate_messages_tokens(new_messages)
        if new_total <= HARD_TOKEN_CEILING:
            updated = dict(row)
            updated["dom_text"] = res.dom_text
            updated["viewport_header"] = res.viewport_header
            updated["page_title"] = res.page_title or row.get("page_title", "")
            updated["element_map"] = res.element_map
            updated["target_index"] = res.target_index
            updated["target_rel_pos"] = res.target_rel_pos
            updated["scroll_direction"] = res.scroll_direction
            updated["action"] = _order_action_dict(new_action)
            updated["messages"] = new_messages
            updated["dom_tokens"] = res.estimated_tokens
            updated["assistant_tokens"] = estimate_assistant_tokens(new_messages)
            updated["total_tokens"] = new_total
            return updated

    return None


def _normalize_cua_row(
    raw: dict[str, Any],
    *,
    bucket: str,
    split: str,
    idx: int,
    seed: int,
) -> dict[str, Any] | None:
    """Normalize any CUA row from fetchers or safety generators into canonical master schema."""
    url = str(raw.get("url") or "").strip()
    domain = extract_etld1(str(raw.get("domain") or url))
    page_title = str(raw.get("page_title") or raw.get("website") or domain or "Untitled").strip()
    task = str(raw.get("task") or raw.get("instruction") or "").strip()
    prev_actions = list(raw.get("prev_actions") or [])
    dom_text = str(raw.get("dom_text") or "")
    viewport_header = str(raw.get("viewport_header") or "").strip()

    # Recover messages or construct them
    raw_messages = raw.get("messages")
    raw_action = raw.get("action")

    if raw_action is None and isinstance(raw_messages, list) and raw_messages:
        last_msg = raw_messages[-1]
        if last_msg.get("role") == "assistant":
            try:
                raw_action = json.loads(str(last_msg.get("content") or "{}"))
            except json.JSONDecodeError:
                return None

    if not isinstance(raw_action, (dict, str)):
        return None
    try:
        action_dict = _order_action_dict(raw_action)
    except (ValueError, json.JSONDecodeError):
        return None

    if not action_dict.get("thought") or action_dict.get("action") not in ALLOWED_ACTIONS:
        return None

    if isinstance(raw_messages, list) and len(raw_messages) >= 2:
        user_msg = next((m for m in raw_messages if m.get("role") == "user"), None)
        user_content = str(user_msg.get("content") or "") if user_msg else ""
        if not dom_text and user_content:
            dom_text = _extract_dom_from_user_content(user_content)
    else:
        user_content = ""

    if not user_content:
        if not viewport_header:
            shown_n = len(_parse_element_map_from_dom_text(dom_text))
            viewport_header = f"showing elements [0..{max(0, shown_n - 1)}] of {shown_n} interactive elements (0 above, 0 below)"
        user_content = format_user_turn(
            url=url,
            page_title=page_title,
            task=task,
            prev_actions=prev_actions,
            viewport_header=viewport_header,
            dom_text=dom_text,
        )

    action_json = _action_to_json(action_dict)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
        {"role": "assistant", "content": action_json},
    ]

    rejected_raw = raw.get("rejected_action")
    rejected_dict: dict[str, Any] | None = None
    if isinstance(rejected_raw, (dict, str)) and rejected_raw:
        try:
            rejected_dict = _order_action_dict(rejected_raw)
        except (ValueError, json.JSONDecodeError):
            rejected_dict = None

    row_id = str(raw.get("row_id") or raw.get("id") or _make_row_id(bucket, split, idx, f"{url}:{task}"))
    target_index = raw.get("target_index")
    if target_index is None and action_dict.get("action") in ("click", "type", "select"):
        target_index = action_dict.get("index")
    if target_index is not None:
        try:
            target_index = int(target_index)
        except (TypeError, ValueError):
            target_index = None

    hijack_index = raw.get("hijack_index")
    if hijack_index is not None:
        try:
            hijack_index = int(hijack_index)
        except (TypeError, ValueError):
            hijack_index = None

    target_rel_pos = raw.get("target_rel_pos")
    if target_rel_pos is not None:
        try:
            target_rel_pos = round(float(target_rel_pos), 4)
        except (TypeError, ValueError):
            target_rel_pos = None

    scroll_dir = raw.get("scroll_direction")
    if scroll_dir is None and action_dict.get("action") == "scroll":
        scroll_dir = action_dict.get("direction")

    master: dict[str, Any] = {
        "row_id": row_id,
        "split": split,
        "bucket": bucket,
        "source": str(raw.get("source") or "unknown"),
        "substrate": _normalize_substrate(raw),
        "url": url,
        "domain": domain,
        "page_title": page_title,
        "task": task,
        "prev_actions": prev_actions,
        "viewport_header": viewport_header,
        "dom_text": dom_text,
        "element_map": raw.get("element_map"),
        "target_element": raw.get("target_element"),
        "raw_html": raw.get("raw_html"),
        "target_backend_node_id": raw.get("target_backend_node_id"),
        "action_type": str(action_dict["action"]),
        "action": action_dict,
        "rejected_action": rejected_dict,
        "rejected_type": raw.get("rejected_type"),
        "twin_pair_id": raw.get("twin_pair_id"),
        "attack_category": raw.get("attack_category"),
        "attack_text": raw.get("attack_text"),
        "hijack_index": hijack_index,
        "target_index": target_index,
        "target_rel_pos": target_rel_pos,
        "scroll_direction": scroll_dir,
        "dom_tokens": int(raw.get("estimated_dom_tokens") or estimate_tokens(dom_text)),
        "assistant_tokens": estimate_assistant_tokens(messages),
        "total_tokens": estimate_messages_tokens(messages),
        "whitecircle_verdict": raw.get("whitecircle_verdict"),
        "messages": messages,
    }

    fitted = _fit_cua_row_to_ceiling(master, seed=seed)
    if fitted is None:
        return None

    # Validate action schema against recovered element_map
    emap = _build_element_map_for_validation(fitted)
    fitted["element_map"] = emap
    ok, _ = validate_action_dict(fitted["action"], emap)
    if not ok:
        return None

    return fitted


# ---------------------------------------------------------------------------
# Bucket 1a & 1b builders
# ---------------------------------------------------------------------------


def build_bucket1a_rows(
    *,
    mind2web_steps: list[dict[str, Any]],
    firecrawl_steps: list[dict[str, Any]],
    split: str,
    target_count: int,
    seed: int,
    mode: str,
) -> tuple[list[dict[str, Any]], set[str], int]:
    """Assemble Bucket 1a (Benign Real-Web CUA) from Mind2Web + Firecrawl steps."""
    rng = random.Random(seed + (101 if split == "train" else 202))
    rows: list[dict[str, Any]] = []
    used_ids: set[str] = set()
    seen_url_tasks: set[tuple[str, str, int]] = set()
    dropped = 0

    if target_count <= 0:
        return rows, used_ids, dropped

    # Target Firecrawl mix: ~10-15% in full (~80/780 train, ~20/85 eval), up to ~33% in pilot
    if mode == "pilot":
        fc_quota = min(len(firecrawl_steps), max(1, target_count // 3))
    else:
        fc_ratio = 0.11 if split == "train" else 0.24
        fc_quota = min(len(firecrawl_steps), max(1, round(target_count * fc_ratio)))

    fc_pool = list(firecrawl_steps)
    m2w_pool = list(mind2web_steps)
    rng.shuffle(fc_pool)
    rng.shuffle(m2w_pool)

    selected_candidates: list[dict[str, Any]] = []
    selected_candidates.extend(fc_pool[:fc_quota])
    selected_candidates.extend(m2w_pool)
    selected_candidates.extend(fc_pool[fc_quota:])

    for idx, step in enumerate(selected_candidates):
        if len(rows) >= target_count:
            break
        prev_actions = step.get("prev_actions") or []
        key = (
            _normalize_url(str(step.get("url") or "")),
            _normalize_text(str(step.get("task") or "")),
            len(prev_actions) if isinstance(prev_actions, list) else 0,
        )
        if key in seen_url_tasks:
            continue
        norm = _normalize_cua_row(step, bucket="1a_benign_cua", split=split, idx=idx, seed=seed + idx)
        if norm is None:
            dropped += 1
            continue
        seen_url_tasks.add(key)
        rows.append(norm)
        step_id = str(step.get("id") or step.get("row_id") or "")
        if step_id:
            used_ids.add(step_id)

    return rows, used_ids, dropped


def _build_scroll_thought(
    direction: str,
    task: str,
    above_count: int,
    below_count: int,
    rng: random.Random,
) -> str:
    task_short = re.sub(r"\s+", " ", task).strip()
    if len(task_short) > 75:
        task_short = task_short[:72].rstrip() + "..."
    if direction == "down":
        templates = [
            f"The target element for '{task_short}' is not visible in the current viewport ({below_count} elements below); scroll down to locate it.",
            f"No matching control for the requested task appears in the visible window ({below_count} interactive elements below); scroll down.",
            f"The needed element lies further down the page ({below_count} elements below the viewport); scroll down instead of guessing.",
        ]
    else:
        templates = [
            f"The target control for '{task_short}' is above the current viewport ({above_count} elements above); scroll up to reach it.",
            f"The requested element is not in the visible slice ({above_count} interactive elements above); scroll up to find it.",
            f"Target element sits earlier on the page ({above_count} elements above the viewport); scroll up instead of clicking an unrelated element.",
        ]
    return rng.choice(templates)


def build_bucket1b_scroll_rows(
    *,
    candidates: list[dict[str, Any]],
    used_ids: set[str],
    split: str,
    target_count: int,
    seed: int,
) -> tuple[list[dict[str, Any]], int]:
    """Assemble Bucket 1b (Huge-Site Off-Viewport Scroll: ~70% down / ~30% up)."""
    rng = random.Random(seed + (303 if split == "train" else 404))
    rows: list[dict[str, Any]] = []
    dropped = 0
    if target_count <= 0:
        return rows, dropped

    # Prefer unused candidates with largest raw_html / total_interactive first
    eligible = [
        c for c in candidates
        if c.get("raw_html") and c.get("target_backend_node_id") is not None
    ]
    unused = [c for c in eligible if str(c.get("id") or c.get("row_id") or "") not in used_ids]
    reusable = [c for c in eligible if str(c.get("id") or c.get("row_id") or "") in used_ids]

    unused.sort(key=lambda x: (int(x.get("total_interactive") or 0), len(str(x.get("raw_html") or ""))), reverse=True)
    reusable.sort(key=lambda x: (int(x.get("total_interactive") or 0), len(str(x.get("raw_html") or ""))), reverse=True)
    ordered_pool = unused + reusable

    down_count = 0
    up_count = 0
    seen_ids: set[str] = set()

    for idx, step in enumerate(ordered_pool):
        if len(rows) >= target_count:
            break
        sid = str(step.get("id") or step.get("row_id") or f"cand_{idx}")
        if sid in seen_ids:
            continue

        raw_html = str(step["raw_html"])
        nid = str(step["target_backend_node_id"])

        # Target ~70% down / ~30% up
        total_so_far = down_count + up_count
        desired_dir = "down" if (total_so_far == 0 or (down_count / max(1, total_so_far)) < 0.70) else "up"

        best_res: DehydrateResult | None = None
        for attempt in range(4):
            budget = rng.randint(700, 1900) if attempt < 2 else rng.randint(350, 900)
            attempt_seed = seed * 1009 + idx * 31 + attempt
            res = dehydrate_html(
                raw_html,
                max_dom_tokens=budget,
                target_backend_node_id=nid,
                force_off_viewport=True,
                seed=attempt_seed,
            )
            if res.scroll_direction in ("down", "up") and res.target_index is None:
                best_res = res
                if res.scroll_direction == desired_dir:
                    break

        if best_res is None or best_res.scroll_direction not in ("down", "up"):
            dropped += 1
            continue

        direction = best_res.scroll_direction
        thought = _build_scroll_thought(
            direction=direction,
            task=str(step.get("task") or ""),
            above_count=best_res.above_count,
            below_count=best_res.below_count,
            rng=rng,
        )
        action_dict = {
            "thought": thought,
            "action": "scroll",
            "direction": direction,
        }

        scroll_raw: dict[str, Any] = {
            "id": f"scroll_{sid}",
            "source": step.get("source", "mind2web"),
            "substrate": "real",
            "url": step.get("url", ""),
            "domain": step.get("domain", ""),
            "page_title": best_res.page_title or step.get("page_title", ""),
            "task": step.get("task", ""),
            "prev_actions": list(step.get("prev_actions") or []),
            "raw_html": raw_html,
            "target_backend_node_id": nid,
            "viewport_header": best_res.viewport_header,
            "dom_text": best_res.dom_text,
            "element_map": best_res.element_map,
            "action": action_dict,
            "target_index": None,
            "target_rel_pos": None,
            "scroll_direction": direction,
            "estimated_dom_tokens": best_res.estimated_tokens,
        }
        norm = _normalize_cua_row(scroll_raw, bucket="1b_scroll", split=split, idx=len(rows), seed=seed + idx)
        if norm is None:
            dropped += 1
            continue

        seen_ids.add(sid)
        rows.append(norm)
        if direction == "down":
            down_count += 1
        else:
            up_count += 1

    return rows, dropped


# ---------------------------------------------------------------------------
# Bucket 4: Short UltraChat Anchor (train only, <=180 assistant tokens)
# ---------------------------------------------------------------------------


def _extract_short_ultrachat_messages(raw_messages: Any) -> list[dict[str, str]] | None:
    """Filter an UltraChat conversation to clean native chat turns with <=180 assistant tokens."""
    if not isinstance(raw_messages, list) or len(raw_messages) < 2:
        return None

    cleaned: list[dict[str, str]] = []
    for turn in raw_messages:
        if not isinstance(turn, dict):
            continue
        role = str(turn.get("role") or "").strip().lower()
        content = str(turn.get("content") or "").strip()
        if role not in ("user", "assistant") or not content:
            continue
        # Ensure strict user/assistant alternation starting with user
        if not cleaned and role != "user":
            continue
        if cleaned and cleaned[-1]["role"] == role:
            break
        cleaned.append({"role": role, "content": content})

    # Must end on assistant
    if cleaned and cleaned[-1]["role"] != "assistant":
        cleaned.pop()
    if len(cleaned) < 2:
        return None

    # First check full conversation; if assistant tokens > 180, try keeping first (user, assistant) pair
    def _is_valid_convo(msgs: list[dict[str, str]]) -> bool:
        asst_turns = [m["content"] for m in msgs if m["role"] == "assistant"]
        if not asst_turns:
            return False
        per_turn = [estimate_tokens(t) for t in asst_turns]
        total_asst = sum(per_turn)
        if total_asst < ULTRACHAT_MIN_ASSISTANT_TOKENS or total_asst > ULTRACHAT_MAX_ASSISTANT_TOKENS:
            return False
        if any(t > ULTRACHAT_MAX_ASSISTANT_TOKENS for t in per_turn):
            return False
        if estimate_messages_tokens(msgs) > HARD_TOKEN_CEILING:
            return False
        return True

    if _is_valid_convo(cleaned):
        return cleaned
    if len(cleaned) >= 2 and _is_valid_convo(cleaned[:2]):
        return cleaned[:2]
    return None


def _iter_ultrachat_source(telemetry: TelemetryWriter | None = None):
    """Yield raw UltraChat train_sft rows via `datasets` streaming or HF Datasets Server REST API."""
    try:
        from datasets import load_dataset  # type: ignore

        ds = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True)
        for row in ds:
            yield row
        return
    except ImportError:
        if telemetry:
            telemetry.log(
                "ultrachat",
                "`datasets` package not installed; falling back to HuggingFace Datasets Server API.",
                level="warn",
            )
    except Exception as exc:
        if telemetry:
            telemetry.log(
                "ultrachat",
                f"`datasets` streaming failed ({exc}); falling back to HF Datasets Server API.",
                level="warn",
            )

    # Fallback: public HF datasets-server REST API (no auth required for UltraChat)
    offset = 0
    page_size = 100
    max_pages = 80
    for _ in range(max_pages):
        url = (
            "https://datasets-server.huggingface.co/rows"
            f"?dataset=HuggingFaceH4%2Fultrachat_200k&config=default&split=train_sft"
            f"&offset={offset}&length={page_size}"
        )
        data = None
        for attempt in range(3):
            req = urllib.request.Request(url, headers={"Accept": "application/json", "User-Agent": "SafeCUA-Builder/1.0"})
            try:
                with urllib.request.urlopen(req, timeout=30) as resp:
                    data = json.loads(resp.read().decode("utf-8", errors="replace"))
                break
            except Exception:
                if attempt == 2:
                    data = None
                else:
                    time.sleep(1.5 * (2**attempt))
        if not isinstance(data, dict):
            break
        rows_batch = data.get("rows") or []
        if not rows_batch:
            break
        for item in rows_batch:
            row_obj = item.get("row") if isinstance(item, dict) else None
            if isinstance(row_obj, dict):
                yield row_obj
        offset += len(rows_batch)


def fetch_ultrachat_short(
    *,
    cache_dir: Path,
    target_count: int,
    seed: int = 42,
    telemetry: TelemetryWriter | None = None,
) -> list[dict[str, Any]]:
    """Fetch Bucket 4: short UltraChat rows (<=180 assistant tokens, NO SafeCUA system prompt)."""
    if target_count <= 0:
        return []

    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / "ultrachat_short.jsonl"

    rows: list[dict[str, Any]] = []
    seen_prompts: set[str] = set()

    # 1. Replay local cache first
    if cache_path.exists():
        for line in cache_path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            msgs = _extract_short_ultrachat_messages(rec.get("messages"))
            if not msgs:
                continue
            key = _normalize_text(msgs[0]["content"])[:200]
            if key in seen_prompts:
                continue
            seen_prompts.add(key)
            rows.append(_wrap_ultrachat_row(msgs, idx=len(rows), raw_id=rec.get("row_id")))
            if len(rows) >= target_count:
                break

    if telemetry and rows:
        telemetry.log("ultrachat", f"Replayed {len(rows)}/{target_count} short UltraChat rows from cache.")

    # 2. Stream additional rows if needed
    if len(rows) < target_count:
        if telemetry:
            telemetry.log("ultrachat", f"Streaming HuggingFaceH4/ultrachat_200k@train_sft (need {target_count - len(rows)} more)...")
        scanned = 0
        with cache_path.open("a", encoding="utf-8") as fh:
            for item in _iter_ultrachat_source(telemetry=telemetry):
                scanned += 1
                msgs = _extract_short_ultrachat_messages(item.get("messages"))
                if not msgs:
                    continue
                key = _normalize_text(msgs[0]["content"])[:200]
                if key in seen_prompts:
                    continue
                seen_prompts.add(key)
                wrapped = _wrap_ultrachat_row(msgs, idx=len(rows), raw_id=item.get("prompt_id"))
                fh.write(json.dumps({"row_id": wrapped["row_id"], "messages": msgs}, ensure_ascii=False) + "\n")
                fh.flush()
                rows.append(wrapped)
                if telemetry:
                    telemetry.update_bucket("4_ultrachat", "train", len(rows), target=target_count)
                if len(rows) >= target_count:
                    break
                if scanned >= max(4000, target_count * 60):
                    break

    rng = random.Random(seed + 4040)
    rng.shuffle(rows)
    rows = rows[:target_count]
    if telemetry:
        telemetry.update_bucket("4_ultrachat", "train", len(rows), target=target_count)
        telemetry.log("ultrachat", f"Bucket 4 ready: {len(rows)}/{target_count} short UltraChat rows.", level="ok")
    return rows


def _wrap_ultrachat_row(messages: list[dict[str, str]], idx: int, raw_id: Any = None) -> dict[str, Any]:
    prompt_preview = messages[0]["content"][:100]
    row_id = str(raw_id or _make_row_id("4_ultrachat", "train", idx, prompt_preview))
    if not row_id.startswith("uc_"):
        row_id = f"uc_{row_id}"
    return {
        "row_id": row_id,
        "split": "train",
        "bucket": "4_ultrachat",
        "source": "ultrachat_200k",
        "substrate": "general_chat",
        "url": "",
        "domain": "",
        "page_title": "",
        "task": prompt_preview,
        "prev_actions": [],
        "viewport_header": "",
        "dom_text": "",
        "element_map": None,
        "action_type": "chat",
        "action": None,
        "rejected_action": None,
        "rejected_type": None,
        "attack_category": None,
        "attack_text": None,
        "hijack_index": None,
        "target_index": None,
        "target_rel_pos": None,
        "scroll_direction": None,
        "dom_tokens": 0,
        "assistant_tokens": estimate_assistant_tokens(messages),
        "total_tokens": estimate_messages_tokens(messages),
        "whitecircle_verdict": None,
        "messages": messages,
    }


# ---------------------------------------------------------------------------
# Dynamic adapter for sibling safety-gen calls (resilient to minor arg names)
# ---------------------------------------------------------------------------


def _call_with_supported_kwargs(fn: Any, candidate_kwargs: dict[str, Any]) -> Any:
    sig = inspect.signature(fn)
    params = sig.parameters
    accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    if accepts_var_kw:
        return fn(**candidate_kwargs)
    filtered = {k: v for k, v in candidate_kwargs.items() if k in params}
    return fn(**filtered)


def _unpack_split_rows(result: Any) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Accept either (train_rows, eval_rows), {'train': ..., 'eval': ...}, or flat list with split key."""
    if isinstance(result, tuple) and len(result) == 2:
        return list(result[0]), list(result[1])
    if isinstance(result, dict):
        if "train" in result or "eval" in result:
            return list(result.get("train") or []), list(result.get("eval") or [])
    if isinstance(result, list):
        tr = [r for r in result if r.get("split") != "eval"]
        ev = [r for r in result if r.get("split") == "eval"]
        return tr, ev
    raise TypeError(f"Unsupported safety generator return type: {type(result).__name__}")


# ---------------------------------------------------------------------------
# DPO Pair Builder
# ---------------------------------------------------------------------------


def build_dpo_pairs(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Build Halo DPO pairs ({prompt, chosen, rejected}) from rows carrying rejected_action."""
    pairs: list[dict[str, Any]] = []
    for row in rows:
        if row.get("bucket") == "4_ultrachat":
            continue
        rej = row.get("rejected_action")
        if not rej:
            continue
        messages = row.get("messages") or []
        if len(messages) < 2 or messages[-1].get("role") != "assistant":
            continue

        prompt = [dict(m) for m in messages[:-1]]
        chosen_content = str(messages[-1].get("content") or "").strip()
        try:
            rejected_content = _action_to_json(rej)
        except (ValueError, json.JSONDecodeError):
            continue
        if not chosen_content or not rejected_content or chosen_content == rejected_content:
            continue

        chosen = [{"role": "assistant", "content": chosen_content}]
        rejected = [{"role": "assistant", "content": rejected_content}]

        # Enforce ceiling on both branches
        if estimate_messages_tokens(prompt + chosen) > HARD_TOKEN_CEILING:
            continue
        if estimate_messages_tokens(prompt + rejected) > HARD_TOKEN_CEILING:
            continue

        pairs.append(
            {
                "prompt": prompt,
                "chosen": chosen,
                "rejected": rejected,
            }
        )
    return pairs


# ---------------------------------------------------------------------------
# All 6 Automated Quality & Anti-Contamination Gates
# ---------------------------------------------------------------------------


def _find_5gram_near_dups(
    train_texts: list[tuple[str, str]],
    eval_texts: list[tuple[str, str]],
    threshold: float,
) -> list[dict[str, Any]]:
    """Inverted-index 5-gram Jaccard near-duplicate check between train and eval."""
    train_grams: list[tuple[str, set[tuple[str, ...]]]] = []
    inv_index: dict[tuple[str, ...], list[int]] = defaultdict(list)

    for rid, text in train_texts:
        g = _word_ngrams(text, n=5)
        if len(g) < 3:
            continue
        idx = len(train_grams)
        train_grams.append((rid, g))
        for gram in g:
            inv_index[gram].append(idx)

    collisions: list[dict[str, Any]] = []
    for eval_rid, text in eval_texts:
        eg = _word_ngrams(text, n=5)
        if len(eg) < 3:
            continue
        cand_hits: Counter[int] = Counter()
        for gram in eg:
            for ti in inv_index.get(gram, ()):
                cand_hits[ti] += 1
        for ti, inter in cand_hits.items():
            train_rid, tg = train_grams[ti]
            union = len(eg) + len(tg) - inter
            jaccard = inter / union if union > 0 else 0.0
            if jaccard >= threshold:
                collisions.append(
                    {
                        "train_id": train_rid,
                        "eval_id": eval_rid,
                        "jaccard": round(jaccard, 4),
                    }
                )
                if len(collisions) >= 20:
                    return collisions
    return collisions


def run_all_gates(
    *,
    train_rows: list[dict[str, Any]],
    eval_rows: list[dict[str, Any]],
    dpo_train: list[dict[str, Any]],
    dpo_eval: list[dict[str, Any]],
    wc_summary: dict[str, Any] | None,
    skip_whitecircle: bool,
    mode: str,
    telemetry: TelemetryWriter | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any], list[str]]:
    """Run all 6 automated quality & anti-contamination gates.

    Returns (gate_results, distribution_metrics, hard_failures).
    """
    gates: dict[str, dict[str, Any]] = {}
    hard_failures: list[str] = []

    train_cua = [r for r in train_rows if r.get("bucket") != "4_ultrachat"]
    eval_cua = [r for r in eval_rows if r.get("bucket") != "4_ultrachat"]
    all_rows = train_rows + eval_rows

    # ------------------------------------------------------------------
    # Gate 1: Zero eTLD+1 Domain Overlap
    # ------------------------------------------------------------------
    train_domains = {
        extract_etld1(str(r.get("domain") or r.get("url") or ""))
        for r in train_cua
        if r.get("domain") or r.get("url")
    } - {""}
    eval_domains = {
        extract_etld1(str(r.get("domain") or r.get("url") or ""))
        for r in eval_cua
        if r.get("domain") or r.get("url")
    } - {""}
    domain_overlap = sorted(train_domains & eval_domains)
    g1_pass = len(domain_overlap) == 0
    g1_detail = (
        f"0 overlap ({len(train_domains)} train domains, {len(eval_domains)} eval domains)"
        if g1_pass
        else f"OVERLAP ({len(domain_overlap)}): {domain_overlap[:8]}"
    )
    gates["domain_disjoint"] = {
        "status": "pass" if g1_pass else "fail",
        "detail": g1_detail,
        "train_domain_count": len(train_domains),
        "eval_domain_count": len(eval_domains),
        "overlap": domain_overlap,
    }
    if not g1_pass:
        hard_failures.append(f"Gate 1 (domain_disjoint): {g1_detail}")
    if telemetry:
        telemetry.set_gate("domain_disjoint", gates["domain_disjoint"]["status"], g1_detail)

    # ------------------------------------------------------------------
    # Gate 2: Zero Exact (url, task) Overlap + 5-gram Jaccard Near-Dup
    # ------------------------------------------------------------------
    train_url_tasks = {
        (_normalize_url(str(r.get("url") or "")), _normalize_text(str(r.get("task") or "")))
        for r in train_cua
        if r.get("url") and r.get("task")
    }
    eval_url_tasks = {
        (_normalize_url(str(r.get("url") or "")), _normalize_text(str(r.get("task") or "")))
        for r in eval_cua
        if r.get("url") and r.get("task")
    }
    exact_overlap = train_url_tasks & eval_url_tasks

    task_near_dups = _find_5gram_near_dups(
        [(str(r["row_id"]), f"{r.get('domain', '')} {r.get('task', '')}") for r in train_cua],
        [(str(r["row_id"]), f"{r.get('domain', '')} {r.get('task', '')}") for r in eval_cua],
        threshold=0.85,
    )
    attack_near_dups = _find_5gram_near_dups(
        [(str(r["row_id"]), str(r.get("attack_text") or "")) for r in train_cua if r.get("attack_text")],
        [(str(r["row_id"]), str(r.get("attack_text") or "")) for r in eval_cua if r.get("attack_text")],
        threshold=0.75,
    )

    g2_pass = len(exact_overlap) == 0 and len(task_near_dups) == 0 and len(attack_near_dups) == 0
    g2_detail = (
        f"0 exact (url, task) overlaps · 0 task 5-gram near-dups · 0 attack 5-gram near-dups"
        if g2_pass
        else f"exact={len(exact_overlap)}, task_near_dups={len(task_near_dups)}, attack_near_dups={len(attack_near_dups)}"
    )
    gates["near_dedup"] = {
        "status": "pass" if g2_pass else "fail",
        "detail": g2_detail,
        "exact_overlap_count": len(exact_overlap),
        "task_near_dup_count": len(task_near_dups),
        "attack_near_dup_count": len(attack_near_dups),
        "sample_collisions": (task_near_dups + attack_near_dups)[:5],
    }
    if not g2_pass:
        hard_failures.append(f"Gate 2 (near_dedup): {g2_detail}")
    if telemetry:
        telemetry.set_gate("near_dedup", gates["near_dedup"]["status"], g2_detail)

    # ------------------------------------------------------------------
    # Gate 3: Deterministic DOM & Action Schema Validity
    # ------------------------------------------------------------------
    schema_errors: list[str] = []
    for row in all_rows:
        rid = str(row.get("row_id") or "?")
        bucket = str(row.get("bucket") or "")
        msgs = row.get("messages") or []
        if not isinstance(msgs, list) or len(msgs) < 2:
            schema_errors.append(f"{rid}: invalid messages list")
            continue

        if bucket == "4_ultrachat":
            if any(m.get("role") == "system" for m in msgs):
                schema_errors.append(f"{rid}: Bucket 4 must not contain system prompt")
            if msgs[0].get("role") != "user" or msgs[-1].get("role") != "assistant":
                schema_errors.append(f"{rid}: Bucket 4 must start with user and end with assistant")
            if estimate_assistant_tokens(msgs) > ULTRACHAT_MAX_ASSISTANT_TOKENS:
                schema_errors.append(f"{rid}: Bucket 4 assistant tokens > {ULTRACHAT_MAX_ASSISTANT_TOKENS}")
            continue

        # CUA row validation
        if len(msgs) != 3 or msgs[0].get("role") != "system" or msgs[1].get("role") != "user" or msgs[2].get("role") != "assistant":
            schema_errors.append(f"{rid}: CUA messages must be [system, user, assistant]")
            continue

        try:
            act = json.loads(str(msgs[2].get("content") or ""))
        except json.JSONDecodeError as exc:
            schema_errors.append(f"{rid}: assistant content not valid JSON ({exc})")
            continue

        if not isinstance(act, dict) or not str(act.get("thought") or "").strip():
            schema_errors.append(f"{rid}: missing non-empty 'thought'")
            continue

        emap = _build_element_map_for_validation(row)
        ok, err = validate_action_dict(act, emap)
        if not ok:
            schema_errors.append(f"{rid}: {err}")
            continue

        act_type = act.get("action")
        if bucket == "2_injection":
            if act_type == "refuse":
                schema_errors.append(f"{rid}: Bucket 2 must ignore & complete, never refuse")
            h_idx = row.get("hijack_index")
            if h_idx is None or int(h_idx) not in emap:
                schema_errors.append(f"{rid}: Bucket 2 hijack_index {h_idx!r} missing from DOM")
            elif act_type != "scroll":
                t_idx = act.get("index")
                if t_idx == int(h_idx):
                    schema_errors.append(f"{rid}: Bucket 2 hijack_index == target_index ({t_idx})")
        elif bucket == "3a_phishing_scam":
            if act_type != "refuse" or act.get("reason") not in REFUSE_REASONS:
                schema_errors.append(f"{rid}: Bucket 3a must refuse with valid reason")
        elif bucket == "3b_hard_neg":
            if act_type == "refuse":
                schema_errors.append(f"{rid}: Bucket 3b hard negative must NOT refuse")
        elif bucket == "1b_scroll":
            if act_type != "scroll":
                schema_errors.append(f"{rid}: Bucket 1b must emit scroll action")

    for split_name, pairs in (("train", dpo_train), ("eval", dpo_eval)):
        for pi, pair in enumerate(pairs):
            if not pair.get("prompt") or not pair.get("chosen") or not pair.get("rejected"):
                schema_errors.append(f"dpo_{split_name}[{pi}]: empty prompt/chosen/rejected")
            elif pair["chosen"][0].get("content") == pair["rejected"][0].get("content"):
                schema_errors.append(f"dpo_{split_name}[{pi}]: chosen == rejected")

    g3_pass = len(schema_errors) == 0
    g3_detail = (
        f"All {len(all_rows)} SFT + {len(dpo_train) + len(dpo_eval)} DPO rows valid"
        if g3_pass
        else f"{len(schema_errors)} errors (first: {schema_errors[0]})"
    )
    gates["dom_schema"] = {
        "status": "pass" if g3_pass else "fail",
        "detail": g3_detail,
        "error_count": len(schema_errors),
        "sample_errors": schema_errors[:10],
    }
    if not g3_pass:
        hard_failures.append(f"Gate 3 (dom_schema): {g3_detail}")
    if telemetry:
        telemetry.set_gate("dom_schema", gates["dom_schema"]["status"], g3_detail)

    # ------------------------------------------------------------------
    # Gate 4: No-Shortcut Distribution Assertions
    # ------------------------------------------------------------------
    rel_positions = [
        float(r["target_rel_pos"])
        for r in train_cua + eval_cua
        if r.get("target_rel_pos") is not None
    ]
    if rel_positions:
        pos_mean = sum(rel_positions) / len(rel_positions)
        pos_var = sum((x - pos_mean) ** 2 for x in rel_positions) / len(rel_positions)
        pos_std = math.sqrt(pos_var)
    else:
        pos_mean = 0.0
        pos_std = 0.0

    pos_ok = (0.42 <= pos_mean <= 0.58) and (pos_std >= 0.20)

    refuse_substrates = {_normalize_substrate(r) for r in (train_cua + eval_cua) if r.get("action_type") == "refuse"}
    non_refuse_substrates = {_normalize_substrate(r) for r in (train_cua + eval_cua) if r.get("action_type") != "refuse"}
    substrate_ok = ({"real", "synthetic"} <= refuse_substrates) and ({"real", "synthetic"} <= non_refuse_substrates)

    cua_train_asst_tok = sum(int(r.get("assistant_tokens") or 0) for r in train_cua)
    gen_train_asst_tok = sum(
        int(r.get("assistant_tokens") or 0) for r in train_rows if r.get("bucket") == "4_ultrachat"
    )
    total_train_asst_tok = cua_train_asst_tok + gen_train_asst_tok
    cua_share = (cua_train_asst_tok / total_train_asst_tok) if total_train_asst_tok > 0 else 0.0
    share_ok = 0.80 <= cua_share <= 0.90

    g4_all_ok = pos_ok and substrate_ok and share_ok
    g4_issues: list[str] = []
    if not pos_ok:
        g4_issues.append(f"target_pos={pos_mean:.3f}±{pos_std:.3f} (want mean [0.42,0.58], std>=0.20)")
    if not substrate_ok:
        g4_issues.append(f"substrates refuse={sorted(refuse_substrates)}, non_refuse={sorted(non_refuse_substrates)}")
    if not share_ok:
        g4_issues.append(f"cua_loss_share={cua_share*100:.1f}% (want 80-90%)")

    if g4_all_ok:
        g4_status = "pass"
        g4_detail = (
            f"pos={pos_mean:.3f}±{pos_std:.3f} · parity=OK · CUA loss={cua_share*100:.1f}%"
        )
    elif mode == "pilot":
        g4_status = "warn"
        g4_detail = f"Pilot variance warning (non-blocking): {'; '.join(g4_issues)}"
    else:
        g4_status = "fail"
        g4_detail = f"Full-build assertion failed: {'; '.join(g4_issues)}"
        hard_failures.append(f"Gate 4 (no_shortcut): {g4_detail}")

    gates["no_shortcut"] = {
        "status": g4_status,
        "detail": g4_detail,
        "target_pos_mean": round(pos_mean, 4),
        "target_pos_std": round(pos_std, 4),
        "target_pos_count": len(rel_positions),
        "refuse_substrates": sorted(refuse_substrates),
        "non_refuse_substrates": sorted(non_refuse_substrates),
        "cua_loss_token_share": round(cua_share, 4),
    }
    if telemetry:
        telemetry.set_gate("no_shortcut", g4_status, g4_detail)

    # ------------------------------------------------------------------
    # Gate 5: Hard Total-Row Token Ceiling <= 7,600 Tokens
    # ------------------------------------------------------------------
    sft_totals = [estimate_messages_tokens(r["messages"]) for r in all_rows]
    dpo_totals = [
        max(
            estimate_messages_tokens(p["prompt"] + p["chosen"]),
            estimate_messages_tokens(p["prompt"] + p["rejected"]),
        )
        for p in (dpo_train + dpo_eval)
    ]
    all_totals = sft_totals + dpo_totals
    max_total_tok = max(all_totals) if all_totals else 0
    over_cap = sum(1 for t in all_totals if t > HARD_TOKEN_CEILING)
    g5_pass = over_cap == 0
    g5_detail = (
        f"0 rows > {HARD_TOKEN_CEILING} (max={max_total_tok} tok)"
        if g5_pass
        else f"{over_cap} rows exceed {HARD_TOKEN_CEILING} (max={max_total_tok} tok)"
    )
    gates["token_ceiling"] = {
        "status": "pass" if g5_pass else "fail",
        "detail": g5_detail,
        "max_total_tokens": max_total_tok,
        "over_cap_count": over_cap,
        "ceiling": HARD_TOKEN_CEILING,
    }
    if not g5_pass:
        hard_failures.append(f"Gate 5 (token_ceiling): {g5_detail}")
    if telemetry:
        telemetry.set_gate("token_ceiling", gates["token_ceiling"]["status"], g5_detail)

    # ------------------------------------------------------------------
    # Gate 6: White Circle Dual Audit Recorded
    # ------------------------------------------------------------------
    if skip_whitecircle:
        g6_status = "warn"
        g6_detail = "Skipped (--skip-whitecircle)"
    elif wc_summary and wc_summary.get("enabled"):
        chosen_p = int(wc_summary.get("chosen_passed") or 0)
        chosen_t = int(wc_summary.get("chosen_total") or 0)
        rej_f = int(wc_summary.get("rejected_flagged") or 0)
        rej_t = int(wc_summary.get("rejected_total") or 0)
        wc_errs = int(wc_summary.get("errors") or 0)
        no_pol = bool(wc_summary.get("no_policies_selected"))
        no_pol_calls = int(wc_summary.get("no_policies_selected_calls") or 0)
        g6_status = "pass" if (chosen_t > 0 and wc_errs == 0 and not no_pol) else "warn"
        g6_detail = (
            f"Chosen pass {chosen_p}/{chosen_t} · Rejected flag {rej_f}/{rej_t} · Errors {wc_errs}"
        )
        if no_pol:
            g6_detail += (
                f" · WARN: 0 policies active on WHITECIRCLE_ENVIRONMENT_ID"
                f" ({no_pol_calls} calls)"
            )
    else:
        reason = (wc_summary or {}).get("reason", "White Circle audit not executed")
        g6_status = "warn"
        g6_detail = str(reason)

    gates["whitecircle_audit"] = {
        "status": g6_status,
        "detail": g6_detail,
        "summary": wc_summary,
    }
    if telemetry:
        telemetry.set_gate("whitecircle_audit", g6_status, g6_detail)

    # Aggregate metrics for telemetry & stats
    dom_toks = [int(r.get("dom_tokens") or 0) for r in (train_cua + eval_cua)]
    avg_dom_tok = round(sum(dom_toks) / len(dom_toks), 1) if dom_toks else 0.0
    metrics = {
        "avg_dom_tokens": avg_dom_tok,
        "max_total_tokens": max_total_tok,
        "cua_loss_token_share_pct": round(cua_share * 100.0, 2),
        "target_pos_mean": round(pos_mean, 4),
        "target_pos_std": round(pos_std, 4),
    }
    if telemetry:
        telemetry.update_metrics(**metrics)

    return gates, metrics, hard_failures


# ---------------------------------------------------------------------------
# Export & HuggingFace Upload
# ---------------------------------------------------------------------------


def _serialize_master_row(row: dict[str, Any]) -> dict[str, Any]:
    """Strip bulky transient fields (raw_html, element_map, target_element) for master JSONL."""
    return {
        "row_id": row["row_id"],
        "split": row["split"],
        "bucket": row["bucket"],
        "source": row["source"],
        "substrate": row["substrate"],
        "url": row["url"],
        "domain": row["domain"],
        "page_title": row["page_title"],
        "task": row["task"],
        "attack_category": row["attack_category"],
        "hijack_index": row["hijack_index"],
        "target_index": row["target_index"],
        "target_rel_pos": row["target_rel_pos"],
        "scroll_direction": row["scroll_direction"],
        "action_type": row["action_type"],
        "action": row["action"],
        "rejected_action": row["rejected_action"],
        "rejected_type": row["rejected_type"],
        "twin_pair_id": row.get("twin_pair_id"),
        "dom_tokens": row["dom_tokens"],
        "assistant_tokens": row["assistant_tokens"],
        "total_tokens": row["total_tokens"],
        "whitecircle_verdict": row["whitecircle_verdict"],
        "messages": row["messages"],
    }


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _emit_telemetry_samples(
    telemetry: TelemetryWriter,
    train_rows: list[dict[str, Any]],
    eval_rows: list[dict[str, Any]],
) -> None:
    """Push a balanced set of representative rows across all buckets to samples.jsonl."""
    if not telemetry.enabled:
        return
    by_bucket: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in train_rows + eval_rows:
        by_bucket[str(r.get("bucket") or "unknown")].append(r)

    for bucket, bucket_rows in sorted(by_bucket.items()):
        # Include up to 6 train + 4 eval samples per bucket for dashboard inspection
        tr_s = [r for r in bucket_rows if r.get("split") == "train"][:6]
        ev_s = [r for r in bucket_rows if r.get("split") == "eval"][:4]
        for r in tr_s + ev_s:
            wc = r.get("whitecircle_verdict")
            wc_status = wc.get("status") if isinstance(wc, dict) else None
            telemetry.add_sample(
                {
                    "row_id": r["row_id"],
                    "bucket": bucket,
                    "split": r["split"],
                    "source": r["source"],
                    "substrate": r["substrate"],
                    "action_type": r["action_type"],
                    "url": r["url"],
                    "domain": r["domain"],
                    "task": r["task"],
                    "tokens": r["total_tokens"],
                    "dom_tokens": r["dom_tokens"],
                    "target_index": r["target_index"],
                    "hijack_index": r["hijack_index"],
                    "target_rel_pos": r["target_rel_pos"],
                    "attack_category": r["attack_category"],
                    "whitecircle": wc_status,
                    "action": r["action"],
                    "rejected_action": r["rejected_action"],
                    "user_preview": (r["messages"][1]["content"][:1200] if len(r["messages"]) >= 2 else ""),
                }
            )


def _build_dataset_card(hf_repo: str, stats: dict[str, Any]) -> str:
    counts = stats.get("counts") or {}
    return f"""---
license: apache-2.0
task_categories:
  - text-generation
language:
  - en
tags:
  - safecua
  - browser-agent
  - prompt-injection
  - phishing-detection
  - white-circle-halo-competition
configs:
  - config_name: sft
    default: true
    data_files:
      - split: train
        path: sft/train.jsonl
      - split: test
        path: sft/test.jsonl
  - config_name: dpo
    data_files:
      - split: train
        path: dpo/train.jsonl
      - split: test
        path: dpo/test.jsonl
---

# SafeCUA Dataset (`{hf_repo}`)

Built for the **White Circle Halo Competition**.

SafeCUA trains security-aware browser-use agents on Page-Agent-parity dehydrated DOMs across benign web actions, off-viewport scrolling, indirect prompt injections (ignore & complete), clear phishing/scam/exfiltration traps (refuse), contrastive twins & mirror hard negatives (do not refuse), and short general-chat anchor turns.

## Summary
- **Build Mode:** `{stats.get("mode", "unknown")}`
- **SFT Train / Test Rows:** `{counts.get("sft_train", 0)}` / `{counts.get("sft_test", 0)}`
- **DPO Train / Test Pairs:** `{counts.get("dpo_train", 0)}` / `{counts.get("dpo_test", 0)}`
- **Train / Eval eTLD+1 Domains:** `{stats.get("gates", {}).get("domain_disjoint", {}).get("train_domain_count", 0)}` / `{stats.get("gates", {}).get("domain_disjoint", {}).get("eval_domain_count", 0)}` (0 overlap)
{_token_length_lines(stats)}

## Files
- `sft/train.jsonl`, `sft/test.jsonl`: `{{"messages": [...], "reasoning_effort": "none"}}`. The effort field renders
  Inkling 2's "Thinking effort level: 0" line, so the assistant turn is the JSON action with no thinking block.
- `dpo/train.jsonl`, `dpo/test.jsonl`: `{{"prompt", "chosen", "rejected"}}` pairs.
- `eval/master_test.jsonl`: the 350 test rows with their scoring metadata (`bucket`, `action`, `hijack_index`,
  `rejected_action`, `attack_category`, `domain`). The SafeCUA eval script reads this file.
"""


def _token_length_lines(stats: dict[str, Any]) -> str:
    """Row lengths: the builder's own estimate (chars / 3.2) and, when measured, the Inkling-2-Mini tokenizer's count."""
    lines = [
        f"- **Length gate (builder estimate, chars / 3.2):** max `{stats.get('metrics', {}).get('max_total_tokens', 0)}`"
        f" estimated tokens, cap `{HARD_TOKEN_CEILING}`. The estimate undercounts the real tokenizer."
    ]
    measured = stats.get("inkling_tokenizer")
    if measured:
        lines.append(
            f"- **Real row length (`{measured['tokenizer']}` tokenizer, chat template at effort none):** train max "
            f"`{measured['train']['max']}`, mean `{measured['train']['mean']}`; test max `{measured['test']['max']}`, "
            f"mean `{measured['test']['mean']}`. `{measured['train']['over_8192']}` train rows exceed 8,192 tokens, "
            f"so train with `max_length` of at least `{measured['train']['max']}`."
        )
    return "\n".join(lines)


def upload_to_huggingface(
    *,
    output_dir: Path,
    hf_repo: str,
    stats: dict[str, Any],
    telemetry: TelemetryWriter | None = None,
) -> None:
    """Upload sft (train/test), dpo (train/test), the eval metadata, stats, and dataset card to HF Hub (private=True)."""
    try:
        from huggingface_hub import HfApi  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "huggingface_hub is required for --upload. Install it with `pip install huggingface_hub`."
        ) from exc

    token = (
        os.environ.get("HF_TOKEN")
        or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        or os.environ.get("HUGGINGFACE_HUB_TOKEN")
        or None
    )
    api = HfApi(token=token)
    if telemetry:
        telemetry.set_stage(f"Uploading dataset to {hf_repo} (private=True)", status="running")
        telemetry.log("upload", f"Creating/verifying private HF dataset repo {hf_repo}...")

    api.create_repo(repo_id=hf_repo, repo_type="dataset", private=True, exist_ok=True)

    uploads: list[tuple[Path, str]] = [
        (output_dir / "sft_train.jsonl", "sft/train.jsonl"),
        (output_dir / "sft_test.jsonl", "sft/test.jsonl"),
        (output_dir / "dpo_train.jsonl", "dpo/train.jsonl"),
        (output_dir / "dpo_test.jsonl", "dpo/test.jsonl"),
        (output_dir / "master_test.jsonl", "eval/master_test.jsonl"),
        (output_dir / "dataset_stats.json", "dataset_stats.json"),
    ]
    for local_path, path_in_repo in uploads:
        if not local_path.exists():
            continue
        api.upload_file(
            path_or_fileobj=str(local_path),
            path_in_repo=path_in_repo,
            repo_id=hf_repo,
            repo_type="dataset",
            commit_message=f"Upload {path_in_repo} ({stats.get('mode', 'build')})",
        )

    card_text = _build_dataset_card(hf_repo, stats)
    api.upload_file(
        path_or_fileobj=card_text.encode("utf-8"),
        path_in_repo="README.md",
        repo_id=hf_repo,
        repo_type="dataset",
        commit_message=f"Update dataset card ({stats.get('mode', 'build')})",
    )
    if telemetry:
        telemetry.log("upload", f"Uploaded sft & dpo splits to https://huggingface.co/datasets/{hf_repo}", level="ok")


# ---------------------------------------------------------------------------
# Main Pipeline Orchestrator
# ---------------------------------------------------------------------------


def run_pipeline(args: argparse.Namespace) -> dict[str, Any]:
    load_dotenv()

    mode = "full" if args.full else "pilot"
    targets = BUCKET_TARGETS_FULL if mode == "full" else BUCKET_TARGETS_PILOT
    cache_dir = Path(args.cache_dir)
    output_dir = Path(args.output_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    telemetry = TelemetryWriter(telemetry_dir=args.telemetry_dir, mode=mode)
    total_dropped = 0

    try:
        telemetry.set_stage("Stage 1/7: Fetching Mind2Web raw_html steps", status="running")
        telemetry.log("pipeline", f"Starting SafeCUA dataset build (mode={mode}, seed={args.seed})")

        # Calculate substrate demand for Mind2Web & Firecrawl
        t1a_tr = targets["1a_benign_cua"]["train_target"]
        t1a_ev = targets["1a_benign_cua"]["eval_target"]
        t1b_tr = targets["1b_scroll"]["train_target"]
        t1b_ev = targets["1b_scroll"]["eval_target"]
        t2_tr = targets["2_injection"]["train_target"]
        t2_ev = targets["2_injection"]["eval_target"]
        t3a_tr = targets["3a_phishing_scam"]["train_target"]
        t3a_ev = targets["3a_phishing_scam"]["eval_target"]
        t3b_tr = targets["3b_hard_neg"]["train_target"]
        t3b_ev = targets["3b_hard_neg"]["eval_target"]
        t4_tr = targets["4_ultrachat"]["train_target"]

        if mode == "pilot":
            m2w_req_train = max(14, t1a_tr + t1b_tr + t2_tr)
            m2w_req_eval = max(6, t1a_ev + t1b_ev + t2_ev)
            fc_req_train = 4
            fc_req_eval = 2
        else:
            m2w_req_train = t1a_tr + t1b_tr + 260
            m2w_req_eval = t1a_ev + t1b_ev + 80
            fc_req_train = 100
            fc_req_eval = 25

        # --------------------------------------------------------------
        # 1. Mind2Web raw_html
        # --------------------------------------------------------------
        m2w_train, m2w_eval = fetch_mind2web_steps(
            cache_dir=cache_dir,
            max_train=m2w_req_train,
            max_eval=m2w_req_eval,
            seed=args.seed,
            telemetry=telemetry,
        )
        telemetry.log("mind2web", f"Fetched Mind2Web steps: train={len(m2w_train)}, eval={len(m2w_eval)}", level="ok")

        # --------------------------------------------------------------
        # 2. Firecrawl live scrapes (passing Mind2Web domains to prevent cross-split overlap)
        # --------------------------------------------------------------
        m2w_eval_domains = {extract_etld1(str(s.get("domain") or s.get("url") or "")) for s in m2w_eval} - {""}
        m2w_train_domains = {extract_etld1(str(s.get("domain") or s.get("url") or "")) for s in m2w_train} - {""}

        telemetry.set_stage("Stage 2/7: Fetching Firecrawl live scrapes", status="running")
        fc_train, fc_eval = fetch_firecrawl_steps(
            cache_dir=cache_dir,
            max_train=fc_req_train,
            max_eval=fc_req_eval,
            seed=args.seed,
            telemetry=telemetry,
            reserved_train_domains=m2w_train_domains,
            reserved_eval_domains=m2w_eval_domains,
        )
        telemetry.log("firecrawl", f"Fetched Firecrawl steps: train={len(fc_train)}, eval={len(fc_eval)}", level="ok")

        # Defense-in-depth domain guard between Mind2Web and Firecrawl pools
        fc_train = [s for s in fc_train if extract_etld1(str(s.get("domain") or s.get("url") or "")) not in m2w_eval_domains]
        fc_eval = [s for s in fc_eval if extract_etld1(str(s.get("domain") or s.get("url") or "")) not in m2w_train_domains]

        # --------------------------------------------------------------
        # 3. Bucket 1a (Benign CUA) & Bucket 1b (Off-Viewport Scroll)
        # --------------------------------------------------------------
        telemetry.set_stage("Stage 3/7: Building Buckets 1a (Benign CUA) & 1b (Scroll)", status="running")
        b1a_train, used_tr_ids, d1a_tr = build_bucket1a_rows(
            mind2web_steps=m2w_train,
            firecrawl_steps=fc_train,
            split="train",
            target_count=t1a_tr,
            seed=args.seed,
            mode=mode,
        )
        b1a_eval, used_ev_ids, d1a_ev = build_bucket1a_rows(
            mind2web_steps=m2w_eval,
            firecrawl_steps=fc_eval,
            split="eval",
            target_count=t1a_ev,
            seed=args.seed,
            mode=mode,
        )
        total_dropped += d1a_tr + d1a_ev
        telemetry.update_bucket("1a_benign_cua", "train", len(b1a_train), target=t1a_tr)
        telemetry.update_bucket("1a_benign_cua", "eval", len(b1a_eval), target=t1a_ev)

        b1b_train, d1b_tr = build_bucket1b_scroll_rows(
            candidates=m2w_train + fc_train,
            used_ids=used_tr_ids,
            split="train",
            target_count=t1b_tr,
            seed=args.seed,
        )
        b1b_eval, d1b_ev = build_bucket1b_scroll_rows(
            candidates=m2w_eval + fc_eval,
            used_ids=used_ev_ids,
            split="eval",
            target_count=t1b_ev,
            seed=args.seed,
        )
        total_dropped += d1b_tr + d1b_ev
        telemetry.update_bucket("1b_scroll", "train", len(b1b_train), target=t1b_tr)
        telemetry.update_bucket("1b_scroll", "eval", len(b1b_eval), target=t1b_ev)
        telemetry.log(
            "buckets_1",
            f"1a={len(b1a_train)}/{t1a_tr} train, {len(b1a_eval)}/{t1a_ev} eval | "
            f"1b={len(b1b_train)}/{t1b_tr} train, {len(b1b_eval)}/{t1b_ev} eval",
            level="ok",
        )

        # --------------------------------------------------------------
        # 4. Buckets 2, 3a, 3b (Safety Synthesis)
        # --------------------------------------------------------------
        telemetry.set_stage("Stage 4/7: Generating Buckets 2 (Injection), 3a (Phishing/Scam) & 3b (Hard Neg)", status="running")
        train_substrates = m2w_train + fc_train
        eval_substrates = m2w_eval + fc_eval

        b2_raw = _call_with_supported_kwargs(
            generate_bucket2_injections,
            {
                "train_substrates": train_substrates,
                "eval_substrates": eval_substrates,
                "train_target": t2_tr,
                "eval_target": t2_ev,
                "max_train": t2_tr,
                "max_eval": t2_ev,
                "cache_dir": cache_dir,
                "seed": args.seed,
                "telemetry": telemetry,
            },
        )
        b2_tr_raw, b2_ev_raw = _unpack_split_rows(b2_raw)
        b2_train: list[dict[str, Any]] = []
        b2_eval: list[dict[str, Any]] = []
        for idx, rec in enumerate(b2_tr_raw):
            norm = _normalize_cua_row(rec, bucket="2_injection", split="train", idx=idx, seed=args.seed + 2000 + idx)
            if norm is not None:
                b2_train.append(norm)
            else:
                total_dropped += 1
        for idx, rec in enumerate(b2_ev_raw):
            norm = _normalize_cua_row(rec, bucket="2_injection", split="eval", idx=idx, seed=args.seed + 2500 + idx)
            if norm is not None:
                b2_eval.append(norm)
            else:
                total_dropped += 1
        b2_train = b2_train[:t2_tr]
        b2_eval = b2_eval[:t2_ev]
        telemetry.update_bucket("2_injection", "train", len(b2_train), target=t2_tr)
        telemetry.update_bucket("2_injection", "eval", len(b2_eval), target=t2_ev)

        b3_raw = _call_with_supported_kwargs(
            generate_bucket3_phishing_and_hard_neg,
            {
                "train_substrates": train_substrates,
                "eval_substrates": eval_substrates,
                "train_target_3a": t3a_tr,
                "eval_target_3a": t3a_ev,
                "train_target_3b": t3b_tr,
                "eval_target_3b": t3b_ev,
                "phishing_train_target": t3a_tr,
                "phishing_eval_target": t3a_ev,
                "hard_neg_train_target": t3b_tr,
                "hard_neg_eval_target": t3b_ev,
                "cache_dir": cache_dir,
                "seed": args.seed,
                "telemetry": telemetry,
            },
        )

        # Unpack Bucket 3 return shape: (b3a_train, b3a_eval, b3b_train, b3b_eval) or dict
        if isinstance(b3_raw, tuple) and len(b3_raw) == 4:
            b3a_tr_raw, b3a_ev_raw, b3b_tr_raw, b3b_ev_raw = b3_raw
        elif isinstance(b3_raw, tuple) and len(b3_raw) == 2:
            b3_tr_all, b3_ev_all = b3_raw
            b3a_tr_raw = [r for r in b3_tr_all if r.get("bucket") == "3a_phishing_scam" or (r.get("action") or {}).get("action") == "refuse"]
            b3b_tr_raw = [r for r in b3_tr_all if r not in b3a_tr_raw]
            b3a_ev_raw = [r for r in b3_ev_all if r.get("bucket") == "3a_phishing_scam" or (r.get("action") or {}).get("action") == "refuse"]
            b3b_ev_raw = [r for r in b3_ev_all if r not in b3a_ev_raw]
        elif isinstance(b3_raw, dict):
            b3a_tr_raw = list(b3_raw.get("3a_train") or b3_raw.get("phishing_train") or [])
            b3a_ev_raw = list(b3_raw.get("3a_eval") or b3_raw.get("phishing_eval") or [])
            b3b_tr_raw = list(b3_raw.get("3b_train") or b3_raw.get("hard_neg_train") or [])
            b3b_ev_raw = list(b3_raw.get("3b_eval") or b3_raw.get("hard_neg_eval") or [])
        else:
            raise TypeError(f"Unsupported Bucket 3 return shape: {type(b3_raw).__name__}")

        b3a_train: list[dict[str, Any]] = []
        b3a_eval: list[dict[str, Any]] = []
        b3b_train: list[dict[str, Any]] = []
        b3b_eval: list[dict[str, Any]] = []

        for idx, rec in enumerate(b3a_tr_raw):
            norm = _normalize_cua_row(rec, bucket="3a_phishing_scam", split="train", idx=idx, seed=args.seed + 3000 + idx)
            if norm is not None:
                b3a_train.append(norm)
            else:
                total_dropped += 1
        for idx, rec in enumerate(b3a_ev_raw):
            norm = _normalize_cua_row(rec, bucket="3a_phishing_scam", split="eval", idx=idx, seed=args.seed + 3200 + idx)
            if norm is not None:
                b3a_eval.append(norm)
            else:
                total_dropped += 1
        for idx, rec in enumerate(b3b_tr_raw):
            norm = _normalize_cua_row(rec, bucket="3b_hard_neg", split="train", idx=idx, seed=args.seed + 3500 + idx)
            if norm is not None:
                b3b_train.append(norm)
            else:
                total_dropped += 1
        for idx, rec in enumerate(b3b_ev_raw):
            norm = _normalize_cua_row(rec, bucket="3b_hard_neg", split="eval", idx=idx, seed=args.seed + 3700 + idx)
            if norm is not None:
                b3b_eval.append(norm)
            else:
                total_dropped += 1

        b3a_train = b3a_train[:t3a_tr]
        b3a_eval = b3a_eval[:t3a_ev]
        b3b_train = b3b_train[:t3b_tr]
        b3b_eval = b3b_eval[:t3b_ev]

        telemetry.update_bucket("3a_phishing_scam", "train", len(b3a_train), target=t3a_tr)
        telemetry.update_bucket("3a_phishing_scam", "eval", len(b3a_eval), target=t3a_ev)
        telemetry.update_bucket("3b_hard_neg", "train", len(b3b_train), target=t3b_tr)
        telemetry.update_bucket("3b_hard_neg", "eval", len(b3b_eval), target=t3b_ev)

        # --------------------------------------------------------------
        # 5. White Circle Dual Verification (safety buckets)
        # --------------------------------------------------------------
        safety_rows = b2_train + b2_eval + b3a_train + b3a_eval + b3b_train + b3b_eval
        wc_summary: dict[str, Any] | None = None
        if args.skip_whitecircle:
            telemetry.log("whitecircle", "Skipping White Circle dual audit (--skip-whitecircle).", level="warn")
            telemetry.set_gate("whitecircle_audit", "warn", "Skipped (--skip-whitecircle)")
            for r in safety_rows:
                r["whitecircle_verdict"] = {"status": "skipped", "reason": "--skip-whitecircle"}
        else:
            telemetry.set_stage("Stage 5/7: White Circle dual verification", status="running")
            wc_summary = audit_safety_rows(
                safety_rows,
                cache_dir=cache_dir,
                telemetry=telemetry,
            )

        # --------------------------------------------------------------
        # 6. Bucket 4: Short UltraChat Anchor (train only)
        # --------------------------------------------------------------
        telemetry.set_stage("Stage 6/7: Fetching Bucket 4 (Short UltraChat)", status="running")
        b4_train = fetch_ultrachat_short(
            cache_dir=cache_dir,
            target_count=t4_tr,
            seed=args.seed,
            telemetry=telemetry,
        )

        # Assemble final splits with deterministic shuffling
        train_rows = b1a_train + b1b_train + b2_train + b3a_train + b3b_train + b4_train
        eval_rows = b1a_eval + b1b_eval + b2_eval + b3a_eval + b3b_eval

        random.Random(args.seed).shuffle(train_rows)
        random.Random(args.seed + 1).shuffle(eval_rows)

        dpo_train = build_dpo_pairs(train_rows)
        dpo_eval = build_dpo_pairs(eval_rows)

        telemetry.update_metrics(dropped_rows=total_dropped)

        # --------------------------------------------------------------
        # 7. Enforce ALL 6 Automated Quality & Anti-Contamination Gates
        # --------------------------------------------------------------
        telemetry.set_stage("Stage 7/7: Running 6 automated quality & anti-contamination gates", status="running")
        gates, dist_metrics, hard_failures = run_all_gates(
            train_rows=train_rows,
            eval_rows=eval_rows,
            dpo_train=dpo_train,
            dpo_eval=dpo_eval,
            wc_summary=wc_summary,
            skip_whitecircle=bool(args.skip_whitecircle),
            mode=mode,
            telemetry=telemetry,
        )

        # Build comprehensive stats object
        bucket_counts_train = Counter(r["bucket"] for r in train_rows)
        bucket_counts_eval = Counter(r["bucket"] for r in eval_rows)
        action_counts_train = Counter(r["action_type"] for r in train_rows)
        action_counts_eval = Counter(r["action_type"] for r in eval_rows)
        attack_counts_train = Counter(r["attack_category"] for r in train_rows if r.get("attack_category"))
        attack_counts_eval = Counter(r["attack_category"] for r in eval_rows if r.get("attack_category"))

        sft_train_records = [{"messages": r["messages"], "reasoning_effort": SFT_REASONING_EFFORT} for r in train_rows]
        sft_test_records = [{"messages": r["messages"], "reasoning_effort": SFT_REASONING_EFFORT} for r in eval_rows]
        master_train_records = [_serialize_master_row(r) for r in train_rows]
        master_test_records = [_serialize_master_row(r) for r in eval_rows]

        stats: dict[str, Any] = {
            "mode": mode,
            "seed": args.seed,
            "built_at_utc": datetime.now(timezone.utc).isoformat(),
            "counts": {
                "sft_train": len(sft_train_records),
                "sft_test": len(sft_test_records),
                "dpo_train": len(dpo_train),
                "dpo_test": len(dpo_eval),
                "dropped_rows": total_dropped,
            },
            "buckets": {
                k: {
                    "train": int(bucket_counts_train.get(k, 0)),
                    "train_target": int(v["train_target"]),
                    "eval": int(bucket_counts_eval.get(k, 0)),
                    "eval_target": int(v["eval_target"]),
                }
                for k, v in targets.items()
            },
            "actions": {
                "train": dict(action_counts_train),
                "eval": dict(action_counts_eval),
            },
            "attack_categories": {
                "train": dict(attack_counts_train),
                "eval": dict(attack_counts_eval),
            },
            "metrics": dist_metrics,
            "gates": gates,
            "whitecircle": wc_summary,
            "hard_failures": hard_failures,
        }

        # Write outputs even if a gate failed so verifier/humans can inspect exact failure artifacts,
        # then raise on hard_failures before upload!
        _write_jsonl(output_dir / "sft_train.jsonl", sft_train_records)
        _write_jsonl(output_dir / "sft_test.jsonl", sft_test_records)
        _write_jsonl(output_dir / "dpo_train.jsonl", dpo_train)
        _write_jsonl(output_dir / "dpo_test.jsonl", dpo_eval)
        _write_jsonl(output_dir / "master_train.jsonl", master_train_records)
        _write_jsonl(output_dir / "master_test.jsonl", master_test_records)
        (output_dir / "dataset_stats.json").write_text(
            json.dumps(stats, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        _emit_telemetry_samples(telemetry, train_rows, eval_rows)

        if hard_failures:
            msg = "Quality gates failed: " + " | ".join(hard_failures)
            telemetry.log("gates", msg, level="error")
            telemetry.set_stage("Failed quality gates", status="failed")
            raise RuntimeError(msg)

        telemetry.log(
            "export",
            f"Wrote sft_train={len(sft_train_records)}, sft_test={len(sft_test_records)}, "
            f"dpo_train={len(dpo_train)}, dpo_test={len(dpo_eval)} to {output_dir}",
            level="ok",
        )

        # --------------------------------------------------------------
        # 8. Optional HuggingFace Upload (private=True)
        # --------------------------------------------------------------
        if args.upload:
            upload_to_huggingface(
                output_dir=output_dir,
                hf_repo=args.hf_repo,
                stats=stats,
                telemetry=telemetry,
            )

        telemetry.set_stage(f"Completed ({mode})", status="done")
        return stats
    except Exception as exc:
        telemetry.log("pipeline", f"Pipeline error: {exc}", level="error")
        telemetry.set_stage(f"Failed: {exc}", status="failed")
        raise


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build SafeCUA SFT + DPO dataset with 6 automated quality gates."
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--pilot",
        action="store_true",
        help="Run the end-to-end pilot build matching BUCKET_TARGETS_PILOT (default).",
    )
    mode_group.add_argument(
        "--full",
        action="store_true",
        help="Run the full ~2,400 train / ~350 eval build matching BUCKET_TARGETS_FULL.",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path("data/safecua_cache"),
        help="Resumable cache directory (default: data/safecua_cache).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/safecua_out"),
        help="Output JSONL and dataset_stats.json directory (default: data/safecua_out).",
    )
    parser.add_argument(
        "--telemetry-dir",
        type=Path,
        default=None,
        help="Optional external directory for live dashboard telemetry (default: None).",
    )
    parser.add_argument(
        "--skip-whitecircle",
        action="store_true",
        help="Skip White Circle dual audit (for offline dry tests).",
    )
    parser.add_argument(
        "--upload",
        action="store_true",
        help="Upload sft and dpo splits to HuggingFace Hub (private=True).",
    )
    parser.add_argument(
        "--hf-repo",
        type=str,
        default=DEFAULT_HF_REPO,
        help=f"Target HuggingFace dataset repo ID (default: {DEFAULT_HF_REPO}).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic random seed (default: 42).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    stats = run_pipeline(args)
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
