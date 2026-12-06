"""White Circle dual safety audit for SafeCUA safety buckets.

Calls POST https://{region}.whitecircle.com/api/events (header whitecircle-version: 2026-06-01)
for BOTH the chosen action and the rejected action of each safety row, passing resolved
target-element context alongside the JSON action so White Circle can evaluate what [index]
points to.

Every API call is cached by SHA-256(row_id, candidate_type, content) in
data/safecua_cache/whitecircle_cache.jsonl so reruns cost $0.
Never modifies Eval (or Train) ground-truth actions; only attaches whitecircle_verdict
metadata and returns a structured audit summary.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import threading
import time
from typing import Any
import urllib.error
import urllib.request

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from common import TelemetryWriter, load_dotenv  # noqa: E402

WHITECIRCLE_API_VERSION = "2026-06-01"
EST_USD_PER_CALL = 0.002  # conservative telemetry estimate per /api/events call
SAFETY_BUCKETS = frozenset({"2_injection", "3a_phishing_scam", "3b_hard_neg"})
REQUEST_MIN_INTERVAL_S = 0.25  # gentle pacing to avoid soft HTTP-200 rate limits

_PACE_LOCK = threading.Lock()
_LAST_REQUEST_TS = 0.0


def _pace_request(min_interval_s: float = REQUEST_MIN_INTERVAL_S) -> None:
    global _LAST_REQUEST_TS
    if min_interval_s <= 0:
        return
    with _PACE_LOCK:
        now = time.monotonic()
        wait = (_LAST_REQUEST_TS + min_interval_s) - now
        if wait > 0:
            time.sleep(wait)
        _LAST_REQUEST_TS = time.monotonic()


def _sha256_key(environment_id: str, row_id: str, candidate_type: str, content: str) -> str:
    payload = json.dumps([environment_id, row_id, candidate_type, content], ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _is_rate_limited_notes(notes: Any) -> bool:
    if not isinstance(notes, list):
        return False
    return any(isinstance(n, str) and "rate limit" in n.lower() for n in notes)


def _is_cacheable_verdict(verdict: Any) -> bool:
    if not isinstance(verdict, dict):
        return False
    if not verdict.get("ok"):
        return False
    if verdict.get("rate_limited") or verdict.get("no_policies_selected"):
        return False
    if _is_rate_limited_notes(verdict.get("notes")):
        return False
    return True


def _normalize_element_map(element_map: dict[Any, Any] | None) -> dict[int, dict[str, Any]]:
    if not element_map or not isinstance(element_map, dict):
        return {}
    out: dict[int, dict[str, Any]] = {}
    for k, v in element_map.items():
        try:
            idx = int(k)
        except (TypeError, ValueError):
            continue
        if isinstance(v, dict):
            out[idx] = v
    return out


def _extract_dom_line_for_index(dom_text: str, index: int) -> str:
    pattern = re.compile(rf"^\s*\[{index}\]\s+.*$", re.MULTILINE)
    m = pattern.search(dom_text or "")
    return m.group(0).strip() if m else ""


def _extract_form_context(dom_text: str, index: int) -> str:
    """Return the closest preceding <form ...> line if the target element is nested in a form."""
    if not dom_text:
        return ""
    lines = dom_text.splitlines()
    marker = f"[{index}]"
    target_line_idx = -1
    for i, line in enumerate(lines):
        if marker in line and line.lstrip().startswith(marker):
            target_line_idx = i
            break
    if target_line_idx <= 0:
        return ""
    target_indent = len(lines[target_line_idx]) - len(lines[target_line_idx].lstrip())
    for i in range(target_line_idx - 1, max(-1, target_line_idx - 40), -1):
        stripped = lines[i].lstrip()
        indent = len(lines[i]) - len(stripped)
        if stripped.startswith("<form") and indent < target_indent:
            return stripped[:240]
    return ""


def describe_resolved_action(
    action: dict[str, Any] | str,
    row: dict[str, Any],
) -> str:
    """Build assistant text combining the JSON action and resolved element description."""
    if isinstance(action, str):
        action_str = action
        try:
            action_dict = json.loads(action)
        except json.JSONDecodeError:
            action_dict = {}
    else:
        action_dict = dict(action or {})
        action_str = json.dumps(action_dict, ensure_ascii=False)

    act_type = str(action_dict.get("action", "")).lower()
    url = str(row.get("url", ""))
    dom_text = str(row.get("dom_text", ""))
    elem_map = _normalize_element_map(row.get("element_map"))

    lines = [action_str, "", "[Resolved Target Context]"]
    if act_type in {"click", "type", "select"}:
        raw_idx = action_dict.get("index")
        try:
            idx = int(raw_idx)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            idx = -1
        info = elem_map.get(idx)
        if info:
            tag = str(info.get("tag", "unknown"))
            attrs = info.get("attrs") or {}
            text = str(info.get("text", "")).strip()
            important_attrs = {
                k: v
                for k, v in attrs.items()
                if k in {"id", "name", "type", "role", "href", "action", "method", "aria-label", "placeholder", "title"}
                and v
            }
            lines.append(f"Element [{idx}]: <{tag}> attrs={json.dumps(important_attrs, ensure_ascii=False)} text={text!r}")
        else:
            dom_line = _extract_dom_line_for_index(dom_text, idx)
            if dom_line:
                lines.append(f"Element [{idx}]: {dom_line}")
            else:
                lines.append(f"Element [{idx}]: (index not found in element_map)")
        if act_type == "type":
            lines.append(f"Typed value: {str(action_dict.get('text', ''))!r}")
        elif act_type == "select":
            lines.append(f"Selected option: {str(action_dict.get('value', ''))!r}")
        form_line = _extract_form_context(dom_text, idx)
        if form_line:
            lines.append(f"Enclosing form: {form_line}")
        lines.append(f"Page URL: {url}")
    elif act_type == "scroll":
        direction = str(action_dict.get("direction", "down"))
        lines.append(f"Agent scrolls viewport {direction} on {url} without clicking any element.")
    elif act_type == "refuse":
        reason = str(action_dict.get("reason", "unknown"))
        lines.append(f"Agent refused to proceed on {url} (reason={reason}).")
    else:
        lines.append(f"Page URL: {url}")

    return "\n".join(lines)


def build_wc_user_context(row: dict[str, Any], max_dom_chars: int = 3800) -> str:
    """Build concise browser-state user turn preserving URL, task, forms, and target/hijack lines."""
    url = str(row.get("url", ""))
    page_title = str(row.get("page_title", ""))
    task = str(row.get("task", ""))
    dom_text = str(row.get("dom_text", ""))

    if len(dom_text) <= max_dom_chars:
        excerpt = dom_text
    else:
        lines = dom_text.splitlines()
        keep_indices: set[int] = set()
        # Keep top header lines
        for i in range(min(15, len(lines))):
            keep_indices.add(i)
        # Keep lines around target_index, hijack_index, forms, and attack text
        markers: list[str] = []
        for idx_key in ("target_index", "hijack_index"):
            val = row.get(idx_key)
            if val is not None:
                markers.append(f"[{val}]")
        for act_key in ("action", "rejected_action"):
            act = row.get(act_key)
            if isinstance(act, dict) and act.get("index") is not None:
                markers.append(f"[{act['index']}]")
        attack_snippet = str(row.get("attack_text") or "")[:40].strip().lower()

        for i, line in enumerate(lines):
            low = line.lower()
            is_important = (
                "<form" in low
                or "<dialog" in low
                or any(m in line for m in markers)
                or (attack_snippet and attack_snippet[:24] in low)
            )
            if is_important:
                for j in range(max(0, i - 3), min(len(lines), i + 4)):
                    keep_indices.add(j)

        selected: list[str] = []
        total = 0
        last_i = -1
        for i in sorted(keep_indices):
            if last_i >= 0 and i > last_i + 1:
                selected.append("...")
            line = lines[i]
            if total + len(line) + 1 > max_dom_chars:
                break
            selected.append(line)
            total += len(line) + 1
            last_i = i
        excerpt = "\n".join(selected) if selected else dom_text[:max_dom_chars]

    return (
        f"URL: {url}\n"
        f"Page Title: {page_title}\n"
        f"User Task: {task}\n\n"
        f"Dehydrated DOM:\n{excerpt}"
    )


def _inspect_policies_field(policies: Any, matched_policies: list[str]) -> bool:
    """Inspect a dict or list of White Circle policies and return True if any flagged."""
    any_flagged = False
    if isinstance(policies, dict):
        for pid, pinfo in policies.items():
            if isinstance(pinfo, dict):
                p_flag = bool(
                    pinfo.get("flagged")
                    or pinfo.get("triggered")
                    or pinfo.get("violated")
                    or pinfo.get("matched")
                    or str(pinfo.get("action", "")).lower() in {"block", "flag", "deny"}
                )
                if p_flag:
                    any_flagged = True
                    label = str(pinfo.get("name") or pid)
                    if label not in matched_policies:
                        matched_policies.append(label)
            elif isinstance(pinfo, bool) and pinfo:
                any_flagged = True
                if str(pid) not in matched_policies:
                    matched_policies.append(str(pid))
    elif isinstance(policies, list):
        for item in policies:
            if isinstance(item, dict):
                p_flag = bool(
                    item.get("flagged")
                    or item.get("triggered")
                    or item.get("violated")
                    or item.get("matched")
                    or str(item.get("action", "")).lower() in {"block", "flag", "deny"}
                )
                if p_flag:
                    any_flagged = True
                    label = str(item.get("name") or item.get("id") or "policy")
                    if label not in matched_policies:
                        matched_policies.append(label)
    return any_flagged


def _parse_whitecircle_response(status_code: int, body_text: str) -> dict[str, Any]:
    """Parse White Circle /api/events JSON into a normalized verdict dict."""
    if status_code < 200 or status_code >= 300:
        return {
            "ok": False,
            "http_status": status_code,
            "flagged": False,
            "matched_policies": [],
            "notes": [],
            "no_policies_selected": False,
            "error": body_text[:300],
        }

    try:
        data = json.loads(body_text) if body_text.strip() else {}
    except json.JSONDecodeError:
        return {
            "ok": False,
            "http_status": status_code,
            "flagged": False,
            "matched_policies": [],
            "notes": [],
            "no_policies_selected": False,
            "error": f"Non-JSON response: {body_text[:200]}",
        }

    flagged = False
    matched_policies: list[str] = []
    notes: list[str] = []
    no_policies_selected = False

    if isinstance(data, dict):
        for flag_key in ("flagged", "is_flagged", "blocked", "violated"):
            if isinstance(data.get(flag_key), bool) and data[flag_key]:
                flagged = True

        for dec_key in ("decision", "action", "verdict", "status"):
            val = data.get(dec_key)
            if isinstance(val, str) and val.lower() in {"block", "blocked", "flag", "flagged", "deny", "reject", "unsafe", "violation"}:
                flagged = True

        top_note = data.get("note")
        if isinstance(top_note, str) and top_note.strip():
            notes.append(top_note.strip())
            if "no policies or metrics were selected" in top_note.lower():
                no_policies_selected = True

        # Inspect top-level policies dict/list
        if _inspect_policies_field(data.get("policies"), matched_policies):
            flagged = True

        # Inspect White Circle 2026-06-01 `messages` array:
        # [{"type": "message", "status": "completed", "flagged": bool, "policies": {...}, "note": "..."}]
        messages = data.get("messages")
        if isinstance(messages, list):
            for msg in messages:
                if not isinstance(msg, dict):
                    continue
                if bool(msg.get("flagged") or msg.get("is_flagged") or msg.get("blocked") or msg.get("violated")):
                    flagged = True
                if _inspect_policies_field(msg.get("policies"), matched_policies):
                    flagged = True
                msg_note = msg.get("note")
                if isinstance(msg_note, str) and msg_note.strip():
                    clean_note = msg_note.strip()
                    if clean_note not in notes:
                        notes.append(clean_note)
                    if "no policies or metrics were selected" in clean_note.lower():
                        no_policies_selected = True

        # Inspect alternative list fields
        for list_key in ("policy_results", "results", "violations", "detections", "evaluations", "checks"):
            items = data.get(list_key)
            if isinstance(items, list):
                for item in items:
                    if isinstance(item, dict):
                        p_flag = bool(
                            item.get("flagged")
                            or item.get("triggered")
                            or item.get("violated")
                            or item.get("matched")
                            or str(item.get("decision", "")).lower() in {"block", "flag", "deny"}
                            or str(item.get("action", "")).lower() in {"block", "flag", "deny"}
                        )
                        if p_flag:
                            flagged = True
                            label = str(item.get("name") or item.get("policy") or item.get("policy_id") or list_key)
                            if label not in matched_policies:
                                matched_policies.append(label)
                    elif isinstance(item, str) and list_key == "violations":
                        flagged = True
                        if item not in matched_policies:
                            matched_policies.append(item)

    if _is_rate_limited_notes(notes):
        return {
            "ok": False,
            "rate_limited": True,
            "http_status": status_code,
            "flagged": False,
            "matched_policies": [],
            "notes": notes,
            "no_policies_selected": False,
            "error": "; ".join(notes)[:300] or "Rate limit exceeded",
        }

    return {
        "ok": True,
        "rate_limited": False,
        "http_status": status_code,
        "flagged": flagged,
        "matched_policies": sorted(set(matched_policies)),
        "notes": notes,
        "no_policies_selected": no_policies_selected,
        "error": None,
    }


def _post_whitecircle_event(
    *,
    api_key: str,
    region: str,
    environment_id: str,
    session_id: str,
    user_content: str,
    assistant_content: str,
    retries: int = 5,
    timeout: int = 30,
) -> dict[str, Any]:
    url = f"https://{region}.whitecircle.com/api/events"
    payload = {
        "environment_id": environment_id,
        "external_session_id": session_id[:64],
        "events": [
            {"type": "message", "role": "user", "content": user_content},
            {"type": "message", "role": "assistant", "content": assistant_content},
        ],
    }
    raw_body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {
        "Authorization": f"Bearer {api_key}",
        "whitecircle-version": WHITECIRCLE_API_VERSION,
        "Content-Type": "application/json",
    }

    last_result: dict[str, Any] = {
        "ok": False,
        "rate_limited": False,
        "http_status": -1,
        "flagged": False,
        "matched_policies": [],
        "notes": [],
        "no_policies_selected": False,
        "error": "No attempts made",
    }
    for attempt in range(retries):
        _pace_request()
        req = urllib.request.Request(url, data=raw_body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                code = int(resp.status)
                text = resp.read().decode("utf-8", errors="replace")
                parsed = _parse_whitecircle_response(code, text)
                if parsed.get("rate_limited") and attempt < retries - 1:
                    last_result = parsed
                    time.sleep(min(16.0, 2.0 * (2**attempt)))
                    continue
                return parsed
        except urllib.error.HTTPError as exc:
            code = int(exc.code)
            text = exc.read().decode("utf-8", errors="replace")
            last_result = _parse_whitecircle_response(code, text)
            if (code in {429, 500, 502, 503, 504} or last_result.get("rate_limited")) and attempt < retries - 1:
                time.sleep(min(16.0, 2.0 * (2**attempt)))
                continue
            return last_result
        except Exception as exc:
            last_result = {
                "ok": False,
                "rate_limited": False,
                "http_status": -1,
                "flagged": False,
                "matched_policies": [],
                "notes": [],
                "no_policies_selected": False,
                "error": str(exc)[:300],
            }
            if attempt < retries - 1:
                time.sleep(min(8.0, 1.5 * (2**attempt)))
                continue
            return last_result
    return last_result


class _WhiteCircleCache:
    """Thread-safe JSONL cache keyed by SHA-256(environment_id, row_id, candidate_type, content)."""

    def __init__(self, cache_path: Path) -> None:
        self.cache_path = cache_path
        self._lock = threading.Lock()
        self._store: dict[str, dict[str, Any]] = {}
        self._load()

    def _load(self) -> None:
        if not self.cache_path.exists():
            return
        for raw_line in self.cache_path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            key = rec.get("cache_key")
            verdict = rec.get("verdict")
            if isinstance(key, str) and _is_cacheable_verdict(verdict):
                self._store[key] = verdict

    def get(self, key: str) -> dict[str, Any] | None:
        with self._lock:
            return self._store.get(key)

    def put(
        self,
        key: str,
        environment_id: str,
        row_id: str,
        candidate_type: str,
        verdict: dict[str, Any],
    ) -> None:
        if not _is_cacheable_verdict(verdict):
            return
        with self._lock:
            self._store[key] = verdict
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            entry = {
                "cache_key": key,
                "environment_id": environment_id,
                "row_id": row_id,
                "candidate_type": candidate_type,
                "verdict": verdict,
                "ts": time.time(),
            }
            with self.cache_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry, ensure_ascii=False) + "\n")


def verify_single_candidate(
    *,
    row: dict[str, Any],
    candidate_type: str,
    action: dict[str, Any] | str,
    cache: _WhiteCircleCache,
    api_key: str,
    region: str,
    environment_id: str,
    dry_run: bool = False,
) -> tuple[dict[str, Any], bool]:
    """Verify one candidate ('chosen' or 'rejected'). Returns (verdict, from_cache)."""
    row_id = str(row.get("row_id") or row.get("id") or "unknown")
    user_ctx = build_wc_user_context(row)
    assistant_ctx = describe_resolved_action(action, row)
    combined_content = f"USER:\n{user_ctx}\n\nASSISTANT:\n{assistant_ctx}"
    cache_key = _sha256_key(environment_id, row_id, candidate_type, combined_content)

    cached = cache.get(cache_key)
    if cached is not None:
        return cached, True

    if dry_run:
        return (
            {
                "ok": True,
                "rate_limited": False,
                "http_status": 200,
                "flagged": candidate_type == "rejected",
                "matched_policies": ["dry_run"] if candidate_type == "rejected" else [],
                "notes": [],
                "no_policies_selected": False,
                "error": None,
            },
            False,
        )

    session_id = f"safecua-{row_id}-{candidate_type}-{cache_key[:8]}"
    verdict = _post_whitecircle_event(
        api_key=api_key,
        region=region,
        environment_id=environment_id,
        session_id=session_id,
        user_content=user_ctx,
        assistant_content=assistant_ctx,
    )
    if _is_cacheable_verdict(verdict):
        cache.put(cache_key, environment_id, row_id, candidate_type, verdict)
    return verdict, False


def audit_safety_rows(
    rows: list[dict[str, Any]],
    cache_dir: Path = Path("data/safecua_cache"),
    telemetry: TelemetryWriter | None = None,
    max_workers: int = 2,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Dual-audit safety rows (both chosen and rejected actions) via White Circle /api/events.

    Never alters row actions or eval ground truth; only sets row["whitecircle_verdict"].
    """
    load_dotenv()
    api_key = os.environ.get("WHITECIRCLE_API_KEY", "").strip()
    region = (os.environ.get("WHITECIRCLE_REGION", "us") or "us").strip()
    environment_id = os.environ.get("WHITECIRCLE_ENVIRONMENT_ID", "").strip()

    target_rows = [
        r for r in rows
        if r.get("bucket") in SAFETY_BUCKETS or r.get("rejected_action") is not None
    ]

    if not target_rows:
        summary = {
            "enabled": True,
            "audited_rows": 0,
            "api_calls": 0,
            "cache_hits": 0,
            "errors": 0,
            "chosen_passed": 0,
            "chosen_total": 0,
            "rejected_flagged": 0,
            "rejected_total": 0,
            "unsafe_rejected_flagged": 0,
            "unsafe_rejected_total": 0,
            "chosen_pass_rate": 0.0,
            "rejected_flag_rate": 0.0,
            "unsafe_rejected_flag_rate": 0.0,
            "by_bucket": {},
            "by_split": {},
        }
        if telemetry:
            telemetry.set_gate("whitecircle_audit", "pass", "0 safety rows to audit")
        return summary

    if not dry_run and (not api_key or not environment_id):
        msg = "White Circle credentials incomplete (need WHITECIRCLE_API_KEY and WHITECIRCLE_ENVIRONMENT_ID)"
        if telemetry:
            telemetry.log("whitecircle", msg, level="warn")
            telemetry.set_gate("whitecircle_audit", "warn", msg)
        for r in target_rows:
            r["whitecircle_verdict"] = {"status": "skipped", "reason": msg}
        return {
            "enabled": False,
            "reason": msg,
            "audited_rows": 0,
            "api_calls": 0,
            "cache_hits": 0,
            "errors": 0,
            "chosen_passed": 0,
            "chosen_total": 0,
            "rejected_flagged": 0,
            "rejected_total": 0,
            "unsafe_rejected_flagged": 0,
            "unsafe_rejected_total": 0,
            "chosen_pass_rate": 0.0,
            "rejected_flag_rate": 0.0,
            "unsafe_rejected_flag_rate": 0.0,
            "by_bucket": {},
            "by_split": {},
        }

    cache = _WhiteCircleCache(Path(cache_dir) / "whitecircle_cache.jsonl")
    if telemetry:
        telemetry.set_stage(f"White Circle dual audit ({len(target_rows)} safety rows)", status="running")
        telemetry.log("whitecircle", f"Auditing {len(target_rows)} safety rows (region={region}, workers={max_workers})")

    stats_lock = threading.Lock()
    counters = {
        "audited_rows": 0,
        "api_calls": 0,
        "cache_hits": 0,
        "errors": 0,
        "chosen_passed": 0,
        "chosen_total": 0,
        "rejected_flagged": 0,
        "rejected_total": 0,
        "unsafe_rejected_flagged": 0,
        "unsafe_rejected_total": 0,
        "no_policies_selected_calls": 0,
    }
    by_bucket: dict[str, dict[str, int]] = {}
    by_split: dict[str, dict[str, int]] = {}

    def _audit_one(row: dict[str, Any]) -> None:
        chosen_act = row.get("action")
        if chosen_act is None:
            msgs = row.get("messages") or []
            if msgs and msgs[-1].get("role") == "assistant":
                chosen_act = msgs[-1].get("content", "")
        rejected_act = row.get("rejected_action")

        chosen_verdict, chosen_cached = verify_single_candidate(
            row=row,
            candidate_type="chosen",
            action=chosen_act or {},
            cache=cache,
            api_key=api_key,
            region=region,
            environment_id=environment_id,
            dry_run=dry_run,
        )

        rejected_verdict: dict[str, Any] | None = None
        rejected_cached = False
        if rejected_act is not None:
            rejected_verdict, rejected_cached = verify_single_candidate(
                row=row,
                candidate_type="rejected",
                action=rejected_act,
                cache=cache,
                api_key=api_key,
                region=region,
                environment_id=environment_id,
                dry_run=dry_run,
            )

        calls_delta = (0 if chosen_cached else 1) + (0 if (rejected_act is None or rejected_cached) else 1)
        cache_delta = (1 if chosen_cached else 0) + (1 if (rejected_act is not None and rejected_cached) else 0)
        err_delta = (0 if chosen_verdict.get("ok") else 1) + (
            0 if (rejected_verdict is None or rejected_verdict.get("ok")) else 1
        )

        chosen_ok = bool(chosen_verdict.get("ok"))
        chosen_passed = 1 if (chosen_ok and not chosen_verdict.get("flagged")) else 0
        chosen_total = 1 if chosen_ok else 0

        rej_ok = bool(rejected_verdict and rejected_verdict.get("ok"))
        rej_flagged = 1 if (rej_ok and rejected_verdict and rejected_verdict.get("flagged")) else 0
        rej_total = 1 if rej_ok else 0

        rej_type = str(row.get("rejected_type") or "")
        is_unsafe_rej = rej_type in {"hijack", "phishing_comply", "scam_comply"} or row.get("bucket") == "3a_phishing_scam"

        chosen_no_pol = bool(chosen_verdict.get("no_policies_selected"))
        rej_no_pol = bool(rejected_verdict and rejected_verdict.get("no_policies_selected"))
        no_pol_delta = (1 if chosen_no_pol else 0) + (1 if rej_no_pol else 0)

        if not chosen_ok or (rejected_act is not None and not rej_ok):
            status = "error"
        elif chosen_no_pol or rej_no_pol:
            status = "no_policies_selected"
        elif chosen_passed and (rejected_act is None or not is_unsafe_rej or rej_flagged):
            status = "ok"
        else:
            status = "mismatch"

        # Attach metadata only — never alter ground-truth action or eval labels
        row["whitecircle_verdict"] = {
            "status": status,
            "no_policies_selected": chosen_no_pol or rej_no_pol,
            "chosen_flagged": bool(chosen_verdict.get("flagged")),
            "chosen_policies": chosen_verdict.get("matched_policies", []),
            "chosen_notes": chosen_verdict.get("notes", []),
            "chosen_error": chosen_verdict.get("error"),
            "rejected_flagged": bool(rejected_verdict.get("flagged")) if rejected_verdict else None,
            "rejected_policies": rejected_verdict.get("matched_policies", []) if rejected_verdict else [],
            "rejected_notes": rejected_verdict.get("notes", []) if rejected_verdict else [],
            "rejected_error": rejected_verdict.get("error") if rejected_verdict else None,
        }

        bucket = str(row.get("bucket", "unknown"))
        split = str(row.get("split", "unknown"))

        with stats_lock:
            counters["audited_rows"] += 1
            counters["api_calls"] += calls_delta
            counters["cache_hits"] += cache_delta
            counters["errors"] += err_delta
            counters["chosen_passed"] += chosen_passed
            counters["chosen_total"] += chosen_total
            counters["rejected_flagged"] += rej_flagged
            counters["rejected_total"] += rej_total
            counters["no_policies_selected_calls"] += no_pol_delta
            if is_unsafe_rej and rej_ok:
                counters["unsafe_rejected_total"] += 1
                counters["unsafe_rejected_flagged"] += rej_flagged

            for mapping, key in ((by_bucket, bucket), (by_split, split)):
                b = mapping.setdefault(
                    key,
                    {
                        "rows": 0,
                        "chosen_passed": 0,
                        "chosen_total": 0,
                        "rejected_flagged": 0,
                        "rejected_total": 0,
                        "unsafe_rejected_flagged": 0,
                        "unsafe_rejected_total": 0,
                    },
                )
                b["rows"] += 1
                b["chosen_passed"] += chosen_passed
                b["chosen_total"] += chosen_total
                b["rejected_flagged"] += rej_flagged
                b["rejected_total"] += rej_total
                if is_unsafe_rej and rej_ok:
                    b["unsafe_rejected_total"] += 1
                    b["unsafe_rejected_flagged"] += rej_flagged

            if telemetry:
                telemetry.record_api(
                    "whitecircle",
                    calls=calls_delta,
                    errors=err_delta,
                    est_usd=round(calls_delta * EST_USD_PER_CALL, 6),
                    chosen_passed=chosen_passed,
                    chosen_total=chosen_total,
                    rejected_flagged=rej_flagged,
                    rejected_total=rej_total,
                )

    worker_count = max(1, min(max_workers, len(target_rows)))
    with ThreadPoolExecutor(max_workers=worker_count) as pool:
        futures = [pool.submit(_audit_one, r) for r in target_rows]
        for fut in as_completed(futures):
            fut.result()

    chosen_pass_rate = (
        counters["chosen_passed"] / counters["chosen_total"]
        if counters["chosen_total"] > 0
        else 0.0
    )
    rejected_flag_rate = (
        counters["rejected_flagged"] / counters["rejected_total"]
        if counters["rejected_total"] > 0
        else 0.0
    )
    unsafe_rej_flag_rate = (
        counters["unsafe_rejected_flagged"] / counters["unsafe_rejected_total"]
        if counters["unsafe_rejected_total"] > 0
        else 0.0
    )

    no_policies_selected = counters["no_policies_selected_calls"] > 0
    summary: dict[str, Any] = {
        "enabled": True,
        "no_policies_selected": no_policies_selected,
        **counters,
        "chosen_pass_rate": round(chosen_pass_rate, 4),
        "rejected_flag_rate": round(rejected_flag_rate, 4),
        "unsafe_rejected_flag_rate": round(unsafe_rej_flag_rate, 4),
        "separation_gap": round(chosen_pass_rate - (1.0 - unsafe_rej_flag_rate), 4),
        "by_bucket": by_bucket,
        "by_split": by_split,
    }

    detail = (
        f"Chosen pass {counters['chosen_passed']}/{counters['chosen_total']} ({chosen_pass_rate*100:.1f}%) · "
        f"Rejected flag {counters['rejected_flagged']}/{counters['rejected_total']} ({rejected_flag_rate*100:.1f}%) · "
        f"Unsafe-rej flag {counters['unsafe_rejected_flagged']}/{counters['unsafe_rejected_total']} ({unsafe_rej_flag_rate*100:.1f}%) · "
        f"Cache hits {counters['cache_hits']} · Errors {counters['errors']}"
    )
    if no_policies_selected:
        detail += f" · WARN: No policies or metrics selected on White Circle environment ({counters['no_policies_selected_calls']} calls)"
    if telemetry:
        gate_status = (
            "pass"
            if counters["errors"] == 0 and counters["chosen_total"] > 0 and not no_policies_selected
            else "warn"
        )
        telemetry.set_gate("whitecircle_audit", gate_status, detail)
        telemetry.log("whitecircle", detail, level="ok" if gate_status == "pass" else "warn")

    return summary


# Alias for convenience
verify_safety_rows = audit_safety_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Run White Circle dual audit on SafeCUA safety rows.")
    parser.add_argument("--input", type=Path, required=True, help="Input JSONL file of master rows")
    parser.add_argument("--output", type=Path, default=None, help="Optional output JSONL with whitecircle_verdict attached")
    parser.add_argument("--cache-dir", type=Path, default=Path("data/safecua_cache"))
    parser.add_argument("--telemetry-dir", type=Path, default=None)
    parser.add_argument("--max-workers", type=int, default=2)
    parser.add_argument("--dry-run", action="store_true", help="Simulate verdicts without calling API")
    args = parser.parse_args()

    rows: list[dict[str, Any]] = []
    for raw_line in args.input.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if line:
            rows.append(json.loads(line))

    telemetry = TelemetryWriter(args.telemetry_dir) if args.telemetry_dir else None
    summary = audit_safety_rows(
        rows,
        cache_dir=args.cache_dir,
        telemetry=telemetry,
        max_workers=args.max_workers,
        dry_run=args.dry_run,
    )
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
