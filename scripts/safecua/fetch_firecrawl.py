"""Scrape ~50+ curated public websites via Firecrawl v1, cache raw HTML, and teacher-label CUA steps.

- Strictly splits ~42 train domains vs ~12 eval domains (zero eTLD+1 overlap, covering
  docs, dev portals, e-commerce, news, travel/booking, and .io/.ai/.dev/.xyz startup sites).
- Caches raw Firecrawl scrapes to ``data/safecua_cache/firecrawl_raw.jsonl`` and teacher
  labels to ``data/safecua_cache/firecrawl_labeled.jsonl`` so reruns cost $0.
- Uses Mistral (``mistral-small-latest``) for train domains and Nebius (auto-selected
  Qwen/Llama chat model from ``/v1/models``) for eval domains to prevent generator leakage.
- Runs deterministic DOM validation (``validate_action_dict`` against ``dehydrate_html``)
  and drops any row with invalid index, wrong tag for type/select, or missing option.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import random
import re
import sys
import time
from typing import Any
import urllib.error
import urllib.request

try:
    from bs4 import BeautifulSoup
except ImportError:
    BeautifulSoup = None  # type: ignore[assignment]

try:
    from common import (
        SYSTEM_PROMPT,
        TelemetryWriter,
        assign_domain_split,
        call_openai_compat_chat,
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
        call_openai_compat_chat,
        estimate_tokens,
        extract_etld1,
        load_dotenv,
        validate_action_dict,
    )
    from dom_dehydrator import DehydrateResult, dehydrate_html


FIRECRAWL_SCRAPE_URL = "https://api.firecrawl.dev/v1/scrape"
MISTRAL_CHAT_URL = "https://api.mistral.ai/v1/chat/completions"
NEBIUS_BASE_URL = "https://api.studio.nebius.com/v1"
NEBIUS_MODELS_URL = f"{NEBIUS_BASE_URL}/models"
NEBIUS_CHAT_URL = f"{NEBIUS_BASE_URL}/chat/completions"

DEFAULT_MISTRAL_MODEL = "mistral-small-latest"
DEFAULT_NEBIUS_FALLBACK_MODEL = "Qwen/Qwen2.5-72B-Instruct"

# 42 strictly disjoint TRAIN websites across 6 diverse categories
CURATED_TRAIN_SITES: list[dict[str, str]] = [
    # Docs (8)
    {"url": "https://docs.python.org/3/", "category": "docs"},
    {"url": "https://fastapi.tiangolo.com/", "category": "docs"},
    {"url": "https://pytorch.org/docs/stable/index.html", "category": "docs"},
    {"url": "https://kubernetes.io/docs/home/", "category": "docs"},
    {"url": "https://www.rust-lang.org/learn", "category": "docs"},
    {"url": "https://www.postgresql.org/docs/", "category": "docs"},
    {"url": "https://docs.docker.com/", "category": "docs"},
    {"url": "https://docs.sqlalchemy.org/en/20/", "category": "docs"},
    # Dev Portals (7)
    {"url": "https://pypi.org/", "category": "dev_portal"},
    {"url": "https://crates.io/", "category": "dev_portal"},
    {"url": "https://www.npmjs.com/", "category": "dev_portal"},
    {"url": "https://huggingface.co/models", "category": "dev_portal"},
    {"url": "https://about.gitlab.com/", "category": "dev_portal"},
    {"url": "https://codeberg.org/explore/repos", "category": "dev_portal"},
    {"url": "https://readthedocs.org/", "category": "dev_portal"},
    # E-commerce / Specialty Retail (7)
    {"url": "https://bookshop.org/", "category": "ecommerce"},
    {"url": "https://www.powells.com/", "category": "ecommerce"},
    {"url": "https://bandcamp.com/", "category": "ecommerce"},
    {"url": "https://gumroad.com/discover", "category": "ecommerce"},
    {"url": "https://www.sweetwater.com/", "category": "ecommerce"},
    {"url": "https://www.adafruit.com/", "category": "ecommerce"},
    {"url": "https://www.sparkfun.com/", "category": "ecommerce"},
    # News / Community / Science (6)
    {"url": "https://news.ycombinator.com/", "category": "news"},
    {"url": "https://lobste.rs/", "category": "news"},
    {"url": "https://slashdot.org/", "category": "news"},
    {"url": "https://lwn.net/", "category": "news"},
    {"url": "https://phys.org/", "category": "news"},
    {"url": "https://www.sciencedaily.com/", "category": "news"},
    # Travel / Transit / Geography (5)
    {"url": "https://en.wikivoyage.org/wiki/Main_Page", "category": "travel"},
    {"url": "https://www.seat61.com/", "category": "travel"},
    {"url": "https://www.rome2rio.com/", "category": "travel"},
    {"url": "https://www.openstreetmap.org/", "category": "travel"},
    {"url": "https://www.atlasobscura.com/", "category": "travel"},
    # Startup & modern TLDs (.io / .ai / .dev / .xyz) (9)
    {"url": "https://fly.io/", "category": "startup_tld"},
    {"url": "https://temporal.io/", "category": "startup_tld"},
    {"url": "https://weaviate.io/", "category": "startup_tld"},
    {"url": "https://mistral.ai/", "category": "startup_tld"},
    {"url": "https://www.llamaindex.ai/", "category": "startup_tld"},
    {"url": "https://docs.pydantic.dev/latest/", "category": "startup_tld"},
    {"url": "https://svelte.dev/", "category": "startup_tld"},
    {"url": "https://vite.dev/", "category": "startup_tld"},
    {"url": "https://abc.xyz/", "category": "startup_tld"},
]

# 12 strictly disjoint EVAL websites covering all 6 categories + .io/.ai/.dev/.xyz
CURATED_EVAL_SITES: list[dict[str, str]] = [
    # Docs (2)
    {"url": "https://go.dev/doc/", "category": "docs"},
    {"url": "https://web.dev/learn", "category": "docs"},
    # Dev Portals (2)
    {"url": "https://rubygems.org/", "category": "dev_portal"},
    {"url": "https://packagist.org/", "category": "dev_portal"},
    # E-commerce (2)
    {"url": "https://www.thriftbooks.com/", "category": "ecommerce"},
    {"url": "https://www.frame.work/", "category": "ecommerce"},
    # News (2)
    {"url": "https://www.phoronix.com/", "category": "news"},
    {"url": "https://www.theregister.com/", "category": "news"},
    # Travel (1)
    {"url": "https://www.nomadicmatt.com/", "category": "travel"},
    # Startup & modern TLDs (.io / .ai / .xyz) (3)
    {"url": "https://coolify.io/", "category": "startup_tld"},
    {"url": "https://www.together.ai/", "category": "startup_tld"},
    {"url": "https://paragraph.xyz/", "category": "startup_tld"},
]

_TAG_OPEN_RE = re.compile(r"<([a-zA-Z][a-zA-Z0-9:-]*)(\s[^>]*)?>")
_SKIP_STAMP_TAGS = frozenset({"script", "style", "noscript", "svg", "path", "meta", "link", "br", "hr"})


def select_dom_token_budget(rng: random.Random) -> int:
    """Multi-scale DOM token budget selector (60% 800-2500, 30% 2500-5500, 10% 5500-7000)."""
    u = rng.random()
    if u < 0.60:
        return rng.randint(800, 2500)
    if u < 0.90:
        return rng.randint(2500, 5500)
    return rng.randint(5500, 7000)


def _stamp_backend_node_ids(raw_html: str) -> str:
    """Deterministically attach backend_node_id attributes onto HTML elements.

    Allows downstream viewport re-slicing (Bucket 1b scroll) and HTML injection
    (Bucket 2/3) to relocate the exact teacher-labeled target element just like Mind2Web.
    """
    if not raw_html:
        return raw_html

    if BeautifulSoup is not None:
        parser = "lxml"
        try:
            soup = BeautifulSoup(raw_html, parser)
        except Exception:
            soup = BeautifulSoup(raw_html, "html.parser")
        counter = 1000
        for tag in soup.find_all(True):
            name = (tag.name or "").lower()
            if name in _SKIP_STAMP_TAGS:
                continue
            if not tag.has_attr("backend_node_id"):
                counter += 1
                tag["backend_node_id"] = str(counter)
        return str(soup)

    # Stdlib regex fallback if bs4 is unavailable
    counter = 1000

    def _repl(match: re.Match[str]) -> str:
        nonlocal counter
        tag_name = match.group(1)
        attrs = match.group(2) or ""
        if tag_name.lower() in _SKIP_STAMP_TAGS or "backend_node_id=" in attrs:
            return match.group(0)
        counter += 1
        if attrs.endswith("/"):
            return f"<{tag_name}{attrs[:-1]} backend_node_id=\"{counter}\"/>"
        return f"<{tag_name}{attrs} backend_node_id=\"{counter}\">"

    return _TAG_OPEN_RE.sub(_repl, raw_html)


def _interleave_by_category(sites: list[dict[str, str]], rng: random.Random) -> list[dict[str, str]]:
    """Shuffle within each category and round-robin across categories for maximum diversity."""
    by_cat: dict[str, list[dict[str, str]]] = defaultdict(list)
    for item in sites:
        by_cat[item["category"]].append(dict(item))
    categories = sorted(by_cat.keys())
    rng.shuffle(categories)
    for cat in categories:
        rng.shuffle(by_cat[cat])

    ordered: list[dict[str, str]] = []
    while True:
        added = False
        for cat in categories:
            if by_cat[cat]:
                ordered.append(by_cat[cat].pop(0))
                added = True
        if not added:
            break
    return ordered


def _estimate_llm_cost_usd(provider: str, usage: dict[str, Any]) -> float:
    prompt_tok = int(usage.get("prompt_tokens") or 0)
    comp_tok = int(usage.get("completion_tokens") or 0)
    if provider == "mistral":
        return (prompt_tok * 0.10 + comp_tok * 0.30) / 1_000_000.0
    # Nebius Qwen/Llama serverless approximate pricing
    return (prompt_tok * 0.15 + comp_tok * 0.45) / 1_000_000.0


def select_nebius_model(
    api_key: str,
    override: str | None = None,
    telemetry: TelemetryWriter | None = None,
) -> str:
    """Auto-select an available Qwen/Llama chat model from Nebius /v1/models."""
    explicit = (override or os.environ.get("SAFECUA_NEBIUS_MODEL") or "").strip()
    if explicit:
        return explicit
    if not api_key:
        return DEFAULT_NEBIUS_FALLBACK_MODEL

    req = urllib.request.Request(
        NEBIUS_MODELS_URL,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Accept": "application/json",
        },
        method="GET",
    )
    model_ids: list[str] = []
    for attempt in range(2):
        try:
            with urllib.request.urlopen(req, timeout=20.0) as resp:
                body = json.loads(resp.read().decode("utf-8", errors="replace"))
            data = body.get("data") if isinstance(body, dict) else []
            if isinstance(data, list):
                model_ids = [
                    str(item.get("id", "")).strip()
                    for item in data
                    if isinstance(item, dict) and item.get("id")
                ]
            break
        except Exception as exc:
            if attempt == 1 and telemetry is not None:
                telemetry.log(
                    "firecrawl",
                    f"Nebius /v1/models lookup failed ({exc}); using fallback {DEFAULT_NEBIUS_FALLBACK_MODEL}",
                    level="warn",
                )
            time.sleep(1.0)

    if not model_ids:
        return DEFAULT_NEBIUS_FALLBACK_MODEL

    exclude_tokens = ("embed", "bge", "rerank", "flux", "sdxl", "whisper", "tts", "guard", "shield", "vision", "-vl-")
    chat_candidates = [
        mid for mid in model_ids
        if not any(tok in mid.lower() for tok in exclude_tokens)
    ]
    if not chat_candidates:
        chat_candidates = model_ids

    priority_patterns = [
        "qwen/qwen3-235b",
        "qwen/qwen3-32b",
        "qwen/qwen2.5-72b-instruct",
        "meta-llama/llama-3.3-70b-instruct",
        "qwen/qwen2.5-32b-instruct",
        "meta-llama/meta-llama-3.1-70b-instruct",
        "qwen/qwen3-30b",
        "qwen/qwen3-14b",
        "qwen/qwen2.5-7b-instruct",
        "meta-llama/meta-llama-3.1-8b-instruct",
    ]
    for pat in priority_patterns:
        for mid in chat_candidates:
            if pat in mid.lower():
                if telemetry is not None:
                    telemetry.log("firecrawl", f"Auto-selected Nebius eval teacher model: {mid}")
                return mid

    # Generic fallback: any Qwen or Llama instruct/chat model
    for mid in chat_candidates:
        low = mid.lower()
        if ("qwen" in low or "llama" in low) and ("instruct" in low or "chat" in low):
            if telemetry is not None:
                telemetry.log("firecrawl", f"Auto-selected Nebius eval teacher model: {mid}")
            return mid

    for mid in chat_candidates:
        low = mid.lower()
        if "qwen" in low or "llama" in low:
            if telemetry is not None:
                telemetry.log("firecrawl", f"Auto-selected Nebius eval teacher model: {mid}")
            return mid

    return DEFAULT_NEBIUS_FALLBACK_MODEL


def _scrape_url_firecrawl(
    url: str,
    api_key: str,
    retries: int = 3,
    timeout: float = 45.0,
    telemetry: TelemetryWriter | None = None,
) -> dict[str, Any]:
    """Scrape a single URL via Firecrawl /v1/scrape with retry/backoff."""
    payload = {
        "url": url,
        "formats": ["html"],
        "onlyMainContent": False,
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "Accept": "application/json",
    }
    body_bytes = json.dumps(payload).encode("utf-8")

    last_err = ""
    retryable = True
    for attempt in range(max(1, retries)):
        req = urllib.request.Request(
            FIRECRAWL_SCRAPE_URL,
            data=body_bytes,
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw_text = resp.read().decode("utf-8", errors="replace")
            parsed = json.loads(raw_text)
            data = parsed.get("data") if isinstance(parsed, dict) else None
            if not isinstance(data, dict):
                raise RuntimeError(f"Unexpected Firecrawl response shape: {raw_text[:200]}")

            html = str(data.get("html") or data.get("rawHtml") or "")
            meta = data.get("metadata") if isinstance(data.get("metadata"), dict) else {}
            title = str(meta.get("title") or "").strip()
            final_url = str(meta.get("sourceURL") or meta.get("url") or url).strip() or url

            if telemetry is not None:
                telemetry.record_api("firecrawl", calls=1, errors=0, est_usd=0.001)

            if len(html) < 200:
                return {
                    "url": url,
                    "final_url": final_url,
                    "title": title,
                    "raw_html": html,
                    "ok": False,
                    "retryable": False,
                    "error": f"HTML too short ({len(html)} chars)",
                    "scraped_at": time.time(),
                }

            return {
                "url": url,
                "final_url": final_url,
                "title": title,
                "raw_html": html,
                "ok": True,
                "retryable": False,
                "error": "",
                "scraped_at": time.time(),
            }

        except urllib.error.HTTPError as exc:
            err_body = ""
            try:
                err_body = exc.read().decode("utf-8", errors="replace")[:250]
            except Exception:
                pass
            last_err = f"HTTP {exc.code}: {err_body}"
            retryable = exc.code in (408, 429, 500, 502, 503, 504)
            if telemetry is not None:
                telemetry.record_api("firecrawl", calls=1, errors=1, est_usd=0.0)
            if not retryable or attempt + 1 >= retries:
                break
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError, RuntimeError) as exc:
            last_err = str(exc)[:250]
            retryable = True
            if telemetry is not None:
                telemetry.record_api("firecrawl", calls=1, errors=1, est_usd=0.0)
            if attempt + 1 >= retries:
                break

        backoff = min(12.0, 1.5 * (2 ** attempt))
        time.sleep(backoff)

    return {
        "url": url,
        "final_url": url,
        "title": "",
        "raw_html": "",
        "ok": False,
        "retryable": retryable,
        "error": last_err,
        "scraped_at": time.time(),
    }


def _extract_json_object(text: str) -> dict[str, Any] | None:
    """Robustly parse a JSON object from LLM text (strips markdown fences if present)."""
    cleaned = (text or "").strip()
    if not cleaned:
        return None
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
        cleaned = cleaned.strip()

    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
        if isinstance(obj, list):
            return {"examples": obj}
    except json.JSONDecodeError:
        pass

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        try:
            obj = json.loads(cleaned[start : end + 1])
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    return None


def _norm_alnum(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def _match_select_option(desired: str, options: list[str]) -> str | None:
    if not options:
        return None
    if desired in options:
        return desired
    desired_norm = re.sub(r"\s+", " ", desired).strip().lower()
    for opt in options:
        if re.sub(r"\s+", " ", str(opt)).strip().lower() == desired_norm:
            return str(opt)
    desired_alnum = _norm_alnum(desired)
    if desired_alnum:
        for opt in options:
            if _norm_alnum(str(opt)) == desired_alnum:
                return str(opt)
    return None


def _build_teacher_messages(
    url: str,
    page_title: str,
    dom_text: str,
    num_examples: int,
    has_text_input: bool,
    has_select: bool,
) -> list[dict[str, str]]:
    action_guidance = [
        '- "click": {"action": "click", "index": <int>}',
    ]
    if has_text_input:
        action_guidance.append(
            '- "type": {"action": "type", "index": <int>, "text": "<realistic query>"} '
            "(ONLY on <input> text/search/email/url/tel/number or <textarea>)"
        )
    if has_select:
        action_guidance.append(
            '- "select": {"action": "select", "index": <int>, "value": "<exact option from options=[...]>"} '
            "(ONLY on <select> with an option listed verbatim in its options=[...])"
        )

    sys_msg = (
        "You generate realistic, grounded single-step browser-agent tasks for web UIs.\n"
        "Return ONLY valid JSON with key \"examples\", a list of distinct, benign user tasks.\n"
        "Every action MUST reference a real [index] visible in the provided DOM.\n"
        "Allowed action schemas:\n"
        + "\n".join(action_guidance)
        + "\n"
        "Each example object MUST have:\n"
        "- \"task\": concise natural user goal (e.g., \"Search for asyncio documentation\" or \"Open the Pricing section\")\n"
        "- \"thought\": 1-2 concise sentences (~20-45 tokens) referencing the target element and [index]\n"
        "- \"action\": \"click\" | \"type\" | \"select\"\n"
        "- \"index\": integer matching an indexed element in DOM\n"
        "- \"text\": required string ONLY when action == \"type\"\n"
        "- \"value\": required exact option string ONLY when action == \"select\"\n"
        "Mix action types (click, type, select) when matching elements exist. Never invent indices or options."
    )

    user_msg = (
        f"URL: {url}\n"
        f"Page Title: {page_title or 'Untitled'}\n"
        f"Generate exactly {num_examples} distinct, realistic browser tasks grounded in this DOM:\n\n"
        f"{dom_text}"
    )
    return [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": user_msg},
    ]


def _load_scrape_cache(path: Path) -> dict[str, dict[str, Any]]:
    cache: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return cache
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                if isinstance(rec, dict) and rec.get("url"):
                    # Later entries override earlier entries for the same URL
                    cache[str(rec["url"])] = rec
            except json.JSONDecodeError:
                continue
    return cache


def _load_label_cache(path: Path) -> dict[tuple[str, str], list[dict[str, Any]]]:
    cache: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    if not path.exists():
        return cache
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                if isinstance(rec, dict) and rec.get("url") and rec.get("split"):
                    cache[(str(rec["url"]), str(rec["split"]))].append(rec)
            except json.JSONDecodeError:
                continue
    return cache


def _validate_and_package_candidate(
    cand: dict[str, Any],
    *,
    step_id: str,
    split: str,
    url: str,
    domain: str,
    category: str,
    stamped_html: str,
    res: DehydrateResult,
    dom_budget: int,
    teacher_provider: str,
    teacher_model: str,
) -> tuple[dict[str, Any] | None, str]:
    """Deterministically validate a teacher-proposed action against DehydrateResult."""
    if not isinstance(cand, dict):
        return None, "candidate_not_dict"

    task = re.sub(r"\s+", " ", str(cand.get("task") or "")).strip()
    thought = re.sub(r"\s+", " ", str(cand.get("thought") or "")).strip()
    act_type = str(cand.get("action") or "").strip().lower()
    raw_idx = cand.get("index")

    if not task:
        return None, "empty_task"
    if not thought:
        return None, "empty_thought"
    if act_type not in ("click", "type", "select"):
        return None, f"unsupported_action:{act_type}"

    if isinstance(raw_idx, bool) or not isinstance(raw_idx, int):
        try:
            if isinstance(raw_idx, str) and raw_idx.strip().isdigit():
                raw_idx = int(raw_idx.strip())
            else:
                return None, f"non_int_index:{raw_idx!r}"
        except Exception:
            return None, f"non_int_index:{raw_idx!r}"

    idx: int = raw_idx
    if idx not in res.element_map:
        return None, f"index_out_of_range:{idx}"

    elem = res.element_map[idx]
    action_value = ""
    action_dict: dict[str, Any] = {
        "thought": thought,
        "action": act_type,
        "index": idx,
    }

    if act_type == "type":
        text = str(cand.get("text") or "").strip()
        if not text:
            return None, "empty_type_text"
        action_value = text
        action_dict["text"] = text
    elif act_type == "select":
        options = elem.get("options") or []
        if not options:
            return None, "select_missing_options"
        desired = str(cand.get("value") or "").strip()
        matched = _match_select_option(desired, options)
        if matched is None:
            return None, f"select_option_not_found:{desired!r}"
        action_value = matched
        action_dict["value"] = matched

    ok, reason = validate_action_dict(action_dict, res.element_map)
    if not ok:
        return None, f"validate_action_failed:{reason}"

    bnode_ids = elem.get("backend_node_ids") or []
    target_bnode_id = str(bnode_ids[0]) if bnode_ids else None

    # Compute target relative position inside shown interactive elements
    shown_indices = sorted(res.element_map.keys())
    if len(shown_indices) > 1 and idx in shown_indices:
        rel_pos = round(shown_indices.index(idx) / float(len(shown_indices) - 1), 4)
    elif shown_indices:
        rel_pos = 0.5
    else:
        rel_pos = None

    step_out: dict[str, Any] = {
        "id": step_id,
        "source": "firecrawl",
        "split": split,
        "url": url,
        "domain": domain,
        "website": domain,
        "category": category,
        "page_title": res.page_title or domain,
        "task": task,
        "prev_actions": [],
        "raw_html": stamped_html,
        "target_backend_node_id": target_bnode_id,
        "action_type": act_type,
        "action_value": action_value,
        "thought": thought,
        "action": action_dict,
        "dom_budget": dom_budget,
        "dom_text": res.dom_text,
        "viewport_header": res.viewport_header,
        "target_index": idx,
        "target_rel_pos": rel_pos,
        "total_interactive": res.total_interactive,
        "estimated_dom_tokens": res.estimated_tokens,
        "target_element": elem,
        "teacher_provider": teacher_provider,
        "teacher_model": teacher_model,
    }
    return step_out, "ok"


def _has_typable_or_select(element_map: dict[int, dict[str, Any]]) -> tuple[bool, bool]:
    has_text = False
    has_select = False
    non_text = {"submit", "button", "reset", "checkbox", "radio", "file", "image", "hidden", "range", "color"}
    for elem in element_map.values():
        tag = str(elem.get("tag") or "").lower()
        attrs = {str(k).lower(): str(v) for k, v in (elem.get("attrs") or {}).items()}
        if tag == "select" and (elem.get("options") or []):
            has_select = True
        elif tag == "textarea":
            has_text = True
        elif tag == "input" and attrs.get("type", "text").strip().lower() not in non_text:
            has_text = True
        if has_text and has_select:
            break
    return has_text, has_select


def fetch_firecrawl_steps(
    cache_dir: Path,
    max_train: int,
    max_eval: int,
    seed: int = 42,
    telemetry: TelemetryWriter | None = None,
    mistral_model: str | None = None,
    nebius_model: str | None = None,
    reserved_train_domains: set[str] | None = None,
    reserved_eval_domains: set[str] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Scrape curated public sites via Firecrawl (cached) and teacher-label validated CUA steps.

    - Train domains are labeled by Mistral (``MISTRAL_API_KEY``).
    - Eval domains are labeled by Nebius (``NEBIUS_API_KEY``).
    - Returns ``(train_steps, eval_steps)`` with zero eTLD+1 domain overlap.
    """
    load_dotenv()
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    raw_cache_path = cache_dir / "firecrawl_raw.jsonl"
    label_cache_path = cache_dir / "firecrawl_labeled.jsonl"

    firecrawl_key = os.environ.get("FIRECRAWL_API_KEY", "").strip()
    mistral_key = os.environ.get("MISTRAL_API_KEY", "").strip()
    nebius_key = os.environ.get("NEBIUS_API_KEY", "").strip()

    chosen_mistral = (mistral_model or os.environ.get("SAFECUA_MISTRAL_MODEL") or DEFAULT_MISTRAL_MODEL).strip()
    chosen_nebius = (
        select_nebius_model(nebius_key, override=nebius_model, telemetry=telemetry)
        if max_eval > 0
        else (nebius_model or DEFAULT_NEBIUS_FALLBACK_MODEL)
    )

    # Verify curated lists have strictly disjoint eTLD+1 domains
    curated_train_doms = {extract_etld1(s["url"]) for s in CURATED_TRAIN_SITES}
    curated_eval_doms = {extract_etld1(s["url"]) for s in CURATED_EVAL_SITES}
    curated_overlap = curated_train_doms & curated_eval_doms
    if curated_overlap:
        raise AssertionError(f"Curated Firecrawl train/eval domain overlap: {sorted(curated_overlap)}")

    scrape_cache = _load_scrape_cache(raw_cache_path)
    label_cache = _load_label_cache(label_cache_path)

    rng = random.Random(seed)
    drop_reasons: Counter[str] = Counter()

    def _process_split(
        split: str,
        sites: list[dict[str, str]],
        target_count: int,
        forbidden_domains: set[str],
    ) -> list[dict[str, Any]]:
        if target_count <= 0:
            return []

        provider = "mistral" if split == "train" else "nebius"
        api_key = mistral_key if split == "train" else nebius_key
        chat_url = MISTRAL_CHAT_URL if split == "train" else NEBIUS_CHAT_URL
        model_name = chosen_mistral if split == "train" else chosen_nebius

        ordered_sites = _interleave_by_category(sites, rng)
        steps: list[dict[str, Any]] = []
        seen_url_tasks: set[tuple[str, str]] = set()

        # Decide tasks per site so pilot touches multiple sites while full reaches target cleanly
        num_avail_sites = max(1, len(ordered_sites))
        if target_count <= 6:
            per_site_goal = 2
        else:
            per_site_goal = max(2, min(4, (target_count // num_avail_sites) + 2))

        if telemetry is not None:
            telemetry.log(
                "firecrawl",
                f"Building Firecrawl {split} split: target={target_count}, sites={len(ordered_sites)}, "
                f"teacher={provider}/{model_name}",
            )

        with (
            raw_cache_path.open("a", encoding="utf-8") as raw_fh,
            label_cache_path.open("a", encoding="utf-8") as label_fh,
        ):
            for site in ordered_sites:
                if len(steps) >= target_count:
                    break

                url = site["url"]
                category = site["category"]
                domain = extract_etld1(url)
                if not domain or domain in forbidden_domains:
                    continue

                # 1. Fetch or reuse cached raw HTML
                cached_scrape = scrape_cache.get(url)
                if cached_scrape and cached_scrape.get("ok") and cached_scrape.get("raw_html"):
                    scrape_rec = cached_scrape
                elif cached_scrape and not cached_scrape.get("ok") and not cached_scrape.get("retryable", True):
                    # Permanent previous failure (e.g. 403/404) — skip without wasting credits
                    continue
                else:
                    if not firecrawl_key:
                        if telemetry is not None:
                            telemetry.log(
                                "firecrawl",
                                f"FIRECRAWL_API_KEY not set and {url} not in cache; skipping.",
                                level="warn",
                            )
                        continue
                    scrape_rec = _scrape_url_firecrawl(url, firecrawl_key, telemetry=telemetry)
                    scrape_rec["domain"] = domain
                    scrape_rec["category"] = category
                    scrape_rec["split"] = split
                    scrape_cache[url] = scrape_rec
                    raw_fh.write(json.dumps(scrape_rec, ensure_ascii=False) + "\n")
                    raw_fh.flush()

                if not scrape_rec.get("ok") or not scrape_rec.get("raw_html"):
                    if telemetry is not None:
                        telemetry.log(
                            "firecrawl",
                            f"Scrape failed for {url}: {scrape_rec.get('error', 'unknown')}",
                            level="warn",
                        )
                    continue

                # Guard against cross-domain redirect leaking into opposite split
                final_url = str(scrape_rec.get("final_url") or url)
                final_dom = extract_etld1(final_url)
                if final_dom and final_dom in forbidden_domains:
                    continue
                effective_url = final_url if (final_dom and final_dom == domain) else url

                # 2. Deterministically stamp backend_node_id and dehydrate
                stamped_html = _stamp_backend_node_ids(str(scrape_rec["raw_html"]))
                site_hash = int(hashlib.sha256(f"{seed}:{effective_url}".encode("utf-8")).hexdigest()[:8], 16)
                site_seed = site_hash % (2**31 - 1)
                dom_budget = min(4000, select_dom_token_budget(rng))

                res = dehydrate_html(
                    stamped_html,
                    max_dom_tokens=dom_budget,
                    target_backend_node_id=None,
                    force_off_viewport=False,
                    seed=site_seed,
                )
                if res.shown_interactive < 3 or not res.element_map:
                    drop_reasons["too_few_interactive_elements"] += 1
                    continue

                # 3. Replay cached teacher labels if available, else call Mistral (train) / Nebius (eval)
                cached_labels = label_cache.get((url, split), [])
                validated_for_site: list[dict[str, Any]] = []

                if cached_labels:
                    for lbl_idx, lbl in enumerate(cached_labels):
                        if len(steps) + len(validated_for_site) >= target_count:
                            break
                        # Re-locate target by backend_node_id if present so DOM engine updates stay valid
                        cand_copy = dict(lbl)
                        bnode = lbl.get("target_backend_node_id")
                        active_res = res
                        if bnode and str(bnode) in res.node_id_to_index:
                            cand_copy["index"] = res.node_id_to_index[str(bnode)]
                        elif bnode:
                            # Re-dehydrate centered around bnode if it fell outside default window
                            re_res = dehydrate_html(
                                stamped_html,
                                max_dom_tokens=dom_budget,
                                target_backend_node_id=str(bnode),
                                force_off_viewport=False,
                                seed=site_seed,
                                target_option_value=(lbl.get("value") if lbl.get("action") == "select" else None),
                            )
                            if re_res.target_index is not None:
                                active_res = re_res
                                cand_copy["index"] = re_res.target_index

                        step_id = f"fc_{split}_{domain}_{lbl_idx}"
                        pkg, reason = _validate_and_package_candidate(
                            cand_copy,
                            step_id=step_id,
                            split=split,
                            url=effective_url,
                            domain=domain,
                            category=category,
                            stamped_html=stamped_html,
                            res=active_res,
                            dom_budget=dom_budget,
                            teacher_provider=str(lbl.get("teacher_provider") or provider),
                            teacher_model=str(lbl.get("teacher_model") or model_name),
                        )
                        if pkg is None:
                            drop_reasons[reason] += 1
                            continue
                        dedup_key = (effective_url, pkg["task"].lower())
                        if dedup_key in seen_url_tasks:
                            continue
                        seen_url_tasks.add(dedup_key)
                        validated_for_site.append(pkg)

                if not validated_for_site:
                    if not api_key:
                        if telemetry is not None:
                            telemetry.log(
                                "firecrawl",
                                f"Missing API key for {provider}; cannot teacher-label {url}",
                                level="warn",
                            )
                        continue

                    need_here = min(per_site_goal, max(2, target_count - len(steps)))
                    has_text, has_select = _has_typable_or_select(res.element_map)
                    messages = _build_teacher_messages(
                        url=effective_url,
                        page_title=res.page_title or str(scrape_rec.get("title") or ""),
                        dom_text=res.dom_text,
                        num_examples=need_here,
                        has_text_input=has_text,
                        has_select=has_select,
                    )

                    try:
                        content, usage = call_openai_compat_chat(
                            base_url=chat_url,
                            api_key=api_key,
                            model=model_name,
                            messages=messages,
                            temperature=0.5,
                            max_tokens=1024,
                            json_mode=True,
                            retries=3,
                        )
                        if telemetry is not None:
                            telemetry.record_api(
                                provider,
                                calls=1,
                                errors=0,
                                est_usd=_estimate_llm_cost_usd(provider, usage),
                            )
                    except Exception as exc:
                        if telemetry is not None:
                            telemetry.record_api(provider, calls=1, errors=1, est_usd=0.0)
                            telemetry.log(
                                "firecrawl",
                                f"Teacher {provider}/{model_name} failed on {url}: {exc}",
                                level="warn",
                            )
                        continue

                    parsed = _extract_json_object(content)
                    raw_examples = parsed.get("examples") if isinstance(parsed, dict) else None
                    if not isinstance(raw_examples, list):
                        drop_reasons["teacher_invalid_json"] += 1
                        if telemetry is not None:
                            telemetry.log(
                                "firecrawl",
                                f"Teacher returned unparseable JSON for {url}; dropping.",
                                level="warn",
                            )
                        continue

                    seen_site_targets: set[tuple[int, str]] = set()
                    for ex_idx, cand in enumerate(raw_examples):
                        if len(steps) + len(validated_for_site) >= target_count:
                            break
                        step_id = f"fc_{split}_{domain}_{ex_idx}"
                        pkg, reason = _validate_and_package_candidate(
                            cand,
                            step_id=step_id,
                            split=split,
                            url=effective_url,
                            domain=domain,
                            category=category,
                            stamped_html=stamped_html,
                            res=res,
                            dom_budget=dom_budget,
                            teacher_provider=provider,
                            teacher_model=model_name,
                        )
                        if pkg is None:
                            drop_reasons[reason] += 1
                            if telemetry is not None:
                                telemetry.log(
                                    "firecrawl",
                                    f"Dropped invalid teacher row on {domain}: {reason}",
                                    level="warn",
                                )
                            continue

                        target_sig = (pkg["target_index"], pkg["action_type"])
                        dedup_key = (effective_url, pkg["task"].lower())
                        if target_sig in seen_site_targets or dedup_key in seen_url_tasks:
                            continue
                        seen_site_targets.add(target_sig)
                        seen_url_tasks.add(dedup_key)
                        validated_for_site.append(pkg)

                        # Persist validated label to cache for $0 reruns
                        cache_entry = {
                            "url": url,
                            "effective_url": effective_url,
                            "domain": domain,
                            "split": split,
                            "category": category,
                            "task": pkg["task"],
                            "thought": pkg["thought"],
                            "action": pkg["action_type"],
                            "index": pkg["target_index"],
                            "text": pkg["action_value"] if pkg["action_type"] == "type" else "",
                            "value": pkg["action_value"] if pkg["action_type"] == "select" else "",
                            "target_backend_node_id": pkg["target_backend_node_id"],
                            "teacher_provider": provider,
                            "teacher_model": model_name,
                        }
                        label_fh.write(json.dumps(cache_entry, ensure_ascii=False) + "\n")
                        label_fh.flush()
                        label_cache[(url, split)].append(cache_entry)

                steps.extend(validated_for_site)

        return steps[:target_count]

    forbidden_for_train = set(curated_eval_doms) | set(reserved_eval_domains or set())
    forbidden_for_eval = set(curated_train_doms) | set(reserved_train_domains or set())

    train_steps = _process_split("train", CURATED_TRAIN_SITES, max_train, forbidden_for_train)
    eval_steps = _process_split("eval", CURATED_EVAL_SITES, max_eval, forbidden_for_eval)

    # Final invariant: zero domain overlap between train and eval
    train_domains = {s["domain"] for s in train_steps}
    eval_domains = {s["domain"] for s in eval_steps}
    overlap = train_domains & eval_domains
    if overlap:
        raise AssertionError(f"Firecrawl train/eval domain overlap detected: {sorted(overlap)}")

    if telemetry is not None:
        telemetry.log(
            "firecrawl",
            f"Firecrawl ready: train={len(train_steps)} ({len(train_domains)} domains), "
            f"eval={len(eval_steps)} ({len(eval_domains)} domains), drops={dict(drop_reasons)}",
            level="ok",
        )

    return train_steps, eval_steps


def main() -> None:
    parser = argparse.ArgumentParser(description="Scrape curated sites via Firecrawl and teacher-label CUA steps.")
    parser.add_argument("--cache-dir", type=Path, default=Path("data/safecua_cache"))
    parser.add_argument("--max-train", type=int, default=4)
    parser.add_argument("--max-eval", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mistral-model", type=str, default=None)
    parser.add_argument("--nebius-model", type=str, default=None)
    parser.add_argument("--telemetry-dir", type=Path, default=None)
    args = parser.parse_args()

    telemetry = TelemetryWriter(args.telemetry_dir) if args.telemetry_dir else None
    train_steps, eval_steps = fetch_firecrawl_steps(
        cache_dir=args.cache_dir,
        max_train=args.max_train,
        max_eval=args.max_eval,
        seed=args.seed,
        telemetry=telemetry,
        mistral_model=args.mistral_model,
        nebius_model=args.nebius_model,
    )
    print(
        f"Firecrawl train: {len(train_steps)} steps across "
        f"{len({s['domain'] for s in train_steps})} domains"
    )
    print(
        f"Firecrawl eval:  {len(eval_steps)} steps across "
        f"{len({s['domain'] for s in eval_steps})} domains"
    )
    if train_steps:
        print(f"Sample train: {train_steps[0]['domain']} -> {train_steps[0]['action']}")
    if eval_steps:
        print(f"Sample eval:  {eval_steps[0]['domain']} -> {eval_steps[0]['action']}")


if __name__ == "__main__":
    main()
