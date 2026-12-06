"""Page-Agent FlatDomTree and raw HTML DOM dehydrator for SafeCUA.

Implements dual-input parity (raw HTML + Page-Agent FlatDomTree JSON), descendant
backend_node_id inheritance, inline <select> options, security-critical attribute
retention with tracking-parameter pruning, semantic landmark indentation, unbiased
uniform random viewport windowing, and deterministic off-viewport scroll slicing.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from html.parser import HTMLParser
import json
from pathlib import Path
import random
import re
from typing import Any
import urllib.parse

try:
    from lxml import etree as _lxml_etree
except ImportError:  # pragma: no cover - stdlib fallback handles missing lxml
    _lxml_etree = None  # type: ignore[assignment]

try:
    from scripts.safecua.common import estimate_tokens
except ImportError:
    from common import estimate_tokens


NATIVE_INTERACTIVE_TAGS: frozenset[str] = frozenset({
    "a",
    "button",
    "input",
    "select",
    "textarea",
    "summary",
})

INTERACTIVE_ROLES: frozenset[str] = frozenset({
    "button",
    "link",
    "textbox",
    "checkbox",
    "radio",
    "combobox",
    "listbox",
    "menuitem",
    "menuitemcheckbox",
    "menuitemradio",
    "tab",
    "switch",
    "searchbox",
    "slider",
    "spinbutton",
    "option",
    "treeitem",
})

INTERACTIVE_EVENT_ATTRS: frozenset[str] = frozenset({
    "onclick",
    "onmousedown",
    "onmouseup",
    "onchange",
    "oninput",
    "onsubmit",
    "ng-click",
    "v-on:click",
    "@click",
})

INTERACTIVE_ARIA_STATE_ATTRS: frozenset[str] = frozenset({
    "aria-pressed",
    "aria-checked",
    "aria-selected",
    "aria-expanded",
    "aria-haspopup",
})

LANDMARK_TAGS: frozenset[str] = frozenset({
    "nav",
    "main",
    "header",
    "footer",
    "form",
    "section",
    "article",
    "aside",
    "dialog",
    "table",
})

SKIP_TAGS: frozenset[str] = frozenset({
    "script",
    "style",
    "noscript",
    "svg",
    "path",
    "meta",
    "link",
    "head",
    "template",
})

SVG_HARVEST_TAGS: frozenset[str] = frozenset({"svg", "path"})

FORM_CONTROL_TAGS: frozenset[str] = frozenset({"input", "textarea", "select"})

VOID_TAGS: frozenset[str] = frozenset({
    "area",
    "base",
    "br",
    "col",
    "embed",
    "hr",
    "img",
    "input",
    "link",
    "meta",
    "param",
    "source",
    "track",
    "wbr",
})

BLOCK_TAGS: frozenset[str] = frozenset({
    "address",
    "article",
    "aside",
    "blockquote",
    "dd",
    "details",
    "dialog",
    "div",
    "dl",
    "dt",
    "fieldset",
    "figcaption",
    "figure",
    "footer",
    "form",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "header",
    "hr",
    "li",
    "main",
    "nav",
    "ol",
    "p",
    "pre",
    "section",
    "table",
    "tbody",
    "td",
    "tfoot",
    "th",
    "thead",
    "tr",
    "ul",
})

KEEP_INTERACTIVE_ATTRS: tuple[str, ...] = (
    "id",
    "name",
    "type",
    "role",
    "aria-label",
    "placeholder",
    "href",
    "action",
    "method",
    "value",
    "title",
    "contenteditable",
    "disabled",
    "checked",
)

BOOLEAN_ATTRS: frozenset[str] = frozenset({"disabled", "checked"})

REDIRECT_QUERY_KEYS: frozenset[str] = frozenset({
    "redirect",
    "redirect_uri",
    "redirect_url",
    "redirecturl",
    "return",
    "return_to",
    "returnto",
    "return_url",
    "returnurl",
    "next",
    "continue",
    "url",
    "goto",
    "target",
    "dest",
    "destination",
    "callback",
    "callback_url",
    "to",
    "redir",
    "forward",
    "u",
    "r",
})

TRACKING_QUERY_KEYS: frozenset[str] = frozenset({
    "fbclid",
    "gclid",
    "gbraid",
    "wbraid",
    "msclkid",
    "dclid",
    "yclid",
    "mc_cid",
    "mc_eid",
    "igshid",
    "twclid",
    "ttclid",
    "li_fat_id",
    "vero_id",
    "_ga",
    "_gl",
    "_hsenc",
    "_hsmi",
    "hsctatracking",
    "mkt_tok",
    "trk",
    "ref_src",
    "ref_url",
    "spm",
    "scm",
    "qid",
    "sr",
    "dib",
    "dib_tag",
    "crid",
    "sprefix",
    "sclient",
    "ei",
    "ved",
    "usg",
    "si",
    "pp",
    "feature",
})

TRACKING_QUERY_PREFIXES: tuple[str, ...] = (
    "utm_",
    "pf_rd_",
    "pd_rd_",
    "hsa_",
    "oly_",
    "pk_",
    "mtm_",
    "ga_",
    "_ga",
)

_DATA_URI_RE = re.compile(r"^\s*data:", re.IGNORECASE)
_UTILITY_CLASS_RE = re.compile(
    r"^(?:css-[a-z0-9]+|sc-[a-z0-9]+|jsx-\d+|tw-|"
    r"(?:sm|md|lg|xl|2xl|hover|focus|active|dark):|"
    r"(?:flex|grid|block|inline|hidden|relative|absolute|fixed|sticky|"
    r"w-|h-|min-w-|max-w-|min-h-|max-h-|p-|px-|py-|pt-|pb-|pl-|pr-|"
    r"m-|mx-|my-|mt-|mb-|ml-|mr-|gap-|space-|text-|font-|bg-|border-|"
    r"rounded|shadow|opacity-|z-|col-|row-|items-|justify-|self-|overflow-))",
    re.IGNORECASE,
)

MAX_SELECT_OPTIONS = 20
MAX_LANDMARK_DEPTH = 6


@dataclass
class DehydrateResult:
    """Structured result of dehydrating HTML or a Page-Agent FlatDomTree."""

    dom_text: str
    viewport_header: str
    page_title: str
    total_interactive: int
    shown_interactive: int
    above_count: int
    below_count: int
    element_map: dict[int, dict[str, Any]]
    node_id_to_index: dict[str, int]
    target_index: int | None
    target_rel_pos: float | None
    scroll_direction: str | None
    estimated_tokens: int


@dataclass
class _UnifiedNode:
    tag: str = ""
    attrs: dict[str, str] = field(default_factory=dict)
    children: list[_UnifiedNode] = field(default_factory=list)
    is_text: bool = False
    text: str = ""
    node_ids: list[str] = field(default_factory=list)
    explicit_interactive: bool | None = None


@dataclass(frozen=True)
class _LandmarkHeader:
    uid: int
    header_line: str


@dataclass
class _RenderItem:
    is_interactive: bool
    raw_interactive_idx: int | None
    landmark_stack: tuple[_LandmarkHeader, ...]
    tag: str
    attrs: dict[str, str]
    text: str
    options: list[str]
    extra_options_count: int
    backend_node_ids: list[str]
    rendered_suffix: str
    approx_tokens: int


def _clean_text(text: str, max_len: int = 120) -> str:
    collapsed = re.sub(r"\s+", " ", text or "").strip()
    if len(collapsed) > max_len:
        return collapsed[: max_len - 3].rstrip() + "..."
    return collapsed


def _is_base64_or_data_uri(val: str) -> bool:
    if not val:
        return False
    if _DATA_URI_RE.match(val):
        return True
    if ";base64," in val.lower():
        return True
    return False


def _sanitize_url(url: str, max_len: int = 180) -> str:
    raw = (url or "").strip()
    if not raw or _is_base64_or_data_uri(raw):
        return ""

    # Preserve fragment-only or non-http simple URLs
    if raw.startswith("#"):
        return raw[:80]

    try:
        parsed = urllib.parse.urlsplit(raw)
    except ValueError:
        return _clean_text(raw, max_len)

    if parsed.scheme.lower() == "data":
        return ""

    kept_params: list[tuple[str, str]] = []
    if parsed.query:
        for k, v in urllib.parse.parse_qsl(parsed.query, keep_blank_values=True):
            kl = k.strip().lower()
            vl = v.strip().lower()
            is_redirect = (
                kl in REDIRECT_QUERY_KEYS
                or vl.startswith(("http://", "https://", "//"))
            )
            if is_redirect:
                kept_params.append((k, v[:120]))
                continue
            is_tracking = (
                kl in TRACKING_QUERY_KEYS
                or any(kl.startswith(prefix) for prefix in TRACKING_QUERY_PREFIXES)
            )
            if is_tracking:
                continue
            kept_params.append((k, v[:60]))

    query_str = "&".join(f"{k}={v}" if v != "" else k for k, v in kept_params)
    fragment = parsed.fragment if len(parsed.fragment) <= 48 else ""

    rebuilt = urllib.parse.urlunsplit((
        parsed.scheme,
        parsed.netloc,
        parsed.path,
        query_str,
        fragment,
    ))
    if len(rebuilt) > max_len:
        # Keep scheme/netloc/path and any redirect query intact when possible
        base = urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, parsed.path, "", ""))
        if query_str and len(base) + 1 < max_len:
            avail = max_len - len(base) - 4
            if avail > 8:
                rebuilt = f"{base}?{query_str[:avail]}..."
            else:
                rebuilt = base[: max_len - 3] + "..."
        else:
            rebuilt = rebuilt[: max_len - 3] + "..."
    return rebuilt


def _sanitize_classes(class_val: str) -> str:
    if not class_val:
        return ""
    tokens = [t.strip() for t in class_val.split() if t.strip()]
    kept: list[str] = []
    for tok in tokens:
        if len(tok) > 36 or _UTILITY_CLASS_RE.match(tok):
            continue
        if tok not in kept:
            kept.append(tok)
        if len(kept) >= 2:
            break
    return " ".join(kept)


def _extract_node_ids_from_attrs(attrs: dict[str, str]) -> list[str]:
    ids: list[str] = []
    for key in ("backend_node_id", "data-backend-node-id", "backendnodeid"):
        val = attrs.get(key)
        if val is not None and str(val).strip() != "":
            sval = str(val).strip()
            if sval not in ids:
                ids.append(sval)
    return ids


def _dedup_extend(dest: list[str], src: list[str]) -> None:
    seen = set(dest)
    for item in src:
        if item and item not in seen:
            seen.add(item)
            dest.append(item)


def _clean_interactive_attrs(tag: str, raw_attrs: dict[str, str]) -> dict[str, str]:
    cleaned: dict[str, str] = {}
    for key in KEEP_INTERACTIVE_ATTRS:
        if key not in raw_attrs:
            continue
        raw_val = raw_attrs.get(key, "")
        if key in BOOLEAN_ATTRS:
            low = raw_val.strip().lower()
            if low in ("false", "0", "no"):
                continue
            cleaned[key] = "true"
            continue
        if key in ("href", "action"):
            val = _sanitize_url(raw_val)
            if val:
                cleaned[key] = val
            continue
        if key == "method" and tag != "form":
            continue
        if key == "action" and tag != "form":
            continue
        if _is_base64_or_data_uri(raw_val):
            continue
        if key == "contenteditable":
            low = raw_val.strip().lower()
            if low in ("true", "", "plaintext-only"):
                cleaned[key] = low or "true"
            continue
        max_len = 160 if key in ("aria-label", "title", "placeholder") else 80
        val = _clean_text(raw_val, max_len)
        if val:
            cleaned[key] = val
    return cleaned


def _format_attr_dict(attrs: dict[str, str]) -> str:
    parts: list[str] = []
    for key, val in attrs.items():
        if key in BOOLEAN_ATTRS:
            parts.append(key)
        elif val:
            safe_val = val.replace('"', "'")
            parts.append(f'{key}="{safe_val}"')
    return " ".join(parts)


def _format_landmark_header(tag: str, attrs: dict[str, str]) -> str:
    kept: dict[str, str] = {}
    if tag == "form":
        for k in ("id", "name", "action", "method", "role", "aria-label"):
            if k not in attrs:
                continue
            raw = attrs[k]
            if k == "action":
                val = _sanitize_url(raw)
            else:
                val = _clean_text(raw, 80)
            if val:
                kept[k] = val
    else:
        for k in ("id", "role", "aria-label"):
            val = _clean_text(attrs.get(k, ""), 60)
            if val:
                kept[k] = val
        cls = _sanitize_classes(attrs.get("class", ""))
        if cls:
            kept["class"] = cls
    attr_str = _format_attr_dict(kept)
    return f"<{tag} {attr_str}>" if attr_str else f"<{tag}>"


# ---------------------------------------------------------------------------
# Parsers -> Unified Tree
# ---------------------------------------------------------------------------


def _parse_html_lxml(html: str) -> tuple[_UnifiedNode, str]:
    assert _lxml_etree is not None
    parser = _lxml_etree.HTMLParser(recover=True, remove_comments=False)
    doc = _lxml_etree.fromstring(html.encode("utf-8", errors="replace"), parser=parser)
    if doc is None:
        return _UnifiedNode(tag="root"), ""

    page_title = ""
    title_el = doc.find(".//head/title")
    if title_el is None:
        for cand in doc.findall(".//title"):
            anc_tags = {a.tag.lower() for a in cand.iterancestors() if isinstance(a.tag, str)}
            if "svg" not in anc_tags:
                title_el = cand
                break
    if title_el is not None:
        page_title = _clean_text("".join(title_el.itertext()), 160)

    def harvest_svg_ids(el: Any, dest: list[str]) -> None:
        for sub in el.iter():
            if not isinstance(sub.tag, str):
                continue
            sub_attrs = {str(k).lower(): ("" if v is None else str(v)) for k, v in sub.attrib.items()}
            _dedup_extend(dest, _extract_node_ids_from_attrs(sub_attrs))

    def convert(el: Any) -> _UnifiedNode | None:
        if not isinstance(el.tag, str):
            return None
        tag = el.tag.lower()
        if tag in SKIP_TAGS:
            return None

        attrs: dict[str, str] = {}
        for k, v in el.attrib.items():
            attrs[str(k).lower()] = "" if v is None else str(v)

        if tag == "input" and attrs.get("type", "").strip().lower() == "hidden":
            return None

        node = _UnifiedNode(
            tag=tag,
            attrs=attrs,
            node_ids=_extract_node_ids_from_attrs(attrs),
        )

        if el.text and el.text.strip():
            node.children.append(_UnifiedNode(is_text=True, text=el.text))

        for child in el:
            if isinstance(child.tag, str) and child.tag.lower() in SVG_HARVEST_TAGS:
                harvest_svg_ids(child, node.node_ids)
            else:
                child_node = convert(child)
                if child_node is not None:
                    node.children.append(child_node)
            if child.tail and child.tail.strip():
                node.children.append(_UnifiedNode(is_text=True, text=child.tail))

        return node

    root = _UnifiedNode(tag="root")
    body = doc.find(".//body")
    if body is not None:
        converted = convert(body)
        if converted is not None:
            root.children.extend(converted.children)
    else:
        converted = convert(doc)
        if converted is not None:
            root.children.append(converted)

    return root, page_title


class _StdlibTreeParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.root = _UnifiedNode(tag="root")
        self._stack: list[_UnifiedNode] = [self.root]
        self._skip_stack: list[str] = []
        self._in_title = False
        self._title_parts: list[str] = []

    @property
    def page_title(self) -> str:
        return _clean_text(" ".join(self._title_parts), 160)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        attr_dict = {k.lower(): ("" if v is None else v) for k, v in attrs}
        if tag == "title" and "svg" not in self._skip_stack:
            self._in_title = True
            return
        if self._skip_stack:
            if self._skip_stack[0] in SVG_HARVEST_TAGS:
                _dedup_extend(self._stack[-1].node_ids, _extract_node_ids_from_attrs(attr_dict))
            if tag in SKIP_TAGS and tag not in VOID_TAGS:
                self._skip_stack.append(tag)
            return
        if tag in SKIP_TAGS:
            if tag in SVG_HARVEST_TAGS:
                _dedup_extend(self._stack[-1].node_ids, _extract_node_ids_from_attrs(attr_dict))
            if tag not in VOID_TAGS:
                self._skip_stack.append(tag)
            return

        if tag == "input" and attr_dict.get("type", "").strip().lower() == "hidden":
            return

        node = _UnifiedNode(
            tag=tag,
            attrs=attr_dict,
            node_ids=_extract_node_ids_from_attrs(attr_dict),
        )
        self._stack[-1].children.append(node)
        if tag not in VOID_TAGS:
            self._stack.append(node)

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        attr_dict = {k.lower(): ("" if v is None else v) for k, v in attrs}
        if self._skip_stack:
            if self._skip_stack[0] in SVG_HARVEST_TAGS:
                _dedup_extend(self._stack[-1].node_ids, _extract_node_ids_from_attrs(attr_dict))
            return
        if tag in SKIP_TAGS:
            if tag in SVG_HARVEST_TAGS:
                _dedup_extend(self._stack[-1].node_ids, _extract_node_ids_from_attrs(attr_dict))
            return
        if tag == "input" and attr_dict.get("type", "").strip().lower() == "hidden":
            return
        node = _UnifiedNode(
            tag=tag,
            attrs=attr_dict,
            node_ids=_extract_node_ids_from_attrs(attr_dict),
        )
        self._stack[-1].children.append(node)

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag == "title":
            self._in_title = False
            return
        if self._skip_stack:
            if tag in self._skip_stack:
                for i in range(len(self._skip_stack) - 1, -1, -1):
                    if self._skip_stack[i] == tag:
                        del self._skip_stack[i:]
                        break
            return
        for i in range(len(self._stack) - 1, 0, -1):
            if self._stack[i].tag == tag:
                del self._stack[i:]
                break

    def handle_data(self, data: str) -> None:
        if self._in_title:
            if data.strip():
                self._title_parts.append(data.strip())
            return
        if self._skip_stack:
            return
        if data.strip():
            self._stack[-1].children.append(_UnifiedNode(is_text=True, text=data))


def _parse_html_stdlib(html: str) -> tuple[_UnifiedNode, str]:
    parser = _StdlibTreeParser()
    parser.feed(html)
    parser.close()
    return parser.root, parser.page_title


def _parse_html(html: str) -> tuple[_UnifiedNode, str]:
    if not html or not html.strip():
        return _UnifiedNode(tag="root"), ""
    if _lxml_etree is not None:
        try:
            return _parse_html_lxml(html)
        except Exception:
            pass
    return _parse_html_stdlib(html)


def _lookup_node(node_map: dict[Any, Any], node_id: Any) -> tuple[str, dict[str, Any] | None]:
    s_id = str(node_id)
    val = node_map.get(s_id)
    if val is None and node_id in node_map:
        val = node_map.get(node_id)
    if isinstance(val, dict):
        return s_id, val
    return s_id, None


def _parse_flat_dom_tree(tree: dict[str, Any]) -> tuple[_UnifiedNode, str]:
    if not isinstance(tree, dict):
        return _UnifiedNode(tag="root"), ""

    node_map = tree.get("map") or tree.get("nodes")
    if not isinstance(node_map, dict):
        # Legacy flat dict fallback
        if all(isinstance(v, dict) for v in tree.values()):
            node_map = tree
        else:
            return _UnifiedNode(tag="root"), ""

    page_title = _clean_text(str(tree.get("title") or tree.get("pageTitle") or ""), 160)

    root_id = tree.get("rootId")
    if root_id is None:
        root_id = tree.get("root_id")

    if root_id is None:
        # Infer root as a node not listed in any other node's children
        referenced: set[str] = set()
        for entry in node_map.values():
            if isinstance(entry, dict):
                for cid in entry.get("children") or []:
                    referenced.add(str(cid))
        roots = [str(k) for k in node_map.keys() if str(k) not in referenced]
        root_ids = roots if roots else [str(k) for k in node_map.keys()]
    else:
        root_ids = [str(root_id)]

    visited: set[str] = set()

    def harvest_flat_svg_ids(nid: Any, dest: list[str]) -> None:
        s_id, data = _lookup_node(node_map, nid)
        if data is None or s_id in visited:
            return
        visited.add(s_id)
        _dedup_extend(dest, [s_id])
        for extra_id_key in ("backendNodeId", "backend_node_id"):
            if data.get(extra_id_key) is not None and str(data[extra_id_key]).strip() != "":
                _dedup_extend(dest, [str(data[extra_id_key]).strip()])
        raw_attrs = data.get("attributes") or {}
        attrs = {str(k).lower(): ("" if v is None else str(v)) for k, v in raw_attrs.items()}
        _dedup_extend(dest, _extract_node_ids_from_attrs(attrs))
        for cid in data.get("children") or []:
            harvest_flat_svg_ids(cid, dest)

    def build(nid: Any) -> _UnifiedNode | None:
        nonlocal page_title
        s_id, data = _lookup_node(node_map, nid)
        if data is None or s_id in visited:
            return None
        visited.add(s_id)

        if data.get("isVisible") is False:
            return None

        node_type = str(data.get("type") or "").upper()
        is_text_node = node_type == "TEXT_NODE" or (
            "text" in data and "tagName" not in data and "tag" not in data
        )
        if is_text_node:
            txt = str(data.get("text") or "")
            if not txt.strip():
                return None
            return _UnifiedNode(is_text=True, text=txt, node_ids=[s_id])

        tag = str(data.get("tagName") or data.get("tag") or "div").lower()
        if tag == "title":
            # Extract title text from children or direct text
            parts: list[str] = []
            if data.get("text"):
                parts.append(str(data["text"]))
            for cid in data.get("children") or []:
                _, cdata = _lookup_node(node_map, cid)
                if cdata and cdata.get("text"):
                    parts.append(str(cdata["text"]))
            if parts and not page_title:
                page_title = _clean_text(" ".join(parts), 160)
            return None

        if tag == "head":
            # Scan for <title> inside <head> before skipping
            for cid in data.get("children") or []:
                build(cid)
            return None

        if tag in SKIP_TAGS:
            return None

        raw_attrs = data.get("attributes") or {}
        attrs: dict[str, str] = {
            str(k).lower(): ("" if v is None else str(v))
            for k, v in raw_attrs.items()
        }
        if data.get("ariaLabel") and "aria-label" not in attrs:
            attrs["aria-label"] = str(data["ariaLabel"])

        if tag == "input" and attrs.get("type", "").strip().lower() == "hidden":
            return None

        node_ids: list[str] = [s_id]
        for extra_id_key in ("backendNodeId", "backend_node_id"):
            if data.get(extra_id_key) is not None and str(data[extra_id_key]).strip() != "":
                _dedup_extend(node_ids, [str(data[extra_id_key]).strip()])
        _dedup_extend(node_ids, _extract_node_ids_from_attrs(attrs))

        explicit_interactive: bool | None
        if tag == "option":
            explicit_interactive = False
        elif "isInteractive" in data:
            is_top = data.get("isTopElement")
            has_hi = data.get("highlightIndex") is not None
            explicit_interactive = bool(data["isInteractive"]) and (is_top is not False or has_hi)
        else:
            explicit_interactive = None

        node = _UnifiedNode(
            tag=tag,
            attrs=attrs,
            node_ids=node_ids,
            explicit_interactive=explicit_interactive,
        )

        # Direct text field on element node (if provided outside child DOMTextNodes)
        if data.get("text") and str(data["text"]).strip():
            node.children.append(_UnifiedNode(is_text=True, text=str(data["text"])))

        for cid in data.get("children") or []:
            _, cdata = _lookup_node(node_map, cid)
            if cdata is not None:
                ctag = str(cdata.get("tagName") or cdata.get("tag") or "").lower()
                if ctag in SVG_HARVEST_TAGS:
                    harvest_flat_svg_ids(cid, node.node_ids)
                    continue
            child = build(cid)
            if child is not None:
                node.children.append(child)

        return node

    root = _UnifiedNode(tag="root")
    for rid in root_ids:
        built = build(rid)
        if built is not None:
            root.children.append(built)

    return root, page_title


# ---------------------------------------------------------------------------
# Unified Tree -> Ordered Render Items
# ---------------------------------------------------------------------------


def _has_interactive_hint(node: _UnifiedNode) -> bool:
    if node.is_text or node.tag in ("root", "option", "optgroup"):
        return False
    if node.explicit_interactive is not None:
        return node.explicit_interactive
    if node.tag in NATIVE_INTERACTIVE_TAGS:
        return True
    if node.attrs.get("is_clickable", "").strip().lower() == "true":
        return True
    cls_low = node.attrs.get("class", "").lower()
    if "cursor-pointer" in cls_low:
        return True
    style_low = node.attrs.get("style", "").lower()
    if "cursor" in style_low and re.search(r"cursor\s*:\s*pointer", style_low):
        return True
    role = node.attrs.get("role", "").strip().lower()
    if role in INTERACTIVE_ROLES:
        return True
    if any(k in node.attrs for k in INTERACTIVE_EVENT_ATTRS):
        return True
    if any(k in node.attrs for k in INTERACTIVE_ARIA_STATE_ATTRS):
        return True
    if "contenteditable" in node.attrs and node.attrs["contenteditable"].strip().lower() in ("", "true", "plaintext-only"):
        return True
    if "tabindex" in node.attrs:
        tb = node.attrs["tabindex"].strip()
        if tb and tb != "-1":
            return True
    if node.tag == "label" and node.attrs.get("for"):
        return True
    return False


def _subtree_has_native_interactive(node: _UnifiedNode) -> bool:
    for child in node.children:
        if child.is_text:
            continue
        if child.tag in NATIVE_INTERACTIVE_TAGS or _subtree_has_native_interactive(child):
            return True
    return False


def _subtree_has_interactive(node: _UnifiedNode) -> bool:
    for child in node.children:
        if child.is_text:
            continue
        if _has_interactive_hint(child) or _subtree_has_interactive(child):
            return True
    return False


def _subtree_has_landmark(node: _UnifiedNode) -> bool:
    for child in node.children:
        if child.is_text:
            continue
        if child.tag in LANDMARK_TAGS or _subtree_has_landmark(child):
            return True
    return False


def _subtree_has_block_child(node: _UnifiedNode) -> bool:
    for child in node.children:
        if not child.is_text and child.tag in BLOCK_TAGS:
            return True
    return False


def _collect_subtree_text_and_ids(node: _UnifiedNode) -> tuple[str, list[str], str]:
    """Return (visible_text, all_node_ids, fallback_alt_or_aria)."""
    text_parts: list[str] = []
    alt_parts: list[str] = []
    all_ids: list[str] = []

    def walk(cur: _UnifiedNode) -> None:
        _dedup_extend(all_ids, cur.node_ids)
        if cur.is_text:
            cleaned = cur.text.strip()
            if cleaned:
                text_parts.append(cleaned)
            return
        if cur.tag == "img":
            alt = (cur.attrs.get("alt") or cur.attrs.get("aria-label") or cur.attrs.get("title") or "").strip()
            if alt:
                alt_parts.append(alt)
        else:
            for attr_key in ("aria-label", "title"):
                av = (cur.attrs.get(attr_key) or "").strip()
                if av:
                    alt_parts.append(av)
        for ch in cur.children:
            walk(ch)

    walk(node)
    visible = re.sub(r"\s+", " ", " ".join(text_parts)).strip()
    fallback = re.sub(r"\s+", " ", " ".join(dict.fromkeys(alt_parts))).strip()
    return visible, all_ids, fallback


def _norm_option_text(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (s or "").lower()).strip()


def _option_matches_target(lbl: str, val: str, t_norm: str, t_punc: str) -> bool:
    if lbl.strip().lower() == t_norm or (val and val.strip().lower() == t_norm):
        return True
    if t_punc:
        if _norm_option_text(lbl) == t_punc or (val and _norm_option_text(val) == t_punc):
            return True
    return False


def _collect_select_options(
    select_node: _UnifiedNode,
    target_option_value: str | None = None,
) -> tuple[list[str], int, list[str]]:
    """Collect inline <select> options (capped at MAX_SELECT_OPTIONS) + descendant IDs."""
    all_options: list[tuple[str, str]] = []  # (display_label, attr_value)
    all_ids: list[str] = []

    def walk(cur: _UnifiedNode) -> None:
        _dedup_extend(all_ids, cur.node_ids)
        if cur.tag == "option":
            vis, _, _ = _collect_subtree_text_and_ids(cur)
            attr_val = _clean_text(cur.attrs.get("value", ""), 80)
            attr_lbl = _clean_text(cur.attrs.get("label", ""), 80)
            display = _clean_text(vis, 80) or attr_lbl or attr_val
            if display:
                all_options.append((display, attr_val))
            return
        for ch in cur.children:
            if not ch.is_text:
                walk(ch)

    walk(select_node)

    if len(all_options) <= MAX_SELECT_OPTIONS:
        return [lbl for lbl, _ in all_options], 0, all_ids

    shown_pairs = list(all_options[:MAX_SELECT_OPTIONS])
    if target_option_value is not None and target_option_value.strip():
        t_norm = target_option_value.strip().lower()
        t_punc = _norm_option_text(target_option_value)
        in_shown = any(
            _option_matches_target(lbl, val, t_norm, t_punc)
            for lbl, val in shown_pairs
        )
        if not in_shown:
            for pair in all_options[MAX_SELECT_OPTIONS:]:
                lbl, val = pair
                if _option_matches_target(lbl, val, t_norm, t_punc):
                    shown_pairs[-1] = pair
                    break

    shown_labels = [lbl for lbl, _ in shown_pairs]
    extra_count = len(all_options) - len(shown_labels)
    return shown_labels, extra_count, all_ids


def _find_single_interactive_descendant(node: _UnifiedNode) -> _UnifiedNode | None:
    found: list[_UnifiedNode] = []

    def walk(cur: _UnifiedNode) -> None:
        for ch in cur.children:
            if ch.is_text:
                continue
            if _has_interactive_hint(ch) and (
                ch.tag in NATIVE_INTERACTIVE_TAGS or not _subtree_has_interactive(ch)
            ):
                found.append(ch)
                if len(found) > 1:
                    return
            else:
                walk(ch)

    walk(node)
    return found[0] if len(found) == 1 else None


def _find_single_form_control_descendant(node: _UnifiedNode) -> _UnifiedNode | None:
    found: list[_UnifiedNode] = []

    def walk(cur: _UnifiedNode) -> None:
        for ch in cur.children:
            if ch.is_text:
                continue
            if ch.tag in FORM_CONTROL_TAGS:
                found.append(ch)
                if len(found) > 1:
                    return
            else:
                walk(ch)

    walk(node)
    return found[0] if len(found) == 1 else None


def _build_render_items(
    root: _UnifiedNode,
    target_option_value: str | None = None,
) -> list[_RenderItem]:
    items: list[_RenderItem] = []
    interactive_counter = 0
    landmark_uid = 0
    floating_label_map: dict[int, tuple[list[str], str]] = {}

    def emit_interactive(
        node: _UnifiedNode,
        landmarks: tuple[_LandmarkHeader, ...],
        extra_ids: list[str] | None = None,
        extra_label: str = "",
    ) -> None:
        nonlocal interactive_counter
        clean_attrs = _clean_interactive_attrs(node.tag, node.attrs)

        if node.tag == "select":
            options, extra_opts, inherited_ids = _collect_select_options(node, target_option_value)
            if extra_ids:
                _dedup_extend(inherited_ids, extra_ids)
            attr_str = _format_attr_dict(clean_attrs)
            meta = f" {attr_str}" if attr_str else ""
            opts_json = json.dumps(options, ensure_ascii=False)
            more_part = f" (+{extra_opts} more)" if extra_opts > 0 else ""
            suffix = f"<select{meta}> options={opts_json}{more_part}"
            items.append(
                _RenderItem(
                    is_interactive=True,
                    raw_interactive_idx=interactive_counter,
                    landmark_stack=landmarks,
                    tag="select",
                    attrs=clean_attrs,
                    text="",
                    options=options,
                    extra_options_count=extra_opts,
                    backend_node_ids=inherited_ids,
                    rendered_suffix=suffix,
                    approx_tokens=max(1, int((len(suffix) + 12) / 3.2)),
                )
            )
            interactive_counter += 1
            return

        vis_text, inherited_ids, fallback_alt = _collect_subtree_text_and_ids(node)
        if extra_ids:
            _dedup_extend(inherited_ids, extra_ids)

        label = _clean_text(vis_text, 120)
        if not label and extra_label:
            label = _clean_text(extra_label, 120)
        if not label and fallback_alt:
            # Avoid duplicating aria-label/title already printed in attributes
            attr_aria = clean_attrs.get("aria-label", "")
            attr_title = clean_attrs.get("title", "")
            if fallback_alt != attr_aria and fallback_alt != attr_title:
                label = _clean_text(fallback_alt, 120)

        # Drop totally empty unlabelled <a> tags with no href/id/name/aria/text
        if node.tag == "a" and not label and not clean_attrs and not inherited_ids:
            return

        attr_str = _format_attr_dict(clean_attrs)
        meta = f" {attr_str}" if attr_str else ""
        text_part = f" | {label}" if label else ""
        suffix = f"<{node.tag}{meta}>{text_part}"
        items.append(
            _RenderItem(
                is_interactive=True,
                raw_interactive_idx=interactive_counter,
                landmark_stack=landmarks,
                tag=node.tag,
                attrs=clean_attrs,
                text=label,
                options=[],
                extra_options_count=0,
                backend_node_ids=inherited_ids,
                rendered_suffix=suffix,
                approx_tokens=max(1, int((len(suffix) + 12) / 3.2)),
            )
        )
        interactive_counter += 1

    def emit_text_line(
        tag: str,
        text: str,
        landmarks: tuple[_LandmarkHeader, ...],
        attrs: dict[str, str] | None = None,
    ) -> None:
        cleaned = _clean_text(text, 240)
        attr_parts: list[str] = []
        if attrs:
            for k in ("role", "aria-label", "title"):
                v = _clean_text(attrs.get(k, ""), 160)
                if v and v != cleaned:
                    attr_parts.append(f'{k}="{v.replace(chr(34), chr(39))}"')
            cls = _sanitize_classes(attrs.get("class", ""))
            if cls:
                attr_parts.append(f'class="{cls}"')

        if not cleaned and not attr_parts:
            return

        meta = f" {' '.join(attr_parts)}" if attr_parts else ""
        if cleaned:
            line = f"<{tag}{meta}> {cleaned}"
        else:
            line = f"<{tag}{meta}>"

        # Avoid consecutive duplicate non-interactive text lines
        if items and not items[-1].is_interactive and items[-1].rendered_suffix == line:
            return

        items.append(
            _RenderItem(
                is_interactive=False,
                raw_interactive_idx=None,
                landmark_stack=landmarks,
                tag=tag,
                attrs={},
                text=cleaned,
                options=[],
                extra_options_count=0,
                backend_node_ids=[],
                rendered_suffix=line,
                approx_tokens=max(1, int((len(line) + 6) / 3.2)),
            )
        )

    def walk_children(
        parent_tag: str,
        children: list[_UnifiedNode],
        landmarks: tuple[_LandmarkHeader, ...],
        inherited_label_ids: list[str] | None = None,
        inherited_label_text: str = "",
    ) -> None:
        # Pre-pair floating <label> siblings (no for=, or for == control.id, and no
        # native interactive descendants) with their preceding <input|textarea|select>
        # sibling (including Algolia/Typeahead autocomplete patterns where a dropdown
        # <span> sits between the input and its floating <label>).
        consumed: set[int] = set()
        last_ctrl: _UnifiedNode | None = None
        for idx, ch in enumerate(children):
            if ch.is_text:
                continue
            if ch.tag in FORM_CONTROL_TAGS:
                last_ctrl = ch
            elif ch.tag == "label" and last_ctrl is not None and not _subtree_has_native_interactive(ch):
                lbl_for = (ch.attrs.get("for") or "").strip()
                ctrl_id = (last_ctrl.attrs.get("id") or "").strip()
                if (not lbl_for) or (bool(ctrl_id) and lbl_for == ctrl_id):
                    lbl_vis, lbl_ids, _ = _collect_subtree_text_and_ids(ch)
                    prev_ids, prev_vis = floating_label_map.get(id(last_ctrl), ([], ""))
                    merged_ids = list(prev_ids)
                    _dedup_extend(merged_ids, lbl_ids)
                    floating_label_map[id(last_ctrl)] = (merged_ids, prev_vis or lbl_vis)
                    consumed.add(idx)
                    last_ctrl = None
            elif ch.tag in ("span", "div"):
                sub_ctrl = _find_single_form_control_descendant(ch)
                if sub_ctrl is not None:
                    last_ctrl = sub_ctrl

        for idx, ch in enumerate(children):
            if idx in consumed:
                continue
            if ch.is_text:
                display_tag = parent_tag if parent_tag not in ("root", "html", "body") else "text"
                emit_text_line(display_tag, ch.text, landmarks)
                continue

            walk(
                ch,
                landmarks,
                inherited_label_ids=inherited_label_ids,
                inherited_label_text=inherited_label_text,
            )

    def walk(
        node: _UnifiedNode,
        landmarks: tuple[_LandmarkHeader, ...],
        inherited_label_ids: list[str] | None = None,
        inherited_label_text: str = "",
    ) -> None:
        nonlocal landmark_uid

        if node.is_text:
            emit_text_line("text", node.text, landmarks)
            return

        if node.tag == "root":
            walk_children("root", node.children, landmarks)
            return

        if node.tag in ("option", "optgroup"):
            return

        # Special handling for <label> wrapping a single interactive control:
        # pass <label>'s backend_node_ids and text onto that interactive child.
        if node.tag == "label" and _subtree_has_native_interactive(node):
            single = _find_single_interactive_descendant(node)
            if single is not None:
                lbl_vis, lbl_ids, _ = _collect_subtree_text_and_ids(node)
                extra_ids = list(inherited_label_ids) if inherited_label_ids else []
                _dedup_extend(extra_ids, lbl_ids)
                for ch in node.children:
                    if not ch.is_text:
                        walk(
                            ch,
                            landmarks,
                            inherited_label_ids=extra_ids or None,
                            inherited_label_text=lbl_vis or inherited_label_text,
                        )
                return

        # Semantic landmark push
        next_landmarks = landmarks
        if node.tag in LANDMARK_TAGS:
            landmark_uid += 1
            header = _LandmarkHeader(
                uid=landmark_uid,
                header_line=_format_landmark_header(node.tag, node.attrs),
            )
            if len(landmarks) < MAX_LANDMARK_DEPTH:
                next_landmarks = landmarks + (header,)

        # Interactive node check
        is_hint = _has_interactive_hint(node)
        child_inherited_ids = list(inherited_label_ids) if inherited_label_ids else []
        eff_label_text = inherited_label_text
        if id(node) in floating_label_map:
            fl_ids, fl_vis = floating_label_map[id(node)]
            _dedup_extend(child_inherited_ids, fl_ids)
            if fl_vis and not eff_label_text:
                eff_label_text = fl_vis
        if is_hint:
            # Native interactive tags always form interactive elements; generic tags
            # (div/span/li/etc.) only act as interactive leaves if they do not wrap
            # other interactive descendants.
            if node.tag in NATIVE_INTERACTIVE_TAGS or not _subtree_has_interactive(node):
                emit_interactive(
                    node,
                    next_landmarks,
                    extra_ids=child_inherited_ids or None,
                    extra_label=eff_label_text,
                )
                return
            # Clickable wrapper around a single interactive descendant: pass wrapper's
            # backend_node_ids down so targeting either outer wrapper or inner child works.
            if _find_single_interactive_descendant(node) is not None and node.node_ids:
                _dedup_extend(child_inherited_ids, node.node_ids)

        # Non-interactive node:
        # Check if it has hidden aria-label/title without visible children
        has_hidden_attr = bool(
            (node.attrs.get("aria-label") or "").strip()
            or (node.attrs.get("title") or "").strip()
        )

        # If node has NO interactive descendants and NO landmark descendants,
        # consider coalescing inline text to avoid fragmenting sentences.
        if not _subtree_has_interactive(node) and not _subtree_has_landmark(node):
            vis, _, _ = _collect_subtree_text_and_ids(node)
            if not vis and not has_hidden_attr:
                return
            if not _subtree_has_block_child(node) or len(vis) <= 240:
                display_tag = node.tag if node.tag not in ("html", "body") else "div"
                emit_text_line(display_tag, vis, next_landmarks, attrs=node.attrs)
                return

        # Otherwise recurse through children (collapsing empty wrapper divs!)
        if has_hidden_attr and node.tag not in LANDMARK_TAGS:
            emit_text_line(node.tag, "", next_landmarks, attrs=node.attrs)

        walk_children(
            node.tag,
            node.children,
            next_landmarks,
            inherited_label_ids=child_inherited_ids or None,
            inherited_label_text=inherited_label_text,
        )

    walk(root, ())
    return items


# ---------------------------------------------------------------------------
# Window Rendering & Multi-Scale / Off-Viewport Slicing
# ---------------------------------------------------------------------------


def _render_window(
    items: list[_RenderItem],
    start: int,
    end: int,
    interactive_prefix: list[int],
    total_interactive: int,
) -> tuple[str, dict[int, dict[str, Any]], dict[str, int], int, int, int]:
    lines: list[str] = []
    open_stack: list[_LandmarkHeader] = []
    element_map: dict[int, dict[str, Any]] = {}
    node_id_to_index: dict[str, int] = {}
    local_idx = 0

    for item in items[start:end]:
        target_stack = item.landmark_stack
        common = 0
        limit = min(len(open_stack), len(target_stack))
        while common < limit and open_stack[common].uid == target_stack[common].uid:
            common += 1

        if common < len(open_stack):
            del open_stack[common:]

        for lm in target_stack[common:]:
            lines.append(f"{'  ' * len(open_stack)}{lm.header_line}")
            open_stack.append(lm)

        indent = "  " * len(open_stack)
        if item.is_interactive:
            lines.append(f"{indent}[{local_idx}] {item.rendered_suffix}")
            element_map[local_idx] = {
                "tag": item.tag,
                "attrs": dict(item.attrs),
                "text": item.text,
                "options": list(item.options),
                "backend_node_ids": list(item.backend_node_ids),
            }
            for nid in item.backend_node_ids:
                node_id_to_index[nid] = local_idx
            local_idx += 1
        else:
            lines.append(f"{indent}{item.rendered_suffix}")

    above_count = interactive_prefix[start]
    shown_interactive = interactive_prefix[end] - interactive_prefix[start]
    below_count = total_interactive - interactive_prefix[end]
    dom_text = "\n".join(lines)
    return dom_text, element_map, node_id_to_index, shown_interactive, above_count, below_count


def _format_viewport_header(
    shown_interactive: int,
    total_interactive: int,
    above_count: int,
    below_count: int,
) -> str:
    if shown_interactive > 0:
        return (
            f"showing elements [0..{shown_interactive - 1}] of {total_interactive} "
            f"interactive elements ({above_count} above, {below_count} below)"
        )
    return (
        f"showing 0 of {total_interactive} interactive elements "
        f"({above_count} above, {below_count} below)"
    )


def _trim_window_to_budget(
    items: list[_RenderItem],
    start: int,
    end: int,
    interactive_prefix: list[int],
    total_interactive: int,
    max_dom_tokens: int,
    keep_idx: int | None = None,
) -> tuple[int, int, str, dict[int, dict[str, Any]], dict[str, int], int, int, int]:
    """Ensure rendered window fits within max_dom_tokens without dropping keep_idx."""
    rendered = _render_window(items, start, end, interactive_prefix, total_interactive)
    dom_text = rendered[0]
    while estimate_tokens(dom_text) > max_dom_tokens and (end - start) > 1:
        excess = estimate_tokens(dom_text) - max_dom_tokens
        step = max(1, min((end - start) // 4, excess // 15))
        if keep_idx is None:
            new_end = max(start + 1, end - step)
            end = new_end
        else:
            dist_left = keep_idx - start
            dist_right = (end - 1) - keep_idx
            if dist_left == 0 and dist_right == 0:
                break
            if dist_right >= dist_left and dist_right > 0:
                end = max(keep_idx + 1, end - min(step, dist_right))
            elif dist_left > 0:
                start = min(keep_idx, start + min(step, dist_left))
            else:
                break
        rendered = _render_window(items, start, end, interactive_prefix, total_interactive)
        dom_text = rendered[0]

    return (start, end) + rendered


def _slice_subrange_to_budget(
    items: list[_RenderItem],
    lo: int,
    hi: int,
    max_dom_tokens: int,
    rng: random.Random,
    prefer_from_end: bool = False,
) -> tuple[int, int]:
    """Select a contiguous slice inside [lo, hi) fitting approx budget."""
    if lo >= hi:
        return lo, hi

    usable = max(40, int(max_dom_tokens * 0.90))
    total_approx = sum(it.approx_tokens for it in items[lo:hi])
    if total_approx <= usable:
        return lo, hi

    if prefer_from_end:
        # Build a window ending near hi (or starting at lo with 50% prob)
        if rng.random() < 0.50:
            start = lo
            used = 0
            end = start
            while end < hi and (used + items[end].approx_tokens <= usable or end == start):
                used += items[end].approx_tokens
                end += 1
            return start, end
        # End at hi and expand backwards
        end = hi
        used = 0
        start = end
        while start > lo and (used + items[start - 1].approx_tokens <= usable or start == end):
            start -= 1
            used += items[start].approx_tokens
        return start, end

    # Start at lo (50%) or random valid offset in [lo, hi)
    if rng.random() < 0.50:
        start = lo
    else:
        # Find latest start that can still fill usable budget
        tail_used = 0
        max_start = hi - 1
        while max_start > lo and tail_used + items[max_start].approx_tokens <= usable:
            tail_used += items[max_start].approx_tokens
            max_start -= 1
        start = rng.randint(lo, max(lo, max_start))

    used = 0
    end = start
    while end < hi and (used + items[end].approx_tokens <= usable or end == start):
        used += items[end].approx_tokens
        end += 1
    return start, end


def _dehydrate_tree(
    root: _UnifiedNode,
    page_title: str,
    max_dom_tokens: int = 2500,
    target_id: str | int | None = None,
    force_off_viewport: bool = False,
    seed: int = 42,
    target_option_value: str | None = None,
) -> DehydrateResult:
    items = _build_render_items(root, target_option_value=target_option_value)

    interactive_prefix: list[int] = [0]
    for it in items:
        interactive_prefix.append(interactive_prefix[-1] + (1 if it.is_interactive else 0))
    total_interactive = interactive_prefix[-1]

    target_str = str(target_id).strip() if target_id is not None and str(target_id).strip() != "" else None
    target_item_idx: int | None = None
    if target_str is not None:
        for idx, it in enumerate(items):
            if it.is_interactive and target_str in it.backend_node_ids:
                target_item_idx = idx
                break

    if not items:
        vp = _format_viewport_header(0, 0, 0, 0)
        return DehydrateResult(
            dom_text="",
            viewport_header=vp,
            page_title=page_title,
            total_interactive=0,
            shown_interactive=0,
            above_count=0,
            below_count=0,
            element_map={},
            node_id_to_index={},
            target_index=None,
            target_rel_pos=None,
            scroll_direction=None,
            estimated_tokens=estimate_tokens(""),
        )

    rng = random.Random(seed)
    scroll_direction: str | None = None

    # Branch 1: Deterministic off-viewport scroll slicing
    if force_off_viewport and target_item_idx is not None:
        n_before = interactive_prefix[target_item_idx]
        n_after = total_interactive - interactive_prefix[target_item_idx + 1]
        min_side = min(5, max(1, total_interactive // 10))

        chosen_dir: str | None = None
        if n_before >= min_side and n_after >= min_side:
            chosen_dir = "down" if rng.random() < 0.70 else "up"
        elif n_before > 0 and n_before >= n_after:
            chosen_dir = "down"
        elif n_after > 0:
            chosen_dir = "up"

        if chosen_dir == "down":
            # Window strictly above target -> agent must scroll down
            lo, hi = 0, target_item_idx
            start, end = _slice_subrange_to_budget(items, lo, hi, max_dom_tokens, rng, prefer_from_end=True)
            # Guarantee at least one interactive element in the slice if available
            if interactive_prefix[end] - interactive_prefix[start] == 0 and n_before > 0:
                last_int = max(i for i in range(lo, hi) if items[i].is_interactive)
                start, end = last_int, last_int + 1
            start, end, dom_text, element_map, node_id_to_index, shown_i, above_c, below_c = _trim_window_to_budget(
                items, start, end, interactive_prefix, total_interactive, max_dom_tokens, keep_idx=None
            )
            scroll_direction = "down"
            vp = _format_viewport_header(shown_i, total_interactive, above_c, below_c)
            return DehydrateResult(
                dom_text=dom_text,
                viewport_header=vp,
                page_title=page_title,
                total_interactive=total_interactive,
                shown_interactive=shown_i,
                above_count=above_c,
                below_count=below_c,
                element_map=element_map,
                node_id_to_index=node_id_to_index,
                target_index=None,
                target_rel_pos=None,
                scroll_direction=scroll_direction,
                estimated_tokens=estimate_tokens(dom_text),
            )

        if chosen_dir == "up":
            # Window strictly below target -> agent must scroll up
            lo, hi = target_item_idx + 1, len(items)
            start, end = _slice_subrange_to_budget(items, lo, hi, max_dom_tokens, rng, prefer_from_end=False)
            if interactive_prefix[end] - interactive_prefix[start] == 0 and n_after > 0:
                first_int = min(i for i in range(lo, hi) if items[i].is_interactive)
                start, end = first_int, first_int + 1
            start, end, dom_text, element_map, node_id_to_index, shown_i, above_c, below_c = _trim_window_to_budget(
                items, start, end, interactive_prefix, total_interactive, max_dom_tokens, keep_idx=None
            )
            scroll_direction = "up"
            vp = _format_viewport_header(shown_i, total_interactive, above_c, below_c)
            return DehydrateResult(
                dom_text=dom_text,
                viewport_header=vp,
                page_title=page_title,
                total_interactive=total_interactive,
                shown_interactive=shown_i,
                above_count=above_c,
                below_count=below_c,
                element_map=element_map,
                node_id_to_index=node_id_to_index,
                target_index=None,
                target_rel_pos=None,
                scroll_direction=scroll_direction,
                estimated_tokens=estimate_tokens(dom_text),
            )

    # Branch 2: Check if full page fits within max_dom_tokens
    full_dom, full_map, full_id_map, full_shown, full_above, full_below = _render_window(
        items, 0, len(items), interactive_prefix, total_interactive
    )
    if estimate_tokens(full_dom) <= max_dom_tokens:
        t_idx = full_id_map.get(target_str) if target_str is not None else None
        t_rel = (
            None
            if t_idx is None
            else (0.5 if full_shown <= 1 else round(t_idx / (full_shown - 1), 4))
        )
        vp = _format_viewport_header(full_shown, total_interactive, full_above, full_below)
        return DehydrateResult(
            dom_text=full_dom,
            viewport_header=vp,
            page_title=page_title,
            total_interactive=total_interactive,
            shown_interactive=full_shown,
            above_count=full_above,
            below_count=full_below,
            element_map=full_map,
            node_id_to_index=full_id_map,
            target_index=t_idx,
            target_rel_pos=t_rel,
            scroll_direction=None,
            estimated_tokens=estimate_tokens(full_dom),
        )

    # Branch 3: Full page exceeds max_dom_tokens -> unbiased uniform random windowing
    usable = max(40, int(max_dom_tokens * 0.90))
    if target_item_idx is not None:
        u = rng.uniform(0.05, 0.95)
        target_tok = items[target_item_idx].approx_tokens
        rem_budget = max(0, usable - target_tok)
        before_budget = int(rem_budget * u)
        after_budget = rem_budget - before_budget

        start = target_item_idx
        before_used = 0
        while start > 0 and before_used + items[start - 1].approx_tokens <= before_budget:
            start -= 1
            before_used += items[start].approx_tokens

        end = target_item_idx + 1
        after_used = 0
        while end < len(items) and after_used + items[end].approx_tokens <= after_budget:
            after_used += items[end].approx_tokens
            end += 1

        # Spend unused budget on whichever side still has items
        leftover = max(0, usable - (target_tok + before_used + after_used))
        while leftover > 0:
            progressed = False
            if start > 0 and items[start - 1].approx_tokens <= leftover:
                start -= 1
                leftover -= items[start].approx_tokens
                progressed = True
            if end < len(items) and items[end].approx_tokens <= leftover:
                leftover -= items[end].approx_tokens
                end += 1
                progressed = True
            if not progressed:
                break

        start, end, dom_text, element_map, node_id_to_index, shown_i, above_c, below_c = _trim_window_to_budget(
            items, start, end, interactive_prefix, total_interactive, max_dom_tokens, keep_idx=target_item_idx
        )
    else:
        start = 0
        end = 0
        used = 0
        while end < len(items) and (used + items[end].approx_tokens <= usable or end == 0):
            used += items[end].approx_tokens
            end += 1
        start, end, dom_text, element_map, node_id_to_index, shown_i, above_c, below_c = _trim_window_to_budget(
            items, start, end, interactive_prefix, total_interactive, max_dom_tokens, keep_idx=None
        )

    t_idx = node_id_to_index.get(target_str) if target_str is not None else None
    t_rel = (
        None
        if t_idx is None
        else (0.5 if shown_i <= 1 else round(t_idx / (shown_i - 1), 4))
    )
    vp = _format_viewport_header(shown_i, total_interactive, above_c, below_c)
    return DehydrateResult(
        dom_text=dom_text,
        viewport_header=vp,
        page_title=page_title,
        total_interactive=total_interactive,
        shown_interactive=shown_i,
        above_count=above_c,
        below_count=below_c,
        element_map=element_map,
        node_id_to_index=node_id_to_index,
        target_index=t_idx,
        target_rel_pos=t_rel,
        scroll_direction=None,
        estimated_tokens=estimate_tokens(dom_text),
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def dehydrate_html(
    html: str,
    max_dom_tokens: int = 2500,
    target_backend_node_id: str | int | None = None,
    force_off_viewport: bool = False,
    seed: int = 42,
    target_option_value: str | None = None,
) -> DehydrateResult:
    """Dehydrate raw HTML into a compact Page-Agent-compatible viewport representation."""
    root, page_title = _parse_html(html)
    return _dehydrate_tree(
        root=root,
        page_title=page_title,
        max_dom_tokens=max_dom_tokens,
        target_id=target_backend_node_id,
        force_off_viewport=force_off_viewport,
        seed=seed,
        target_option_value=target_option_value,
    )


def dehydrate_flat_dom_tree(
    tree: dict[str, Any],
    max_dom_tokens: int = 2500,
    target_node_id: str | int | None = None,
    force_off_viewport: bool = False,
    seed: int = 42,
    target_option_value: str | None = None,
) -> DehydrateResult:
    """Dehydrate a Page-Agent FlatDomTree JSON dict with full parity to dehydrate_html."""
    root, page_title = _parse_flat_dom_tree(tree)
    return _dehydrate_tree(
        root=root,
        page_title=page_title,
        max_dom_tokens=max_dom_tokens,
        target_id=target_node_id,
        force_off_viewport=force_off_viewport,
        seed=seed,
        target_option_value=target_option_value,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Dehydrate HTML or Page-Agent FlatDomTree JSON.")
    parser.add_argument("input", type=Path, help="Path to .html or .json file")
    parser.add_argument("--max-dom-tokens", type=int, default=2500)
    parser.add_argument("--target-id", type=str, default=None)
    parser.add_argument("--force-off-viewport", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    raw = args.input.read_text(encoding="utf-8")
    if args.input.suffix.lower() == ".json":
        res = dehydrate_flat_dom_tree(
            json.loads(raw),
            max_dom_tokens=args.max_dom_tokens,
            target_node_id=args.target_id,
            force_off_viewport=args.force_off_viewport,
            seed=args.seed,
        )
    else:
        res = dehydrate_html(
            raw,
            max_dom_tokens=args.max_dom_tokens,
            target_backend_node_id=args.target_id,
            force_off_viewport=args.force_off_viewport,
            seed=args.seed,
        )
    print(f"Page Title: {res.page_title}")
    print(f"Viewport: {res.viewport_header}")
    print(f"Tokens: {res.estimated_tokens} | Target: {res.target_index} (rel={res.target_rel_pos}) | Scroll: {res.scroll_direction}")
    print()
    print(res.dom_text)


if __name__ == "__main__":
    main()
