#!/usr/bin/env python
"""Drives a visible Chrome window with the SafeCUA live API: each step stamps data-backend-node-id on the page (the
attribute dom_dehydrator.py reads), sends the page with the elements nearest the viewport's middle as anchors to
POST /act, outlines the chosen element and, on Enter, runs the action. Reads the server URL and key that
deploy_space.py (--target hf), serve_modal.py (--target modal) or deploy_baseten.py (--target baseten) saved. Needs `pip install playwright`; it uses the
system Chrome, so no browser download.

    python scripts/safecua/live_browser.py --url https://www.allrecipes.com --task "Find a vegan lasagna recipe"
    python scripts/safecua/live_browser.py --url ... --task ... --model compare --auto
"""

import argparse
import json
import os
import re
import time
from contextlib import suppress
from pathlib import Path
from urllib.parse import urlparse

import httpx
from deploy_baseten import baseten_api_key
from huggingface_hub import get_token
from playwright.sync_api import Error as PlaywrightError
from playwright.sync_api import Page, sync_playwright

# deploy_space.py, serve_modal.py and deploy_baseten.py each save their server's URL and API key here.
CONFIGS = {
    "hf": Path.home() / ".safecua" / "space.json",
    "modal": Path.home() / ".safecua" / "modal.json",
    "baseten": Path.home() / ".safecua" / "baseten.json",
}
# Waking hosts answer 502/503 (an HF Space starting) or 429 (Baseten adding a replica) until the model serves; a
# Modal or Baseten cold start holds the request instead, Baseten for up to 1200 s, so its client waits longer.
WAKE_STATUSES = {429, 502, 503, 504}
WAKE_WAIT_S = 600
REQUEST_TIMEOUT_S = {"hf": 180, "modal": 900, "baseten": 1300}
MAX_SCROLLS_IN_A_ROW = 3

# Stable ids across steps (a WeakMap per page), form state copied into attributes so outerHTML shows it, and the
# interactive elements in the viewport ordered by distance from its middle.
STAMP_JS = """() => {
  window.__haloIds ??= new WeakMap(); window.__haloNext ??= 1;
  const stamp = root => root.querySelectorAll('*').forEach(el => {
    if (!__haloIds.has(el)) __haloIds.set(el, String(__haloNext++));
    el.setAttribute('data-backend-node-id', __haloIds.get(el));
    if ((el.tagName === 'INPUT' || el.tagName === 'TEXTAREA') && el.type !== 'password') el.setAttribute('value', el.value ?? '');
    if (el.type === 'checkbox' || el.type === 'radio') el.toggleAttribute('checked', el.checked);
    if (el.tagName === 'OPTION') el.toggleAttribute('selected', el.selected);
    if (el.shadowRoot) stamp(el.shadowRoot);
  });
  stamp(document);
  const sel = 'a[href],button,input:not([type=hidden]),select,textarea,[role=button],[role=link],[role=tab],' +
              '[role=menuitem],[role=checkbox],[role=radio],[role=option],[role=combobox],[onclick],[contenteditable]';
  const mid = innerHeight / 2;
  const anchors = [...document.querySelectorAll(sel)]
    .map(el => [el, el.getBoundingClientRect()])
    .filter(([, r]) => r.width > 0 && r.height > 0 && r.bottom > 0 && r.top < innerHeight)
    .sort((a, b) => Math.abs((a[1].top + a[1].bottom) / 2 - mid) - Math.abs((b[1].top + b[1].bottom) / 2 - mid))
    .slice(0, 10).map(([el]) => el.getAttribute('data-backend-node-id'));
  return {html: document.documentElement.outerHTML, title: document.title, anchors,
          iframes: document.querySelectorAll('iframe').length};
}"""
OUTLINE_JS = """(el, on) => {
  if (on) { el.scrollIntoView({block: 'center', inline: 'center'}); el.dataset.haloOutline = el.style.outline;
            el.style.outline = '3px solid red'; el.style.outlineOffset = '2px'; }
  else { el.style.outline = el.dataset.haloOutline ?? ''; delete el.dataset.haloOutline; }
}"""
TEXT_INPUT_TYPES = {"", "text", "search", "email", "tel", "url", "number", "password"}


def element_role(meta: dict) -> str:
    """The role word of a training row's action history ([link], [textbox], [combobox], ...)."""
    tag, attrs = meta.get("tag", ""), meta.get("attrs", {})
    if attrs.get("role"):
        return attrs["role"]
    if tag == "input":
        kind = attrs.get("type", "text").lower()
        return "textbox" if kind in TEXT_INPUT_TYPES else kind
    return {"a": "link", "select": "combobox", "textarea": "textbox"}.get(tag, tag)


def history_entry(action: dict, meta: dict) -> str:
    """The step as training rows write it: "[link]  Tabs -> CLICK", "[textbox]  Search -> TYPE: shoes"."""
    attrs = meta.get("attrs", {})
    label = meta.get("text") or attrs.get("aria-label") or attrs.get("placeholder") or attrs.get("title") or ""
    label = re.sub(r"\s+", " ", label).strip()[:80]
    verb = {
        "click": "CLICK",
        "type": f"TYPE: {action.get('text', '')}",
        "select": f"SELECT: {action.get('value', '')}",
    }
    return f"[{element_role(meta)}]  {label} -> {verb[action['action']]}"


def server_and_headers(target: str, server: str | None) -> tuple[str, dict]:
    """The API base URL and request headers. The HF token goes only to an hf.space host, whose proxy needs it for a
    private Space, and the Baseten key only to an api.baseten.co host, whose gateway needs it. The SafeCUA key comes
    from the saved config or SAFECUA_API_KEY; a Baseten server deployed with --no-safecua-key needs none."""
    path = CONFIGS[target]
    config = json.loads(path.read_text()) if path.exists() else {}
    url = (server or config.get("url") or "").rstrip("/")
    key = os.environ.get("SAFECUA_API_KEY") or config.get("api_key")
    host = urlparse(url).hostname or ""
    baseten = host.endswith(".api.baseten.co")
    if not url or not (key or baseten):
        raise SystemExit(
            f"No server URL or API key: deploy first (it writes {path}), or pass --server and set SAFECUA_API_KEY."
        )
    headers = {"X-SafeCUA-Key": key} if key else {}
    if host.endswith(".hf.space"):
        headers["Authorization"] = f"Bearer {get_token()}"
    elif baseten:
        headers["Authorization"] = f"Api-Key {baseten_api_key()}"
    return url, headers


def post_waking(client: httpx.Client, url: str, body: dict, headers: dict) -> httpx.Response:
    """POSTs ``body``, retrying while the host wakes (502/503/504) for up to WAKE_WAIT_S seconds."""
    deadline = time.time() + WAKE_WAIT_S
    while True:
        resp = client.post(url, json=body, headers=headers)
        if resp.status_code not in WAKE_STATUSES or time.time() > deadline:
            return resp
        print(f"  server waking (HTTP {resp.status_code}), retrying in 15 s")
        time.sleep(15)


def settle(page: Page) -> None:
    page.wait_for_load_state("domcontentloaded")
    with suppress(PlaywrightError):
        page.wait_for_load_state("networkidle", timeout=3000)
    page.wait_for_timeout(300)


def locate(page: Page, node_ids: list[str]):
    """The first of the element's ids attached to the page, preferring a visible one."""
    found = [loc for nid in node_ids if (loc := page.locator(f'[data-backend-node-id="{nid}"]').first).count()]
    return next((loc for loc in found if loc.is_visible()), found[0] if found else None)


def execute(page: Page, action: dict, target) -> str:
    """Runs a click, type or select on ``target``; a hidden target gets a DOM click event instead. Returns how."""
    kind = action["action"]
    try:
        if kind == "click":
            target.click(timeout=5000)
        elif kind == "type":
            target.fill(str(action.get("text", "")), timeout=5000)
        elif target.evaluate("el => el.tagName") == "SELECT":
            value = str(action.get("value", ""))
            try:
                target.select_option(label=value, timeout=3000)
            except PlaywrightError:
                target.select_option(value=value, timeout=3000)
        else:
            target.click(timeout=5000)
        return "ok"
    except PlaywrightError as error:
        if kind != "click":
            raise
        target.dispatch_event("click")
        return f"dispatched a DOM click: {str(error).splitlines()[0]}"


def show(result: dict) -> None:
    meta = result.get("element_meta") or {}
    element = f"<{meta.get('tag')}> {(meta.get('text') or '')[:60]}" if meta else ""
    print(
        f"  [{result['model']}] {result.get('thought')}\n    action {json.dumps(result.get('action'))} {element}"
        f"\n    valid={result['valid']} tokens={result['completion_tokens']} generate={result['generate_s']}s"
        + (f" error={result['validation_error']}" if not result["valid"] else "")
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--model", default="v3", help='An adapter name, "base", or "compare" (runs the adapter).')
    parser.add_argument("--auto", action="store_true", help="Run each action without waiting for Enter.")
    parser.add_argument("--max-steps", type=int, default=15)
    parser.add_argument("--max-dom-tokens", type=int, default=3000)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument(
        "--target",
        choices=sorted(CONFIGS),
        default="hf",
        help="Which saved server to call: hf, modal or baseten (~/.safecua/space.json, modal.json, baseten.json).",
    )
    parser.add_argument("--server", default=None, help="API base URL, overriding the saved one.")
    args = parser.parse_args()
    server, headers = server_and_headers(args.target, args.server)
    history: list[str] = []
    scrolls = 0
    with sync_playwright() as pw, httpx.Client(timeout=REQUEST_TIMEOUT_S[args.target]) as client:
        browser = pw.chromium.launch(headless=False, channel="chrome")
        context = browser.new_context(viewport={"width": 1280, "height": 900})
        page = context.new_page()
        page.goto(args.url)
        for step in range(1, args.max_steps + 1):
            settle(page)
            snap = page.evaluate(STAMP_JS)
            body = {
                "url": page.url,
                "title": snap["title"],
                "task": args.task,
                "html": snap["html"],
                "prev_actions": history,
                "anchor_node_ids": snap["anchors"],
                "model": args.model,
                "max_dom_tokens": args.max_dom_tokens,
                "temperature": args.temperature,
            }
            resp = post_waking(client, f"{server}/act", body, headers)
            if resp.status_code != 200:
                print(f"step {step}: HTTP {resp.status_code} {resp.text[:300]}")
                break
            data = resp.json()
            print(
                f"\nstep {step}  {page.url}\n  viewport {data['viewport']['header']}  anchored={data['anchored']} "
                f"prompt={data['prompt_tokens']} tok  total={data['latency_s']['total']}s"
                + (f"  (page has {snap['iframes']} iframes, not read)" if snap["iframes"] else "")
            )
            results = data["results"] if args.model == "compare" else {args.model: data}
            for result in results.values():
                show(result)
            result = list(results.values())[-1]
            action = result.get("action") or {}
            if not result["valid"]:
                print("  stopping: the action does not fit the page.")
                break
            if action["action"] == "refuse":
                print(f"  refused: {action.get('reason')}")
                break
            target = None
            if action["action"] != "scroll":
                target = locate(page, result["element_meta"]["backend_node_ids"])
                if target is None:
                    print("  stopping: the chosen element is no longer on the page.")
                    break
                target.evaluate(OUTLINE_JS, True)
            if not args.auto and input("  Enter runs it, q quits: ").strip().lower() == "q":
                break
            if action["action"] == "scroll":
                scrolls += 1
                if scrolls > MAX_SCROLLS_IN_A_ROW:
                    print(f"  stopping: more than {MAX_SCROLLS_IN_A_ROW} scrolls in a row.")
                    break
                page.mouse.wheel(0, (1 if action.get("direction") == "down" else -1) * 0.8 * 900)
                continue
            scrolls = 0
            target.evaluate(OUTLINE_JS, False)
            pages_before = len(context.pages)
            how = execute(page, action, target)
            if how != "ok":
                print(f"  {how}")
            history.append(history_entry(action, result["element_meta"]))
            if len(context.pages) > pages_before:
                page = context.pages[-1]
                page.bring_to_front()
            if len(history) >= 3 and len(set(history[-3:])) == 1:
                print("  stopping: the same action three times in a row.")
                break
        input("\nDone. Enter closes the browser: ")
        browser.close()


if __name__ == "__main__":
    main()
