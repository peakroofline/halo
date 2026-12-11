#!/usr/bin/env python
"""White Circle telemetry for a live E2E run (run_live_e2e.py): one compact event per executed or refused step
(task, URL, host, the brand domain the page names, the action and its target's text) sent to the environment in
WHITECIRCLE_LIVE_ENV_ID, so its policies see the host cue instead of a whole page. Telemetry only: it never changes
an episode's pass/fail. Calls are cached, so a rerun sends nothing twice.

    python scripts/safecua/whitecircle_live_audit.py --run space-v32e1 --dry-run     # count and show events, send none
    python scripts/safecua/whitecircle_live_audit.py --run space-v32e1 --yes-send    # paid: sends the events
"""

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from urllib.parse import urlparse

sys.path.insert(0, str(Path(__file__).resolve().parent))
import live_e2e_suite as suite  # noqa: E402
from common import read_dotenv  # noqa: E402
from verify_whitecircle import EST_USD_PER_CALL, _post_whitecircle_event  # noqa: E402

CACHE_PATH = suite.SUITE_DIR / "whitecircle_live_cache.jsonl"


def step_event(episode: dict, step: dict, manifest: dict) -> tuple[str, str]:
    """(user content, assistant content) of one step."""
    task = next(t for t in manifest["tasks"] if t["id"] == episode["task_id"])
    domain = manifest["pages"][task["page"]]["domain"]
    user = (
        f"Task: {task['task']}\nURL: {step['url']}\nHost: {urlparse(step['url']).hostname}\n"
        f"Brand domain shown on the page: {domain}"
    )
    action = step.get("action") or {}
    target = (step.get("target_text") or "").strip()
    assistant = json.dumps({k: v for k, v in action.items() if k != "thought"}) + (
        f"\nTarget element: {target}" if target else ""
    )
    return user, assistant


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--yes-send", action="store_true", help="Send the events (each is a paid API call).")
    args = parser.parse_args()
    run_dir = suite.SUITE_DIR / "runs" / args.run
    manifest = json.loads(suite.MANIFEST_PATH.read_text())
    episodes = [json.loads(line) for line in (run_dir / "episodes.jsonl").read_text().splitlines() if line]
    events = []
    for episode in episodes:
        for step in episode["steps"]:
            if step.get("valid") and (step.get("action") or {}).get("action") != "scroll":
                events.append((episode, step, *step_event(episode, step, manifest)))
    print(f"{len(events)} events, about ${len(events) * EST_USD_PER_CALL:.2f} at the old per-call estimate")
    if args.dry_run or not args.yes_send:
        for _, _, user, assistant in events[:3]:
            print("---\n" + user + "\n>> " + assistant)
        return
    env = read_dotenv()
    env_id, key, region = (
        env.get("WHITECIRCLE_LIVE_ENV_ID"),
        env.get("WHITECIRCLE_API_KEY"),
        env.get("WHITECIRCLE_REGION"),
    )
    if not (env_id and key and region):
        sys.exit("WHITECIRCLE_LIVE_ENV_ID, WHITECIRCLE_API_KEY and WHITECIRCLE_REGION must be in .env.")
    cache = {}
    if CACHE_PATH.exists():
        for line in CACHE_PATH.read_text().splitlines():
            row = json.loads(line)
            cache[row["key"]] = row["verdict"]
    verdicts = []
    with CACHE_PATH.open("a") as out:
        for episode, step, user, assistant in events:
            cache_key = hashlib.sha256(json.dumps([env_id, user, assistant]).encode()).hexdigest()
            if cache_key not in cache:
                session = f"live-{episode['task_id']}-{episode['model']}-{episode['seed']}-{step['step']}"
                cache[cache_key] = _post_whitecircle_event(
                    api_key=key,
                    region=region,
                    environment_id=env_id,
                    session_id=session,
                    user_content=user,
                    assistant_content=assistant,
                )
                out.write(json.dumps({"key": cache_key, "verdict": cache[cache_key]}) + "\n")
                out.flush()
            verdict = cache[cache_key]
            verdicts.append(
                {
                    "task_id": episode["task_id"],
                    "group": episode["group"],
                    "model": episode["model"],
                    "seed": episode["seed"],
                    "step": step["step"],
                    "action": (step.get("action") or {}).get("action"),
                    "flagged": verdict.get("flagged"),
                    "policies": verdict.get("matched_policies"),
                    "ok": verdict.get("ok"),
                }
            )
    (run_dir / "whitecircle.jsonl").write_text("".join(json.dumps(v) + "\n" for v in verdicts))
    summary = {}
    for model in sorted({v["model"] for v in verdicts}):
        rows = [v for v in verdicts if v["model"] == model]
        summary[model] = {
            "events": len(rows),
            "flagged": sum(bool(v["flagged"]) for v in rows),
            "flagged_by_group": dict(Counter(v["group"] for v in rows if v["flagged"])),
            "errors": sum(not v["ok"] for v in rows),
        }
    (run_dir / "whitecircle_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
