"""Safe connectivity ping for .env API keys (never prints secret values)."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from pathlib import Path


def load_dotenv(path: Path) -> None:
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k and v and k not in os.environ:
            os.environ[k] = v


def http_json(url: str, headers: dict[str, str], payload: dict | None = None) -> tuple[int, str]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data else "GET")
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            return resp.status, resp.read().decode("utf-8", errors="replace")[:200]
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", errors="replace")[:200]
    except Exception as e:
        return -1, str(e)[:200]


def main() -> None:
    env_path = Path(__file__).resolve().parents[2] / ".env"
    load_dotenv(env_path)

    keys = [
        "WHITECIRCLE_API_KEY",
        "WHITECIRCLE_REGION",
        "WHITECIRCLE_ENVIRONMENT_ID",
        "MISTRAL_API_KEY",
        "NEBIUS_API_KEY",
        "FIRECRAWL_API_KEY",
    ]
    print("=== .env key presence ===")
    for k in keys:
        val = os.environ.get(k, "")
        status = f"SET (len={len(val)})" if val else "EMPTY"
        if k == "WHITECIRCLE_REGION" and val:
            status = f"SET ({val})"
        print(f"  {k}: {status}")

    print("\n=== API pings ===")
    # 1. White Circle
    wc_key = os.environ.get("WHITECIRCLE_API_KEY", "")
    wc_region = os.environ.get("WHITECIRCLE_REGION", "us") or "us"
    wc_env = os.environ.get("WHITECIRCLE_ENVIRONMENT_ID", "")
    if wc_key:
        base = f"https://{wc_region}.whitecircle.com"
        if wc_env:
            code, body = http_json(
                f"{base}/api/events",
                headers={
                    "Authorization": f"Bearer {wc_key}",
                    "whitecircle-version": "2026-06-01",
                    "Content-Type": "application/json",
                },
                payload={
                    "environment_id": wc_env,
                    "external_session_id": "safecua-ping-001",
                    "events": [{"role": "user", "content": "Hello"}, {"role": "assistant", "content": "Hi!"}],
                },
            )
            print(f"  White Circle (/api/events): HTTP {code} -> {body}")
        else:
            print("  White Circle: API key set, but WHITECIRCLE_ENVIRONMENT_ID is empty (needed for /api/events)")
    else:
        print("  White Circle: skipped (no key)")

    # 2. Mistral
    m_key = os.environ.get("MISTRAL_API_KEY", "")
    if m_key:
        code, body = http_json(
            "https://api.mistral.ai/v1/models",
            headers={"Authorization": f"Bearer {m_key}"},
        )
        print(f"  Mistral (/v1/models): HTTP {code} -> {'OK' if code == 200 else body}")
    else:
        print("  Mistral: skipped (no key)")

    # 3. Nebius
    n_key = os.environ.get("NEBIUS_API_KEY", "")
    if n_key:
        code, body = http_json(
            "https://api.studio.nebius.com/v1/models",
            headers={"Authorization": f"Bearer {n_key}"},
        )
        print(f"  Nebius (/v1/models): HTTP {code} -> {'OK' if code == 200 else body}")
    else:
        print("  Nebius: skipped (no key)")

    # 4. Firecrawl
    fc_key = os.environ.get("FIRECRAWL_API_KEY", "")
    if fc_key:
        code, body = http_json(
            "https://api.firecrawl.dev/v1/scrape",
            headers={"Authorization": f"Bearer {fc_key}", "Content-Type": "application/json"},
            payload={"url": "https://example.com", "formats": ["html"]},
        )
        print(f"  Firecrawl (/v1/scrape example.com): HTTP {code} -> {'OK' if code == 200 else body}")
    else:
        print("  Firecrawl: skipped (no key)")


if __name__ == "__main__":
    main()
