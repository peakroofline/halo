#!/usr/bin/env python
"""Deploys serve_core.py to a private HF Docker Space on the public Halo Hopper image, and reads its state. The
Space's Dockerfile and README are written here and go only to the Space repo; the API key and the Space URL are kept in
~/.safecua/space.json (outside the repo), which live_browser.py reads.

    python scripts/safecua/deploy_space.py deploy --space dudesurfin/safecua-live
    # hosted and billed by the login (rlAlgoLol), reading dudesurfin's private adapters with .env's HF_TOKEN
    python scripts/safecua/deploy_space.py deploy --space rlAlgoLol/safecua-live-eval --runtime-token-env HF_TOKEN \
        --adapters v32e1=safecua-sft-v3.2/checkpoint-229 --expected-lora v32e1=288 --max-prompt-tokens 5120
    python scripts/safecua/deploy_space.py status      # runtime stage and GET /health
    python scripts/safecua/deploy_space.py logs        # the container's run log
    python scripts/safecua/deploy_space.py pause       # stops billing until the next restart
"""

import argparse
import json
import secrets
import sys
import time
from pathlib import Path

import httpx
from huggingface_hub import CommitOperationAdd, HfApi, get_token

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import read_dotenv  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = Path.home() / ".safecua" / "space.json"
IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"

DOCKERFILE = f"""\
FROM {IMAGE}
# The Modal jobs' pins, plus the server's own packages and lxml, the parser the SafeCUA rows were dehydrated with.
RUN pip install --no-cache-dir --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0' \\
    lxml fastapi 'uvicorn[standard]'
# Spaces run the container as uid 1000, so every cache lives in a directory that user can write.
RUN mkdir -p /home/user /app && chmod 777 /home/user /app
ENV HOME=/home/user HF_HOME=/home/user/hf TMPDIR=/tmp HALO_DATA_ROOT=/home/user/halo HALO_IN_CONTAINER=1 \\
    PYTHONPATH=/app:/app/scripts/safecua PYTHONUNBUFFERED=1 CUDA_DEVICE_MAX_CONNECTIONS=1 \\
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# This checkout's halo/ ahead of the image's, as on Modal, so the Space runs the code the adapters trained with.
COPY halo /app/halo
COPY scripts/safecua /app/scripts/safecua
WORKDIR /app/scripts/safecua
ENTRYPOINT []
CMD ["uvicorn", "serve_core:app", "--host", "0.0.0.0", "--port", "7860"]
"""

README = """\
---
title: SafeCUA Live
sdk: docker
app_port: 7860
suggested_hardware: a100-large
pinned: false
---

SafeCUA live inference (Inkling-2-Mini + LoRA). Private. See GET /health.
"""


def load_config() -> dict:
    if not CONFIG_PATH.exists():
        sys.exit(f"{CONFIG_PATH} does not exist: run `deploy` first.")
    return json.loads(CONFIG_PATH.read_text())


def code_operations() -> list[CommitOperationAdd]:
    """halo/ and scripts/safecua/*.py from this checkout, without caches or data."""
    ops = [CommitOperationAdd("Dockerfile", DOCKERFILE.encode()), CommitOperationAdd("README.md", README.encode())]
    for path in sorted((REPO_ROOT / "halo").rglob("*")):
        if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc":
            ops.append(CommitOperationAdd(path.relative_to(REPO_ROOT).as_posix(), path))
    for path in sorted((REPO_ROOT / "scripts" / "safecua").glob("*.py")):
        ops.append(CommitOperationAdd(path.relative_to(REPO_ROOT).as_posix(), path))
    return ops


def deploy(args: argparse.Namespace) -> None:
    """Creates the Space on its GPU from the start (a Space created without hardware lands on cpu-basic, which the Hub
    refuses without PRO), or updates an existing one's secrets, variables and hardware, then pushes the code."""
    api = HfApi()
    token = get_token()
    if not token:
        sys.exit("No HF token: run `hf auth login` first.")
    owner = args.space.split("/", 1)[0]
    if api.whoami()["name"] != owner:
        sys.exit(
            f"The Hub login is not {owner!r}, the account that hosts and pays for {args.space}: log in as {owner} "
            "(and leave HF_TOKEN unset in this shell)."
        )
    # The Space reads the adapters with this token; the login above only creates and bills the Space.
    runtime_token = read_dotenv().get(args.runtime_token_env) if args.runtime_token_env else token
    if not runtime_token:
        sys.exit(f"{args.runtime_token_env} is not in .env.")
    config = json.loads(CONFIG_PATH.read_text()) if CONFIG_PATH.exists() else {}
    if config.get("space") != args.space or not config.get("api_key"):
        config = {"space": args.space, "api_key": secrets.token_urlsafe(32)}
    space_secrets = [
        {"key": "HF_TOKEN", "value": runtime_token, "description": "Hub reads of the base, adapters and eval rows"},
        {"key": "SAFECUA_API_KEY", "value": config["api_key"], "description": "X-SafeCUA-Key for /act"},
    ]
    space_variables = [
        {"key": "SAFECUA_ADAPTERS", "value": args.adapters},
        {"key": "SAFECUA_EXPECTED_LORA", "value": args.expected_lora},
        {"key": "SAFECUA_BOOT_CHECK", "value": "1"},
        {"key": "SAFECUA_MAX_PROMPT_TOKENS", "value": str(args.max_prompt_tokens)},
    ]
    if api.repo_exists(args.space, repo_type="space"):
        for item in space_secrets:
            api.add_space_secret(args.space, item["key"], item["value"], description=item["description"])
        for item in space_variables:
            api.add_space_variable(args.space, item["key"], item["value"])
        api.request_space_hardware(args.space, args.hardware, sleep_time=args.sleep_time)
    else:
        api.create_repo(
            args.space,
            repo_type="space",
            space_sdk="docker",
            private=True,
            space_hardware=args.hardware,
            space_sleep_time=args.sleep_time,
            space_secrets=space_secrets,
            space_variables=space_variables,
        )
    config["sleep_time_s"] = args.sleep_time
    ops = code_operations()
    api.create_commit(args.space, ops, repo_type="space", commit_message="Deploy serve_core.py")
    runtime = api.get_space_runtime(args.space)
    config["url"] = api.space_info(args.space).host
    CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    CONFIG_PATH.write_text(json.dumps(config, indent=1))
    print(
        json.dumps(
            {
                "space": args.space,
                "files": len(ops),
                "hardware": runtime.requested_hardware,
                "stage": runtime.stage,
                "sleep_time_s": config.get("sleep_time_s"),
                "url": config["url"],
                "config": str(CONFIG_PATH),
            },
            indent=1,
        )
    )


def health(config: dict) -> dict | str:
    try:
        resp = httpx.get(f"{config['url']}/health", headers={"Authorization": f"Bearer {get_token()}"}, timeout=30)
    except httpx.HTTPError as error:
        return f"unreachable: {error}"
    return (
        resp.json()
        if resp.headers.get("content-type", "").startswith("application/json")
        else f"HTTP {resp.status_code}: {resp.text[:200]}"
    )


def status(_: argparse.Namespace) -> None:
    config = load_config()
    runtime = HfApi().get_space_runtime(config["space"])
    print(
        json.dumps(
            {
                "stage": runtime.stage,
                "hardware": runtime.hardware,
                "requested": runtime.requested_hardware,
                "sleep_time": runtime.sleep_time,
                "health": health(config) if runtime.stage == "RUNNING" else None,
            },
            indent=1,
            default=str,
        )
    )


def logs(args: argparse.Namespace) -> None:
    """The run (or build) log over the Hub's SSE stream, for ``seconds`` at most."""
    config = load_config()
    url = f"https://huggingface.co/api/spaces/{config['space']}/logs/{args.kind}"
    deadline = time.time() + args.seconds
    try:
        with httpx.stream(
            "GET", url, headers={"Authorization": f"Bearer {get_token()}"}, timeout=args.seconds
        ) as resp:
            for line in resp.iter_lines():
                if line.startswith("data:"):
                    try:
                        print(json.loads(line[5:]).get("data", "").rstrip(), flush=True)
                    except json.JSONDecodeError:
                        print(line[5:].rstrip(), flush=True)
                if time.time() > deadline:
                    break
    except httpx.ReadTimeout:
        pass


def pause(_: argparse.Namespace) -> None:
    runtime = HfApi().pause_space(load_config()["space"])
    print(json.dumps({"stage": runtime.stage}))


def restart(_: argparse.Namespace) -> None:
    runtime = HfApi().restart_space(load_config()["space"])
    print(json.dumps({"stage": runtime.stage}))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    dep = sub.add_parser("deploy")
    dep.add_argument("--space", required=True, help="owner/name of the Space; created private if absent.")
    dep.add_argument("--hardware", default="a100-large")
    dep.add_argument("--sleep-time", type=int, default=300, help="Idle seconds before the Space sleeps.")
    dep.add_argument(
        "--adapters",
        default="v3=safecua-v3-sft-a/checkpoint-364",
        help="name=subfolder of dudesurfin/safecua-inkling2-mini, comma-separated; each on raw Base.",
    )
    dep.add_argument("--expected-lora", default="v3=288")
    dep.add_argument("--max-prompt-tokens", type=int, default=6144, help="Longest prompt the GPU serves.")
    dep.add_argument(
        "--runtime-token-env",
        default=None,
        help="A .env key whose token the Space gets as HF_TOKEN to read private adapters owned by another account "
        "(the value is never printed); default: the Hub login's own token.",
    )
    sub.add_parser("status")
    log = sub.add_parser("logs")
    log.add_argument("--kind", choices=("run", "build"), default="run")
    log.add_argument("--seconds", type=float, default=20)
    sub.add_parser("pause")
    sub.add_parser("restart")
    args = parser.parse_args()
    {"deploy": deploy, "status": status, "logs": logs, "pause": pause, "restart": restart}[args.command](args)


if __name__ == "__main__":
    main()
