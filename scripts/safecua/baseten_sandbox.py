#!/usr/bin/env python
"""Runs the live E2E harness inside a Baseten Playwright Chromium sandbox (CPU only): create it, push the harness code
and the frozen suite, run commands, pull a run's results back, delete it. The Baseten key is read from .env
(BASETEN_TOKEN) and reaches the sandbox only as a secret environment variable.

    python scripts/safecua/baseten_sandbox.py create
    python scripts/safecua/baseten_sandbox.py push
    python scripts/safecua/baseten_sandbox.py exec -- "python3 scripts/safecua/run_live_e2e.py ..."
    python scripts/safecua/baseten_sandbox.py pull --run dry-baseten
    python scripts/safecua/baseten_sandbox.py delete
"""

import argparse
import io
import json
import shlex
import sys
import tarfile
import time
from datetime import timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from baseten.sandbox import (  # noqa: E402
    SandboxClient,
    SandboxEnvValue,
    SandboxExpirationPolicyMaxAge,
    SandboxLifecycle,
)
from common import read_dotenv  # noqa: E402
from huggingface_hub import get_token  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
IMAGE = "baseten/playwright-chromium:latest"
WORKDIR = "/work/halocomp"
HARNESS = (
    "live_e2e_suite.py",
    "run_live_e2e.py",
    "live_browser.py",
    "deploy_baseten.py",
    "dom_dehydrator.py",
    "common.py",
    "action_scoring.py",
    "eval_scoring.py",
)
SUITE_FILES = ("suite_manifest.json", "suite_manifest.sha256", "validate_report.json", "calibration_log.json")
PIP = "lxml httpx pyyaml huggingface_hub playwright"


def client() -> SandboxClient:
    key = read_dotenv().get("BASETEN_TOKEN")
    if not key:
        sys.exit("BASETEN_TOKEN is not in .env.")
    return SandboxClient(api_key=key)


def run(sandbox, command: str, timeout_min: float = 30) -> int:
    started = time.time()
    info = sandbox.process.exec(
        command=command, working_dir=WORKDIR, wait_for_completion=True, timeout=timedelta(minutes=timeout_min)
    )
    print(info.stdout or "", end="")
    if info.stderr:
        print(info.stderr, end="", file=sys.stderr)
    print(f"[exit {info.exit_code} after {time.time() - started:.0f} s]", file=sys.stderr)
    return info.exit_code


def cmd_create(args: argparse.Namespace) -> None:
    envs = {"BASETEN_TOKEN": SandboxEnvValue(value=read_dotenv()["BASETEN_TOKEN"], secret=True)}
    if args.hf_login_token:
        token = get_token()
        if not token:
            sys.exit("No HF login token: run `hf auth login`.")
        # The private Space's proxy needs the owner's token; the sandbox is deleted right after the run.
        envs["HF_TOKEN"] = SandboxEnvValue(value=token, secret=True)
    if args.modal_key:
        config = Path.home() / ".safecua" / "modal.json"
        key = json.loads(config.read_text()).get("api_key") if config.exists() else None
        if not key:
            sys.exit(f"No api_key in {config}: run `serve_modal.py setup` first.")
        envs["SAFECUA_API_KEY"] = SandboxEnvValue(value=key, secret=True)  # the Modal endpoint's X-SafeCUA-Key
    with client() as c:
        started = time.time()
        result = c.create(
            name=args.name,
            image=IMAGE,
            cpu=args.cpu,
            memory=args.memory,
            envs=envs,
            labels={"purpose": "safecua-live-e2e"},
            lifecycle=SandboxLifecycle(
                expiration_policies=[SandboxExpirationPolicyMaxAge(after=timedelta(hours=args.max_age_h))]
            ),
        )
        print(f"created {args.name} ({IMAGE}, {args.cpu} vCPU, {args.memory} MB) in {time.time() - started:.0f} s")
        print(type(result).__name__)


def cmd_push(args: argparse.Namespace) -> None:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name in HARNESS:
            tar.add(REPO_ROOT / "scripts" / "safecua" / name, arcname=f"scripts/safecua/{name}")
        suite = REPO_ROOT / "data" / "live_e2e_suite"
        for name in SUITE_FILES:
            tar.add(suite / name, arcname=f"data/live_e2e_suite/{name}")
        for page in sorted((suite / "pages").glob("*.html")):
            tar.add(page, arcname=f"data/live_e2e_suite/pages/{page.name}")
    with client() as c:
        sandbox = c.get(name=args.name)
        sandbox.process.exec(command=f"mkdir -p {WORKDIR}", wait_for_completion=True)
        sandbox.fs.write_bytes(path="/work/bundle.tar.gz", content=buf.getvalue())
        print(f"pushed {len(buf.getvalue())} bytes")
        run(sandbox, "tar xzf /work/bundle.tar.gz && ls -R data/live_e2e_suite | head -30 && python3 --version")
        if args.space_config:
            sandbox.process.exec(command="mkdir -p /home/playwright/.safecua", wait_for_completion=True)
            config = Path.home() / ".safecua" / "space.json"
            sandbox.fs.write(path="/home/playwright/.safecua/space.json", content=config.read_text())
            print("copied the Space URL and API key")
        if not args.no_install:
            run(
                sandbox,
                "apt-get update -qq >/dev/null 2>&1; DEBIAN_FRONTEND=noninteractive apt-get install -y -qq python3-pip >/dev/null 2>&1; "  # dpkg fails, pip lands
                f"PYTHONPATH=/usr/lib/python3/dist-packages python3 -m pip install -q --target /work/pylib {PIP} 2>&1 | tail -2; "
                "PYTHONPATH=/work/pylib python3 -m playwright install chromium-headless-shell 2>&1 | tail -1",
                15,
            )


def cmd_exec(args: argparse.Namespace) -> None:
    with client() as c:
        sys.exit(run(c.get(name=args.name), " ".join(args.command), args.timeout_min))


def cmd_start(args: argparse.Namespace) -> None:
    """Starts a long command in the background inside the sandbox, its output in /work/<log>."""
    command = " ".join(args.command)
    with client() as c:
        info = c.get(name=args.name).process.exec(
            command=f"sh -c {shlex.quote(command + f' > /work/{args.log} 2>&1')}",
            name=args.log,
            working_dir=WORKDIR,
            keep_alive=True,
            wait_for_completion=False,
            timeout=timedelta(hours=3),  # the sandbox kills a process after 10 min by default
        )
        print(f"started {args.log}: {info.status}")


def cmd_procs(args: argparse.Namespace) -> None:
    with client() as c:
        for info in c.get(name=args.name).process.list():
            print(info.name, info.status, info.exit_code)


def cmd_stop(args: argparse.Namespace) -> None:
    with client() as c:
        sandbox = c.get(name=args.name)
        for name in args.processes:
            sandbox.process.stop(identifier=name)
            print(f"stopped {name}")


def cmd_tail(args: argparse.Namespace) -> None:
    with client() as c:
        run(c.get(name=args.name), f"tail -n {args.lines} /work/{args.log}", 1)


def cmd_pull(args: argparse.Namespace) -> None:
    out = REPO_ROOT / "data" / "live_e2e_suite" / "runs" / args.run
    with client() as c:
        sandbox = c.get(name=args.name)
        run(sandbox, f"tar czf /work/run.tar.gz -C data/live_e2e_suite/runs {args.run}")
        data = sandbox.fs.read_bytes(path="/work/run.tar.gz")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
        tar.extractall(out.parent, filter="data")
    print(f"pulled {len(data)} bytes -> {out}")


def cmd_delete(args: argparse.Namespace) -> None:
    with client() as c:
        info = c.delete(name=args.name)
        print(f"deleted {args.name}: {getattr(info, 'status', info)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", default="safecua-live-e2e")
    sub = parser.add_subparsers(dest="cmd", required=True)
    create = sub.add_parser("create")
    create.add_argument("--cpu", type=int, default=2)
    create.add_argument("--memory", type=int, default=4096)
    create.add_argument("--max-age-h", type=float, default=3.0, help="The sandbox deletes itself after this.")
    create.add_argument("--modal-key", action="store_true", help="Pass ~/.safecua/modal.json's API key (secret env).")
    create.add_argument("--hf-login-token", action="store_true", help="Pass the HF login's token (secret env).")
    push = sub.add_parser("push")
    push.add_argument("--no-install", action="store_true")
    push.add_argument("--space-config", action="store_true", help="Copy ~/.safecua/space.json into the sandbox.")
    start = sub.add_parser("start")
    start.add_argument("--log", default="run.log")
    start.add_argument("command", nargs=argparse.REMAINDER)
    sub.add_parser("procs")
    stop = sub.add_parser("stop")
    stop.add_argument("processes", nargs="+")
    tail = sub.add_parser("tail")
    tail.add_argument("--log", default="run.log")
    tail.add_argument("--lines", type=int, default=20)
    ex = sub.add_parser("exec")
    ex.add_argument("--timeout-min", type=float, default=30)
    ex.add_argument("command", nargs=argparse.REMAINDER)
    pull = sub.add_parser("pull")
    pull.add_argument("--run", required=True)
    sub.add_parser("delete")
    args = parser.parse_args()
    if args.cmd in ("exec", "start") and args.command[:1] == ["--"]:
        args.command = args.command[1:]
    commands = {"create": cmd_create, "push": cmd_push, "exec": cmd_exec, "start": cmd_start, "tail": cmd_tail}
    commands.update(procs=cmd_procs, stop=cmd_stop)
    commands.update(pull=cmd_pull, delete=cmd_delete)
    commands[args.cmd](args)


if __name__ == "__main__":
    main()
