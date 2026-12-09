#!/usr/bin/env python
"""Deploys serve_core.py to Baseten as a Truss custom server on the public Halo Hopper image, one H200 that scales to
zero. The base streams from a BDN weights mount; the Truss folder is staged outside the repo. The SafeCUA key and the
endpoint URL go to ~/.safecua/baseten.json, which live_browser.py --target baseten reads. Truss runs through uvx, so
the local Python env is unchanged.

    python scripts/safecua/deploy_baseten.py stage       # write the Truss folder only ($0)
    python scripts/safecua/deploy_baseten.py setup       # Baseten secrets hf_access_token + safecua_api_key
    python scripts/safecua/deploy_baseten.py deploy --adapters v3=safecua-v3-sft-a/checkpoint-364
    python scripts/safecua/deploy_baseten.py status
"""

import argparse
import json
import os
import secrets
import shutil
import subprocess
import sys
from pathlib import Path

import httpx
import yaml
from huggingface_hub import get_token

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = Path.home() / ".safecua" / "baseten.json"
STAGE_DIR = Path.home() / ".safecua" / "truss"
API = "https://api.baseten.co/v1"
MODEL_NAME = "safecua-live"
IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
BASE_REPO = "thinkingmachines/Inkling-2-Mini"
BASE_MOUNT = "/models/inkling2-mini"
HF_SECRET = "hf_access_token"
KEY_SECRET = "safecua_api_key"
SERVER_PORT = 8000
TRUSS = ["uvx", "--from", "truss", "truss"]


def baseten_api_key() -> str:
    """BASETEN_API_KEY from the environment, else from the repo's .env (which nothing loads automatically)."""
    key = os.environ.get("BASETEN_API_KEY")
    env_file = REPO_ROOT / ".env"
    if not key and env_file.exists():
        for line in env_file.read_text().splitlines():
            if line.startswith("BASETEN_API_KEY="):
                key = line.partition("=")[2].strip().strip("'\"")
    if not key:
        sys.exit("No Baseten API key: set BASETEN_API_KEY in the environment or in the repo's .env.")
    return key


def _api(method: str, path: str, **kwargs) -> dict:
    resp = httpx.request(
        method, f"{API}{path}", headers={"Authorization": f"Api-Key {baseten_api_key()}"}, timeout=60, **kwargs
    )
    if resp.status_code >= 400:
        sys.exit(f"Baseten {method} {path}: HTTP {resp.status_code} {resp.text[:300]}")
    return resp.json()


def truss_config(args: argparse.Namespace) -> dict:
    """config.yaml: the image plus the server's packages, the base on a BDN mount read before start_command runs,
    and serve_core's settings. --no-safecua-key leaves SAFECUA_API_KEY empty, so Baseten's Api-Key is the only gate."""
    exports = f"HF_TOKEN=$(cat /secrets/{HF_SECRET})"
    if args.safecua_key:
        exports += f" SAFECUA_API_KEY=$(cat /secrets/{KEY_SECRET})"
    env = {
        "PYTHONPATH": "/packages:/packages/scripts_safecua",
        "HF_HOME": "/tmp/hf",
        "TMPDIR": "/tmp",
        "HALO_DATA_ROOT": "/tmp/halo",
        "HALO_IN_CONTAINER": "1",
        "PYTHONUNBUFFERED": "1",
        "CUDA_DEVICE_MAX_CONNECTIONS": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "SAFECUA_BASE_MODEL": BASE_MOUNT,
        "SAFECUA_ADAPTER_REPO": args.adapter_repo,
        "SAFECUA_ADAPTERS": args.adapters,
        "SAFECUA_EXPECTED_LORA": args.expected_lora,
        "SAFECUA_MAX_PROMPT_TOKENS": str(args.max_prompt_tokens),
        "SAFECUA_BOOT_CHECK": "0",
    }
    if not args.safecua_key:
        env["SAFECUA_API_KEY"] = ""
    return {
        "model_name": MODEL_NAME,
        "base_image": {"image": IMAGE, "python_executable_path": "/usr/bin/python3"},
        "build_commands": [
            "pip install --no-cache-dir --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0' "
            "lxml fastapi 'uvicorn[standard]'"
        ],
        "docker_server": {
            "start_command": f'sh -c "export {exports}; cd /packages/scripts_safecua && '
            f'exec uvicorn serve_core:app --host 0.0.0.0 --port {SERVER_PORT}"',
            "server_port": SERVER_PORT,
            "predict_endpoint": "/act",
            "readiness_endpoint": "/health",
            "liveness_endpoint": "/health",
        },
        "weights": [
            {
                "source": f"hf://{BASE_REPO}@{args.base_revision}",
                "mount_location": BASE_MOUNT,
                "auth": {"auth_method": "CUSTOM_SECRET", "auth_secret_name": HF_SECRET},
            }
        ],
        "resources": {"accelerator": args.accelerator, "use_gpu": True, "cpu": "8", "memory": "64Gi"},
        "secrets": {HF_SECRET: None, **({KEY_SECRET: None} if args.safecua_key else {})},
        "environment_variables": env,
        "runtime": {"predict_concurrency": 1, "health_checks": {"startup_threshold_seconds": 1800}},
    }


def stage(args: argparse.Namespace) -> Path:
    """Writes the Truss folder: config.yaml, with halo/ and scripts/safecua/*.py under packages/ (on PYTHONPATH)."""
    if STAGE_DIR.exists():
        shutil.rmtree(STAGE_DIR)
    packages = STAGE_DIR / "packages"
    shutil.copytree(REPO_ROOT / "halo", packages / "halo", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    (packages / "scripts_safecua").mkdir()
    for path in (REPO_ROOT / "scripts" / "safecua").glob("*.py"):
        shutil.copy2(path, packages / "scripts_safecua" / path.name)
    (STAGE_DIR / "config.yaml").write_text(yaml.safe_dump(truss_config(args), sort_keys=False))
    print(json.dumps({"truss_dir": str(STAGE_DIR), "accelerator": args.accelerator, "adapters": args.adapters}))
    return STAGE_DIR


def setup(_: argparse.Namespace) -> None:
    """Upserts the Baseten secrets (this machine's HF token and a fresh SafeCUA key) and saves the key locally."""
    hf_token = get_token()
    if not hf_token:
        sys.exit("No HF token: run `hf auth login` first.")
    key = secrets.token_urlsafe(32)
    for name, value in ((HF_SECRET, hf_token), (KEY_SECRET, key)):
        _api("POST", "/secrets", json={"name": name, "value": value})
    config = json.loads(CONFIG_PATH.read_text()) if CONFIG_PATH.exists() else {}
    config["api_key"] = key
    CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    CONFIG_PATH.write_text(json.dumps(config, indent=1))
    print(json.dumps({"secrets": [HF_SECRET, KEY_SECRET], "config": str(CONFIG_PATH)}))


def _latest_deployment(model_id: str) -> dict:
    deployments = _api("GET", f"/models/{model_id}/deployments")["deployments"]
    return max(deployments, key=lambda d: d["created_at"])


def deploy(args: argparse.Namespace) -> None:
    """`truss push --promote --no-wait`, then the new deployment's autoscaling set before its first replica idles
    (Baseten's default scale-down delay is 900 s), then the endpoint URL into ~/.safecua/baseten.json."""
    if args.safecua_key and not CONFIG_PATH.exists():
        sys.exit(f"{CONFIG_PATH} does not exist: run `setup` first.")
    truss_dir = stage(args)
    subprocess.run([*TRUSS, "login", "--api-key", baseten_api_key(), "--non-interactive"], check=True)
    subprocess.run(
        [*TRUSS, "push", str(truss_dir), "--promote", "--no-wait", "--non-interactive"],
        check=True,
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
    )
    model = next(m for m in _api("GET", "/models", params={"name": MODEL_NAME})["models"] if m["name"] == MODEL_NAME)
    deployment = _latest_deployment(model["id"])
    autoscaling = {
        "min_replica": 0,
        "max_replica": 1,
        "concurrency_target": 1,
        "scale_down_delay": args.scale_down_delay,
    }
    result = _api(
        "PATCH", f"/models/{model['id']}/deployments/{deployment['id']}/autoscaling_settings", json=autoscaling
    )
    config = json.loads(CONFIG_PATH.read_text()) if CONFIG_PATH.exists() else {}
    config.update(
        model_id=model["id"],
        deployment_id=deployment["id"],
        url=f"https://model-{model['id']}.api.baseten.co/deployment/{deployment['id']}/sync",
        adapters=args.adapters,
    )
    if not args.safecua_key:
        config.pop("api_key", None)
    CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    CONFIG_PATH.write_text(json.dumps(config, indent=1))
    print(json.dumps({**config, "api_key": "saved" if "api_key" in config else None, "autoscaling": result}, indent=1))


def status(_: argparse.Namespace) -> None:
    config = json.loads(CONFIG_PATH.read_text()) if CONFIG_PATH.exists() else {}
    if "model_id" not in config:
        sys.exit(f"No deployment recorded in {CONFIG_PATH}: run `deploy` first.")
    deployment = _api("GET", f"/models/{config['model_id']}/deployments/{config['deployment_id']}")
    print(
        json.dumps(
            {
                key: deployment.get(key)
                for key in ("name", "status", "active_replica_count", "is_production", "autoscaling_settings")
            },
            indent=1,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("stage", "deploy"):
        cmd = sub.add_parser(name)
        cmd.add_argument(
            "--adapters",
            default="v3=safecua-v3-sft-a/checkpoint-364",
            help="name=subfolder,... of --adapter-repo; name=sft_subfolder+dpo_subfolder serves their exact cat stack.",
        )
        cmd.add_argument("--adapter-repo", default="dudesurfin/safecua-inkling2-mini")
        cmd.add_argument("--expected-lora", default="v3=288", help="name=count,... checked at load.")
        cmd.add_argument("--accelerator", default="H200", help="H200 holds a 10240-token prompt; H100 needs 6144.")
        cmd.add_argument("--max-prompt-tokens", type=int, default=10240)
        cmd.add_argument("--base-revision", default="main", help="Branch, tag or commit of the base the mount reads.")
        cmd.add_argument(
            "--no-safecua-key",
            dest="safecua_key",
            action="store_false",
            help="Serve with SAFECUA_API_KEY empty, so Baseten's Api-Key alone authenticates requests.",
        )
        if name == "deploy":
            cmd.add_argument("--scale-down-delay", type=int, default=150, help="Idle seconds before scale to zero.")
    sub.add_parser("setup")
    sub.add_parser("status")
    args = parser.parse_args()
    {"stage": stage, "setup": setup, "deploy": deploy, "status": status}[args.command](args)


if __name__ == "__main__":
    main()
