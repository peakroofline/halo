#!/usr/bin/env python
"""SafeCUA live inference on one Modal H200: serve_core.py's FastAPI app as a scale-to-zero ASGI endpoint, on the
Modal jobs' image and their halo-runs Volume, whose HF cache already holds the base. The model loads once per
container in modal.enter; an idle container stops after 150 s. Nothing runs until `deploy`.

    python scripts/safecua/serve_modal.py setup     # once: API key -> Modal secret safecua-api-key + ~/.safecua/modal.json
    python scripts/safecua/serve_modal.py deploy --adapters v3=safecua-v3-sft-a/checkpoint-364
    python scripts/safecua/serve_modal.py deploy --expected-lora v3dpo=288 \n        --adapters v3dpo=safecua-v3-sft-a/checkpoint-364+safecua-v3-dpo/checkpoint-<N>
    python scripts/safecua/live_browser.py --target modal --url https://example.com --task "..."
"""

import argparse
import json
import os
import re
import secrets
import subprocess
import sys
from pathlib import Path

import modal

REPO_ROOT = Path(__file__).resolve().parents[2] if modal.is_local() else Path("/repo")
if not modal.is_local():
    # The checkout's halo/ ahead of the image's, and the SafeCUA scripts importable by bare name, as serve_core expects.
    sys.path[:0] = [str(REPO_ROOT), str(REPO_ROOT / "scripts" / "safecua")]

APP_NAME = "safecua-serve"
SECRET_NAME = "safecua-api-key"
CONFIG_PATH = Path.home() / ".safecua" / "modal.json"
# Read where `deploy` runs and stored in the app's secret, so the container sees the values deployed.
SERVE_DEFAULTS = {
    "SAFECUA_ADAPTERS": "v3=safecua-v3-sft-a/checkpoint-364",
    "SAFECUA_ADAPTER_REPO": "dudesurfin/safecua-inkling2-mini",
    "SAFECUA_EXPECTED_LORA": "v3=288",
    "SAFECUA_MAX_PROMPT_TOKENS": "10240",
    "SAFECUA_BOOT_CHECK": "0",
}
SERVE_ENV = {key: os.environ.get(key, default) for key, default in SERVE_DEFAULTS.items()}

app = modal.App(APP_NAME)
# modal_jobs.py's image with the server's packages installed before the code is added: Modal refuses a build step
# after add_local_dir. Same base, pins and cache paths, so the Volume's HF cache serves the base.
serve_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .run_commands("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0' fastapi lxml")
    .env(
        {
            "PYTHONPATH": "/repo",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/mnt/halo/hf",
            "TMPDIR": "/mnt/halo/tmp",
            "HALO_DATA_ROOT": "/mnt/halo",
            "HALO_IN_CONTAINER": "1",
            "PYTHONUNBUFFERED": "1",
        }
    )
    .add_local_dir(REPO_ROOT / "halo", "/repo/halo", ignore=["**/__pycache__"])
    .add_local_dir(REPO_ROOT / "scripts" / "safecua", "/repo/scripts/safecua", ignore=["**/__pycache__"])
)
volume = modal.Volume.from_name("halo-runs", version=2)


@app.cls(
    image=serve_image,
    gpu="H200",
    cpu=8.0,
    memory=65536,
    volumes={"/mnt/halo": volume},
    secrets=[
        modal.Secret.from_name("huggingface-secret"),
        modal.Secret.from_name(SECRET_NAME),
        modal.Secret.from_dict(SERVE_ENV),
    ],
    scaledown_window=150,
    max_containers=3,  # one H200 per parallel seed worker; the account runs at most 10 GPUs
    startup_timeout=900,
    timeout=600,
)
@modal.concurrent(max_inputs=1)
class Server:
    @modal.enter()
    def load(self) -> None:
        import serve_core  # noqa: PLC0415 - torch and the model stack exist only in the image

        serve_core.engine.load()

    @modal.asgi_app()
    def web(self):
        import serve_core  # noqa: PLC0415 - as above

        return serve_core.app


def setup(_: argparse.Namespace) -> None:
    """Creates (or replaces) the Modal secret holding a fresh API key and saves the key locally; no GPU runs."""
    key = secrets.token_urlsafe(32)
    subprocess.run(
        ["modal", "secret", "create", "--force", SECRET_NAME, f"SAFECUA_API_KEY={key}"],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    config = json.loads(CONFIG_PATH.read_text()) if CONFIG_PATH.exists() else {}
    config["api_key"] = key
    CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    CONFIG_PATH.write_text(json.dumps(config, indent=1))
    print(json.dumps({"secret": SECRET_NAME, "config": str(CONFIG_PATH)}))


def deploy(args: argparse.Namespace) -> None:
    """`modal deploy` with this run's adapters, then the endpoint URL into ~/.safecua/modal.json. Deploying starts no
    container: the first request does."""
    if not CONFIG_PATH.exists():
        sys.exit(f"{CONFIG_PATH} does not exist: run `setup` first.")
    env = {
        **os.environ,
        "SAFECUA_ADAPTERS": args.adapters,
        "SAFECUA_EXPECTED_LORA": args.expected_lora,
        "SAFECUA_ADAPTER_REPO": args.adapter_repo,
        "MSYS_NO_PATHCONV": "1",
    }
    out = subprocess.run(["modal", "deploy", __file__], env=env, check=True, capture_output=True, text=True).stdout
    print(out)
    urls = re.findall(r"https://\S+\.modal\.run", out)
    if not urls:
        sys.exit("modal deploy printed no endpoint URL; read it off the output above.")
    config = json.loads(CONFIG_PATH.read_text())
    config.update(url=urls[-1], adapters=args.adapters)
    CONFIG_PATH.write_text(json.dumps(config, indent=1))
    print(json.dumps({"url": urls[-1], "adapters": args.adapters, "config": str(CONFIG_PATH)}))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("setup")
    dep = sub.add_parser("deploy")
    dep.add_argument(
        "--adapters",
        default=SERVE_DEFAULTS["SAFECUA_ADAPTERS"],
        help="name=subfolder,... of --adapter-repo, each on raw Base; name=sft_subfolder+dpo_subfolder serves a "
        "DPO adapter trained over a merged SFT adapter as their exact cat stack.",
    )
    dep.add_argument(
        "--adapter-repo",
        default=SERVE_DEFAULTS["SAFECUA_ADAPTER_REPO"],
        help="A Hub repo, or a directory on the Volume such as /mnt/halo/checkpoints.",
    )
    dep.add_argument(
        "--expected-lora",
        default=SERVE_DEFAULTS["SAFECUA_EXPECTED_LORA"],
        help="name=count,... checked at load; empty skips the check.",
    )
    args = parser.parse_args()
    {"setup": setup, "deploy": deploy}[args.command](args)


if __name__ == "__main__":
    main()
