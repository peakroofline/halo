"""SafeCUA jobs on Hugging Face Jobs: modal_jobs.py's job bodies on one HF ``h200`` inside the public Halo image. This
checkout's halo/, scripts/, examples/ and local benchmark/harvest files are uploaded to the private bucket under
code/<content-hash>/ and copied to /repo in the job, so the job runs our Halo, not the image's. The bucket is mounted at
/mnt/halo, where modal_jobs.py already keeps checkpoints, evals, logs and harvests; telemetry goes to
/mnt/halo/logs/telemetry/ instead of the Modal Dict.

Launch with the `hf` CLI login (it owns the bucket and pays for the job); do not export .env first. The repo token is
read from .env and passed to the job as its HF_TOKEN secret.

    python scripts/safecua/hf_jobs.py launch preflight --timeout 1.5h \
        --args '{"recipe": "examples/sft/inkling2/inkling2-mini-safecua-v3-lora.yaml", "probe_rows": 16}'
    python scripts/safecua/hf_jobs.py launch train --timeout 7h --args '{"run_name": "safecua-sft-v3.1-r32-e2", ...}'
    hf jobs logs <job_id>
    hf buckets cp hf://buckets/<owner>/halo-runs/logs/telemetry/<key>.json -
"""

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
import threading
import time
from pathlib import Path

HALO_VERSION = "1.3.0"
IMAGE = f"public.ecr.aws/whitecircle/halo:hopper-{HALO_VERSION}"
# modal_jobs.py imports modal at module level; the job bodies reach it only through the names patched in run_job().
MODAL_VERSION = "1.7.0"
FLAVOR = "h200"
BUCKET_NAME = "halo-runs"
JOBS = ("preflight", "train", "evaluate", "harvest", "merge", "dpo_preflight", "logits_check")
CODE_DIRS = ("halo", "scripts", "examples", "data/safecua_bench")
CODE_FILES = ("data/safecua_dpo/harvest_prompts.jsonl", "data/safecua_v3/harvest_prompts.jsonl")
REPO_ROOT = Path(__file__).resolve().parents[2]
# Model weights and temp files stay on the job's local disk (3 TB on h200); only outputs go to the bucket.
JOB_ENV = {
    "PYTHONPATH": "/repo",
    "CUDA_DEVICE_MAX_CONNECTIONS": "1",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    "HF_HOME": "/tmp/hf",
    "HF_DATASETS_CACHE": "/tmp/hf/datasets",
    "TMPDIR": "/tmp/halo-tmp",
    "HALO_DATA_ROOT": "/mnt/halo",
    "HALO_IN_CONTAINER": "1",
    "PYTHONUNBUFFERED": "1",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    launch = sub.add_parser("launch", help="Upload the code and start one job (local).")
    launch.add_argument("job", choices=JOBS)
    launch.add_argument("--timeout", required=True, help="Hard limit, e.g. 1.5h. Set it to about 1.5x the expected time.")
    launch.add_argument("--args", default="{}", help="JSON keyword arguments for the modal_jobs.py job body.")
    launch.add_argument("--flavor", default=FLAVOR)
    launch.add_argument("--dry-run", action="store_true", help="Upload the code and print the job; start nothing.")
    run = sub.add_parser("run", help="Run one job body (inside the HF job).")
    run.add_argument("job", choices=JOBS)
    run.add_argument("--args", default="{}")
    return parser.parse_args()


def read_env_token(name: str) -> str:
    for line in (REPO_ROOT / ".env").read_text(encoding="utf-8").splitlines():
        key, sep, value = line.partition("=")
        if sep and key.strip() == name:
            return value.strip().strip("'\"")
    raise SystemExit(f"{name} is not set in .env: the job needs it to read the private dataset and model repos")


def code_files() -> list[Path]:
    files = [p for d in CODE_DIRS if (REPO_ROOT / d).is_dir() for p in (REPO_ROOT / d).rglob("*")
             if p.is_file() and "__pycache__" not in p.parts]
    files += [REPO_ROOT / f for f in CODE_FILES if (REPO_ROOT / f).is_file()]
    return sorted(files)


def upload_code(api, bucket: str) -> str:
    """Stages the code files, uploads them to code/<hash>/ in the bucket and returns that prefix. The hash covers
    every path and byte, so a prefix that exists already holds exactly this code."""
    files = code_files()
    digest = hashlib.sha256()
    for path in files:
        digest.update(path.relative_to(REPO_ROOT).as_posix().encode() + b"\0" + path.read_bytes())
    prefix = f"code/{digest.hexdigest()[:16]}"
    with tempfile.TemporaryDirectory() as stage:
        for path in files:
            target = Path(stage, path.relative_to(REPO_ROOT))
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
        api.sync_bucket(stage, f"hf://buckets/{bucket}/{prefix}", quiet=True)
    print(f"code: {len(files)} files -> hf://buckets/{bucket}/{prefix}")
    return prefix


def launch(args: argparse.Namespace) -> None:
    from huggingface_hub import HfApi, Volume  # noqa: PLC0415 - local side only

    if os.environ.get("HF_TOKEN"):
        raise SystemExit("HF_TOKEN is exported: unset it so the job launches with the `hf` CLI login, not the repo token")
    kwargs = json.loads(args.args)
    api = HfApi()
    owner = api.whoami()["name"]
    bucket = f"{owner}/{BUCKET_NAME}"
    api.create_bucket(bucket, private=True, exist_ok=True)
    if api.bucket_info(bucket).private is False:
        raise SystemExit(f"bucket {bucket} is public: make it private first")
    prefix = upload_code(api, bucket)
    tag = f"{args.job}-{time.strftime('%Y%m%d-%H%M%S')}"
    install = (f"pip install -q --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo=={HALO_VERSION}' "
               f"'modal=={MODAL_VERSION}'")
    script = (f"set -euo pipefail; {install}; mkdir -p /repo /tmp/hf /tmp/halo-tmp; cp -r /mnt/halo/{prefix}/. /repo/; "
              f"cd /repo; python scripts/safecua/hf_jobs.py run {args.job} --args {json.dumps(json.dumps(kwargs))}")
    spec = dict(image=IMAGE, command=["bash", "-lc", script], env={**JOB_ENV, "SAFECUA_JOB_TAG": tag},
                secrets={"HF_TOKEN": read_env_token("HF_TOKEN")}, flavor=args.flavor, timeout=args.timeout,
                volumes=[Volume(type="bucket", source=bucket, mount_path="/mnt/halo")], labels={"safecua": args.job})
    shown = {k: v for k, v in spec.items() if k not in ("secrets", "volumes")}
    print(json.dumps({**shown, "volume": f"{bucket} -> /mnt/halo", "secrets": ["HF_TOKEN"]}, indent=1))
    if args.dry_run:
        return
    job = api.run_job(**spec)
    print(f"job {job.id} started: {job.url}\n  hf jobs logs {job.id}")


class FileTelemetry(dict):
    """The Modal telemetry Dict's write side as JSON files under /mnt/halo/logs/telemetry/."""

    root = Path("/mnt/halo/logs/telemetry")
    # Job's heartbeat thread and its main thread both write; one temp name shared by both lost a rename.
    lock = threading.Lock()

    def __setitem__(self, key: str, value: dict) -> None:
        text = json.dumps(value, default=str)
        path = self.root / f"{key.replace(':', '_')}.json"
        with self.lock:
            self.root.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(f".{threading.get_ident()}.tmp")
            tmp.write_text(text, encoding="utf-8")
            try:
                tmp.replace(path)
            except OSError as exc:  # a telemetry write must never take the job down
                print(f"telemetry write skipped: {exc!r}", file=sys.stderr)
            super().__setitem__(key, value)


class BucketVolume:
    """Stands in for the Modal Volume: writes to the mounted bucket land without a commit."""

    def commit(self) -> None:
        pass

    def reload(self) -> None:
        pass


def run_job(args: argparse.Namespace) -> None:
    sys.path.insert(0, "/repo")
    import halo  # noqa: PLC0415 - must resolve after /repo is first on sys.path

    if not halo.__file__.startswith("/repo/halo"):
        raise SystemExit(f"halo resolves to {halo.__file__}, not /repo/halo: the job would run the image's Halo")
    sys.path.insert(0, "/repo/scripts/safecua")
    import modal  # noqa: PLC0415
    import modal_jobs  # noqa: PLC0415

    modal_jobs.volume = BucketVolume()
    modal_jobs.telemetry = FileTelemetry()
    modal.current_function_call_id = lambda: os.environ["SAFECUA_JOB_TAG"]
    print(f"halo {halo.__file__} | image {IMAGE} | job {args.job} {args.args}", flush=True)
    result = getattr(modal_jobs, args.job)._raw_f_(**json.loads(args.args))
    print("RESULT " + json.dumps(result, default=str), flush=True)


def main() -> None:
    args = parse_args()
    launch(args) if args.command == "launch" else run_job(args)


if __name__ == "__main__":
    main()
