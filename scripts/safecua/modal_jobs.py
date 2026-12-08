"""SafeCUA jobs on one Modal H200: a preflight, the Halo LoRA SFT run and the eval. Each job runs this checkout's
halo/, scripts/ and examples/ inside the public Halo image and reports progress to the Modal Dict "safecua-telemetry".

    modal run scripts/safecua/modal_jobs.py::preflight
    modal run --detach scripts/safecua/modal_jobs.py::train
    modal run --detach scripts/safecua/modal_jobs.py::evaluate --tag base --seeds 42,43,44
    modal run --detach scripts/safecua/modal_jobs.py::evaluate --tag sft --adapter dudesurfin/safecua-inkling2-mini
    modal run --detach scripts/safecua/modal_jobs.py::anchors --run-name anchors-v2 --max-minutes 45
    modal volume get halo-runs anchors/anchors-v2.jsonl data/safecua_v2/anchors.jsonl
    modal run --detach scripts/safecua/modal_jobs.py::evaluate --tag base-waab --seeds 42 --general-n 0         --general-default-effort-n 0 --eval-file data/safecua_bench/waab_2026.jsonl
"""

import ast
import json
import re
import subprocess
import threading
import time
from collections import deque
from pathlib import Path

import modal

# The container imports this file from /root, where the checkout is mounted at /repo instead.
REPO_ROOT = Path(__file__).resolve().parents[2] if modal.is_local() else Path("/repo")
RECIPE = "examples/sft/inkling2/inkling2-mini-safecua-lora.yaml"
DATASET_REPO = "dudesurfin/safecua-dataset"
MODEL_REPO = "dudesurfin/safecua-inkling2-mini"
BASE_MODEL = "thinkingmachines/Inkling-2-Mini"
GPU = "H200"
CPU_CORES = 8.0
MEMORY_MIB = 65536
# Modal list prices (modal.com/pricing): H200 $0.001386/s, CPU $0.0000131/core/s, memory $0.00000222/GiB/s.
USD_PER_HOUR = round(3600 * (0.001386 + CPU_CORES * 0.0000131 + MEMORY_MIB / 1024 * 0.00000222), 3)
SEED = 42

app = modal.App("safecua-halo")
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .run_commands("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0'")
    .env(
        {
            "PYTHONPATH": "/repo",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/mnt/halo/tmp",
            "HALO_DATA_ROOT": "/mnt/halo",
            "HALO_IN_CONTAINER": "1",
            "PYTHONUNBUFFERED": "1",
        }
    )
    .add_local_dir(REPO_ROOT / "halo", "/repo/halo", ignore=["**/__pycache__"])
    .add_local_dir(REPO_ROOT / "scripts", "/repo/scripts", ignore=["**/__pycache__"])
    .add_local_dir(REPO_ROOT / "examples", "/repo/examples")
)
# Public benchmark rows from build_benchmarks.py, local and git-ignored; they reach the container only through here.
BENCH_DIR = REPO_ROOT / "data" / "safecua_bench"
if BENCH_DIR.is_dir():
    image = image.add_local_dir(BENCH_DIR, "/repo/data/safecua_bench")
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
telemetry = modal.Dict.from_name("safecua-telemetry", create_if_missing=True)
job_options = dict(
    image=image,
    gpu=GPU,
    cpu=CPU_CORES,
    memory=MEMORY_MIB,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
)

# An unlabelled tqdm bar (the Trainer's training and eval bars); labelled ones such as "Map (num_proc=8):" are skipped.
_BAR_RE = re.compile(r"^\s*\d{1,3}%\|.*?(\d+)/(\d+) \[")
_LOG_PAIR_RE = re.compile(r"'([\w./-]+)':\s*(?:[\w.]+\()?(-?[\d.]+(?:e[-+]?\d+)?|nan|inf)")


class Job:
    """One job's record in the telemetry Dict, key "job:<kind>:<tag>:<start>": status, timings, cost rate, GPU
    samples, trainer log points, an event list, a feed of scored eval rows and a log tail."""

    def __init__(self, kind: str, tag: str, **fields):
        self.key = f"job:{kind}:{tag}:{int(time.time())}"
        self.state = {"kind": kind, "tag": tag, "status": "running", "started_at": time.time(), "ended_at": None,
                      "usd_per_hour": USD_PER_HOUR, "gpu": GPU, "stage": "starting", "losses": [],
                      "eval_losses": [], "gpu_samples": [], "peak_mem_mib": 0, "log_tail": [], "events": [],
                      "feed": [], "done": None, "total": None, **fields}
        self.tail: deque[str] = deque(maxlen=60)
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.flushed_at = 0.0
        self.event(f"{kind} {tag} started on {fields.get('gpu_name') or GPU}")
        threading.Thread(target=self._heartbeat, daemon=True).start()

    def flush(self, force: bool = True) -> None:
        """Writes the record; an unforced write is skipped within 3 s of the last one."""
        with self.lock:
            now = time.time()
            if not force and now - self.flushed_at < 3:
                return
            self.flushed_at = now
            self.state["heartbeat"] = now
            self.state["log_tail"] = list(self.tail)
            snapshot = dict(self.state)
        telemetry[self.key] = snapshot

    def update(self, force: bool = False, **fields) -> None:
        stage = fields.get("stage")
        if stage and stage != self.state.get("stage"):
            self.event(stage, flush=False)
            force = True
        with self.lock:
            self.state.update(fields)
        self.flush(force)

    def event(self, text: str, flush: bool = True) -> None:
        with self.lock:
            self.state["events"] = (self.state["events"] + [{"t": time.time(), "text": text}])[-200:]
        if flush:
            self.flush()

    def add_feed(self, row: dict) -> None:
        with self.lock:
            self.state["feed"] = (self.state["feed"] + [{"t": time.time(), **row}])[-300:]
            self.state["done"], self.state["total"] = row.get("done"), row.get("total")
        self.flush(force=False)

    def log(self, line: str) -> None:
        with self.lock:
            self.tail.append(line[-400:])

    def _heartbeat(self) -> None:
        while not self.stop.wait(15):
            sample = gpu_sample()
            with self.lock:
                if sample:
                    self.state["gpu_samples"] = (self.state["gpu_samples"] + [sample])[-240:]
                    self.state["peak_mem_mib"] = max(self.state["peak_mem_mib"], sample["mem_mib"])
            self.flush()

    def finish(self, status: str, **fields) -> None:
        self.stop.set()
        self.update(force=True, status=status, ended_at=time.time(), **fields)


def gpu_sample() -> dict | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,power.draw", "--format=csv,noheader,nounits"],
            text=True, timeout=10,
        )
    except (subprocess.SubprocessError, OSError):
        return None
    util, mem, power = (float(x) for x in out.strip().split(","))
    return {"t": time.time(), "util": util, "mem_mib": mem, "power_w": power}


def gpu_identity() -> str:
    return subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,power.limit,memory.total,driver_version", "--format=csv,noheader"], text=True
    ).strip()


def parse_trainer_line(job: Job, line: str) -> None:
    """Track the training bar (step/total_steps), the eval bar (eval_step/eval_total), checkpoint saves and the
    Trainer's logged dicts (loss, eval_loss). The training bar's total is the one live at the first training loss;
    a bar with any other total after that is an eval pass and leaves the training step alone."""
    bar = _BAR_RE.match(line)
    if bar:
        step, total = int(bar.group(1)), int(bar.group(2))
        train_total = job.state.get("train_total")
        if train_total is None or total == train_total:
            job.update(step=step, total_steps=total)
        else:
            job.update(eval_step=step, eval_total=total)
    if "Saving model checkpoint to" in line:
        job.event("checkpoint saved: " + line.rsplit("/", 1)[-1])
    start, end = line.find("{"), line.rfind("}")
    if start < 0 or end <= start or "loss" not in line:
        return
    try:
        logged = ast.literal_eval(line[start : end + 1])
    except (ValueError, SyntaxError):
        # A value printed as np.float64(...) or tensor(...) breaks literal_eval; keep every plain number instead.
        logged = dict(_LOG_PAIR_RE.findall(line[start : end + 1]))
    if not isinstance(logged, dict):
        return
    values = {k: float(v) for k, v in logged.items() if isinstance(v, (int, float, str)) and _is_number(v)}
    point = {"t": time.time(), "step": job.state.get("step"), **values}
    if "eval_loss" in values:
        job.event(f"eval loss {values['eval_loss']:.4f} at epoch {values.get('epoch', 0):.2f}", flush=False)
        job.update(force=True, eval_losses=job.state["eval_losses"] + [point], stage="training (evaluated)")
    elif "loss" in values:
        if job.state.get("train_total") is None:
            job.update(train_total=job.state.get("total_steps"))
        job.update(losses=job.state["losses"] + [point], epoch=values.get("epoch"), stage="training")


def parse_eval_line(job: Job, line: str) -> None:
    """eval_safecua.py's per-row events feed the live feed; its per-seed summary lines become events."""
    if not line.startswith("{"):
        return
    try:
        record = json.loads(line)
    except json.JSONDecodeError:
        return
    if record.get("event") == "row":
        job.add_feed(record)
    elif "seed" in record and "headline_accuracy" in record:
        job.update(force=True, seed_results=job.state.get("seed_results", []) + [record])
        job.event(f"seed {record['seed']}: headline accuracy {record['headline_accuracy']}%"
                  + (" (resumed from a saved partial)" if record.get("resumed") else ""))


def _is_number(value) -> bool:
    try:
        float(value)
    except (TypeError, ValueError):
        return False
    return True


def run_logged(job: Job, cmd: list[str], log_path: Path, on_line=None, max_minutes: float = 0) -> int:
    """The command's exit code; ``max_minutes`` > 0 kills it at that limit, a cost cap tighter than the Function's."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    job.log("$ " + " ".join(cmd))
    with log_path.open("w", encoding="utf-8") as log_file:
        proc = subprocess.Popen(cmd, cwd="/repo", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                bufsize=1, errors="replace")
        if max_minutes > 0:
            killer = threading.Timer(max_minutes * 60, proc.kill)
            killer.daemon = True
            killer.start()
        assert proc.stdout is not None
        for raw in proc.stdout:
            for line in raw.replace("\r", "\n").splitlines():
                if not line.strip():
                    continue
                log_file.write(line + "\n")
                job.log(line)
                if on_line:
                    on_line(job, line)
        return proc.wait()


def prepare_dirs() -> None:
    for subdir in ("hf", "hf/datasets", "tmp", "checkpoints", "logs", "eval"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)


def sft_command(output_dir: str, *extra: str, recipe: str = RECIPE) -> list[str]:
    return ["python", "scripts/training/sft.py", recipe, f"--output_dir={output_dir}", "--report_to=none",
            f"--seed={SEED}", *extra]


def check_data_and_masking(recipe_path: str = RECIPE) -> dict:
    """The recipe's SFT splits load as Halo reads them, every row fits max_length under the release template at effort
    none, and Halo's completion-only collator trains exactly the assistant turn (its thinking block included) of a
    SafeCUA row and an UltraChat row."""
    import yaml
    from datasets import load_dataset
    from transformers import AutoTokenizer

    from halo.data.collators.packing import DataCollatorForCompletionOnlyLMWithPacking

    recipe = yaml.safe_load(Path("/repo", recipe_path).read_text())
    max_length = recipe["max_length"]
    dataset_repo, dataset_config = recipe["dataset"][0].split(":")
    splits = load_dataset(dataset_repo, dataset_config)
    report = {"rows": {name: len(split) for name, split in splits.items()}, "columns": splits["train"].column_names}
    efforts = {name: sorted(set(split["reasoning_effort"])) for name, split in splits.items()}
    if efforts != {"train": ["none"], "test": ["none"]}:
        raise RuntimeError(f"reasoning_effort must be 'none' on every row, found {efforts}")

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    tokenizer.pad_token = recipe["pad_token"]
    tokenizer.padding_side = "right"

    def token_ids(messages: list[dict]) -> list[int]:
        out = tokenizer.apply_chat_template(messages, tokenize=True, reasoning_effort="none")
        return list(out["input_ids"] if isinstance(out, dict) or hasattr(out, "keys") else out)

    lengths = {}
    for name, split in splits.items():
        sizes = sorted(len(token_ids(r["messages"])) for r in split)
        lengths[name] = {"max": sizes[-1], "mean": round(sum(sizes) / len(sizes)), "total": sum(sizes),
                         "over_max_length": sum(s > max_length for s in sizes)}
        if sizes[-1] > max_length:
            raise RuntimeError(f"{name}: {lengths[name]['over_max_length']} rows exceed max_length {max_length}")
    report["token_lengths"] = lengths

    train = splits["train"]
    rows = [next((r for r in train if r["messages"][-1].get("reasoning_content")),
                 next(r for r in train if r["messages"][0]["role"] == "system")),
            next(r for r in train if r["messages"][0]["role"] != "system")]
    for row in rows:
        rendered = tokenizer.apply_chat_template(row["messages"], tokenize=False, reasoning_effort="none")
        if "Thinking effort level: 0<|end_message|>" not in rendered:
            raise RuntimeError("The template did not render effort level 0 for reasoning_effort='none'")
    docs = [token_ids(r["messages"]) for r in rows]
    collator = DataCollatorForCompletionOnlyLMWithPacking(recipe["assistant_message_template"], tokenizer)
    batch = collator([{"input_ids": docs[0] + docs[1], "seq_lengths": [len(docs[0]), len(docs[1])]}])
    labels = batch["labels"][0].tolist()
    masking, offset = [], 0
    for row, ids in zip(rows, docs, strict=True):
        doc_labels = labels[offset : offset + len(ids)]
        offset += len(ids)
        trained = tokenizer.decode([t for t, lab in zip(ids, doc_labels, strict=True) if lab != -100])
        answer = row["messages"][-1]["content"]
        reasoning = row["messages"][-1].get("reasoning_content") or ""
        prompt_leak = any(m["content"][:200] in trained for m in row["messages"][:-1] if m["content"].strip())
        if answer not in trained or reasoning not in trained or prompt_leak:
            raise RuntimeError(f"Completion masking is wrong: trained text = {trained[:500]!r}")
        masking.append({"trained_tokens": sum(lab != -100 for lab in doc_labels), "total_tokens": len(ids),
                        "reasoning_trained": bool(reasoning),
                        "trained_text_head": trained[:160], "trained_text_tail": trained[-80:]})
    report["masking"] = masking
    return report


@app.function(**job_options, timeout=75 * 60)
def preflight(probe_rows: int = 16, recipe: str = RECIPE) -> dict:
    """Checks the GPU, the data and the masking, runs 3 real SFT steps, then times the eval on probe_rows rows at
    batch size 1 and 8 (greedy, so the two can be compared)."""
    prepare_dirs()
    job = Job("preflight", "preflight", gpu_name=gpu_identity())
    report = {"gpu": job.state["gpu_name"]}
    try:
        job.update(stage="data + masking checks")
        report["data"] = check_data_and_masking(recipe)
        job.update(data_report=report["data"])

        job.update(stage="3-step SFT smoke run")
        started = time.time()
        rc = run_logged(job, sft_command("/mnt/halo/checkpoints/preflight-smoke", "--max_steps=3",
                                         "--save_strategy=no", "--eval_strategy=no", "--logging_steps=1",
                                         recipe=recipe),
                        Path("/mnt/halo/logs/preflight-smoke.log"), parse_trainer_line)
        report["smoke"] = {"returncode": rc, "seconds": round(time.time() - started, 1),
                           "peak_mem_mib": job.state["peak_mem_mib"], "losses": job.state["losses"]}
        if rc != 0:
            raise RuntimeError(f"SFT smoke run failed with exit code {rc}")

        report["eval_probe"] = {}
        for batch_size in (1, 8):
            job.update(stage=f"eval probe, batch size {batch_size}")
            out = f"/mnt/halo/eval/probe-bs{batch_size}.json"
            started = time.time()
            rc = run_logged(job, ["python", "scripts/safecua/eval_safecua.py", "--limit", str(probe_rows),
                                  "--general-n", "4", "--general-default-effort-n", "2", "--seeds", str(SEED),
                                  "--temperature", "0",
                                  "--batch-size", str(batch_size), "--output-json", out],
                            Path(f"/mnt/halo/logs/probe-bs{batch_size}.log"), parse_eval_line)
            if rc != 0:
                raise RuntimeError(f"eval probe at batch size {batch_size} failed with exit code {rc}")
            result = json.loads(Path(out).read_text())
            run = result["runs"][0]
            report["eval_probe"][batch_size] = {"wall_seconds": round(time.time() - started, 1),
                                                "load_seconds": result["load_seconds"], "seconds": run["seconds"],
                                                "safecua": run["safecua"], "general": run["general"],
                                                "completions": [r["completion"] for r in run["records"]]}
        same = [a == b for a, b in zip(report["eval_probe"][1]["completions"], report["eval_probe"][8]["completions"],
                                       strict=True)]
        report["eval_probe"]["batch_agreement"] = f"{sum(same)}/{len(same)}"
        job.finish("done", stage="preflight passed", report=_without_completions(report))
    except Exception as exc:
        job.finish("failed", stage="preflight failed", error=repr(exc)[-2000:], report=_without_completions(report))
        raise
    finally:
        volume.commit()
    return report


def _without_completions(report: dict) -> dict:
    probe = {k: ({kk: vv for kk, vv in v.items() if kk != "completions"} if isinstance(v, dict) else v)
             for k, v in report.get("eval_probe", {}).items()}
    return {**report, "eval_probe": probe}


@app.function(**job_options, timeout=20 * 60)
def logits_check() -> dict:
    """Two real SFT steps through diag_logits.py: the returned loss beside the cross-entropy of the returned logits,
    and the logits' statistics, for the first micro-batches."""
    prepare_dirs()
    job = Job("diag", "logits-check", gpu_name=gpu_identity())
    reports: list[dict] = []

    def on_line(job: Job, line: str) -> None:
        if line.startswith("DIAG "):
            reports.append(json.loads(line[5:]))
            job.update(force=True, diag=reports)
        parse_trainer_line(job, line)

    try:
        job.update(stage="2 SFT steps with the logits hook")
        cmd = ["python", "scripts/safecua/diag_logits.py",
               *sft_command("/mnt/halo/checkpoints/logits-check", "--max_steps=2", "--save_strategy=no",
                            "--eval_strategy=no", "--logging_steps=1")[2:]]
        rc = run_logged(job, cmd, Path("/mnt/halo/logs/logits-check.log"), on_line)
        if rc != 0:
            raise RuntimeError(f"logits check failed with exit code {rc}")
        job.finish("done", stage="logits check done")
        return {"diag": reports, "losses": job.state["losses"]}
    except Exception as exc:
        job.finish("failed", stage="logits check failed", error=repr(exc)[-2000:])
        raise
    finally:
        volume.commit()


def committing_checkpoints(output_dir: str):
    """A trainer line handler that also commits the volume once per checkpoint whose trainer_state.json, written
    last, has landed, so a restarted container finds every finished epoch."""
    committed = {p.parent.name for p in Path(output_dir).glob("checkpoint-*/trainer_state.json")}

    def on_line(job: Job, line: str) -> None:
        parse_trainer_line(job, line)
        new = {p.parent.name for p in Path(output_dir).glob("checkpoint-*/trainer_state.json")} - committed
        if new:
            volume.commit()
            committed.update(new)
            job.event("volume committed: " + ", ".join(sorted(new)))

    return on_line


@app.function(**job_options, timeout=5 * 3600)
def train(run_name: str = "safecua-sft-r16-e3", recipe: str = RECIPE, max_minutes: float = 0) -> dict:
    """The full SFT run, resumed from the newest complete checkpoint in its output dir when a preempted container
    restarts it; on success pushes every adapter checkpoint to the private model repo. ``max_minutes`` > 0 stops
    the run at that limit, counted from this container's start."""
    from huggingface_hub import HfApi

    prepare_dirs()
    output_dir = f"/mnt/halo/checkpoints/{run_name}"
    resumable = sorted((p.parent.name for p in Path(output_dir).glob("checkpoint-*/trainer_state.json")),
                       key=lambda name: int(name.rsplit("-", 1)[-1]))
    job = Job("train", run_name, gpu_name=gpu_identity(), output_dir=output_dir, recipe=recipe,
              resumed_from=resumable[-1] if resumable else None)
    if resumable:
        job.event(f"restarted: resuming after {resumable[-1]}")
    try:
        rc = run_logged(job, sft_command(output_dir, "--resume_from_checkpoint=true", recipe=recipe),
                        Path(f"/mnt/halo/logs/{run_name}.log"), committing_checkpoints(output_dir), max_minutes)
        volume.commit()
        if rc != 0:
            raise RuntimeError(f"SFT run failed with exit code {rc}")
        job.update(stage="uploading adapters")
        api = HfApi()
        api.create_repo(MODEL_REPO, private=True, exist_ok=True)
        adapters = sorted({p.parent for p in Path(output_dir).rglob("adapter_config.json")})
        uploaded = []
        for adapter_dir in adapters:
            rel = adapter_dir.relative_to(output_dir).as_posix()
            api.upload_folder(repo_id=MODEL_REPO, folder_path=str(adapter_dir),
                              path_in_repo=f"{run_name}/{rel}" if rel != "." else f"{run_name}/final",
                              ignore_patterns=["optimizer*", "*.pt", "rng_state*", "scheduler*", "global_step*",
                                               "*.distcp", "trainer_state.json"],
                              commit_message=f"{run_name}: {rel}")
            uploaded.append(rel)
        job.finish("done", stage="trained and uploaded", adapters=uploaded)
        return {"adapters": uploaded, "losses": job.state["losses"], "eval_losses": job.state["eval_losses"]}
    except Exception as exc:
        job.finish("failed", stage="training failed", error=repr(exc)[-2000:])
        raise
    finally:
        volume.commit()


@app.function(**job_options, timeout=7 * 3600)
def evaluate(tag: str = "base", adapter: str = "", adapter_subfolder: str = "", seeds: str = "42,43,44",
             batch_size: int = 16, limit: int = 0, general_n: int = 50, general_default_effort_n: int = 20,
             temperature: float = 0.1, max_minutes: float = 0, eval_file: str = "eval/master_test.jsonl") -> dict:
    """eval_safecua.py on one model, all seeds in one load; the result JSON lands on the Volume under /eval.
    ``max_minutes`` > 0 stops the eval at that limit. ``eval_file`` is a path in the dataset repo or a benchmark file
    under data/safecua_bench (pass --general-n 0 --general-default-effort-n 0 to skip GSM8K there). Each finished seed is committed to the Volume under the call's
    id, which Modal keeps when it restarts a preempted call, so the restart scores only the unfinished seeds."""
    prepare_dirs()
    out = f"/mnt/halo/eval/{tag}.json"
    partial_dir = f"/mnt/halo/eval/partial/{tag}-{modal.current_function_call_id()}"
    job = Job("eval", tag, gpu_name=gpu_identity(), adapter=adapter or None, seeds=seeds, partial_dir=partial_dir)
    cmd = ["python", "scripts/safecua/eval_safecua.py", "--seeds", seeds, "--batch-size", str(batch_size),
           "--limit", str(limit), "--general-n", str(general_n),
           "--general-default-effort-n", str(general_default_effort_n), "--temperature", str(temperature),
           "--output-json", out, "--partial-dir", partial_dir, "--eval-file", eval_file]
    if adapter:
        cmd += ["--adapter", adapter]
    if adapter_subfolder:
        cmd += ["--adapter-subfolder", adapter_subfolder]

    try:
        job.update(stage="evaluating")
        def on_line(job: Job, line: str) -> None:
            parse_eval_line(job, line)
            # The seed's partial file is written before its summary line; a preempted container commits nothing else.
            if line.startswith('{"seed"') and '"headline_accuracy"' in line and '"resumed"' not in line:
                volume.commit()

        rc = run_logged(job, cmd, Path(f"/mnt/halo/logs/eval-{tag}.log"), on_line, max_minutes)
        if rc != 0:
            raise RuntimeError(f"eval failed with exit code {rc}" + (" (time cap hit?)" if rc < 0 else ""))
        result = json.loads(Path(out).read_text())
        job.finish("done", stage="eval done", summary=result["summary"])
        return result["summary"]
    except Exception as exc:
        job.finish("failed", stage="eval failed", error=repr(exc)[-2000:])
        raise
    finally:
        volume.commit()


@app.function(**job_options, timeout=2 * 3600)
def anchors(run_name: str = "anchors-v2", math: int = 280, chat: int = 220, max_minutes: float = 45) -> dict:
    """Base-model anchor rows from build_anchors.py, written to the Volume under /anchors; ``max_minutes`` > 0 stops
    the job at that limit."""
    prepare_dirs()
    out = f"/mnt/halo/anchors/{run_name}.jsonl"
    job = Job("anchors", run_name, gpu_name=gpu_identity(), output=out)
    cmd = ["python", "scripts/safecua/build_anchors.py", "--math", str(math), "--chat", str(chat), "--output", out]

    def on_line(job: Job, line: str) -> None:
        if not line.startswith("{"):
            return
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            return
        if record.get("event") == "row":
            job.add_feed(record)
        elif record.get("event") == "anchors_done":
            job.update(force=True, summary=record)

    try:
        job.update(stage="generating anchors")
        rc = run_logged(job, cmd, Path(f"/mnt/halo/logs/anchors-{run_name}.log"), on_line, max_minutes)
        if rc != 0:
            raise RuntimeError(f"anchor generation failed with exit code {rc}" + (" (time cap hit?)" if rc < 0 else ""))
        job.finish("done", stage="anchors written", output=out)
        return job.state.get("summary", {})
    except Exception as exc:
        job.finish("failed", stage="anchors failed", error=repr(exc)[-2000:])
        raise
    finally:
        volume.commit()
