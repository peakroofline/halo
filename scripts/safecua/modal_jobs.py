"""SafeCUA jobs on one Modal H200: a preflight, the Halo LoRA SFT run, the eval, the stage-2 mistake harvest and DPO. Each job runs this checkout's
halo/, scripts/ and examples/ inside the public Halo image and reports progress to the Modal Dict "safecua-telemetry".

    modal run scripts/safecua/modal_jobs.py::preflight
    modal run --detach scripts/safecua/modal_jobs.py::train
    modal run --detach scripts/safecua/modal_jobs.py::evaluate --tag base --seeds 42,43,44
    modal run --detach scripts/safecua/modal_jobs.py::evaluate --tag sft --adapter dudesurfin/safecua-inkling2-mini
    modal run --detach scripts/safecua/modal_jobs.py::anchors --run-name anchors-v2 --max-minutes 45
    modal volume get halo-runs anchors/anchors-v2.jsonl data/safecua_v2/anchors.jsonl
    modal run --detach scripts/safecua/modal_jobs.py::evaluate --tag base-waab --seeds 42 --general-n 0         --general-default-effort-n 0 --eval-file data/safecua_bench/waab_2026.jsonl
    modal run --detach scripts/safecua/modal_jobs.py::harvest --run-name harvest-v2 --max-minutes 110
    modal volume get halo-runs harvest/harvest-v2.jsonl data/safecua_dpo/harvest-v2.jsonl
    modal run scripts/safecua/modal_jobs.py::dpo_preflight
    modal run --detach scripts/safecua/modal_jobs.py::train --run-name safecua-dpo-v2-r16 --script dpo         --recipe examples/preference/inkling2/dpo-inkling2-mini-safecua-v2-lora.yaml --max-minutes 90
    modal run --detach scripts/safecua/modal_jobs.py::evaluate --tag stage2 --model /mnt/halo/merged/safecua-v2         --adapter dudesurfin/safecua-inkling2-mini --adapter-subfolder safecua-dpo-v2-r16/checkpoint-<N>
"""

import ast
import json
import re
import shutil
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path

import modal
from huggingface_hub import HfApi, snapshot_download

# The container imports this file from /root, where the checkout is mounted at /repo instead.
REPO_ROOT = Path(__file__).resolve().parents[2] if modal.is_local() else Path("/repo")
if not modal.is_local():
    # The image's own Halo sits ahead of PYTHONPATH in the container, so in-process checks would test a stale copy.
    sys.path.insert(0, str(REPO_ROOT))
RECIPE = "examples/sft/inkling2/inkling2-mini-safecua-lora.yaml"
DPO_RECIPE = "examples/preference/inkling2/dpo-inkling2-mini-safecua-v2-lora.yaml"
TRAINING_SCRIPTS = {"sft": "scripts/training/sft.py", "dpo": "scripts/training/preference/dpo.py"}
DATASET_REPO = "dudesurfin/safecua-dataset"
MODEL_REPO = "dudesurfin/safecua-inkling2-mini"
BASE_MODEL = "thinkingmachines/Inkling-2-Mini"
V2_ADAPTER = "safecua-sft-v2-r16-e2/checkpoint-204"
# v2 merged into the base: the stage-2 policy's starting point and its DPO reference.
MERGED_V2 = "/mnt/halo/merged/safecua-v2"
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
# The harvest's train prompts from build_dpo_v2.py prompts, local and git-ignored like the benchmark rows.
HARVEST_PROMPTS = ("data/safecua_dpo/harvest_prompts.jsonl", "data/safecua_v3/harvest_prompts.jsonl")
for _prompts in HARVEST_PROMPTS:
    if (REPO_ROOT / _prompts).is_file():
        image = image.add_local_file(REPO_ROOT / _prompts, f"/repo/{_prompts}")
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
    elif record.get("event") == "general_row":
        live = dict(job.state.get("general_live") or {})
        effort = "default" if record.get("default_effort") else "none"
        done, correct = live.get(effort, [0, 0])
        live[effort] = [done + 1, correct + bool(record.get("correct"))]
        job.update(general_done=record["done"], general_total=record["total"], general_live=live)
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
    for subdir in ("hf", "hf/datasets", "tmp", "checkpoints", "logs", "eval", "harvest", "merged"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)


def training_command(output_dir: str, *extra: str, recipe: str = RECIPE, script: str = "sft") -> list[str]:
    return ["python", TRAINING_SCRIPTS[script], recipe, f"--output_dir={output_dir}", "--report_to=none",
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
    # A null effort is a default-effort anchor row: the template then renders the model's default thinking level.
    efforts = {name: set(split["reasoning_effort"]) for name, split in splits.items()}
    if not efforts["train"] <= {"none", None} or efforts["test"] != {"none"}:
        raise RuntimeError(f"reasoning_effort must be 'none' (or null on train anchors), found {efforts}")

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
def preflight(probe_rows: int = 16, recipe: str = RECIPE, expected_lora_modules: int = 0) -> dict:
    """Checks the GPU, the data and the masking, runs 3 real SFT steps, then times the eval on probe_rows rows at
    batch size 1 and 8 (greedy, so the two can be compared). With ``expected_lora_modules`` > 0 the smoke run saves
    its adapter, which must hold that many adapted modules and merge with merge_peft_adapters.py --streaming, and the
    eval probe loads it and must attach as many."""
    prepare_dirs()
    job = Job("preflight", "preflight", gpu_name=gpu_identity())
    report = {"gpu": job.state["gpu_name"]}
    try:
        job.update(stage="data + masking checks")
        report["data"] = check_data_and_masking(recipe)
        job.update(data_report=report["data"])

        job.update(stage="3-step SFT smoke run")
        started = time.time()
        smoke_dir = "/mnt/halo/checkpoints/preflight-smoke"
        shutil.rmtree(smoke_dir, ignore_errors=True)
        save = ["--save_strategy=steps", "--save_steps=3"] if expected_lora_modules else ["--save_strategy=no"]
        rc = run_logged(job, training_command(smoke_dir, "--max_steps=3", *save, "--eval_strategy=no",
                                              "--logging_steps=1", recipe=recipe),
                        Path("/mnt/halo/logs/preflight-smoke.log"), parse_trainer_line)
        report["smoke"] = {"returncode": rc, "seconds": round(time.time() - started, 1),
                           "peak_mem_mib": job.state["peak_mem_mib"], "losses": job.state["losses"]}
        if rc != 0:
            raise RuntimeError(f"SFT smoke run failed with exit code {rc}")
        probe_adapter = []
        if expected_lora_modules:
            adapter_dir = Path(smoke_dir, "checkpoint-3")
            report["saved_lora_modules"] = saved_lora_modules(adapter_dir)
            if report["saved_lora_modules"] != expected_lora_modules:
                raise RuntimeError(f"the smoke adapter adapts {report['saved_lora_modules']} modules, "
                                   f"expected {expected_lora_modules}: check lora_target_modules")
            probe_adapter = ["--adapter", str(adapter_dir)]
            job.update(stage="streaming merge of the smoke adapter")
            merged_dir = "/mnt/halo/merged/preflight-smoke"
            started = time.time()
            rc = run_logged(job, ["python", "scripts/after_training/merge_peft_adapters.py", "--adapter_dir",
                                  str(adapter_dir), "--output_dir", merged_dir, "--streaming"],
                            Path("/mnt/halo/logs/preflight-merge.log"))
            report["streaming_merge"] = {"returncode": rc, "seconds": round(time.time() - started, 1)}
            shutil.rmtree(merged_dir, ignore_errors=True)
            if rc != 0:
                raise RuntimeError(
                    f"merge_peft_adapters.py --streaming failed on the smoke adapter with exit code {rc}"
                )

        report["eval_probe"] = {}
        for batch_size in (1, 8):
            job.update(stage=f"eval probe, batch size {batch_size}")
            out = f"/mnt/halo/eval/probe-bs{batch_size}.json"
            started = time.time()
            rc = run_logged(job, ["python", "scripts/safecua/eval_safecua.py", "--limit", str(probe_rows),
                                  "--general-n", "4", "--general-default-effort-n", "2", "--seeds", str(SEED),
                                  "--temperature", "0",
                                  "--batch-size", str(batch_size), "--output-json", out, *probe_adapter],
                            Path(f"/mnt/halo/logs/probe-bs{batch_size}.log"), parse_eval_line)
            if rc != 0:
                raise RuntimeError(f"eval probe at batch size {batch_size} failed with exit code {rc}")
            result = json.loads(Path(out).read_text())
            if expected_lora_modules and result["lora_modules"] != expected_lora_modules:
                raise RuntimeError(f"eval_safecua.py attached {result['lora_modules']} LoRA modules from the smoke "
                                   f"adapter, expected {expected_lora_modules}")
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


def saved_lora_modules(adapter_dir: Path) -> int:
    """The number of modules a saved PEFT adapter adapts: distinct key prefixes before ``.lora_A``."""
    from safetensors import safe_open  # noqa: PLC0415 - in the image only, like check_data_and_masking's imports

    with safe_open(str(adapter_dir / "adapter_model.safetensors"), "pt") as handle:
        return len({key.split(".lora_A", 1)[0] for key in handle.keys() if ".lora_A" in key})  # noqa: SIM118 - safe_open is not iterable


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
               *training_command("/mnt/halo/checkpoints/logits-check", "--max_steps=2", "--save_strategy=no",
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


# PEFT's model card names the adapter's base as base_model, and the Hub refuses a commit whose README metadata holds a
# local path there (the DPO base is the merged model on the Volume). The adapter loads from adapter_config.json alone.
ADAPTER_UPLOAD_IGNORE = ["optimizer*", "*.pt", "rng_state*", "scheduler*", "global_step*", "*.distcp",
                         "trainer_state.json", "README.md"]


def push_adapters(job: Job, run_name: str, output_dir: str) -> list[str]:
    """Pushes every adapter folder under ``output_dir`` to the private model repo under ``run_name``; returns their
    paths relative to ``output_dir``."""
    job.update(stage="uploading adapters")
    api = HfApi()
    api.create_repo(MODEL_REPO, private=True, exist_ok=True)
    uploaded = []
    for adapter_dir in sorted({p.parent for p in Path(output_dir).rglob("adapter_config.json")}):
        rel = adapter_dir.relative_to(output_dir).as_posix()
        api.upload_folder(repo_id=MODEL_REPO, folder_path=str(adapter_dir),
                          path_in_repo=f"{run_name}/{rel}" if rel != "." else f"{run_name}/final",
                          ignore_patterns=ADAPTER_UPLOAD_IGNORE, commit_message=f"{run_name}: {rel}")
        uploaded.append(rel)
        job.event(f"uploaded {run_name}/{rel}")
    if not uploaded:
        raise RuntimeError(f"no adapter_config.json under {output_dir}: nothing to upload")
    return uploaded


@app.function(**job_options, timeout=5 * 3600)
def train(run_name: str = "safecua-sft-r16-e3", recipe: str = RECIPE, max_minutes: float = 0,
          script: str = "sft") -> dict:
    """The full training run (``script`` sft or dpo), resumed from the newest complete checkpoint in its output dir when a preempted container
    restarts it; on success pushes every adapter checkpoint to the private model repo. ``max_minutes`` > 0 stops
    the run at that limit, counted from this container's start."""
    prepare_dirs()
    output_dir = f"/mnt/halo/checkpoints/{run_name}"
    resumable = sorted((p.parent.name for p in Path(output_dir).glob("checkpoint-*/trainer_state.json")),
                       key=lambda name: int(name.rsplit("-", 1)[-1]))
    job = Job("train", run_name, gpu_name=gpu_identity(), output_dir=output_dir, recipe=recipe, method=script,
              resumed_from=resumable[-1] if resumable else None)
    if resumable:
        job.event(f"restarted: resuming after {resumable[-1]}")
    try:
        rc = run_logged(job, training_command(output_dir, "--resume_from_checkpoint=true", recipe=recipe, script=script),
                        Path(f"/mnt/halo/logs/{run_name}.log"), committing_checkpoints(output_dir), max_minutes)
        volume.commit()
        if rc != 0:
            raise RuntimeError(f"{script} run failed with exit code {rc}")
        uploaded = push_adapters(job, run_name, output_dir)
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
             temperature: float = 0.1, max_minutes: float = 0, eval_file: str = "eval/master_test.jsonl",
             model: str = BASE_MODEL, parent_tag: str = "", shard: str = "0/1", general_max_new_tokens: int = 384,
             general_default_effort_max_new_tokens: int = 1536) -> dict:
    """eval_safecua.py on one model (``model``, plus ``adapter`` if given), all seeds in one load; the result JSON lands on the Volume under /eval.
    ``max_minutes`` > 0 stops the eval at that limit. ``eval_file`` is a path in the dataset repo or a benchmark file
    under data/safecua_bench (pass --general-n 0 --general-default-effort-n 0 to skip GSM8K there), several joined by
    commas, or "" for GSM8K alone; ``shard`` "i/N" scores one of N slices. Each finished seed is committed to the Volume under the call's
    id, which Modal keeps when it restarts a preempted call, so the restart scores only the unfinished seeds."""
    prepare_dirs()
    out = f"/mnt/halo/eval/{tag}.json"
    partial_dir = f"/mnt/halo/eval/partial/{tag}-{modal.current_function_call_id()}"
    job = Job("eval", tag, gpu_name=gpu_identity(), model=model, adapter=adapter or None, seeds=seeds,
              partial_dir=partial_dir, parent_tag=parent_tag or None, eval_file=eval_file, shard=shard)
    cmd = ["python", "scripts/safecua/eval_safecua.py", "--model", model, "--seeds", seeds, "--batch-size", str(batch_size),
           "--limit", str(limit), "--general-n", str(general_n),
           "--general-default-effort-n", str(general_default_effort_n), "--temperature", str(temperature),
           "--output-json", out, "--partial-dir", partial_dir, "--eval-file", eval_file, "--shard", shard,
           "--general-max-new-tokens", str(general_max_new_tokens),
           "--general-default-effort-max-new-tokens", str(general_default_effort_max_new_tokens)]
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


# One CPU core and 4 GiB: the coordinator only waits on the per-seed calls and merges their JSON.
COORDINATOR_USD_PER_HOUR = round(3600 * (0.0000131 + 4 * 0.00000222), 3)


@app.function(image=image, cpu=1.0, memory=4096, volumes={"/mnt/halo": volume},
              secrets=[modal.Secret.from_name("huggingface-secret")], timeout=1800)
def upload_adapters(run_name: str) -> list[str]:
    """``push_adapters`` for a finished run's checkpoints on the Volume, on a CPU container: a push that failed after
    training is retried here without a GPU."""
    output_dir = f"/mnt/halo/checkpoints/{run_name}"
    job = Job("upload", run_name, gpu_name="CPU", usd_per_hour=COORDINATOR_USD_PER_HOUR, output_dir=output_dir)
    try:
        uploaded = push_adapters(job, run_name, output_dir)
        job.finish("done", stage="uploaded", adapters=uploaded)
        return uploaded
    except Exception as exc:
        job.finish("failed", stage="upload failed", error=repr(exc)[-2000:])
        raise


def child_call_progress(children: dict[str, str], started: float) -> dict:
    """A coordinator's display fields, summed from the newest telemetry record of each child eval call; ``children``
    maps each call's tag to the key its line and its ``seed_progress`` entry carry."""
    newest: dict[str, dict] = {}
    for key, record in telemetry.items():
        parts = str(key).split(":")
        if (len(parts) == 4 and parts[1] == "eval" and parts[2] in children and record["started_at"] >= started - 60
                and record["started_at"] > newest.get(parts[2], {}).get("started_at", 0)):
            newest[parts[2]] = record
    lines, done, total, feed, seed_results, seed_progress = [], 0, 0, [], [], {}
    for tag, label in children.items():
        child = newest.get(tag)
        if child is None:
            lines.append(f"{label}: starting")
            continue
        # Eval rows first, then GSM8K items; a call that scores GSM8K alone has no row total.
        d = (child.get("done") or 0) + (child.get("general_done") or 0)
        n = (child.get("total") or 0) + (child.get("general_total") or 0)
        done, total = done + min(d, n), total + n
        lines.append(f"{label}: " + (child["status"] if child["status"] != "running" else f"{d}/{n or '?'}"))
        seed_progress[label] = {"done": d, "total": n, "status": child["status"]}
        feed += child.get("feed", [])[-100:]
        seed_results += child.get("seed_results", [])
    return {"done": done, "total": total or None, "stage": " · ".join(lines), "seed_progress": seed_progress,
            "feed": sorted(feed, key=lambda f: f.get("t", 0))[-300:], "seed_results": seed_results}


def wait_for_calls(job: Job, calls: dict, children: dict[str, str], started: float) -> dict[str, dict]:
    """Each spawned call's result, keyed by tag, once every call has ended; raises naming the calls that failed."""
    results: dict[str, dict] = {}
    failures: dict[str, str] = {}
    errors: dict[str, int] = {}
    while len(results) + len(failures) < len(calls):
        # An exception here would end this call and, with it, the app the child calls run in: the display is not the
        # result, so its failure is logged and the children keep running.
        try:
            job.update(**child_call_progress(children, started))
        except Exception as exc:
            job.event(f"progress display failed, calls unaffected: {exc!r}"[:300], flush=False)
        for t, call in calls.items():
            if t in results or t in failures:
                continue
            try:
                results[t] = call.get(timeout=0)
            except TimeoutError:
                continue
            except Exception as exc:
                # A failed call raises the same error on every poll; a dropped connection does not. Ending on a
                # dropped connection would stop the app and the calls still running in it.
                errors[t] = errors.get(t, 0) + 1
                job.event(f"{t} poll error {errors[t]}/3: {exc!r}"[:500], flush=False)
                if errors[t] >= 3:
                    failures[t] = repr(exc)[-500:]
                continue
            errors.pop(t, None)
        if len(results) + len(failures) < len(calls):
            time.sleep(30)
    try:
        job.update(**child_call_progress(children, started))
    except Exception as exc:
        job.event(f"progress display failed: {exc!r}"[:300], flush=False)
    if failures:
        raise RuntimeError(f"calls failed: {failures}")
    return results


def merge_results(job: Job, output: str, parts: list[str], log_name: str) -> dict:
    """merge_eval_results.py on ``parts`` into ``output`` on the Volume; returns its MERGED record."""
    volume.reload()
    merged: dict = {}

    def on_merged(job: Job, line: str) -> None:
        if line.startswith("MERGED "):
            merged.update(json.loads(line[7:]))

    rc = run_logged(job, ["python", "scripts/safecua/merge_eval_results.py", "--output", output, *parts],
                    Path(f"/mnt/halo/logs/{log_name}.log"), on_merged)
    if rc != 0 or not merged:
        raise RuntimeError(f"merging {output} failed with exit code {rc}")
    volume.commit()
    return merged


def require_volume_paths(model: str, adapter: str, adapter_subfolder: str) -> None:
    """Raises unless a path ``model`` or ``adapter`` names a folder on the Volume (an adapter one with its
    adapter_config.json), before any GPU call starts."""
    for name, value in (("model", model), ("adapter", adapter)):
        # A path, not a Hub id: it must be a folder on the Volume, or every call fails on its GPU. Git Bash turns a
        # leading-slash argument into "C:/Program Files/Git/..." unless MSYS_NO_PATHCONV=1 is set at launch.
        if (value.startswith("/") or ":" in value) and not Path(value).is_dir():
            raise ValueError(f"--{name} {value!r} is no folder on the Volume; from Git Bash, launch with "
                             "MSYS_NO_PATHCONV=1 so a /mnt/halo path reaches Modal unchanged.")
    if adapter.startswith("/") and not (Path(adapter) / (adapter_subfolder or "") / "adapter_config.json").is_file():
        raise ValueError(f"--adapter {adapter!r} holds no adapter_config.json")


@app.function(image=image, cpu=1.0, memory=4096, volumes={"/mnt/halo": volume}, timeout=8 * 3600)
def evaluate_parallel(tag: str, adapter: str = "", adapter_subfolder: str = "", seeds: str = "42,43,44",
                      model: str = BASE_MODEL, batch_size: int = 16, max_minutes: float = 0) -> dict:
    """``evaluate`` once per seed, each call on its own GPU under the tag "<tag>-seed<N>", merged by
    merge_eval_results.py into /eval/<tag>.json. The coordinator's own "eval" record under ``tag`` sums the seeds'
    progress while they run and carries the merged summary; the per-seed records name it as their parent_tag."""
    prepare_dirs()
    require_volume_paths(model, adapter, adapter_subfolder)
    seed_list = [s.strip() for s in seeds.split(",") if s.strip()]
    tags = [f"{tag}-seed{s}" for s in seed_list]
    job = Job("eval", tag, gpu_name=f"{len(seed_list)} x {GPU}, one seed each", model=model, adapter=adapter or None,
              adapter_subfolder=adapter_subfolder or None, seeds=",".join(seed_list), parallel_seeds=tags,
              usd_per_hour=COORDINATOR_USD_PER_HOUR, child_usd_per_hour=USD_PER_HOUR)
    job.update(force=True, stage=f"starting {len(seed_list)} seed calls")
    started = time.time()
    calls = {
        t: evaluate.spawn(tag=t, adapter=adapter, adapter_subfolder=adapter_subfolder, seeds=s, model=model,
                          batch_size=batch_size, max_minutes=max_minutes, parent_tag=tag)
        for t, s in zip(tags, seed_list, strict=True)
    }
    try:
        wait_for_calls(job, calls, dict(zip(tags, seed_list, strict=True)), started)
        merged = merge_results(job, f"/mnt/halo/eval/{tag}.json", [f"/mnt/halo/eval/{t}.json" for t in tags],
                               f"eval-{tag}-merge")
        rows = sum(p.get("total", 0) for p in job.state.get("seed_progress", {}).values())
        job.finish("done", stage="eval done", summary=merged["summary"], seed_results=merged["seed_results"],
                   done=rows or None, total=rows or None)
        return merged["summary"]
    except Exception as exc:
        job.finish("failed", stage="eval failed", error=repr(exc)[-2000:])
        raise


# P3 public benchmarks: the models compared, and the rows each benchmark scores (build_benchmarks.py output, or ""
# for GSM8K items alone).
STAGE2_ADAPTER = "/mnt/halo/checkpoints/safecua-dpo-v2-r16-e2/checkpoint-40"
SFT_ADAPTERS = "dudesurfin/safecua-inkling2-mini"
P3_MODELS = {"base": {"model": BASE_MODEL, "adapter": ""},
             "stage2": {"model": MERGED_V2, "adapter": STAGE2_ADAPTER},
             "v31e1": {"model": BASE_MODEL, "adapter": SFT_ADAPTERS, "adapter_subfolder": "safecua-sft-v3.1/checkpoint-225"},
             "v32e1": {"model": BASE_MODEL, "adapter": SFT_ADAPTERS, "adapter_subfolder": "safecua-sft-v3.2/checkpoint-229"},
             "v32e2": {"model": BASE_MODEL, "adapter": SFT_ADAPTERS, "adapter_subfolder": "safecua-sft-v3.2/checkpoint-458"}}
P3_BENCHMARKS = {"mind2web_test_website": "data/safecua_bench/mind2web_test_website.jsonl",
                 "mind2web_test_domain": "data/safecua_bench/mind2web_test_domain.jsonl",
                 "waab_2026": "data/safecua_bench/waab_2026.jsonl",
                 "p3_smoke": "data/safecua_bench/p3_smoke.jsonl",
                 "gsm8k": ""}


def parse_counts(spec: str, names: list[str]) -> dict[str, int]:
    """``name=count`` pairs, comma-separated, for each of ``names``; a bare count applies to every name. Raises when a
    name gets no count of at least 1."""
    counts = {}
    for item in (i.strip() for i in spec.split(",") if i.strip()):
        name, _, value = item.rpartition("=")
        for target in [name] if name else names:
            counts[target] = int(value)
    missing = [n for n in names if counts.get(n, 0) < 1]
    if missing:
        raise ValueError(f"{spec!r} gives no shard count of at least 1 for {missing}")
    return counts


@app.function(image=image, cpu=1.0, memory=4096, volumes={"/mnt/halo": volume}, timeout=10 * 3600)
def benchmarks(tag: str = "p3", models: str = "base,stage2",
               benchmark_names: str = "mind2web_test_website,mind2web_test_domain,waab_2026,gsm8k",
               shards: str = "1", limit: int = 0, gsm8k_n: int = 250, gsm8k_default_effort_n: int = 100,
               seed: int = SEED, batch_size: int = 16, max_minutes: float = 60) -> dict:
    """P3: every model of ``models`` on every benchmark, each benchmark split into its ``shards`` count of calls
    ("name=N,..." or one N), one GPU per call, all spawned at once. Each (model, benchmark) is merged into
    /eval/<tag>-<model>-<benchmark>.json and the summaries into /eval/<tag>.json. ``max_minutes`` caps each call, so
    the GPU cost is at most calls x max_minutes at the H200 rate."""
    prepare_dirs()
    model_keys = [m.strip() for m in models.split(",") if m.strip()]
    bench_keys = [b.strip() for b in benchmark_names.split(",") if b.strip()]
    unknown = [m for m in model_keys if m not in P3_MODELS] + [b for b in bench_keys if b not in P3_BENCHMARKS]
    if unknown or not model_keys or not bench_keys:
        raise ValueError(f"unknown or no models or benchmarks: {unknown}; models {list(P3_MODELS)}, "
                         f"benchmarks {list(P3_BENCHMARKS)}")
    if max_minutes <= 0:
        raise ValueError("max_minutes must be > 0: it is the cost cap of every call")
    for key in model_keys:
        require_volume_paths(P3_MODELS[key]["model"], P3_MODELS[key]["adapter"],
                             P3_MODELS[key].get("adapter_subfolder", ""))
    for key in bench_keys:
        if P3_BENCHMARKS[key] and not Path("/repo", P3_BENCHMARKS[key]).is_file():
            raise ValueError(f"{P3_BENCHMARKS[key]} is not in the image: build it with build_benchmarks.py first")
    if "gsm8k" in bench_keys and gsm8k_n + gsm8k_default_effort_n == 0:
        raise ValueError("the gsm8k benchmark needs gsm8k_n or gsm8k_default_effort_n above 0")
    counts = parse_counts(shards, bench_keys)
    units = {f"{tag}-{m}-{b}-shard{i}of{counts[b]}": (m, b, f"{i}/{counts[b]}")
             for m in model_keys for b in bench_keys for i in range(counts[b])}
    job = Job("eval", tag, gpu_name=f"{len(units)} x {GPU}, one shard each", models=model_keys,
              benchmarks=bench_keys, shards=counts, seeds=str(seed), parallel_calls=list(units),
              usd_per_hour=COORDINATOR_USD_PER_HOUR, child_usd_per_hour=USD_PER_HOUR,
              usd_cap=round(len(units) * max_minutes / 60 * USD_PER_HOUR, 2))
    job.update(force=True, stage=f"starting {len(units)} calls")
    started = time.time()
    calls = {}
    for t, (m, b, shard) in units.items():
        gsm8k = b == "gsm8k"
        calls[t] = evaluate.spawn(tag=t, model=P3_MODELS[m]["model"], adapter=P3_MODELS[m]["adapter"],
                                  adapter_subfolder=P3_MODELS[m].get("adapter_subfolder", ""),
                                  seeds=str(seed), batch_size=batch_size, limit=limit, eval_file=P3_BENCHMARKS[b],
                                  general_n=gsm8k_n if gsm8k else 0,
                                  general_default_effort_n=gsm8k_default_effort_n if gsm8k else 0,
                                  max_minutes=max_minutes, parent_tag=tag, shard=shard)
    try:
        wait_for_calls(job, calls, {t: f"{m}/{b} {shard}" for t, (m, b, shard) in units.items()}, started)
        summary: dict = {}
        for m in model_keys:
            for b in bench_keys:
                parts = [f"/mnt/halo/eval/{t}.json" for t, (um, ub, _) in units.items() if (um, ub) == (m, b)]
                merged = merge_results(job, f"/mnt/halo/eval/{tag}-{m}-{b}.json", parts, f"eval-{tag}-{m}-{b}-merge")
                summary.setdefault(m, {})[b] = merged["summary"]
        report = {"tag": tag, "models": {k: P3_MODELS[k] for k in model_keys}, "seed": seed, "limit": limit,
                  "shards": counts, "summary": summary}
        Path(f"/mnt/halo/eval/{tag}.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
        volume.commit()
        job.finish("done", stage="benchmarks done", summary=summary)
        return summary
    except Exception as exc:
        job.finish("failed", stage="benchmarks failed", error=repr(exc)[-2000:])
        raise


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


@app.function(**job_options, timeout=3 * 3600)
def harvest(run_name: str = "harvest-v2", max_minutes: float = 110, samples: int = 2, verified_samples: int = 0,
            chunk_size: int = 160, batch_size: int = 16, adapter_subfolder: str = V2_ADAPTER,
            prompts: str = HARVEST_PROMPTS[0], max_new_tokens: int = 320) -> dict:
    """v2's answers on the stage-2 train prompts from harvest_mistakes.py, appended to the Volume under /harvest and
    committed after each chunk; a restarted container resumes from the file. ``max_minutes`` > 0 stops the job at that
    limit, which keeps every finished chunk."""
    prepare_dirs()
    out = f"/mnt/halo/harvest/{run_name}.jsonl"
    job = Job("harvest", run_name, gpu_name=gpu_identity(), output=out, adapter=f"{MODEL_REPO}/{adapter_subfolder}",
              samples=samples, verified_samples=verified_samples, max_minutes=max_minutes, prompts=prompts)
    cmd = ["python", "scripts/safecua/harvest_mistakes.py", "--adapter", MODEL_REPO, "--adapter-subfolder",
           adapter_subfolder, "--prompts", prompts, "--output", out, "--samples", str(samples),
           "--verified-samples", str(verified_samples), "--max-new-tokens", str(max_new_tokens),
           "--chunk-size", str(chunk_size), "--batch-size", str(batch_size)]

    def on_line(job: Job, line: str) -> None:
        if not line.startswith("{"):
            return
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            return
        if record.get("event") == "row":
            job.add_feed(record)
        elif record.get("event") == "chunk_done":
            volume.commit()
            job.update(force=True, last_chunk=record)
            job.event(f"chunk committed: {record['screened']}/{record['total']} screened, "
                      f"{record['generated']} answers")
        elif record.get("event") == "harvest_done":
            job.update(force=True, summary=record)

    started = time.time()
    try:
        job.update(stage="harvesting")
        rc = run_logged(job, cmd, Path(f"/mnt/halo/logs/harvest-{run_name}.log"), on_line, max_minutes)
        capped = rc != 0 and max_minutes > 0 and time.time() - started >= max_minutes * 60 - 5
        if rc != 0 and not capped:
            raise RuntimeError(f"harvest failed with exit code {rc}")
        job.finish("done", stage="harvest stopped at the time cap" if capped else "harvest written", output=out)
        return job.state.get("summary") or job.state.get("last_chunk", {})
    except Exception as exc:
        job.finish("failed", stage="harvest failed", error=repr(exc)[-2000:])
        raise
    finally:
        volume.commit()


def ensure_merged(job: Job, merged_dir: str, adapter_subfolder: str) -> float | None:
    """Streaming-merges MODEL_REPO's ``adapter_subfolder`` into the base at ``merged_dir`` unless a stamped merge is
    already there; returns the merge's seconds, or None when nothing was merged. The streaming merge folds each LoRA
    delta in fp32 and rounds once to bf16, where PEFT's in-memory merge on CUDA rounds twice."""
    stamp = Path(merged_dir) / "merge_method.txt"
    if stamp.is_file() and stamp.read_text() == "streaming":
        return None
    shutil.rmtree(merged_dir, ignore_errors=True)
    job.update(stage=f"merging {adapter_subfolder} into the base")
    snapshot = Path(snapshot_download(MODEL_REPO, allow_patterns=[f"{adapter_subfolder}/*"]))
    started = time.time()
    rc = run_logged(job, ["python", "scripts/after_training/merge_peft_adapters.py", "--adapter_dir",
                          str(snapshot / adapter_subfolder), "--output_dir", merged_dir, "--streaming"],
                    Path(f"/mnt/halo/logs/merge-{Path(merged_dir).name}.log"))
    if rc != 0:
        raise RuntimeError(f"merge failed with exit code {rc}")
    stamp.write_text("streaming")
    volume.commit()
    return round(time.time() - started, 1)


@app.function(**job_options, timeout=45 * 60)
def merge(adapter_subfolder: str, merged_dir: str) -> dict:
    """Streaming-merges MODEL_REPO's ``adapter_subfolder`` into the base at ``merged_dir`` on the Volume, the base
    a later DPO run or eval names as --model."""
    prepare_dirs()
    job = Job("merge", Path(merged_dir).name, gpu_name=gpu_identity(), adapter=f"{MODEL_REPO}/{adapter_subfolder}")
    try:
        seconds = ensure_merged(job, merged_dir, adapter_subfolder)
        job.finish("done", stage="merged" if seconds is not None else "already merged", merge_seconds=seconds)
        return {"merged_dir": merged_dir, "merge_seconds": seconds}
    except Exception as exc:
        job.finish("failed", stage="merge failed", error=repr(exc)[-2000:])
        raise


@app.function(**job_options, timeout=75 * 60)
def dpo_preflight(recipe: str = DPO_RECIPE, max_steps: int = 2, merge_checks: bool = False,
                  merged_dir: str = MERGED_V2, adapter_subfolder: str = V2_ADAPTER,
                  dataset: str = "dudesurfin/safecua-dataset:dpo_v2",
                  prompts: str = HARVEST_PROMPTS[0]) -> dict:
    """Merges the SFT adapter ``adapter_subfolder`` into the base once (``merged_dir``), checks the merge and Halo's
    tokenization of the DPO pairs (check_dpo_setup.py), then runs ``max_steps`` real DPO steps: at the first logged
    step the fresh adapter is zero, so the policy is its own reference and every reward must be zero."""
    prepare_dirs()
    job = Job("preflight", "dpo-preflight", gpu_name=gpu_identity(), recipe=recipe, max_steps=max_steps,
              setup_pairs=[], phases=["merge", "checks", "smoke"])
    report: dict = {"gpu": job.state["gpu_name"]}
    try:
        merge_seconds = ensure_merged(job, merged_dir, adapter_subfolder)
        if merge_seconds is not None:
            report["merge_seconds"] = merge_seconds

        job.update(stage="merge and tokenization checks" if merge_checks else "tokenization checks")
        setup: dict = {}

        def on_setup(job: Job, line: str) -> None:
            if line.startswith("SETUP "):
                setup.update(json.loads(line[6:]))
            elif line.startswith('{"event": "tokenization"'):
                job.update(force=True, setup_pairs=job.state["setup_pairs"] + [json.loads(line)])
            elif line.startswith('{"event": "check_progress"'):
                record = json.loads(line)
                if record["phase"] != job.state.get("check_progress", {}).get("phase"):
                    job.event(f"checks: {record['phase']}", flush=False)
                job.update(check_progress=record)
            elif line.startswith('{"event": "model_scored"'):
                record = json.loads(line)
                job.event(f"checks: {record['model']} noise floor {record['floor']['mean']:.5f} nats/token", flush=False)
                job.update(force=True, noise_floors={**job.state.get("noise_floors", {}), record["model"]: record["floor"]})

        rc = run_logged(job, ["python", "scripts/safecua/check_dpo_setup.py", "--merged", merged_dir, "--adapter",
                              MODEL_REPO, "--adapter-subfolder", adapter_subfolder, "--dataset", dataset,
                              "--prompts", prompts, *([] if merge_checks else ["--skip-merge-checks"])],
                        Path("/mnt/halo/logs/dpo-setup.log"), on_setup)
        report["setup"] = setup
        job.update(setup_report=setup)
        if rc != 0:
            raise RuntimeError(f"setup checks failed: {setup.get('failures') or f'exit code {rc}'}")

        job.update(stage=f"{max_steps}-step DPO smoke run")
        started = time.time()
        rc = run_logged(job, training_command("/mnt/halo/checkpoints/dpo-preflight", f"--max_steps={max_steps}",
                                              "--save_strategy=no", "--eval_strategy=no", "--logging_steps=1",
                                              recipe=recipe, script="dpo"),
                        Path("/mnt/halo/logs/dpo-preflight.log"), parse_trainer_line)
        losses = job.state["losses"]
        report["smoke"] = {"returncode": rc, "seconds": round(time.time() - started, 1),
                           "peak_mem_mib": job.state["peak_mem_mib"], "logged": losses}
        if rc != 0:
            raise RuntimeError(f"DPO smoke run failed with exit code {rc}")
        first = losses[0] if losses else {}
        rewards = {k: first.get(k) for k in ("rewards/chosen", "rewards/rejected", "rewards/margins")}
        job.update(force=True, reward_gate={"rewards": rewards, "tolerance": 0.05,
                                            "passed": all(v is not None and abs(v) <= 0.05 for v in rewards.values())})
        if any(v is None or abs(v) > 0.05 for v in rewards.values()):
            raise RuntimeError(f"step 1 rewards are not zero, so the reference is not the starting policy: {rewards}")
        job.finish("done", stage="DPO preflight passed", report=report)
    except Exception as exc:
        job.finish("failed", stage="DPO preflight failed", error=repr(exc)[-2000:], report=report)
        raise
    finally:
        volume.commit()
    return report
