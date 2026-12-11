"""Gate 1 evals: E1 and E2 of an SFT run (v3.1 or v3.2), each on dev and on safety_dev, as four Modal H200 jobs at once.

    python scripts/safecua/run_gate1_evals.py --preflight   # 16 rows per job: capacity, adapters, settings, outputs
    python scripts/safecua/run_gate1_evals.py               # the full evals (354 dev rows, 500 safety_dev items)

Launches the four `modal_jobs.py::evaluate` calls detached, counts how many of them run at the same time, waits for
all four, then checks each result JSON on the Volume and prints one PASS/FAIL line per job. Run with .venv-modal.
"""

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
MODAL = str(Path(sys.executable).parent / "modal")
MODEL_REPO = "dudesurfin/safecua-inkling2-mini"
BASE_MODEL = "thinkingmachines/Inkling-2-Mini"
CHECKPOINTS = {"v31": {"e1": "safecua-sft-v3.1/checkpoint-225", "e2": "safecua-sft-v3.1/checkpoint-450"},
               "v32": {"e1": "safecua-sft-v3.2/checkpoint-229", "e2": "safecua-sft-v3.2/checkpoint-458"}}
EVAL_SETS = {"dev": "data/safecua_bench/mind2web_dev.jsonl", "sd": "data/safecua_bench/safety_dev.jsonl"}
FULL_ROWS = {"dev": 354, "sd": 500}
GENERATION = {"temperature": 0.1, "top_p": 1.0, "batch_size": 16, "max_new_tokens": 768, "reasoning_effort": "none"}
LORA_MODULES = 288


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--preflight", action="store_true", help="16 rows per job, tags prefixed pf-, 20 min cap")
    p.add_argument("--version", choices=sorted(CHECKPOINTS), default="v31", help="which SFT run's checkpoints")
    return p.parse_args()


def job_specs(preflight: bool, version: str) -> list[dict]:
    specs = []
    for ck, sub in CHECKPOINTS[version].items():
        for es, path in EVAL_SETS.items():
            tag = f"{'pf-' if preflight else ''}g1-{es}-{version}{ck}"
            general = (2, 1) if preflight else (50, 20)
            if es == "sd":
                general = (0, 0)
            args = ["--tag", tag, "--adapter", MODEL_REPO, "--adapter-subfolder", sub, "--seeds", "42",
                    "--eval-file", path, "--general-n", str(general[0]), "--general-default-effort-n", str(general[1])]
            if preflight:
                args += ["--limit", "16", "--max-minutes", "20"]
            specs.append({"tag": tag, "subfolder": sub, "eval_set": es, "eval_file": path,
                          "rows": 16 if preflight else FULL_ROWS[es], "general": general[0] > 0, "args": args})
    return specs


def running_apps() -> int:
    out = subprocess.run([MODAL, "app", "list"], capture_output=True, text=True, timeout=60).stdout
    return sum("detache" in line for line in out.splitlines())


def check(spec: dict, workdir: Path) -> list[str]:
    """Problems with one job's result JSON; empty when it passes."""
    local = workdir / f"{spec['tag']}.json"
    got = subprocess.run([MODAL, "volume", "get", "halo-runs", f"eval/{spec['tag']}.json", str(local), "--force"],
                         capture_output=True, text=True, timeout=300)
    if got.returncode != 0 or not local.is_file():
        return ["no result JSON on the Volume"]
    d = json.loads(local.read_text())
    run = d["runs"][0]
    problems = []
    if d["model"] != BASE_MODEL:
        problems.append(f"model {d['model']}")
    if d["adapter"] != MODEL_REPO or d["adapter_subfolder"] != spec["subfolder"]:
        problems.append(f"adapter {d['adapter']}/{d['adapter_subfolder']}")
    if d["lora_modules"] != LORA_MODULES:
        problems.append(f"lora_modules {d['lora_modules']} (want {LORA_MODULES})")
    for k, v in GENERATION.items():
        if d["generation"].get(k) != v:
            problems.append(f"generation {k}={d['generation'].get(k)}")
    if d["seeds"] != [42]:
        problems.append(f"seeds {d['seeds']}")
    if d["eval_file"] != spec["eval_file"]:
        problems.append(f"eval_file {d['eval_file']}")
    if run["safecua"]["rows"] != spec["rows"]:
        problems.append(f"rows {run['safecua']['rows']} (want {spec['rows']})")
    parsed = run["safecua"]["parsed_action_rate"]
    if parsed is None or parsed < 50:  # broken generation or prompt; a few unparsed rows are a model-quality result
        problems.append(f"parsed_action_rate {parsed}")
    elif parsed < 90:
        print(f"WARN {spec['tag']}: parsed_action_rate {parsed}", flush=True)
    if spec["general"] and not (run.get("general") or {}).get("items"):
        problems.append("GSM8K check missing")
    return problems


def main() -> None:
    args = parse_args()
    specs = job_specs(args.preflight, args.version)
    workdir = Path(tempfile.mkdtemp(prefix="gate1-"))
    procs = []
    for spec in specs:
        log = (workdir / f"{spec['tag']}.log").open("w")
        cmd = [MODAL, "run", "--detach", "scripts/safecua/modal_jobs.py::evaluate", *spec["args"]]
        procs.append(subprocess.Popen(cmd, cwd=REPO, stdout=log, stderr=subprocess.STDOUT))
        print(f"launched {spec['tag']}", flush=True)
    peak, start = 0, time.time()
    while any(p.poll() is None for p in procs):
        try:
            peak = max(peak, running_apps())
        except subprocess.TimeoutExpired:
            pass
        time.sleep(30)
    minutes = (time.time() - start) / 60
    print(f"all jobs ended after {minutes:.1f} min; at most {peak} ran at the same time", flush=True)
    failed = 0
    for spec, proc in zip(specs, procs):
        problems = check(spec, workdir)
        if proc.returncode != 0:
            problems.insert(0, f"modal run exit {proc.returncode} (log {workdir / (spec['tag'] + '.log')})")
        failed += bool(problems)
        print(f"{'PASS' if not problems else 'FAIL'} {spec['tag']}: {'; '.join(problems) or 'ok'}", flush=True)
    if peak < len(specs):
        print(f"WARN only {peak} of {len(specs)} jobs were seen running at once")
    print(json.dumps({"preflight": args.preflight, "jobs": len(specs), "failed": failed, "peak_parallel": peak,
                      "minutes": round(minutes, 1), "workdir": str(workdir)}))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
