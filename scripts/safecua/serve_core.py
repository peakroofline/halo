#!/usr/bin/env python
"""SafeCUA live inference: one warm Inkling-2-Mini with its LoRA adapters behind POST /act (raw page in, action out)
and POST /v1/chat/completions, on eval_safecua.py's load and generation path at reasoning effort "none". Any GPU host
runs it (HF Space, HF Endpoint, Modal); SAFECUA_BOOT_CHECK=1 first checks the host and reports at GET /health.

    uvicorn serve_core:app --host 0.0.0.0 --port 7860
"""

import asyncio
import hmac
import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
from contextlib import asynccontextmanager, nullcontext
from pathlib import Path

import torch
from action_scoring import PAD_TOKEN, action_matches, split_completion
from common import SYSTEM_PROMPT, format_user_turn, validate_action_dict
from dom_dehydrator import DehydrateResult, dehydrate_flat_dom_tree, dehydrate_html
from eval_safecua import generate, load_for_generation, render_prompt
from eval_scoring import read_action
from fastapi import FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from huggingface_hub import hf_hub_download, snapshot_download
from pydantic import BaseModel, Field

BASE = "base"
COMPARE = "compare"
# The eval's batching guard; a live request is always one row, so it never splits anything.
ATTENTION_BUDGET = 2 * 8192**2
NODE_ID_ATTRS = ("data-backend-node-id", "backend_node_id")
MIN_DOM_TOKENS = 400


def _env_list(name: str, default: str) -> list[str]:
    return [part.strip() for part in os.environ.get(name, default).split(",") if part.strip()]


def _adapter_specs() -> dict[str, list[str]]:
    """SAFECUA_ADAPTERS as {served name: [Hub subfolder, ...]}, from "name=subfolder,..."; "name=a+b" stacks a and b
    into one adapter. Every adapter sits on raw Base."""
    specs = {}
    for item in _env_list("SAFECUA_ADAPTERS", "v3=safecua-v3-sft-a/checkpoint-364"):
        name, _, subfolders = item.partition("=")
        parts = [part.strip() for part in subfolders.split("+") if part.strip()]
        if not parts or name in (BASE, COMPARE):
            raise ValueError(
                f"SAFECUA_ADAPTERS entry {item!r}: expected name=subfolder or name=subfolder+subfolder, with a name "
                f"other than {BASE!r} or {COMPARE!r}"
            )
        specs[name] = parts
    return specs


# A Hub repo, or a local directory holding the release (a host's read-only weights mount).
BASE_MODEL = os.environ.get("SAFECUA_BASE_MODEL", "thinkingmachines/Inkling-2-Mini")
# A Hub repo, or a local directory (a Modal Volume's checkpoints) holding the adapter subfolders.
ADAPTER_REPO = os.environ.get("SAFECUA_ADAPTER_REPO", "dudesurfin/safecua-inkling2-mini")
ADAPTERS = _adapter_specs()
EXPECTED_LORA_MODULES = {
    k: int(v) for k, _, v in (i.partition("=") for i in _env_list("SAFECUA_EXPECTED_LORA", "v3=288"))
}
MAX_PROMPT_TOKENS = int(os.environ.get("SAFECUA_MAX_PROMPT_TOKENS", "6144"))
# Unset refuses every request; set empty, the server checks no key, for a host whose gateway authenticates every
# request (Baseten's Api-Key) and may strip X-SafeCUA-Key.
API_KEY = os.environ.get("SAFECUA_API_KEY")
CORS_ORIGINS = _env_list("SAFECUA_CORS_ORIGINS", "")
BOOT_CHECK = os.environ.get("SAFECUA_BOOT_CHECK", "1") == "1"
DATASET_REPO = os.environ.get("SAFECUA_DATASET_REPO", "dudesurfin/safecua-dataset")


def log_event(event: str, **fields) -> None:
    print(json.dumps({"event": event, **fields}, default=str), flush=True)


def _load_adapter(model, repo: str, subfolder: str, adapter_name: str) -> None:
    if os.path.isdir(repo):
        model.load_adapter(os.path.join(repo, subfolder), adapter_name=adapter_name)
    else:
        model.load_adapter(repo, adapter_name=adapter_name, subfolder=subfolder)


def _localize_adapters(base_dir: str, repo: str, subfolders: list[str]) -> str:
    """A copy of ``subfolders`` under TMPDIR whose adapter_config.json names ``base_dir`` as the base. Returns its
    root. The adapters record the base's Hub id, from which the loader would download the base again instead of
    reading the local copy."""
    root = Path(tempfile.gettempdir()) / "safecua_adapters"
    for subfolder in subfolders:
        source = (
            Path(repo) if os.path.isdir(repo) else Path(snapshot_download(repo, allow_patterns=[f"{subfolder}/*"]))
        )
        target = root / subfolder
        shutil.copytree(source / subfolder, target, dirs_exist_ok=True)
        config_path = target / "adapter_config.json"
        config = json.loads(config_path.read_text())
        config["base_model_name_or_path"] = base_dir
        config_path.write_text(json.dumps(config, indent=2))
    return str(root)


def _stack_adapters(model, name: str, components: list[str]) -> str:
    """Folds ``components`` into one adapter ``name`` and frees them. "cat" concatenates their ranks with each
    scaling folded in, so the stack's delta is exactly the sum of theirs: a DPO adapter trained over a merged SFT
    adapter serves on raw Base as SFT + DPO."""
    model.add_weighted_adapter(components, [1.0] * len(components), adapter_name=name, combination_type="cat")
    model.set_adapter(name)
    for component in components:
        model.delete_adapter(component)
    return name


class PromptTooLongError(ValueError):
    pass


class Engine:
    """The model, its tokenizer and one lock: adapter choice is global state on a PeftModel, so one generation runs
    at a time."""

    def __init__(self) -> None:
        self.tokenizer = None
        self.model = None
        self.peft_names: dict[str, str] = {}
        self.lora_modules: dict[str, int] = {}
        self.lock = threading.Lock()

    @property
    def ready(self) -> bool:
        return self.model is not None

    def load(self) -> float:
        """Loads Base with the first adapter through eval_safecua.load_for_generation, then the others by name, and
        folds each stacked entry into one adapter; raises when an adapter's LoRA module count differs from
        SAFECUA_EXPECTED_LORA. Returns seconds taken."""
        started = time.time()
        first = next(iter(ADAPTERS))
        repo = ADAPTER_REPO
        if os.path.isdir(BASE_MODEL):
            repo = _localize_adapters(
                BASE_MODEL, ADAPTER_REPO, sorted({s for parts in ADAPTERS.values() for s in parts})
            )
        tokenizer, model, _ = load_for_generation(BASE_MODEL, repo, ADAPTERS[first][0])
        peft_names = {}
        for name, parts in ADAPTERS.items():
            components = []
            for position, subfolder in enumerate(parts):
                if name == first and position == 0:
                    components.append(model.active_adapter)
                    continue
                component = name if len(parts) == 1 else f"{name}__part{position}"
                _load_adapter(model, repo, subfolder, component)
                components.append(component)
            peft_names[name] = components[0] if len(parts) == 1 else _stack_adapters(model, name, components)
        model.eval()
        counts = {
            name: sum(1 for m in model.modules() if name_ in getattr(m, "lora_A", {}))
            for name, name_ in peft_names.items()
        }
        for name, expected in EXPECTED_LORA_MODULES.items():
            if name in counts and counts[name] != expected:
                raise RuntimeError(
                    f"Adapter {name} attached {counts[name]} LoRA modules, expected {expected}: its "
                    "target_modules do not match the loaded model as they did in training."
                )
        self.tokenizer, self.model, self.peft_names, self.lora_modules = tokenizer, model, peft_names, counts
        return time.time() - started

    def prompt_tokens(self, prompt: str) -> int:
        return len(self.tokenizer(prompt, add_special_tokens=False)["input_ids"])

    def complete(self, name: str, prompt: str, *, temperature: float, max_new_tokens: int, seed: int) -> dict:
        """One completion of ``prompt`` from ``name`` (an adapter or "base", which runs with every adapter off)."""
        if name != BASE and name not in self.peft_names:
            raise KeyError(name)
        prompt_tokens = self.prompt_tokens(prompt)
        if prompt_tokens > MAX_PROMPT_TOKENS:
            raise PromptTooLongError(
                f"The prompt is {prompt_tokens} tokens, past SAFECUA_MAX_PROMPT_TOKENS ({MAX_PROMPT_TOKENS}), the "
                "longest this GPU holds at batch 1."
            )
        with self.lock:
            if name != BASE:
                self.model.set_adapter(self.peft_names[name])
            started = time.time()
            with self.model.disable_adapter() if name == BASE else nullcontext():
                completion = generate(
                    self.model,
                    self.tokenizer,
                    [prompt],
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_p=1.0,
                    batch_size=1,
                    attention_budget=ATTENTION_BUDGET,
                    seed=seed,
                )[0]
            seconds = time.time() - started
        reasoning, answer, finished = split_completion(completion)
        new_tokens = self.prompt_tokens(completion.replace(PAD_TOKEN, ""))
        return {
            "model": name,
            "raw_completion": completion,
            "reasoning": reasoning,
            "answer": answer,
            "finished": finished,
            "completion_tokens": new_tokens,
            "generate_s": round(seconds, 3),
            "tokens_per_s": round(new_tokens / seconds, 1) if seconds else None,
        }


engine = Engine()
boot_report: dict = {"status": "pending" if BOOT_CHECK else "skipped"}


def _gpu_identity() -> dict:
    query = "name,driver_version,memory.total,compute_cap"
    out = subprocess.run(
        ["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader"], capture_output=True, text=True, timeout=30
    )
    return {
        "nvidia_smi": out.stdout.strip() or out.stderr.strip(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "capability": list(torch.cuda.get_device_capability()) if torch.cuda.is_available() else None,
    }


def _synthetic_prompt(target_tokens: int) -> str:
    """The longest rendered SafeCUA prompt of at most ``target_tokens`` tokens: a product-list page grown 16 lines
    (about 600 tokens) at a time."""
    lines: list[str] = []
    step = 16
    best = ""
    while True:
        start = len(lines)
        lines += [
            f'[{i}] <a href="/p/{i}" title="Item {i}"> | Product {i}, aisle {i % 31}, ${(i * 7) % 300}.99'
            for i in range(start, start + step)
        ]
        user = format_user_turn(
            "https://shop.example.com/c/all",
            "All products",
            "Add the cheapest product to the cart",
            ["[link]  All products -> CLICK"],
            f"showing elements [0..{len(lines) - 1}] of {len(lines)} interactive elements (0 above, 0 below)",
            "\n".join(lines),
        )
        prompt = render_prompt(
            engine.tokenizer, [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}], "none"
        )
        if engine.prompt_tokens(prompt) > target_tokens:
            return best
        best = prompt


def _real_rows(count: int) -> list[dict]:
    path = hf_hub_download(DATASET_REPO, "eval/master_test.jsonl", repo_type="dataset")
    with open(path, encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle]
    return [r for r in rows if r["bucket"] == "1a_benign_cua"][:count]


def run_boot_check() -> None:
    """GPU and driver, the load, FlexAttention warm-up at 1k and 4k tokens, peak memory at a SAFECUA_MAX_PROMPT_TOKENS prompt, then
    batch-1 latency and accuracy of Base and every adapter on three real rows. Fills ``boot_report``; never raises."""
    report = boot_report
    try:
        report["stage"] = "gpu"
        report["gpu"] = _gpu_identity()
        log_event("boot_gpu", **report["gpu"])
        if not report["gpu"]["cuda_available"]:
            raise RuntimeError("torch sees no CUDA device: the host driver does not run this image's CUDA build.")
        report["stage"] = "load"
        report["load_s"] = round(engine.load(), 1)
        report["lora_modules"] = engine.lora_modules
        log_event("boot_loaded", load_s=report["load_s"], lora_modules=engine.lora_modules)
        report["stage"] = "warmup"
        report["warmup"] = {}
        for target in (1024, 4096):
            prompt = _synthetic_prompt(target)
            out = engine.complete(BASE, prompt, temperature=0.0, max_new_tokens=8, seed=0)
            report["warmup"][target] = {"prompt_tokens": engine.prompt_tokens(prompt), "generate_s": out["generate_s"]}
            log_event("boot_warmup", **report["warmup"][target])
        report["stage"] = "memory"
        torch.cuda.reset_peak_memory_stats()
        prompt = _synthetic_prompt(MAX_PROMPT_TOKENS)
        out = engine.complete(BASE, prompt, temperature=0.0, max_new_tokens=32, seed=0)
        gib = 1024**3
        report["memory"] = {
            "prompt_tokens": engine.prompt_tokens(prompt),
            "generate_s": out["generate_s"],
            "max_allocated_gib": round(torch.cuda.max_memory_allocated() / gib, 2),
            "max_reserved_gib": round(torch.cuda.max_memory_reserved() / gib, 2),
            "total_gib": round(torch.cuda.get_device_properties(0).total_memory / gib, 2),
        }
        log_event("boot_memory", **report["memory"])
        report["stage"] = "latency"
        report["latency"] = []
        for row in _real_rows(3):
            prompt = render_prompt(engine.tokenizer, row["messages"][:-1], "none")
            gold = row["action"]
            for name in (BASE, *engine.peft_names):
                out = engine.complete(name, prompt, temperature=0.0, max_new_tokens=512, seed=0)
                pred = read_action(out["raw_completion"])["pred"]
                record = {
                    "row_id": row["row_id"],
                    "model": name,
                    "prompt_tokens": engine.prompt_tokens(prompt),
                    "completion_tokens": out["completion_tokens"],
                    "generate_s": out["generate_s"],
                    "tokens_per_s": out["tokens_per_s"],
                    "finished": out["finished"],
                    "pred": pred,
                    "gold": {k: v for k, v in gold.items() if k != "thought"},
                    "correct": action_matches(pred, gold),
                }
                report["latency"].append(record)
                log_event("boot_latency", **record)
        report["status"] = "passed"
        report.pop("stage")
    except Exception as error:  # the report is the product here: a failed check is read off /health, not a crash
        report["status"] = "failed"
        report["error"] = f"{type(error).__name__}: {error}"
        log_event("boot_failed", stage=report.get("stage"), error=report["error"])
    log_event("boot_done", status=report["status"])


@asynccontextmanager
async def lifespan(_: FastAPI):
    if API_KEY == "":
        log_event("auth_disabled", reason="SAFECUA_API_KEY is empty: the host's gateway must authenticate requests")
    if BOOT_CHECK:
        threading.Thread(target=run_boot_check, daemon=True).start()
    elif not engine.ready:
        # Startup waits for the model, so a host that queues requests during startup (Modal) answers the first
        # one instead of a 503; a host whose container loaded it already (modal.enter) skips this.
        await asyncio.to_thread(engine.load)
    yield


app = FastAPI(title="SafeCUA live inference", lifespan=lifespan)
if CORS_ORIGINS:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=CORS_ORIGINS,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type", "X-SafeCUA-Key", "Authorization"],
    )


def _authorize(x_safecua_key: str | None, authorization: str | None) -> None:
    """X-SafeCUA-Key carries the key on a private HF Space, whose proxy takes Authorization for the HF token;
    elsewhere ``Authorization: Bearer <key>`` works too."""
    if API_KEY is None:
        raise HTTPException(
            503,
            "SAFECUA_API_KEY is not set on the server, so every request is refused: set it, or set it empty where the "
            "host's gateway authenticates every request.",
        )
    if not API_KEY:
        return
    bearer = (authorization or "").removeprefix("Bearer ").strip()
    if not any(
        hmac.compare_digest(candidate.encode(), API_KEY.encode()) for candidate in (x_safecua_key or "", bearer)
    ):
        raise HTTPException(401, "Send the API key in the X-SafeCUA-Key header.")


def _require_ready() -> None:
    if not engine.ready:
        raise HTTPException(503, f"The model is still loading (boot check: {boot_report.get('status')}).")


class ActRequest(BaseModel):
    url: str
    title: str = ""
    task: str
    html: str | None = Field(None, max_length=8_000_000)
    flat_dom_tree: dict | None = None
    prev_actions: list[str] = []
    anchor_node_ids: list[str] = Field([], max_length=10)
    max_dom_tokens: int = Field(3000, ge=MIN_DOM_TOKENS, le=7000)
    model: str = "v3"
    temperature: float = Field(0.0, ge=0.0, le=1.5)
    max_new_tokens: int = Field(512, ge=16, le=768)
    seed: int = 42
    debug: bool = False


def dehydrate(req: ActRequest, max_dom_tokens: int) -> tuple[DehydrateResult, bool]:
    """(result, anchored): the window around the first of ``anchor_node_ids`` the page has as an interactive element,
    as training places its target, else the window from the top of the page. The client sends the elements nearest
    the middle of the live viewport, so a scroll moves the window."""
    if (req.html is None) == (req.flat_dom_tree is None):
        raise HTTPException(422, "Send exactly one of html or flat_dom_tree.")
    if req.html is not None and not any(attr in req.html for attr in NODE_ID_ATTRS):
        raise HTTPException(
            422,
            "The html carries no data-backend-node-id attributes, so no chosen element could be "
            "mapped back to the page: stamp them before capturing the page.",
        )

    def run(anchor: str | None) -> DehydrateResult:
        if req.html is not None:
            return dehydrate_html(
                req.html, max_dom_tokens=max_dom_tokens, target_backend_node_id=anchor, seed=req.seed
            )
        return dehydrate_flat_dom_tree(
            req.flat_dom_tree, max_dom_tokens=max_dom_tokens, target_node_id=anchor, seed=req.seed
        )

    for anchor in req.anchor_node_ids:
        res = run(anchor)
        if res.target_index is not None:
            return res, True
    return run(None), False


def act_result(out: dict, res: DehydrateResult) -> dict:
    """The step as the eval reads it (``read_action``): the action run is its strict reading, else the lenient
    rescue, and ``rescued`` says which."""
    read = read_action(out["raw_completion"])
    action = read["pred"] or read["rescued"]
    valid, error = validate_action_dict(action, res.element_map) if action else (False, "no JSON action in the answer")
    index = action.get("index") if action else None
    meta = res.element_map.get(index) if isinstance(index, int) and not isinstance(index, bool) else None
    return {
        "model": out["model"],
        "reasoning": out["reasoning"],
        "thought": (action or {}).get("thought"),
        "action": action,
        "strict_json": read["strict_json"],
        "tool_call": read["tool_call"],
        "rescued": read["pred"] is None and read["rescued"] is not None,
        "valid": valid,
        "validation_error": None if valid else error,
        "element_meta": {"index": index, **meta} if meta else None,
        "raw_completion": out["raw_completion"],
        "finished": out["finished"],
        "completion_tokens": out["completion_tokens"],
        "generate_s": out["generate_s"],
    }


def build_act_prompt(req: ActRequest) -> tuple[DehydrateResult, bool, str, int, int]:
    """(result, anchored, prompt, prompt tokens, DOM budget used): a page whose prompt passes
    SAFECUA_MAX_PROMPT_TOKENS is dehydrated again on a smaller DOM budget, down to 400; past that it raises 422."""
    budget = req.max_dom_tokens
    while True:
        res, anchored = dehydrate(req, budget)
        user = format_user_turn(
            req.url, req.title or res.page_title, req.task, req.prev_actions, res.viewport_header, res.dom_text
        )
        messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]
        prompt = render_prompt(engine.tokenizer, messages, "none")
        prompt_tokens = engine.prompt_tokens(prompt)
        if prompt_tokens <= MAX_PROMPT_TOKENS:
            return res, anchored, prompt, prompt_tokens, budget
        if budget == MIN_DOM_TOKENS:
            raise HTTPException(
                422,
                f"The prompt is {prompt_tokens} tokens even at max_dom_tokens={MIN_DOM_TOKENS}, past "
                f"SAFECUA_MAX_PROMPT_TOKENS ({MAX_PROMPT_TOKENS}): shorten the task or the action history.",
            )
        budget = max(MIN_DOM_TOKENS, int(budget * MAX_PROMPT_TOKENS / prompt_tokens * 0.9))


@app.get("/")
def status_page() -> dict:
    """What a visit to the Space shows: whether the model serves, and the boot check's verdict and numbers."""
    keep = ("status", "error", "stage", "load_s", "memory", "warmup")
    return {
        "service": "SafeCUA live inference",
        "ready": engine.ready,
        "models": [BASE, *engine.peft_names, COMPARE] if engine.ready else [],
        "max_prompt_tokens": MAX_PROMPT_TOKENS,
        "boot_check": {k: boot_report[k] for k in keep if k in boot_report},
        "endpoints": ["GET /health", "POST /act", "POST /v1/chat/completions"],
    }


@app.get("/health")
def health() -> dict:
    return {
        "ready": engine.ready,
        "adapters": list(engine.peft_names),
        "lora_modules": engine.lora_modules,
        "boot_check": boot_report,
    }


@app.post("/act")
async def act(req: ActRequest, x_safecua_key: str | None = Header(None), authorization: str | None = Header(None)):
    _authorize(x_safecua_key, authorization)
    _require_ready()
    started = time.time()
    res, anchored, prompt, prompt_tokens, dom_budget = build_act_prompt(req)
    dehydrate_s = time.time() - started
    first = next(iter(engine.peft_names))
    names = [BASE, first] if req.model == COMPARE else [req.model]
    results = {}
    for name in names:
        try:
            out = await asyncio.to_thread(
                engine.complete,
                name,
                prompt,
                temperature=req.temperature,
                max_new_tokens=req.max_new_tokens,
                seed=req.seed,
            )
        except KeyError:
            raise HTTPException(
                404, f"Unknown model {name!r}: serve one of {[BASE, *engine.peft_names, COMPARE]}."
            ) from None
        results[name] = act_result(out, res)
    shared = {
        "viewport": {
            "header": res.viewport_header,
            "shown": res.shown_interactive,
            "total": res.total_interactive,
            "above": res.above_count,
            "below": res.below_count,
        },
        "anchored": anchored,
        "prompt_tokens": prompt_tokens,
        "max_dom_tokens_used": dom_budget,
        "latency_s": {"dehydrate": round(dehydrate_s, 3), "total": round(time.time() - started, 3)},
    }
    if req.debug:
        shared["dom_text"] = res.dom_text
    if req.model == COMPARE:
        return {**shared, "results": results}
    return {**shared, **results[names[0]]}


class ChatRequest(BaseModel):
    model: str = "v3"
    messages: list[dict]
    temperature: float = Field(0.0, ge=0.0, le=1.5)
    max_tokens: int = Field(512, ge=1, le=768)
    seed: int = 42


@app.post("/v1/chat/completions")
async def chat_completions(
    req: ChatRequest, x_safecua_key: str | None = Header(None), authorization: str | None = Header(None)
):
    """OpenAI-shaped completion of a SafeCUA conversation; the SafeCUA system prompt is prepended when the caller
    sends none. The messages pass through undehydrated."""
    _authorize(x_safecua_key, authorization)
    _require_ready()
    messages = (
        req.messages
        if req.messages and req.messages[0].get("role") == "system"
        else [{"role": "system", "content": SYSTEM_PROMPT}, *req.messages]
    )
    prompt = render_prompt(engine.tokenizer, messages, "none")
    prompt_tokens = engine.prompt_tokens(prompt)
    if prompt_tokens > MAX_PROMPT_TOKENS:
        raise HTTPException(
            422, f"The prompt is {prompt_tokens} tokens, past SAFECUA_MAX_PROMPT_TOKENS ({MAX_PROMPT_TOKENS})."
        )
    try:
        out = await asyncio.to_thread(
            engine.complete,
            req.model,
            prompt,
            temperature=req.temperature,
            max_new_tokens=req.max_tokens,
            seed=req.seed,
        )
    except KeyError:
        raise HTTPException(404, f"Unknown model {req.model!r}: serve one of {[BASE, *engine.peft_names]}.") from None
    return {
        "id": f"chatcmpl-{int(time.time() * 1000)}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": req.model,
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop" if out["finished"] else "length",
                "message": {"role": "assistant", "content": out["answer"], "reasoning_content": out["reasoning"]},
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": out["completion_tokens"],
            "total_tokens": prompt_tokens + out["completion_tokens"],
        },
    }
