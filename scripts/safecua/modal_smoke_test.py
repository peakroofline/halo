"""Minimal Modal H200 smoke test for Halo 1.3.0 + Inkling-2-Mini."""

from pathlib import Path

import modal

app = modal.App("safecua-halo-smoke")

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .run_commands(
        "pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0'"
    )
    .env(
        {
            "PYTHONPATH": "/workspace",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/mnt/halo/tmp",
            "HALO_DATA_ROOT": "/mnt/halo",
            "HALO_IN_CONTAINER": "1",
        }
    )
)

volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


@app.function(
    image=image,
    gpu="H200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=600,
)
def smoke_test() -> dict:
    import os
    import subprocess

    import torch
    import whitehalo as wh
    from huggingface_hub import HfApi

    for subdir in ("hf", "hf/datasets", "tmp", "checkpoints", "data"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)

    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 1)

    hf_user = HfApi(token=os.environ["HF_TOKEN"]).whoami()["name"]
    recipe_path = str(wh.example("examples/sft/inkling2/inkling2-mini-1gpu-lora.yaml"))
    halo_ver = subprocess.check_output(
        ["python3", "-c", "import importlib.metadata as m; print(m.version('whitehalo'))"],
        text=True,
    ).strip()

    volume.commit()
    return {
        "gpu": gpu_name,
        "vram_gb": vram_gb,
        "whitehalo": halo_ver,
        "hf_user": hf_user,
        "recipe_exists": Path(recipe_path).exists(),
        "recipe_path": recipe_path,
    }


@app.local_entrypoint()
def main() -> None:
    res = smoke_test.remote()
    print("SMOKE TEST PASSED:", res)
