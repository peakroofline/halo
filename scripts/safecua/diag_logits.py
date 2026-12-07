#!/usr/bin/env python
"""Runs scripts/training/sft.py unchanged with the SFT trainer's metrics hook wrapped: for the first micro-batches it
prints one "DIAG {...}" line with the returned loss, the cross-entropy recomputed from the returned logits and the
logits' statistics. Arguments are those of sft.py."""

import json
import runpy
import sys

import torch
import torch.nn.functional as F

import halo.trainers.sft as sft_trainer

LABEL_IGNORE_INDEX = -100
REPORTED_CALLS = 3
_original = sft_trainer._record_loss_metrics
_calls = [0]


@torch.no_grad()
def _logits_report(outputs, labels) -> dict:
    logits = getattr(outputs, "logits", None)
    loss = getattr(outputs, "loss", None)
    report = {"output_type": type(outputs).__name__, "loss": None if loss is None else float(loss),
              "logits": None if logits is None else {"shape": list(logits.shape), "dtype": str(logits.dtype),
                                                     "requires_grad": logits.requires_grad}}
    if logits is None or labels is None:
        return report
    shift_logits, shift_labels = logits[:, logits.size(1) - labels.size(1) : -1], labels[:, 1:]
    mask = shift_labels != LABEL_IGNORE_INDEX
    picked = shift_logits[mask]
    targets = shift_labels[mask]
    ce_sum, argmax_hits = 0.0, 0
    for start in range(0, picked.size(0), 1024):
        chunk = picked[start : start + 1024].float()
        ce_sum += float(F.cross_entropy(chunk, targets[start : start + 1024], reduction="sum"))
        argmax_hits += int((chunk.argmax(-1) == targets[start : start + 1024]).sum())
    sample = picked[: min(64, picked.size(0))].float()
    report["logits"] |= {
        "trained_tokens": int(mask.sum()),
        "ce_from_logits": ce_sum / max(int(mask.sum()), 1),
        "argmax_accuracy": argmax_hits / max(int(mask.sum()), 1),
        "min": float(sample.min()), "max": float(sample.max()), "mean": float(sample.mean()),
        "std_over_vocab_mean": float(sample.std(dim=-1).mean()),
        "all_equal_rows": int((sample.amax(-1) == sample.amin(-1)).sum()),
        "nonfinite": int((~torch.isfinite(sample)).sum()),
        "first_row_head": [round(float(v), 4) for v in sample[0, :8]],
    }
    return report


def _reporting_record_loss_metrics(metrics, outputs, inputs, labels, cp_shard, *, training):
    if _calls[0] < REPORTED_CALLS:
        _calls[0] += 1
        report = {"call": _calls[0], "training": training,
                  "input_keys": sorted(k for k in inputs if not k.startswith("_")),
                  **_logits_report(outputs, labels)}
        print("DIAG " + json.dumps(report), flush=True)
    return _original(metrics, outputs, inputs, labels, cp_shard, training=training)


sft_trainer._record_loss_metrics = _reporting_record_loss_metrics
sys.argv = ["scripts/training/sft.py", *sys.argv[1:]]
runpy.run_path("scripts/training/sft.py", run_name="__main__")
