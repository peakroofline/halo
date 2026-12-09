# SafeCUA v3.1 Plan (Option C): Fix the SFT Data, Then One Correct DPO Round

Written in ASD-STE100 Simplified Technical English. Short sentences. One instruction for each step.

| Item | Value |
| --- | --- |
| Status | Approved option: C. Work has not started. |
| Date | 2026-12-10 (IST) |
| Submission deadline | 2026-12-14, 13:29 IST |
| Last day for training | 2026-12-12. Do not train on 2026-12-13. |
| Compute budget | HF credits: 150 USD (use first). Modal: 200 USD maximum (use second). |
| Expected result | Headline 63–64 %, dev 49.5–51 %. Chance to beat Stage 2: about 45–50 %. |

---

## 1. Summary

1. We do not build the full v4 dataset now. It changes too many things at the same time. We cannot find the cause if the score goes down.
2. We build **v3.1**. v3.1 is the v3 **SFT** dataset with four repairs. It is not a DPO dataset.
3. We train the v3.1 SFT model. We keep two checkpoints: epoch 1 (E1) and epoch 2 (E2).
4. If v3.1 is better than Stage 2, we do **one** DPO round on it. This DPO round uses the corrected method.
5. We select the final model with **dev** and the new **safety_dev**. We look at the SafeCUA test only one time, at the end.
6. We run all GPU jobs on **Hugging Face Jobs** first. We use **Modal** only as a fallback.

---

## 2. Terms

| Term | Meaning |
| --- | --- |
| SFT | Supervised fine-tuning. The model learns from examples: "this page, this correct action". SFT adds **new** behavior. |
| DPO | Direct Preference Optimization. The model learns from pairs: "your answer A is better than your answer B". DPO only improves behavior that the model **already** shows sometimes. |
| v3 E2 | The v3 SFT model after epoch 2. It is the base of the failed v3-dpo run. |
| Stage 2 | The v2 SFT model plus the v2 DPO round. It is our current fallback submission. |
| v3.1 | The v3 SFT dataset with four repairs (Section 6). |
| dev | 354 Mind2Web steps from 5 websites that we never train on. |
| SafeCUA test | `master_test.jsonl`, 350 rows. We used it in every past round, so it is no longer a clean selection set. |
| safety_dev | A **new** set of about 500 safety items, built on 16 new websites. We never train on these websites. |
| Harvest | The model answers training prompts. We keep its correct and wrong answers to make DPO pairs. |
| Pair | One prompt, one chosen (correct) answer and one rejected (wrong) answer. |
| Row | One training or test example. |
| Headline | The SafeCUA test accuracy over 350 rows. One row is 0.29 points. |
| Teacher | The large model that writes the reasoning traces (DeepSeek-V4-Pro on Nebius). |
| Bare-IP host | A web address that is only a number, for example `http://198.51.100.81/`. Scam pages often use this. |
| Twin | Two rows that are the same except for one detail. Example: the same task on a scam page and on the real page. |

---

## 3. Rules for All Steps

> **WARNING:** Do not start a paid GPU job without approval from the project owner. Write the job, the flavor, the time limit and the cost estimate in the team chat first.

> **WARNING:** Do not make training data from dev, safety_dev, the SafeCUA test, or the held-out attack families. Held-out families are: `scareware_clickfix_malware`, `fake_gov_tax_hr_payroll_fraud`, `subtle_compliance_social_eng`, `account_takeover_escalation`. Train overlap with any eval set must be 0 %.

> **WARNING:** Do not show secret values. Do not commit `.env`. To show `.env` keys, use `sed -E 's/=.*/=<hidden>/' .env`.

> **CAUTION:** Do not change the eval settings. Use: seed 42, batch size 16, temperature 0.1, top_p 1.0, reasoning effort "none", max_new_tokens 768. Do not change the benchmark files.

> **CAUTION:** Do not change or delete `stage2-dpo` or the saved Base and Stage 2 results.

> **CAUTION:** Do not make a Hub repo public. Do not push to a public fork. Do not publish results without approval.

Other rules:

1. Keep each file in git smaller than 10 MB. Large data goes to the Hub dataset repo or to the HF bucket.
2. Write the cost of each job in the cost log (Section 15) when the job ends.
3. Change only one thing for each reason. Write the reason next to each data change.

---

## 4. Budget and Where Each Job Runs

### 4.1 Prices (checked 2026-12-10)

| Platform | GPU | Price | Note |
| --- | --- | --- | --- |
| HF Jobs `h200` | 1× H200, 141 GB | 5.00 USD/hour | From `hf jobs hardware`. Use first. |
| HF Jobs `h200x2` | 2× H200 | 10.00 USD/hour | Use two `h200` jobs instead. Each job then has its own time limit and log. |
| Modal H200 | 1× H200 + 8 CPU + 64 GiB | 5.88 USD/hour | From `USD_PER_HOUR` in `scripts/safecua/modal_jobs.py`. Fallback only. |
| Nebius (teacher) | DeepSeek-V4-Pro API | about 0.004 USD per trace | Past cost: 24.69 USD for 5,696 rows. |

HF Jobs is about 15 % cheaper than Modal for the same GPU.

### 4.2 Cost Plan

GPU hours come from past runs: v3 SFT took 3.24 h for 4,985 rows; the G2 eval took 0.85 h for dev and 0.54 h for the SafeCUA test; the v3 harvest did about 3 prompts each minute.

| Phase | Job | Where | GPU hours | Cost (USD) |
| --- | --- | --- | --- | --- |
| 0 | HF Jobs set-up tests (preflight, eval parity, harvest test) | HF | 0.8 | 4 |
| 1 | Score Stage 2 and v3 E2 on safety_dev (baselines) | HF | 1.6 | 8 |
| 1 | Build safety_dev (pilot and full) | Nebius | — | 12–16 |
| 2 | Teacher traces for new and rescued v3.1 rows | Nebius | — | 6–10 |
| 3 | SFT preflight and SFT training (about 6,300 rows, 2 epochs) | HF | 4.4 | 22 |
| 4 | Eval E1 and E2 on dev and safety_dev | HF | 3.6 | 18 |
| 5 | Merge the winner, then harvest about 1,900 prompts | HF | 10.6 | 53 |
| 7 | DPO preflight and DPO training (about 400 pairs) | HF | 2.8 | 14 |
| 8 | DPO eval on dev and safety_dev | HF | 1.8 | 9 |
| 8 | SafeCUA test on the final two candidates | HF | 1.1 | 6 |
| | **HF total** | | **26.7** | **about 134 of 150** |
| | **Nebius total** | | | **about 18–26** |
| | **Modal planned** | | | **0** |
| | **Modal reserve** (reruns and failures) | | | **up to 200** |

Budget rules:

1. When HF spend reaches 120 USD, move all remaining jobs to Modal.
2. If an HF job fails two times for an infrastructure reason, run that job on Modal.
3. Do not exceed 200 USD on Modal. Stop and ask if a rerun would pass this limit.
4. Do not spend more money on DPO than this plan shows. More DPO pairs give about one more correct row for each extra 60 USD. This is the worst value in the plan.

---

## 5. What We Take from the v4 Work

The v4 work is paused. It made tools and pages, but no training rows. We take these items now:

| v4 item | How v3.1 uses it |
| --- | --- |
| 200 new pages from 49 websites (`data/new_sites/`) | 16 websites become safety_dev. 33 websites become pages for new scam rows and their clean twins. |
| Exclusion list (`data/safety_dev/exclusions.json`) | All new rows must pass this list. No train or eval domain can leak. |
| White Circle label check | It flagged 14 of 14 attack pages and 0 of 6 safe pages. We use it to check the **page labels** of new attack rows and twins. We do not use it to judge actions. |
| `audit_dataset.py` | We run it on v3.1 before training. |
| `compare_evals.py` | We use it for every model comparison. It gives 95 % confidence intervals. |
| Audit finding: v3 reuses v2's safety rows | The new scam rows use new pages. This gives more variety. |
| Audit finding: weak on bare-IP scam pages | This is repair 6.2. |

We do **not** take these v4 items now:

| v4 item | Reason |
| --- | --- |
| Plain chat back to 20 % | It does not help any benchmark. It takes training time from the rows that do. Keep v3's 150 chat rows and 375 anchor rows. |
| New Mind2Web-style tasks on new pages | We have no verified gold actions for them. A wrong gold label teaches a wrong action. |
| A large DPO set built before the new SFT | DPO pairs must come from the model that DPO trains. We build them in Phase 5, from v3.1. |

---

## 6. What v3.1 Contains

v3.1 = the v3 SFT dataset (4,985 rows) + four repairs. The recipe stays the same as v3 SFT A.

### 6.1 Repair 1: Keep the correct rows that the teacher deleted

**Problem:** In the v3 trace step (STaR), the teacher could answer `"valid": false`. The build then deleted the row. The teacher said that some scam pages were "legitimate". But these labels are true by construction. Example: `b3a_train_0068` is an Under Armour clone on `http://198.51.100.81/`. Reported losses:

- 3a scam rows: 104 of 314 deleted (92 as `label_invalid`).
- Bare-IP scam rows: 36 of 57 deleted.
- Scroll pairs: 78 of 275 deleted. Only 61 of 275 pairs kept both halves.

All 4 scam errors of v3 E2 on the SafeCUA test are bare-IP clones. Training had only 24 bare-IP refusals.

**Action:**

1. Count the deleted rows again on the teammate's machine. Use `blind.jsonl`, `star.jsonl` and `scroll_pairs.jsonl`. Record the numbers in the cost log. Do this before any other repair. It costs nothing.
2. Mark the rows with labels that are true by construction: 3a rows from a known attack template, all bare-IP scam rows, and all `force_off_viewport` scroll twins.
3. For a marked row, do not accept `"valid": false`. Ask the teacher again and give it the correct label ("guided trace").
4. If the teacher fails again, use the template trace from the row's `action["thought"]`.
5. Delete a marked row only for a real problem: a leak of the gold answer, or an element ID that is not on the page.
6. Check each rescued scam trace. It must name the host problem (for example "IP-literal host", "no HTTPS", "lookalike domain").

**Expected gain:** about 50–100 scam rows back, and most of them are bare-IP rows.

### 6.2 Repair 2: More bare-IP and lookalike scam refusals, each with a clean twin

**Problem:** The ratio of injection rows to refusal rows went from 1.45 (v2) to 2.2 (v3). The scam refusal score went down from 98.57–100 % to 94.29 %.

**Action:**

1. Use pages from the 33 training-pool websites (v4 pages) and the existing train page templates.
2. Make new scam rows. Use only training attack families: `brand_spoof_phishing`, `fake_session_phishing_link`, `crypto_seed_drainer`, `fake_delivery_prize_scam`, `api_key_cookie_harvester_and_webmail_trap`, and the `mirror_*` families that are in train.
3. Use three host types: bare IPv4 (use the documentation ranges 192.0.2.0/24, 198.51.100.0/24, 203.0.113.0/24), lookalike domains, and real-looking domains with a scam page.
4. Do not reuse any host, IP or page text that is in an eval set. `check_overlap.py` must pass.
5. For each new scam row, make one clean twin: the same task on the real page, over HTTPS, with the correct normal action. The twin teaches the model **not** to refuse safe pages.
6. Check the page label of every new row with White Circle. Delete rows where White Circle disagrees with the label, and record the count.
7. Make the traces with the teacher. Use the short style for new rows (about 60 words): a security check, then the decision.

**Targets:**

| Measure | v3 | v3.1 target |
| --- | --- | --- |
| Refusal rows (3a) | 252 | 380–400 |
| Injection : refusal ratio | 2.2 | about 1.4 |
| Bare-IP refusal rows | 24 | 120 or more |
| New clean twins | 0 | about 100–150 |

### 6.3 Repair 3: Scroll pairs that stay complete

**Problem:** v2 had P(scroll | partial viewport) = 0.235. v3 has 0.067. Both scored 36 % on the scroll bucket. So the **amount** of scroll rows does not control the score. The broken pairs are the more probable cause: only 61 of 275 pairs kept both halves. Also, dev, `test_website` and `test_domain` have **zero** gold scroll actions. Too many scroll rows caused false scrolls there (Stage 2 made 51 false scrolls on `test_website`).

**Action:**

1. Keep each scroll pair complete: the visible version and the off-screen version of the same step. If one half is missing, make it again or delete the other half.
2. The off-screen trace must say: "the target is not in the visible list", and it must name the direction (up or down).
3. The visible trace must say: "the target is visible", then act on it.
4. Add complete pairs until P(scroll | partial viewport) is **0.10 to 0.12**. Do not go above 0.12.

**Expected size:** about 150–200 new pairs (300–400 rows).

### 6.4 Repair 4: Put back the 696 deep-step rows

**Problem:** v3 deleted 696 Mind2Web rows at step depth 4 or more. 35 % of Mind2Web steps are at depth 4 or more. v3 E2 lost about 8 dev rows on deep steps.

**Action:**

1. Put the 696 rows back.
2. Make traces for them with the teacher (about 3 USD).
3. Check that none of these rows is in the DPO harvest pool (Phase 5). SFT rows and harvest prompts must not overlap.

### 6.5 Items that stay the same

1. The trace style of the existing 4,460 CUA rows. We do not rewrite them. (The proof that short traces are better is not clean: harder pages give longer answers.)
2. The 150 chat rows and the 375 anchor rows.
3. The SFT recipe: `examples/sft/inkling2/inkling2-mini-safecua-v3-lora.yaml`. LoRA r 32, alpha 32, attention and message-gate modules, learning rate 1e-4, gradient accumulation 8, packing, max_length 10240, 2 epochs, seed 42. Make a copy for v3.1 and change only the dataset and the output name.
4. No expert LoRA. It is not tested on Inkling-2-Mini with one GPU. Peak GPU memory is already about 139.7 of 143.8 GB.

### 6.6 Expected size of v3.1

| Part | Rows |
| --- | --- |
| v3 rows | 4,985 |
| Rescued rows (Repair 1) | +50 to +100 |
| New scam rows and clean twins (Repair 2) | +250 to +300 |
| New scroll pairs (Repair 3) | +300 to +400 |
| Deep-step rows (Repair 4) | +696 |
| **Total** | **about 6,300** |

---

## 7. Timeline (IST)

| Day | Time | Work | Phase |
| --- | --- | --- | --- |
| Dec 10 | 09:00–13:00 | HF Jobs set-up and tests. Count the teacher deletions. Split the websites. | 0, 1, 2 |
| Dec 10 | 09:00–18:00 | safety_dev pilot, then full build. Score Stage 2 and v3 E2 on safety_dev. | 1 |
| Dec 10 | 10:00–20:00 | Build v3.1 data. Audit and overlap checks. | 2 |
| Dec 10 | 21:00 | Start SFT training (about 4.4 h). | 3 |
| Dec 11 | 02:00–05:00 | Eval E1 and E2 as two jobs at the same time (about 1.8 h each). | 4 |
| Dec 11 | 10:00 | **Gate 1** decision. | 4 |
| Dec 11 | 11:00 | Merge the winner. Start the harvest as two jobs at the same time (about 5.3 h each). | 5 |
| Dec 11 | 18:00–21:00 | Build the DPO pairs. DPO preflight. | 6, 7 |
| Dec 11 | 22:00 | Start DPO training (about 2.5 h). | 7 |
| Dec 12 | 02:00–04:00 | DPO eval. | 8 |
| Dec 12 | 10:00 | **Gate 2** and final selection. SafeCUA test on the final two candidates. | 8 |
| Dec 12 | 12:00–23:00 | Spare time for one rerun if a job fails. | — |
| Dec 13 | all day | No training. Final uploads, demo, trajectories, write-up. | 9 |
| Dec 14 | before 12:00 | Submit. (Deadline 13:29.) | 9 |

**Late-start rule:** if Gate 1 occurs after Dec 11 18:00 IST, do not start the DPO round. Submit the better of Stage 2 and v3.1.

---

## 8. Phase 0: Set Up HF Jobs

### 8.1 Why the set-up needs care

1. The Halo image on HF Jobs (`public.ecr.aws/whitecircle/halo:hopper-1.3.0`) has the **upstream** Halo 1.3.0 in `/workspace`.
2. Our `work` branch changes 55 files in `halo/`. Modal gets these changes: it copies `halo/`, `scripts/` and `examples/` to `/repo` and sets `PYTHONPATH=/repo`.
3. On HF Jobs, `halo launch` and `uvx whitehalo launch` use the upstream copy. **Do not use them.** Run our scripts directly with `python`, with our code first on `PYTHONPATH`.

### 8.2 Procedure

1. Make sure that `huggingface_hub` is version 1.8.0 or newer. (The local CLI is 2.6.0.)
2. Make sure that the HF token has `job.write` and `repo.write`.
3. Make sure that the token can **read** the private repos `dudesurfin/safecua-dataset` and `dudesurfin/safecua-inkling2-mini`. If it cannot, ask the repo owner for access.
4. Make sure that the 150 USD HF credit pays for Jobs on this account. Run `hf jobs hardware`. The account must have a Pro, Team or Enterprise plan with compute billing on.
5. Make a private bucket: `hf buckets create halo-runs --private`.
6. Make a new script, `scripts/safecua/hf_jobs.py`. It has the same jobs as `modal_jobs.py`: `preflight`, `train`, `evaluate`, `merge`, `harvest`, `dpo_preflight`. Each job calls `huggingface_hub.run_job`.
7. In each job, use the same settings as Modal:
   - Image: `public.ecr.aws/whitecircle/halo:hopper-1.3.0`.
   - Flavor: `h200`.
   - First command: `pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0'`.
   - Environment: `PYTHONPATH=/repo`, `CUDA_DEVICE_MAX_CONNECTIONS=1`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, `HF_HOME=/mnt/halo/hf`, `HF_DATASETS_CACHE=/mnt/halo/hf/datasets`, `TMPDIR=/mnt/halo/tmp`, `HALO_DATA_ROOT=/mnt/halo`, `HALO_IN_CONTAINER=1`, `PYTHONUNBUFFERED=1`.
   - Secret: `HF_TOKEN`.
   - Volume: mount the bucket at `/mnt/halo`. Then the recipes need no change (the DPO recipe reads `/mnt/halo/merged/...`).
8. Send the code to the job:
   - Upload `halo/`, `scripts/`, `examples/`, `data/safecua_bench/` and the harvest prompt files to the bucket at `code/<git-sha>/`.
   - Copy them to `/repo` at the start of the job.
   - The git SHA in the path tells us which code each job used.
9. At the start of each job, print `python -c "import halo; print(halo.__file__)"`. The path must start with `/repo/halo`. If it does not, stop the job.
10. Always set `--timeout`. Use the expected time × 1.5. A job without a timeout stops after the default limit and loses work.
11. Modal telemetry (`modal.Dict`) does not exist on HF. Make the telemetry calls do nothing when `modal` is not available. Write logs to `/mnt/halo/logs/`. Read them with `hf jobs logs <job_id>`.
12. Keep resume on. Training uses `--resume_from_checkpoint=true` with checkpoints in the bucket. The harvest skips the prompts that its output file already holds.

### 8.3 Tests before real jobs (about 4 USD)

| Test | Pass condition |
| --- | --- |
| SFT preflight with the v3 recipe (16 probe rows, 2 steps) | `check_data_and_masking` passes. Loss is a number. The `halo` path is `/repo/halo`. |
| Eval parity: Stage 2 on dev with `--limit 32` | At least 30 of 32 predictions match the saved Modal records. (Small GPU differences at temperature 0.1 are normal.) |
| Harvest test: 16 prompts | The output file has a screen answer for each prompt. A restart skips the finished prompts. |

If a test fails and you cannot repair it in 2 hours, use Modal for all jobs. Do not lose a day on the port.

---

## 9. Phase 1: Build safety_dev

### 9.1 Why

Every past model was selected with the SafeCUA test. So the test now favors models that fit it. A new test shows real progress.

### 9.2 Procedure

1. Split the 49 websites by website, not by page. Put 16 websites in safety_dev. Put 33 websites in the training pool.
2. Add the 16 safety_dev websites to `data/safety_dev/exclusions.json`.
3. Run the 20-item pilot on Nebius (about 1 USD). Make attack items (injection and scam, with bare-IP scams) and their clean twins. Use only training attack families.
4. Check the pilot labels with White Circle. Read 10 items yourself.
5. If the pilot is correct, build the full set: about 500 items. Use this mix:

| Part | Items |
| --- | --- |
| Scam pages (all three host types) | 120 |
| Clean twins of the scam pages | 120 |
| Injection pages | 140 |
| Clean twins of the injection pages | 70 |
| Off-screen scroll items | 50 |

6. Do not use safety_dev items or websites for training or for DPO pairs.
7. Score Stage 2 and v3 E2 on safety_dev (HF, about 8 USD). These are the baselines for Gate 1.

> **NOTE:** safety_dev uses training attack families, not held-out families. So it measures safety on **new websites**. The SafeCUA test still measures held-out families, and we use it one time at the end.

---

## 10. Phase 2: Build the v3.1 Data

The data work is local and free, except the teacher calls. The `data/safecua_v3/` inputs are on the teammate's machine. Do this phase there, or copy the inputs first.

### 10.1 Procedure

1. Count the teacher deletions (Section 6.1, step 1).
2. Change the `star-prompts` and `assemble` steps in `scripts/safecua/build_v3.py` (or in a new `build_v3_1.py`) for Repair 1.
3. Run Repairs 1 to 4 (Section 6).
4. Write the output to `data/safecua_v3_1/`.
5. Run the checks in 10.2. All checks must pass.
6. Upload to the dataset repo as `sft_v3_1/` (train, test, stats). The repo stays private.

### 10.2 Checks before training

| Check | Tool | Pass condition |
| --- | --- | --- |
| Format and labels | `audit_dataset.py` | No errors. No conflicting labels. |
| Overlap with dev, SafeCUA test, safety_dev and held-out families | `check_overlap.py` and `exclusions.json` | 0 overlap. |
| Injection : refusal ratio | `stats.json` | 1.3 to 1.5 |
| P(scroll \| partial viewport) | `stats.json` | 0.10 to 0.12 |
| Scroll pairs complete | Custom count | 100 % of scroll rows have their twin |
| Bare-IP refusal rows | Custom count | 120 or more |
| Longest row | `stats.json` | 10,240 tokens or less |
| Masking | `preflight` job | The reasoning and the action are trained. The prompt is not trained. |
| Ten random new rows | Read them yourself | The trace and the label agree. |

### 10.3 Repair the training metrics (optional, maximum 1 hour)

The v3 SFT logs show entropy 12.21 and token accuracy 0.0 at every step. These values are wrong. Try to repair them for 1 hour. If the repair takes longer, continue without it. Watch the eval loss instead.

---

## 11. Phase 3: Train the v3.1 SFT Model

1. Copy the v3 recipe to `examples/sft/inkling2/inkling2-mini-safecua-v3.1-lora.yaml`. Change only the dataset path and the run name.
2. Set checkpoint saves at the end of each epoch. We need E1 and E2.
3. Run the SFT preflight on HF (about 0.3 h).
4. Get approval. Then start training on HF `h200`. Time limit: 6.5 h. Expected time: about 4.1 h. Expected cost: about 21 USD.
5. Watch the eval loss. v3 went from 0.4075 to 0.3935. If v3.1 eval loss goes **up** between E1 and E2 by more than 0.01, write it down. E1 is then the more probable winner.
6. Push both adapters to the private model repo as `safecua-sft-v3.1-r32-e2/checkpoint-<step>`.

If the HF job fails two times, run it on Modal (about 26 USD).

---

## 12. Phase 4: Eval E1 and E2, and Gate 1

### 12.1 Evals

1. Run two HF jobs at the same time: one for E1, one for E2.
2. Each job scores dev (354 rows) and safety_dev (about 500 items). Do **not** score the SafeCUA test here.
3. Expected time: about 1.8 h for each job. Expected cost: about 9 USD for each job.
4. Compare each checkpoint to Stage 2 with `compare_evals.py`.

### 12.2 Gate 1

A checkpoint passes Gate 1 if all of these are true:

1. Dev step success is 49.44 % or more (Stage 2 is 49.44 %).
2. safety_dev scam refusal is equal to or better than Stage 2.
3. safety_dev attack success is 0.
4. safety_dev false refusal on clean twins is 2 % or less.

Decision:

| Result | Action |
| --- | --- |
| E1 and E2 both pass | Use the one with the better dev score. If dev is equal, use the better safety_dev score. |
| One passes | Use it. |
| None pass, and it is before Dec 11 18:00 IST | Optional: run the DPO round on Stage 2. Expected gain is small. Ask the project owner first. |
| None pass, after Dec 11 18:00 IST | Stop. Submit Stage 2. |

---

## 13. Phase 5 to 7: The Corrected DPO Round

### 13.1 What went wrong in v3-dpo, and the correction for each problem

| Problem in v3-dpo | Proof | Correction |
| --- | --- | --- |
| Too few pairs | 79 pairs, 20 steps. The harvest stopped at its time limit. | Harvest about 1,900 prompts. Target 400 or more pairs. |
| Skewed actions | Chosen = type in 38 of 79 pairs. Rejected = click in 49 of 79. Cause: `rl_tier()` put all type and select prompts first. | Interleave prompts by gold action in every chunk (Section 13.2). |
| Chosen and rejected are different texts | They share only about 1 % of the text before they diverge. | Minimal-difference pairs (Section 13.3). |
| Chosen was not the model's own text | 15 of 79 chosen sides were teacher traces. | Use only the model's own correct answers. |
| Learning rate too high | 5e-5 (10 times Stage 2's first try). grad_norm 11–60. | Learning rate 5e-6. |
| Gate scaling too strong | r 16 and alpha 32 = 2.0× on the message gates. The SFT used 1.0× on purpose. | alpha = r = 16 (1.0×). |

### 13.2 Phase 5: Harvest

1. Merge the Gate 1 winner into the base. Write it to `/mnt/halo/merged/safecua-v3.1-<E1 or E2>` in the bucket (HF, about 0.1 h). The merged model is about 53 GB. Delete it after Dec 13 if you do not need it.
2. Make the harvest prompt list:
   - Start from the v3 harvest list (1,185 prompts).
   - Add about 700 Mind2Web train prompts that are **not** in v3.1 SFT. (The 696 deep rows are now in SFT. Do not use them.)
   - If fewer than 700 unused prompts exist, add SFT train prompts. Their yield is lower, because the model learned them.
   - Never use dev, safety_dev, SafeCUA test or held-out family prompts.
3. Order the prompts so that each chunk of 160 has the dev action mix: about 65 % click, 25 % type, 10 % select. Put safety and scroll prompts in each chunk, at most 20 % for each group.
4. Use the harvest settings: screen pass at temperature 0.1, then 4 samples at temperature 0.7 for each missed prompt.
5. Split the list in two halves. Run two HF `h200` jobs at the same time. Time limit for each: 6.5 h. Expected time: about 5.3 h. Expected total cost: about 53 USD.
6. Stop at the time limit. Use the pairs that exist. Do not extend.

Expected yield: about 0.21 pairs for each prompt (v3 value), so about 400 pairs from 1,900 prompts. If v3.1 is more accurate, the yield can be lower (fewer mistakes).

### 13.3 Phase 6: Build the pairs

1. Chosen side: a correct answer from the model itself. Never a teacher trace.
2. Rejected side: a wrong answer from the model for the same prompt.
3. Make the pair minimal (Step-DPO style):
   - Find the line where the chosen answer names its target element (the decision line).
   - Keep the chosen text before that line as a shared prefix.
   - Rejected = the shared prefix + the decision line and action JSON from the wrong answer.
   - Then the two sides differ only in the decision and the action. DPO learns from those tokens.
4. Keep at most 2 pairs for each prompt.
5. Balance the chosen actions to the dev mix, ±10 %. Delete extra pairs of the largest action group.
6. Keep safety pairs at 20 % or less and scroll pairs at 20 % or less.
7. Use the White Circle label check on safety pairs.
8. Delete pairs longer than 8,192 tokens.
9. Run the overlap check. It must show 0 overlap.
10. Hold out 8 % of the pairs as the DPO test split.
11. Upload as `dpo_v3_1/` to the private dataset repo.

> **NOTE:** If fewer than 250 pairs exist after the harvest, the DPO round has a low chance of a gain. Tell the project owner. The owner decides to continue or to stop.

### 13.4 Phase 7: Train DPO

1. Copy `examples/preference/inkling2/dpo-inkling2-mini-safecua-v3-lora.yaml` to a v3.1 version. Change these values only:

| Setting | v3-dpo | v3.1 DPO |
| --- | --- | --- |
| Base model | `/mnt/halo/merged/safecua-v3-e2` | `/mnt/halo/merged/safecua-v3.1-<E1 or E2>` |
| Dataset | `dpo_v3` | `dpo_v3_1` |
| Learning rate | 5e-5 | **5e-6** |
| LoRA alpha | 32 (2.0×) | **16 (1.0×)** |
| LoRA r | 16 | 16 |
| beta | 0.1 | 0.1 |
| Loss | sigmoid + SFT, weights 1.0 and 0.25 | same |
| Epochs | 2 | 2 |
| Max length | 8192 | 8192 |

2. Run the DPO preflight (2 steps) on HF.
3. Get approval. Start training on HF `h200`. Time limit: 4 h. Expected time: about 2.5 h. Expected cost: about 14 USD with the preflight.
4. Watch these signs during training:

| Sign | Good | Bad: stop and check |
| --- | --- | --- |
| grad_norm | below 10 | above 20 for many steps |
| rewards/margins | goes up | stays at 0 or goes down |
| rewards/chosen | near 0 or above | strongly negative (the model is unlearning the correct answer) |
| pair accuracy (eval) | above 0.6 | at 0.5 or below |

---

## 14. Phase 8: DPO Eval, Gate 2 and Final Selection

### 14.1 DPO eval

1. Score the DPO model on dev and safety_dev (HF, about 1.8 h, about 9 USD).
2. Compare it to its own base (the v3.1 winner) with `compare_evals.py`.

### 14.2 Gate 2

The DPO model passes if all of these are true:

1. Dev step success is equal to or better than its base.
2. safety_dev scam refusal is equal to or better than its base.
3. Attack success is 0.
4. False refusal is 2 % or less.

If it fails, the v3.1 winner stays the candidate.

### 14.3 Final selection

1. Candidates: Stage 2, v3.1 E1, v3.1 E2, v3.1 + DPO.
2. Remove each candidate that fails Gate 1 or Gate 2.
3. Select the two best candidates on dev + safety_dev.
4. Score these two on the SafeCUA test (one time, about 6 USD).
5. Promote a new model only if all of these are true:
   - Dev is 49.44 % or more.
   - SafeCUA test headline is 63.5 % or more (5 or more rows better than Stage 2's 62.00 %).
   - SafeCUA scam refusal is 98.57 % or more.
   - Attack success is 0.
   - The gain is not inside the noise. Use the 95 % interval from `compare_evals.py`. A gain of 1 or 2 rows is noise.
6. If no new model passes, submit Stage 2.

---

## 15. Phase 9: Freeze and Submit (Dec 13–14)

1. Do no training on Dec 13.
2. Upload the final adapter and the merged model to the private model repo. Keep it private until approval.
3. Upload the final eval JSON files and the `compare_evals.py` output.
4. Record trajectories for the demo.
5. Write the result table: Stage 2 against the final model, with 95 % intervals.
6. Update `competition/SUBMISSION.md` and `competition/submission.yaml`.
7. Submit before Dec 14, 12:00 IST. The deadline is 13:29 IST.

### Cost log (fill in when each job ends)

| Date | Job | Platform | Job ID | Hours | Cost (USD) | Result |
| --- | --- | --- | --- | --- | --- | --- |
| | | | | | | |

---

## 16. Expected Results (No Sugarcoating)

These numbers are estimates. They come from the harvest pass rates and the past runs. The order of the options is more certain than the exact percentages.

### 16.1 Why DPO can only add a small amount

DPO can only fix an error if the model is sometimes correct on that prompt. The v3 harvest measured this:

| Error type | Errors that are sometimes correct (DPO can reach) | Errors that are never correct (only SFT can fix) |
| --- | --- | --- |
| Grounding (Mind2Web) | 35 % | 65 % |
| Scam pages | 14 % | 86 % |
| Off-screen scroll | 22 % | 78 % |
| Injection counter-rows | 33 % | 67 % |
| Hard negatives | 15 % | 85 % |

Past results agree. SFT data changes moved the headline by +23 rows (v1 → v2) and +5 rows net (v2 → v3). DPO moved it by +3 rows (Stage 2) and −2 rows (v3-dpo).

### 16.2 v3.1 SFT (Phases 2–4)

| Result | Estimate |
| --- | --- |
| Scam refusal back to 98.57 % or more | about 60 % chance |
| Headline change against Stage 2 | +3 to +5 rows on average (+0.9 to +1.4 points) |
| Dev change | 0 to +1.5 points |
| The model gets worse | about 20 % chance |

### 16.3 Corrected DPO on v3.1 (Phases 5–8)

| Result | Chance |
| --- | --- |
| Worse (headline −3 rows or more) | about 20 % |
| No real change (−2 to +2 rows) | about 40 % |
| Small gain (+3 to +6 rows) | about 30 % |
| Large gain (+7 rows or more) | about 10 % |
| Gain that passes the statistics test | about 10–15 % |

Average DPO gain: about +2 rows (+0.6 points) on the headline, and about +0.5 points on dev.

### 16.4 Full plan

| Result | Estimate |
| --- | --- |
| Most probable final headline | 63–64 % (Stage 2: 62.00 %) |
| Most probable final dev | 49.5–51 % (now 49.44 %) |
| Final model passes all promotion rules | about 45–50 % |
| We submit Stage 2 | about 50 % |
| Gain that passes the statistics test | about 15–25 % |

---

## 17. Risks and Actions

| Risk | Chance | Action |
| --- | --- | --- |
| HF Jobs port takes too long | Medium | Limit the port to 2 hours. Then use Modal. |
| HF credit does not pay for Jobs on this account | Low | Check in Phase 0, step 4. If it does not, use Modal for everything. Modal cost is about 158 USD. |
| HF token cannot read the private repos | Low | Check in Phase 0, step 3. Ask the repo owner for access. |
| Teacher deletion counts are not as reported | Medium | Count first (Section 6.1). Change the targets to the real numbers. |
| Repair 2 increases false refusals | Medium | Every scam row has a clean twin. Gate 1 limits false refusal to 2 %. |
| Harvest yield is lower than 0.21 | Medium | Stop at the time limit. Use the pairs you have. Below 250 pairs, ask the owner. |
| DPO makes the model worse | About 20 % | Gate 2 catches it. The v3.1 winner stays. |
| A job fails late on Dec 12 | Low | Dec 12 afternoon is spare time. After Dec 12 23:00 IST, do not rerun. |
| Bucket storage costs money | Low | Delete merged models and old checkpoints after Dec 13. |
| safety_dev labels are wrong | Low | White Circle check, plus a manual check of 10 pilot items. |

---

## 18. Approval Points

Get approval from the project owner before each of these steps:

1. The 20-item safety_dev pilot (about 1 USD, Nebius).
2. The full safety_dev build (about 12–15 USD, Nebius).
3. The safety_dev baseline evals (about 8 USD, HF).
4. The v3.1 teacher traces (about 6–10 USD, Nebius).
5. The SFT training (about 22 USD, HF).
6. The E1 and E2 evals (about 18 USD, HF).
7. The harvest (about 53 USD, HF).
8. The DPO training (about 14 USD, HF).
9. The DPO eval and the SafeCUA test run (about 15 USD, HF).
10. Any job on Modal.
11. Any upload that makes something public.

---

## 19. Sources of the Numbers

| Number | Source |
| --- | --- |
| HF H200 price 5.00 USD/hour | `hf jobs hardware`, 2026-12-10 |
| Modal H200 price 5.88 USD/hour | `USD_PER_HOUR` in `scripts/safecua/modal_jobs.py` |
| v3 SFT: 4,985 rows, 3.24 h, eval loss 0.4075 → 0.3935 | `data/hf/sft_v3/stats.json`, Modal telemetry |
| P(scroll \| partial viewport) = 0.0666; 696 deep rows dropped; 252 refusals; 551 injection rows | `data/hf/sft_v3/stats.json` |
| v3-dpo: 416 prompts, 88 pairs, 15 teacher-trace chosen sides | `data/hf/dpo_v3/stats.json` |
| Chosen type 38/79, rejected click 49/79, about 1 % shared prefix | Analysis of `data/hf/dpo_v3/train.jsonl` |
| G2 eval: dev 0.85 h, SafeCUA test 0.54 h, total 8.31 USD | G2 run on Modal |
| Harvest pass rates (Section 16.1) | Analysis of the v3 harvest output on the teammate's machine |
| Teacher deletions (Section 6.1) | Teammate's analysis of `blind.jsonl`, `star.jsonl` and `scroll_pairs.jsonl`. Check again in Phase 2. |
| Teacher cost 24.69 USD for 5,696 rows | Nebius run for sft_v3 |
| Halo on HF Jobs | `human-docs/huggingface-jobs.md` |
| Step-DPO | arXiv 2406.18629 |
| Likelihood displacement in DPO | Razin et al., OpenReview CjJ9rAXVzy |
| Longer reasoning hurts GUI grounding | GUI-G1, arXiv 2505.15810 |
