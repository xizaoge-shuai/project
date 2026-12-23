# Independent baselines and supplementary ACL experiments

## Full independent matrix

On each dedicated AutoDL instance use the pinned `scripts/wait_model_then_run_acl_baselines.sh --resume-matrix REV [TAG]` from the project root. The launcher identifies one model from local output directories when TAG is omitted. It extracts the two Python modules from that revision, runs in the original project directory and appends to `outputs/logs/acl_matrix_v2/TAG.log`. The command returns after a short log preview. Use `--matrix-status REV [TAG]` for an on-disk check. Neither operation merges Git revisions. The queue takes a single-writer lock, waits for the shared run and engine to finish, then loads the model once. It never signals a process.

Each model has 35 independent cells. Each of Direct1, CoT1, SC8, BoN8 and width-4 beam search runs on GSM8K (1,319), SVAMP (300), ASDiv numeric (2,249), MATH500 (500), MathQA (500), BBH logical deduction five objects (100) and BBH formal fallacies (100). The matrix uses the original v2 prompts and generation settings with context 4,096, direct batch 8, and memory utilization 0.60 or 0.78 for DS14B. SC8 and BoN8 sample independently at seeds 42 and 142. The verifier scores all eight BoN candidates. Beam search uses the dedicated API when available and otherwise the original beam parameters. The recorded beam tokens describe the returned best path and exclude internal search expansions. P50 and P95 use batch-amortized times.

The queue validates the independent v2 JSONL records by method, dataset, model, ID, question, gold and candidate counts before reuse. A torn, non-JSON final line without a newline triggers a full backup next to the source and recovery of the valid prefix. Duplicate IDs or interior corruption flag the affected cell. Completed files and existing metrics are retained. Missing full summaries can be rebuilt without inference. Do not copy shared-pool or paired-budget outputs into these paths.

The first pass targets eight Direct1 and CoT1 questions and one for each expensive method across all seven datasets. The schedule then expands to 8, 50, 100, successive hundreds and the exact split sizes. Stages follow the same stable question ranking as the pilot, with separate generation. All stored IDs count toward the final split even when outside the current prefix. The command continues automatically through the full matrix.

- `outputs/predictions/independent_baselines_v2/TAG/` holds the independent predictions. Only verified full cells get summaries in `outputs/metrics/independent_baselines_v2/TAG/`.
- `outputs/acl_matrix_v2/TAG/DATASET/` contains selections and separate reports for matched prefixes and full splits. Paired metrics use CoT1 as reference, with changes, fixes, harms, parse and truncation diagnostics, paired bootstrap intervals and exact McNemar tests. Stages are nested. They are not independent replications.
- The additional offline ESC reports replay the archived consecutive-agreement rule on ordered SC8 candidates at windows 2, 3 and 4. A window must contain a nonempty unanimous answer. Otherwise the completed SC8 decision stands. Costs count stored prefix tokens without estimating latency. These reports do not add independent cells.
- `status.json` is a snapshot, while `--matrix-status` checks the live files. A failed cell is reported and other cells proceed. Only a final successful disk audit prints `[FULL MATRIX COMPLETE]`. A pilot's `[PLAN COMPLETE]` covers that pilot only.

## ACL shared-pool pilot

Run from the repository root on one dedicated Linux instance per model tag.
Use /usr/bin/python -u -m scripts.run_acl_shared --tag qwen7b, qwen3b, ds7b, or ds14b (one tag per command).
Use --replace-pid PID only to retire the specific original 7-dataset, 5-method watcher child on that host.
For a dedicated single-engine matrix, record the runner PID and the PID of its direct VLLM::EngineCore child with ps -eo pid,ppid,etime,args before switching. Add --replace-engine-pid ENGINE_PID to --replace-pid RUNNER_PID to retire that core as well. Both IDs are local to the original machine.
The command verifies the original runner command, working directory and child relationship before sending TERM. When the parent is already gone, the core must still belong to the project and point to the model-specific watcher log, or be reparented to PID 1 with matching HANDOFF and WAIT lines in outputs/logs/acl_shared_v1/TAG.log. Retain that log across retries.
After the matrix exits, the specified core receives TERM, followed by KILL only if the same process remains after 12 seconds. No other engine or worker is signaled. Omitting the engine option keeps the original runner-only behavior.
It waits up to 180 seconds for old engines and refuses to start on top of them.
Old files are read only. An interrupted write can leave an invalid final line in the old matrix. Inspect old_inventory.json before reusing it.

## Scope

- Qwen Instruct 3B and 7B. The same 100 qids per dataset in the pilot, sampled by sorting SHA256("acl-42/"+dataset+"/"+sample_id). Stages of 8, 50 and 100 are nested. No accuracy-based stopping. Pass --limit 0 to extend to the complete splits later.
- DeepSeek-R1-Distill-Qwen-7B. 50 paired MATH500 questions by default. Same prompts and seeds at 1024 and 8192 output tokens, T=0.6, top-p=0.95, three separate paths per cap. This isolates a budget change in a new protocol.
- DeepSeek 14B defaults to inventory only. Add `--ds14b-pilot` to enable the supplementary run below.
- --inventory checks old results without loading a model. --replay rebuilds reports from available complete stages with no vLLM dependency. Use --batch 1 for a smaller generation batch. Default is two questions per batch.
- Raw per-question JSON, selection manifests, decisions and metrics live in outputs/acl_shared_v1/TAG/. Retain the raw records, runtime and logs. Never pool independent-run records with this study. Do not change the weights, templates or tokenizer between resume attempts.

## DeepSeek 14B supplementary run

From the project root, run `/usr/bin/python -u -m scripts.run_acl_shared --tag ds14b --ds14b-pilot --batch 1 --limit 50` on the dedicated 14B machine. No other job is signaled. Generation uses 0.78 GPU memory utilization and 12,288 context tokens. The 8, 20 and 50 question stages are nested prefixes of the same ranked MATH500 IDs used by DS7B. Compare the 50-question qids_hash across hosts before comparing models. Each question uses seeds 42, 101 and 202 at both 1,024 and 8,192 output tokens. The primary metric is three-path plurality for each cap. Single-path mean and sample SD summarize those three seeds. A length stop on a corrected question is descriptive and does not establish causation.

The command first reads GSM8K independent v2 predictions. With `--inventory` it performs only this offline part. With `--replay` it also rebuilds complete MATH500 stages without starting a model. The offline phase checks unique IDs, questions, labels, completions, token totals and the original scores. A warning identifies any failed check and permits the independent MATH500 job to continue. Outputs are under `outputs/acl_shared_v1/ds14b/`.

- `gsm8k/summary_singles_1319.json` compares Direct1 and CoT1 over the complete split.
- `gsm8k/summary_paired_N.json` restricts all methods to the saved SC8 IDs. SC1/2/3/4/6/8 use ordered candidate prefixes and the original plurality rule. Only Direct1, CoT1 and SC8 have observed amortized times. The 200 resamples of 3, 4 or 6 draws without replacement measure variability conditional on the stored eight paths. This interrupted subset does not estimate the missing outcomes. The baseline for changes is CoT1, with a separate SC8 versus SC3 comparison.
- `math500/summary_N.json` compares budgets within the new chat protocol. Each complete question has a separate raw checkpoint. Rerunning the same invocation validates and skips completed questions. Keep these pilot results separate from historical GSM8K, full-split tables and PCE transfer results.

## Qwen protocol

Render the existing CoT prompt with the model chat template. Initial paths use seeds 42, 101, 202 and T=0.2, top-p=0.9, max_tokens=1024. Each extra group draws four outputs from a single seeded sampling request at T=0.8 and top-p=0.95. Caps are 256 for GSM8K, 384 for SVAMP/ASDiv, 768 for MathQA and 1024 for MATH500. Seeds 303, 404 and 505 supply the 12 primary extras. A fourth group at seed 606 allows SC16 and perturbation analysis. Equal answers or texts remain draws, not duplicate question records.

The scorer accepts an explicit final answer, #### or a boxed expression and uses normalized exact match. Unparsed outputs abstain in voting and count as incorrect when no answer remains. Ties in a plurality go to first occurrence. MATH500 exact match can undercount equivalent expressions. Raw texts support subsequent regrading. No history-derived oracle configurations, PCE, CLR or judge run in this fixed answer-only comparison.

- initial3 is the initial plurality. Trigger when the three are not unanimously valid and equal.
- merge votes over the three initial answers plus 12 confirmations on triggered questions.
- guard considers a unique leading valid confirmation answer with at least three votes from at least two seed groups, at least one vote ahead of the current answer. A current answer with two initial supporters is protected unless the challenger has at least eight votes. This is a fixed controlled variant, not the full historical controller.
- scK is ordinary plurality on the first K extra paths alone. It has a different decoding budget from initial3. Report the generated-token curve explicitly. Linear SC interpolation is restricted to the observed cost range. No matched latency is asserted.
- The 200 replays randomly choose three of four groups without replacement per question per draw. The interval is conditional on these saved draws, not the variance of independent model runs.

For each method, the reference for fixed/broken, paired bootstrap (10,000 question resamples of the three-valued accuracy difference, seed 42) and two-sided exact McNemar is initial3, or the short cap on DS7B. An additional comparison pairs guard directly with merge. Individual p-values are unadjusted. Initially unparsed fixes are a format proxy, not proof of truncation. Replay costs are logical prefix costs (one prompt per requested group, output tokens for the chosen paths). Physical pool totals and amortized batch seconds include all generations. Neither estimates single-query latency. These pilots do not establish cross-fitted results, PCE transfer, RASC performance or full factorial ablations.

## Split independent matrix on SothisAI and AutoDL

Use the existing project branch. Fetch the commit and set REV to its full hash.
Run the following in the AutoDL project root. Substitute the actual tag for each machine.

```bash
git show "$REV:scripts/wait_model_then_run_acl_baselines.sh" | bash -s -- --export-sothis "$REV" qwen7b
```

Export reads the original test inputs and validated independent v2 predictions for SVAMP (300), MATH500 (500) and MathQA (500). It saves a fresh archive under /root/autodl-tmp and leaves running jobs alone. Extract it into a private persistent workspace. Keep one root per source model. Preserve transfer.json, including the source revision, split hashes and prior prediction counts. The zip omits weights, shared pilots and other splits.

On SothisAI select non-distributed training, one accelerator and an image with compatible PyTorch, vLLM, Transformers and NumPy. Choose acl_sothis as the working directory and scripts/run_acl_shared.py inside that directory as the Python program. The scheduler takes only the arguments following the script name. Use the modes in order.

```text
--tag qwen7b --scope sothis --probe-runtime
--tag qwen7b --scope sothis --smoke
--tag qwen7b --scope sothis --independent-matrix
--tag qwen7b --scope sothis --matrix-status
```

1. The probe checks workspace, data, device and imports without loading weights. After [RUNTIME PASS], stage the original complete model under models/Qwen2.5-7B-Instruct or append --model-path with the same mounted absolute directory to smoke and production. The SothisAI default memory fraction is 0.85, configurable using --gpu-memory-utilization.
2. The smoke test checks file metadata, loads the model and tests short synthetic draws, verifier logprobs and beam search. Require [SMOKE PASS] before reassigning work. Neither test generates benchmark predictions.
3. Check the source queue again. If the old seven-dataset task still waits for the pilot, the following optional command explicitly terminates **only that verified blocked waiter** and schedules ASDiv, both BBH splits and GSM8K for the existing pilot to release the GPU. Set WAITING_PID to the PID on the latest matching [QUEUE] line and verify the command with ps. If no queue exists, omit the PID. If the queue has started inference or its lock state is unavailable, leave it running and reconcile ownership first. Refresh any changed checkpoints before production.

```bash
git show "$REV:scripts/wait_model_then_run_acl_baselines.sh" | bash -s -- --resume-rest "$REV" qwen7b "$WAITING_PID"
```

4. Confirm the new four-dataset [QUEUE] before starting the SothisAI independent job. One task processes all 15 cells. Alternatively submit three single-card jobs, appending --datasets svamp, --datasets math500 or --datasets mathqa to each invocation respectively. Use disjoint selections. The same persistence root and file locks must work on all nodes. Reuse the same job parameters after an interruption. The full-scope status command reads all three sets without loading the model. Check [MATRIX TOTAL] 15/15 on SothisAI and 20/20 on AutoDL, or 5/5 per single-dataset job.
5. Save the full outputs trees and scheduler logs separately for each platform. Predictions and full metrics retain their original locations. Stage reports are under outputs/acl_matrix_v2/sothis/DATASET_SELECTION/TAG and outputs/acl_matrix_v2/autodl-rest/TAG. Distinguish device-specific time measurements and any imported records in transfer.json. Keep the same weights, tokenizer, split IDs, sampling seeds, scorer and independent generation budgets. Do not add pilot scores to independent cells.
