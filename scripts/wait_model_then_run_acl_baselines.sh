#!/usr/bin/env bash
# Wait for a complete local model, validate the fixed ACL data pools, then run
# the existing independent-baseline matrix on one dedicated MUSA instance.
# Usage: bash scripts/wait_model_then_run_acl_baselines.sh MODEL_TAG MODEL_DIR GPU_UTIL

ROOT="/root/pce_reasoning_project/project"
MODEL_TAG="$1"
MODEL_DIR="$2"
GPU_UTIL="$3"
PYTHON="/usr/bin/python"
DATASETS=(gsm8k svamp asdiv math500 mathqa bbh_logical5 bbh_formal)
METHODS=(direct1 cot1 sc8 bon8 beam4)

if [ -z "$MODEL_TAG" ] || [ -z "$MODEL_DIR" ] || [ -z "$GPU_UTIL" ]; then
    echo "Usage: bash scripts/wait_model_then_run_acl_baselines.sh MODEL_TAG MODEL_DIR GPU_UTIL"
else
    cd "$ROOT"
    mkdir -p outputs/logs/acl_baseline_matrix

    echo "[WATCHER] model=$MODEL_TAG"
    echo "[WATCHER] model_dir=$MODEL_DIR"
    echo "[WATCHER] python=$PYTHON"
    echo "[WATCHER] gpu_memory_utilization=$GPU_UTIL"

    PREVIOUS_SIZE=""
    STABLE_COUNT=0
    MODEL_READY=0

    while [ "$MODEL_READY" -eq 0 ]; do
        MODEL_STATUS=$("$PYTHON" - "$MODEL_DIR" <<'PY'
import json, sys
from pathlib import Path

root = Path(sys.argv[1])
if not root.is_dir() or not (root / "config.json").is_file():
    print("WAIT: config.json")
    raise SystemExit(0)

tokenizers = ("tokenizer.json", "tokenizer.model", "vocab.json", "tokenizer_config.json")
if not any((root / name).is_file() for name in tokenizers):
    print("WAIT: tokenizer")
    raise SystemExit(0)

incomplete = [p for p in root.rglob("*.incomplete") if p.is_file()]
if incomplete:
    print("WAIT: incomplete files=" + str(len(incomplete)))
    raise SystemExit(0)

index = next((p for p in (
    root / "model.safetensors.index.json",
    root / "pytorch_model.bin.index.json",
) if p.is_file()), None)

if index:
    try:
        obj = json.loads(index.read_text(encoding="utf-8"))
        shards = sorted(set(obj.get("weight_map", {}).values()))
        missing = [name for name in shards
                   if not (root / name).is_file() or (root / name).stat().st_size <= 0]
        if not shards or missing:
            print("WAIT: missing shards=" + str(missing[:5]))
        else:
            size = sum((root / name).stat().st_size for name in shards)
            print("READY:" + str(size))
    except Exception as error:
        print("WAIT: index error=" + repr(error))
else:
    weights = [p for p in list(root.rglob("*.safetensors")) +
               list(root.rglob("pytorch_model*.bin"))
               if p.is_file() and p.stat().st_size > 0]
    if not weights:
        print("WAIT: no weight files")
    else:
        print("READY:" + str(sum(p.stat().st_size for p in weights)))
PY
)

        echo "[$(date '+%F %T')] MODEL=$MODEL_STATUS"

        if [[ "$MODEL_STATUS" == READY:* ]]; then
            CURRENT_SIZE="${MODEL_STATUS#READY:}"
            if [ "$CURRENT_SIZE" = "$PREVIOUS_SIZE" ]; then
                STABLE_COUNT=$((STABLE_COUNT + 1))
            else
                PREVIOUS_SIZE="$CURRENT_SIZE"
                STABLE_COUNT=0
            fi
            if [ "$STABLE_COUNT" -ge 2 ]; then
                MODEL_READY=1
            fi
        else
            PREVIOUS_SIZE=""
            STABLE_COUNT=0
        fi

        if [ "$MODEL_READY" -eq 0 ]; then
            sleep 60
        fi
    done

    echo "[MODEL READY] weights and tokenizer complete and size stable"

    echo "[CHECK] MUSA Python runtime"
    "$PYTHON" - <<'PY'
import torch, vllm
print("torch:", torch.__version__)
print("vllm:", vllm.__version__)
print("torch.musa available:", bool(hasattr(torch, "musa") and torch.musa.is_available()))
if not (hasattr(torch, "musa") and torch.musa.is_available()):
    raise RuntimeError("MUSA is not available in /usr/bin/python")
PY
    MUSA_STATUS=$?

    if [ "$MUSA_STATUS" -eq 0 ]; then
        echo "[CHECK] all seven ACL datasets"
        "$PYTHON" - <<'PY'
from scripts.run_independent_baselines_v2 import load_dataset_rows

datasets = ("gsm8k", "svamp", "asdiv", "math500", "mathqa", "bbh_logical5", "bbh_formal")
failed = []
for name in datasets:
    try:
        rows = load_dataset_rows(name)
        print("[DATA READY]", name, len(rows))
    except Exception as error:
        failed.append((name, repr(error)))
        print("[DATA MISSING/INVALID]", name, repr(error))
if failed:
    raise RuntimeError("ACL data pools incomplete: " + repr(failed))
PY
        DATA_STATUS=$?

        if [ "$DATA_STATUS" -eq 0 ]; then
            echo "[CHECK] waiting for stale vLLM EngineCore/Worker processes to disappear"
            while ps -eo args | grep -Eq '[V]LLM::(EngineCore|Worker)'; do
                echo "[$(date '+%F %T')] existing vLLM process still present; waiting"
                ps -eo pid,ppid,stat,etime,args | grep -E '[V]LLM::(EngineCore|Worker)'
                sleep 30
            done

            echo "[START] $MODEL_TAG independent baseline matrix"
            "$PYTHON" -u scripts/run_independent_baselines_v2.py \
                --model-tag "$MODEL_TAG" \
                --model-path "$MODEL_DIR" \
                --datasets "${DATASETS[@]}" \
                --methods "${METHODS[@]}" \
                --max-model-len 4096 \
                --gpu-memory-utilization "$GPU_UTIL" \
                --batch-direct 8
            RUN_STATUS=$?
            echo "[MATRIX FINISHED] model=$MODEL_TAG status=$RUN_STATUS"
            echo "[PREDICTIONS] outputs/predictions/independent_baselines_v2/$MODEL_TAG"
            echo "[METRICS] outputs/metrics/independent_baselines_v2/$MODEL_TAG"

            if [ "$RUN_STATUS" -eq 0 ] && { [ "$MODEL_TAG" = "qwen7b" ] || [ "$MODEL_TAG" = "qwen3b" ]; }; then
                if [ "$MODEL_TAG" = "qwen7b" ]; then
                    GEN_CFG="configs/model/generator_llama_local_rewrite.yaml"
                else
                    GEN_CFG="configs/model/generator_qwen25_3b_original.yaml"
                fi

                POOL_ROOT="data/processed/trajectories/acl_candidate_pool/$MODEL_TAG"
                mkdir -p "$POOL_ROOT"
                echo "[POOL P] generating 16 candidates/question for $MODEL_TAG"

                /usr/bin/python -u scripts/generate_numeric_trajectories_resume.py \
                    --input data/processed/unified/gsm8k/test.jsonl \
                    --output "$POOL_ROOT/gsm8k_pool16_seed42.jsonl" \
                    --generator_config "$GEN_CFG" --dataset gsm8k --n_traj 16 --max_samples 0 \
                    --max_new_tokens 256 --temperature 0.8 --top_p 0.95 --seed 42
                echo "[POOL P] GSM8K status=$?"

                /usr/bin/python -u scripts/generate_numeric_trajectories_resume.py \
                    --input data/processed/unified/svamp/test.jsonl \
                    --output "$POOL_ROOT/svamp_pool16_seed42.jsonl" \
                    --generator_config "$GEN_CFG" --dataset svamp --n_traj 16 --max_samples 0 \
                    --max_new_tokens 384 --temperature 0.8 --top_p 0.95 --seed 42
                echo "[POOL P] SVAMP status=$?"

                if [ -s data/processed/unified/asdiv/test_numeric_full.jsonl ]; then
                    ASDIV_INPUT="data/processed/unified/asdiv/test_numeric_full.jsonl"
                elif [ -s data/processed/unified/asdiv/test_numeric_full2305.jsonl ]; then
                    ASDIV_INPUT="data/processed/unified/asdiv/test_numeric_full2305.jsonl"
                else
                    ASDIV_INPUT="data/processed/unified/asdiv/test.jsonl"
                fi
                /usr/bin/python -u scripts/generate_numeric_trajectories_resume.py \
                    --input "$ASDIV_INPUT" \
                    --output "$POOL_ROOT/asdiv_pool16_seed42.jsonl" \
                    --generator_config "$GEN_CFG" --dataset asdiv --n_traj 16 --max_samples 0 \
                    --max_new_tokens 384 --temperature 0.8 --top_p 0.95 --seed 42
                echo "[POOL P] ASDiv status=$?"

                /usr/bin/python -u scripts/generate_math500_trajectories_vllm.py \
                    --input data/processed/unified/math500/test.jsonl \
                    --output "$POOL_ROOT/math500_pool16_seed42.jsonl" \
                    --generator_config "$GEN_CFG" --dataset math500 --n_traj 16 --max_samples 0 \
                    --max_new_tokens 1024 --temperature 0.8 --top_p 0.95 --seed 42 --batch_size 4
                echo "[POOL P] MATH500 status=$?"

                /usr/bin/python -u scripts/generate_reasoning_qa_trajectories_vllm.py \
                    --input data/processed/unified/mathqa/test.jsonl \
                    --output "$POOL_ROOT/mathqa_pool16_seed42.jsonl" \
                    --generator_config "$GEN_CFG" --dataset mathqa --n_traj 16 --max_samples 0 \
                    --max_new_tokens 768 --temperature 0.8 --top_p 0.95 --seed 42 --batch_size 4
                echo "[POOL P] MathQA status=$?"
                echo "[POOL P FINISHED] $MODEL_TAG -> $POOL_ROOT"
            fi
        else
            echo "[STOP] model is ready but one or more ACL datasets are missing/invalid; no partial matrix launched"
        fi
    else
        echo "[STOP] MUSA runtime check failed; no model was loaded"
    fi
fi
