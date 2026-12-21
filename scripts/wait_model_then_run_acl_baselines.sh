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

# Both commands are also supported from a pinned git-show pipe, with a dirty tree.
# Usage: --resume-matrix REV [TAG] or --matrix-status REV [TAG].
acl_matrix_action() {
    local mode="$1" revision="$2" tag="$3" code py file log pos job t
    local -a tags=() scope_args=()
    cd "$ROOT" || return
    revision=$(git rev-parse --verify "$revision^{commit}") || return
    if [ -z "$tag" ]; then
        for t in qwen7b qwen3b ds7b ds14b; do
            if [ -s "outputs/acl_shared_v1/$t/old_inventory.json" ]; then
                tags+=("$t")
            fi
        done
        if [ "${#tags[@]}" -eq 0 ]; then
            for t in qwen7b qwen3b ds7b ds14b; do
                if [ -s "outputs/predictions/independent_baselines_v2/$t/gsm8k_direct1.jsonl" ]; then
                    tags+=("$t")
                fi
            done
        fi
        if [ "${#tags[@]}" -ne 1 ]; then
            echo "[STOP] Missing or ambiguous model tag. Supply the machine's tag after REV."
            return 1
        fi
        tag="${tags[0]}"
    fi
    case "$tag" in
        qwen7b|qwen3b|ds7b|ds14b) ;;
        *) echo "[STOP] Invalid model tag: $tag"; return 1 ;;
    esac
    mkdir -p outputs/logs/acl_matrix_v2 || return
    code=$(mktemp -d "$PWD/outputs/acl_matrix_code.XXXXXX") || return
    mkdir "$code/scripts" && touch "$code/scripts/__init__.py" || return
    for file in run_acl_shared.py run_independent_baselines_v2.py; do
        git show "$revision:scripts/$file" > "$code/scripts/$file" || return
    done
    py="$code/scripts/run_acl_shared.py"
    export PYTHONPATH="$code${PYTHONPATH:+:$PYTHONPATH}"
    echo "[PINNED] tag=$tag revision=$revision"
    if [ "$mode" = "--export-sothis" ]; then
        local target="/root/autodl-tmp/acl_sothis_${tag}_$(date +%Y%m%d_%H%M%S).zip"
        ACL_CODE_REVISION="$revision" "$PYTHON" -u "$py" --tag "$tag" --export-sothis "$target"
        return
    fi
    if [ "$mode" = "--resume-rest" ]; then
        scope_args=(--scope autodl-rest)
        if [ -n "$4" ]; then
            scope_args+=(--replace-waiter "$4")
        fi
    fi
    if [ "$mode" = "--matrix-status" ]; then
        "$PYTHON" -u "$py" --tag "$tag" --matrix-status
        return
    fi
    log="outputs/logs/acl_matrix_v2/$tag.log"
    echo "===== $(date) $tag $revision $code =====" >> "$log" || return
    pos=$(wc -l < "$log")
    nohup "$PYTHON" -u "$py" --tag "$tag" --independent-matrix "${scope_args[@]}" </dev/null >>"$log" 2>&1 &
    job=$!
    echo "[SUBMITTED] PID=$job LOG=$log"
    sleep 3
    tail -n "+$pos" "$log" | tail -n 24
    if ! kill -0 "$job" 2>/dev/null; then
        wait "$job"
        echo "[PROCESS RETURNED] status=$?"
    fi
}

if [[ "$MODEL_TAG" == "--resume-matrix" || "$MODEL_TAG" == "--matrix-status" ||
      "$MODEL_TAG" == "--export-sothis" || "$MODEL_TAG" == "--resume-rest" ]]; then
    acl_matrix_action "$MODEL_TAG" "$MODEL_DIR" "$GPU_UTIL" "$4"
elif [ -z "$MODEL_TAG" ] || [ -z "$MODEL_DIR" ] || [ -z "$GPU_UTIL" ]; then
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
    incomplete = [p for p in root.rglob("*.incomplete") if p.is_file()]
    if incomplete:
        print("WAIT: incomplete files without a shard index=" + str(len(incomplete)))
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

            echo "[MATRIX FINISHED] model=$MODEL_TAG status=$RUN_STATUS"
            echo "[PREDICTIONS] outputs/predictions/independent_baselines_v2/$MODEL_TAG"
            echo "[METRICS] outputs/metrics/independent_baselines_v2/$MODEL_TAG"
        else
            echo "[STOP] model is ready but one or more ACL datasets are missing/invalid; no partial matrix launched"
        fi
    else
        echo "[STOP] MUSA runtime check failed; no model was loaded"
    fi
fi
