#!/usr/bin/env bash
# Wait for a complete local model and all seven processed datasets, then run
# the independent baseline matrix for exactly one model on this GPU instance.

MODEL_TAG="$1"
MODEL_DIR="$2"
ROOT="/root/pce_reasoning_project/project"
PYTHON_BIN="${PYTHON_BIN:-python}"

if [ -z "$MODEL_TAG" ] || [ -z "$MODEL_DIR" ]; then
    echo "Usage: bash scripts/wait_and_run_baselines.sh MODEL_TAG MODEL_DIR"
else
    cd "$ROOT"
    mkdir -p outputs/logs/independent_baselines_v2
    echo "[WATCHER] model=$MODEL_TAG"
    echo "[WATCHER] model_dir=$MODEL_DIR"
    echo "[WATCHER] python=$PYTHON_BIN"
    echo "[WATCHER] waiting for model files and all seven datasets"

    PREVIOUS_SIZE=""
    STABLE_COUNT=0

    while true; do
        MODEL_STATUS=$("$PYTHON_BIN" - "$MODEL_DIR" <<'PY'
import json, sys
from pathlib import Path

root = Path(sys.argv[1])
if not root.is_dir() or not (root / "config.json").is_file():
    print("WAIT: config.json not ready")
elif not any((root / name).is_file() for name in ("tokenizer.json", "tokenizer.model", "vocab.json")):
    print("WAIT: tokenizer files not ready")
else:
    incomplete = list(root.rglob("*.incomplete"))
    if incomplete:
        print("WAIT: incomplete download files present")
    else:
        index = next((p for p in (
            root / "model.safetensors.index.json",
            root / "pytorch_model.bin.index.json",
        ) if p.is_file()), None)
        if index:
            try:
                data = json.loads(index.read_text(encoding="utf-8"))
                shards = sorted(set(data.get("weight_map", {}).values()))
                missing = [name for name in shards
                           if not (root / name).is_file() or (root / name).stat().st_size == 0]
                if missing:
                    print("WAIT: missing weight shards " + ",".join(missing[:4]))
                else:
                    size = sum((root / name).stat().st_size for name in shards)
                    print("READY:" + str(size))
            except Exception as error:
                print("WAIT: index check failed " + repr(error))
        else:
            weights = [p for p in list(root.rglob("*.safetensors")) +
                       list(root.rglob("pytorch_model*.bin")) if p.is_file() and p.stat().st_size > 0]
            if not weights:
                print("WAIT: model weight files not found")
            else:
                print("READY:" + str(sum(p.stat().st_size for p in weights)))
PY
)

        DATA_STATUS=$("$PYTHON_BIN" - <<'PY'
import json
from pathlib import Path

root = Path("/root/pce_reasoning_project/project")
specs = [
    ("gsm8k", ["data/processed/unified/gsm8k/test.jsonl"], 1319),
    ("svamp", ["data/processed/unified/svamp/test.jsonl"], 300),
    ("asdiv", ["data/processed/unified/asdiv/test_numeric_full.jsonl",
               "data/processed/unified/asdiv/test.jsonl"], 2249),
    ("math500", ["data/processed/unified/math500/test.jsonl"], 500),
    ("mathqa", ["data/processed/unified/mathqa/test.jsonl"], 500),
    ("bbh_logical_deduction_five_objects",
     ["data/processed/unified/bbh_logic/logical_deduction_five_objects.jsonl"], 100),
    ("bbh_formal_fallacies",
     ["data/processed/unified/bbh_logic/formal_fallacies.jsonl"], 100),
]
missing = []
for name, candidates, expected in specs:
    path = next((root / item for item in candidates if (root / item).is_file()), None)
    if path is None:
        missing.append(name + ":file_missing")
        continue
    usable = 0
    try:
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                row = json.loads(line)
                question = next((row.get(k) for k in ("question", "problem", "input", "prompt") if row.get(k)), None)
                gold = next((row.get(k) for k in ("gold_answer", "answer", "target", "label", "output") if row.get(k) is not None and str(row.get(k)).strip()), None)
                if question and gold is not None:
                    usable += 1
    except Exception as error:
        missing.append(name + ":read_error:" + repr(error))
        continue
    if usable < expected:
        missing.append(name + ":usable=" + str(usable) + "/" + str(expected))
if missing:
    print("WAIT:" + "; ".join(missing))
else:
    print("READY")
PY
)

        echo "[$(date '+%F %T')] MODEL=$MODEL_STATUS | DATA=$DATA_STATUS"

        if [[ "$MODEL_STATUS" == READY:* ]] && [[ "$DATA_STATUS" == "READY" ]]; then
            CURRENT_SIZE="${MODEL_STATUS#READY:}"
            if [ "$CURRENT_SIZE" = "$PREVIOUS_SIZE" ]; then
                STABLE_COUNT=$((STABLE_COUNT + 1))
            else
                PREVIOUS_SIZE="$CURRENT_SIZE"
                STABLE_COUNT=0
            fi
            if [ "$STABLE_COUNT" -ge 2 ]; then
                break
            fi
        else
            STABLE_COUNT=0
            PREVIOUS_SIZE=""
        fi
        sleep 60
    done

    echo "[READY] model download complete and stable; all datasets available"
    export MODEL_SET="$MODEL_TAG"
    export MODEL_PATH_OVERRIDE="$MODEL_DIR"
    export DATASET_SET="all"
    export PYTHONUNBUFFERED=1
    export PYTHONPATH="$ROOT:${PYTHONPATH:-}"

    "$PYTHON_BIN" -u scripts/run_independent_baselines_matrix.py
    RUN_STATUS=$?
    echo "[MATRIX PROCESS FINISHED] model=$MODEL_TAG status=$RUN_STATUS"
fi
