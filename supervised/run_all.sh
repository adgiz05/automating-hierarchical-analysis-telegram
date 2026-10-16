#!/usr/bin/env bash
# Train the supervised baseline across both label variants and five seeds, the
# same five the LLM runs use, so the two can be reported with comparable
# mean ± sd. Resumable: a seed whose summary.json exists is skipped.
#
#   Analysis/supervised/run_all.sh                    # both variants, seeds 1-5
#   SEEDS="1 2" Analysis/supervised/run_all.sh majority
set -euo pipefail

REPO="$(cd "$(dirname "$0")/../.." && pwd)"
HERE="$REPO/Analysis/supervised"
[ $# -gt 0 ] && VARIANTS=("$@") || VARIANTS=(per-annotator majority)
SEEDS="${SEEDS:-1 2 3 4 5}"

source "$REPO/.venv-train/bin/activate"

pick_gpu() {
    nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits \
        | sort -t, -k2 -n | head -1 | cut -d, -f1 | tr -d ' '
}

for variant in "${VARIANTS[@]}"; do
    for seed in $SEEDS; do
        out="$HERE/runs/${variant}_seed${seed}"
        if [ -f "$out/summary.json" ]; then
            echo "[skip] $variant / seed $seed"
            continue
        fi
        gpu="$(pick_gpu)"
        echo "[run ] $variant / seed $seed on GPU $gpu  ($(date +%H:%M:%S))"
        CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$gpu" \
            python "$HERE/train.py" --labels "$variant" --seed "$seed" \
            > "$HERE/train_${variant}_seed${seed}.log" 2>&1
        python - "$out/summary.json" <<'PY'
import json, sys
s = json.load(open(sys.argv[1]))["test"]
print("       overall %.4f | %s" % (
    s["overall_score"],
    " ".join("%s %.4f" % (k[:4], v) for k, v in s["section_means"].items())))
PY
    done
done

echo
echo "Done. Summaries under $HERE/runs/*/summary.json"
