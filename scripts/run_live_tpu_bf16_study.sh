#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Ephemeral Cloud TPU Trillium (v6e-1) 100% Lossless BF16 All-HBM Study Runner.
# Streams google/cellgemma-e4b uncompressed BF16 shards directly into /dev/shm (hf_cache_dir_created == False),
# executes the full 20-perturbation 8,192-tok natural-EOS greedy + 32-seed T=0.7 MC study + 13 decoders,
# retrieves JSON receipts & FP32 LFC vectors, and ALWAYS deletes the ephemeral TPU VM on exit.
set -euo pipefail

TPU_TYPE="${1:-v6e-1}"
ZONES="${2:-europe-west4-a us-east5-a us-east5-b}"
OUT_DIR="${3:-/data/cellgemma-e4b-20261201/artifacts}"
PROMPTS_JSON="${4:-/tmp/prompts_v11_tokenized.json}"
TPU_REPO_LOCAL="${5:-/data/cellgemma-e4b-tpu-20261201}"
SPOT_FLAG="${6:---spot}"

RUNTIME_VER="v2-alpha-tpuv6e"
VM_NAME="cg-e4b-bf16-$(date +%H%M%S)"
CREATED_ZONE=""

cleanup() {
  if [[ -n "$CREATED_ZONE" ]]; then
    echo "[TPU-BF16-RUNNER] Deleting ephemeral TPU VM $VM_NAME in $CREATED_ZONE (zero idle credits)..."
    gcloud compute tpus tpu-vm delete "$VM_NAME" --zone="$CREATED_ZONE" --quiet || true
  fi
}
trap cleanup EXIT

for z in $ZONES; do
  echo "[TPU-BF16-RUNNER] Attempting ephemeral $TPU_TYPE ($RUNTIME_VER $SPOT_FLAG) in $z: $VM_NAME"
  CREATE_ARGS=("$VM_NAME" --zone="$z" --accelerator-type="$TPU_TYPE" --version="$RUNTIME_VER" --quiet)
  if [[ "$SPOT_FLAG" == "--spot" ]]; then
    CREATE_ARGS+=(--spot)
  fi
  if gcloud compute tpus tpu-vm create "${CREATE_ARGS[@]}"; then
    CREATED_ZONE="$z"
    echo "[TPU-BF16-RUNNER] Provisioned $VM_NAME in $CREATED_ZONE!"
    break
  fi
  echo "[TPU-BF16-RUNNER] Zone $z unavailable, trying next..."
done

if [[ -z "$CREATED_ZONE" ]]; then
  echo "[TPU-BF16-RUNNER] Trying on-demand fallback across zones: $ZONES"
  for z in $ZONES; do
    if gcloud compute tpus tpu-vm create "$VM_NAME" --zone="$z" --accelerator-type="$TPU_TYPE" --version="$RUNTIME_VER" --quiet; then
      CREATED_ZONE="$z"
      echo "[TPU-BF16-RUNNER] Provisioned on-demand $VM_NAME in $CREATED_ZONE!"
      break
    fi
  done
fi

if [[ -z "$CREATED_ZONE" ]]; then
  echo "[TPU-BF16-RUNNER] ERROR: Could not provision $TPU_TYPE in any zone!"
  exit 1
fi

echo "[TPU-BF16-RUNNER] Staging Python engine & exact C++-tokenized 20-task manifest to /dev/shm/cg_code..."
gcloud compute tpus tpu-vm ssh "$VM_NAME" --zone="$CREATED_ZONE" --command="mkdir -p /dev/shm/cg_code /dev/shm/cellgemma_e4b/lfc_vectors_tpu_bf16"
gcloud compute tpus tpu-vm scp --zone="$CREATED_ZONE" \
  "$TPU_REPO_LOCAL/tpu/cellgemma_hf_shm_stream.py" \
  "$TPU_REPO_LOCAL/tpu/cellgemma_pallas_vmem.py" \
  "$TPU_REPO_LOCAL/tpu/cellgemma_bf16_tpu_study.py" \
  "$PROMPTS_JSON" \
  "$VM_NAME:/dev/shm/cg_code/"

echo "[TPU-BF16-RUNNER] Streaming 100% BF16 google/cellgemma-e4b into /dev/shm & executing full study..."
gcloud compute tpus tpu-vm ssh "$VM_NAME" --zone="$CREATED_ZONE" --command="set -euo pipefail
python3 - <<'PY'
import importlib.util, subprocess, sys
if importlib.util.find_spec('jax') is None:
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'jax[tpu]', '-f', 'https://storage.googleapis.com/jax-releases/libtpu_releases.html'])
PY
python3 /dev/shm/cg_code/cellgemma_hf_shm_stream.py \
  --repo google/cellgemma-e4b \
  --shm-dir /dev/shm/cellgemma_e4b \
  --full-bf16 \
  --workers 12 \
  --receipt /dev/shm/cellgemma_e4b/tpu_v6e_bf16_hf_pull.json
PYTHONPATH=/dev/shm/cg_code python3 /dev/shm/cg_code/cellgemma_bf16_tpu_study.py \
  --shm-dir /dev/shm/cellgemma_e4b \
  --prompts-json /dev/shm/cg_code/$(basename "$PROMPTS_JSON") \
  --out-json /dev/shm/cellgemma_e4b/tpu_v6e_bf16_study_receipt.json \
  --save-lfc-dir /dev/shm/cellgemma_e4b/lfc_vectors_tpu_bf16 \
  --mc-seeds 32 \
  --mc-batch 16 \
  --mc-group small_molecule_tahoe \
  --max-new-tokens 8192 \
  --max-ctx 14336
"

mkdir -p "$OUT_DIR/lfc_vectors/tpu_bf16"
gcloud compute tpus tpu-vm scp --zone="$CREATED_ZONE" \
  "$VM_NAME:/dev/shm/cellgemma_e4b/tpu_v6e_bf16_study_receipt.json" \
  "$OUT_DIR/tpu_v6e_bf16_study_receipt.json"
gcloud compute tpus tpu-vm scp --zone="$CREATED_ZONE" \
  "$VM_NAME:/dev/shm/cellgemma_e4b/tpu_v6e_bf16_hf_pull.json" \
  "$OUT_DIR/tpu_v6e_bf16_hf_pull.json"
gcloud compute tpus tpu-vm scp --zone="$CREATED_ZONE" --recurse \
  "$VM_NAME:/dev/shm/cellgemma_e4b/lfc_vectors_tpu_bf16/*" \
  "$OUT_DIR/lfc_vectors/tpu_bf16/"

echo "[TPU-BF16-RUNNER] Retrieved all receipts & LFC vectors -> $OUT_DIR"
