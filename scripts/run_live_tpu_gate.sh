#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Ephemeral Cloud TPU Live Gate-0 Benchmark Runner (v6e-1 Trillium & v5litepod-1 Free-Colab parity).
# Creates a temporary TPU VM, installs JAX/libtpu if needed, runs live /dev/shm streaming +
# native Pallas Mosaic VMEM Gate-0 benchmark, retrieves the JSON receipt, and ALWAYS deletes the TPU VM on exit.
set -euo pipefail

TPU_TYPE="${1:-v6e-1}"
ZONE="${2:-us-east5-a}"
RECEIPT_OUT="${3:-./artifacts/tpu_${TPU_TYPE}_receipt.json}"
HLUT4_LOCAL="${4:-./weights/cellgemma_e4b_wht128_hlut4.hlut4}"
SPINE_LOCAL="${5:-/dev/shm/cg_stage_hf/model_spine_bf16.safetensors}"
UPSTREAM_LOCAL="${6:-./upstream}"
TPU_REPO_LOCAL="${7:-.}"
SPOT_FLAG="${8:-}"

if [[ "$TPU_TYPE" == v6e-* ]]; then
  RUNTIME_VER="v2-alpha-tpuv6e"
else
  RUNTIME_VER="v2-alpha-tpuv5-lite"
fi

VM_NAME="cg-e4b-${TPU_TYPE//[^a-z0-9]/-}-$(date +%H%M%S)"
cleanup() {
  echo "[TPU-RUNNER] Deleting ephemeral TPU VM $VM_NAME in $ZONE (zero idle credits)..."
  gcloud compute tpus tpu-vm delete "$VM_NAME" --zone="$ZONE" --quiet || true
}
trap cleanup EXIT

echo "[TPU-RUNNER] Creating ephemeral $TPU_TYPE ($RUNTIME_VER ${SPOT_FLAG:-on-demand}) in $ZONE: $VM_NAME"
CREATE_ARGS=(
  "$VM_NAME"
  --zone="$ZONE"
  --accelerator-type="$TPU_TYPE"
  --version="$RUNTIME_VER"
  --quiet
)
if [[ "$SPOT_FLAG" == "--spot" ]]; then
  CREATE_ARGS+=(--spot)
fi
gcloud compute tpus tpu-vm create "${CREATE_ARGS[@]}"

echo "[TPU-RUNNER] Staging scripts, decoders, and WHT128-HLUT4 directly into remote /dev/shm/cellgemma_e4b..."
gcloud compute tpus tpu-vm ssh "$VM_NAME" --zone="$ZONE" --command="mkdir -p /dev/shm/cellgemma_e4b/decoders /dev/shm/cg_code"
gcloud compute tpus tpu-vm scp --zone="$ZONE" \
  "$TPU_REPO_LOCAL/tpu/cellgemma_pallas_vmem.py" \
  "$TPU_REPO_LOCAL/tpu/cellgemma_hf_shm_stream.py" \
  "$VM_NAME:/dev/shm/cg_code/"

# Stream weights & decoders directly to remote /dev/shm (0 disk cache!)
gcloud compute tpus tpu-vm scp --zone="$ZONE" --recurse \
  "$UPSTREAM_LOCAL/decoders" \
  "$VM_NAME:/dev/shm/cellgemma_e4b/"
gcloud compute tpus tpu-vm scp --zone="$ZONE" \
  "$HLUT4_LOCAL" \
  "$VM_NAME:/dev/shm/cellgemma_e4b/cellgemma_e4b_wht128_hlut4.hlut4"

echo "[TPU-RUNNER] Executing live JAX/Pallas Mosaic VMEM Gate-0 + /dev/shm HF range-stream probe on $TPU_TYPE..."
gcloud compute tpus tpu-vm ssh "$VM_NAME" --zone="$ZONE" --command="set -euo pipefail
export LIBTPU_INIT_ARGS='--xla_tpu_scoped_vmem_limit_kib=65536 --xla_tpu_use_enhanced_launch_barrier=true'
python3 - <<'PY'
import importlib.util, subprocess, sys
if importlib.util.find_spec('jax') is None:
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'jax[tpu]', '-f', 'https://storage.googleapis.com/jax-releases/libtpu_releases.html'])
PY
# Probe zero-cache HTTPS range stream directly into /dev/shm (hf_cache_dir_created == False, 0 failed ranges)
python3 - <<'PY'
import json, sys, pathlib
sys.path.insert(0, '/dev/shm/cg_code')
from cellgemma_hf_shm_stream import stream_file_to_shm
hf_cache = pathlib.Path.home() / '.cache' / 'huggingface'
existed = hf_cache.exists()
dst = pathlib.Path('/dev/shm/cellgemma_e4b_stream_probe')
dst.mkdir(parents=True, exist_ok=True)
tot_b, tot_t, fail_r = 0, 0.0, 0
for rel in ('config.json', 'tokenizer.json', 'controls_sample.json', 'decoders/tahoe/model.safetensors'):
    nb, dt, fr = stream_file_to_shm('google/cellgemma-e4b', rel, dst, workers=8)
    tot_b += nb; tot_t += dt; fail_r += fr
rec = {
    'repo_id': 'google/cellgemma-e4b',
    'bytes_streamed_to_shm': tot_b,
    'elapsed_s': round(tot_t, 3),
    'throughput_mib_s': round((tot_b / 1048576.0) / max(1e-6, tot_t), 2),
    'failed_http_ranges': fail_r,
    'hf_cache_dir_created': (not existed) and hf_cache.exists(),
}
pathlib.Path('/dev/shm/cellgemma_e4b/tpu_hf_pull_receipt.json').write_text(json.dumps(rec, indent=2) + '\n')
print('[TPU-SHM-STREAM]', json.dumps(rec))
assert rec['failed_http_ranges'] == 0
assert rec['hf_cache_dir_created'] is False
PY
# Run live Pallas Mosaic VMEM Gate-0 benchmark
python3 /dev/shm/cg_code/cellgemma_pallas_vmem.py \
  --shm-dir /dev/shm/cellgemma_e4b \
  --receipt /dev/shm/cellgemma_e4b/gate_tpu_receipt.json
"

mkdir -p "$(dirname "$RECEIPT_OUT")"
gcloud compute tpus tpu-vm scp --zone="$ZONE" \
  "$VM_NAME:/dev/shm/cellgemma_e4b/gate_tpu_receipt.json" \
  "$RECEIPT_OUT"
gcloud compute tpus tpu-vm scp --zone="$ZONE" \
  "$VM_NAME:/dev/shm/cellgemma_e4b/tpu_hf_pull_receipt.json" \
  "${RECEIPT_OUT%.json}_hf_pull.json"
echo "[TPU-RUNNER] Saved live receipt -> $RECEIPT_OUT"
