#!/bin/bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MP_DIR="${ROOT_DIR}/third_party/mediapipe"
OUT_DIR="${ROOT_DIR}/bin"

if [ ! -d "${MP_DIR}" ]; then
  echo "MediaPipe not found at ${MP_DIR}"
  echo "Clone it first:"
  echo "  git clone https://github.com/google-ai-edge/mediapipe ${MP_DIR}"
  exit 1
fi

mkdir -p "${OUT_DIR}"

echo "Building MediaPipe Metal tracker..."
cd "${ROOT_DIR}"

# Build via Bazel in this workspace.
# You may need to tweak these flags for your MediaPipe revision.
bazel build \
  //:mediapipe_metal_tracker \
  -c opt \
  --define MEDIAPIPE_DISABLE_GPU=0

BIN_PATH="bazel-bin/mediapipe_metal_tracker"
if [ ! -f "${BIN_PATH}" ]; then
  echo "Build succeeded but output not found at ${BIN_PATH}"
  exit 1
fi

cp "${BIN_PATH}" "${OUT_DIR}/SnekMediaPipeMetalTracker"
echo "Done: ${OUT_DIR}/SnekMediaPipeMetalTracker"

