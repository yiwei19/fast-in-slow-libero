#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
EXTERNAL_DIR="${ROOT_DIR}/external"
FIS_DIR="${EXTERNAL_DIR}/Fast-in-Slow"
LIBERO_DIR="${EXTERNAL_DIR}/LIBERO"
ENV_NAME="${ENV_NAME:-fis-libero}"

mkdir -p "${EXTERNAL_DIR}"

if [[ ! -d "${FIS_DIR}/.git" ]]; then
  git clone https://github.com/CHEN-H01/Fast-in-Slow.git "${FIS_DIR}"
else
  echo "Fast-in-Slow already present at ${FIS_DIR}"
fi

if [[ ! -d "${LIBERO_DIR}/.git" ]]; then
  git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git "${LIBERO_DIR}"
else
  echo "LIBERO already present at ${LIBERO_DIR}"
fi

cat <<EOF

Repository roots:
  FiS:    ${FIS_DIR}
  LIBERO: ${LIBERO_DIR}

Suggested environment bootstrap:
  conda create -n ${ENV_NAME} python=3.10 -y
  conda activate ${ENV_NAME}
  cd "${FIS_DIR}"
  pip install -r requirement.txt
  cd "${LIBERO_DIR}"
  pip install mujoco==3.1.6 bddl==1.0.1 easydict==1.9 hydra-core==1.2.0 gym==0.25.2
  pip install robosuite==1.4.0 --no-deps
  pip install -e .
  cd "${ROOT_DIR}"
  pip install -e .
  python scripts/patch_runtime_compat.py

Optional LIBERO dataset download:
  python "${LIBERO_DIR}/benchmark_scripts/download_libero_datasets.py" --datasets libero_spatial

Notes:
  - FiS's upstream README also requires RLBench/CoppeliaSim for RLBench evaluation, but this bridge targets LIBERO first.
  - The bridge currently uses inference-only compatibility stubs for `pytorch3d` and `dlimp`.
  - You still need a valid FiS checkpoint path and a Hugging Face token with access to `meta-llama/Llama-2-7b-hf`.
EOF

