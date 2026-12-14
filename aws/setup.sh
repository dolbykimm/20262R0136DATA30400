#!/bin/bash
set -e
PY=${PY:-python}
BASE=/home/ec2-user/SageMaker/final
cd "$BASE"
export HF_HOME=/home/ec2-user/SageMaker/hf
$PY -m pip install -q bm25s PyStemmer "transformers>=4.48" gdown lightgbm 2>&1 | tail -2
if [ ! -f data/raw/project_release/catalog.json ]; then
  mkdir -p data/raw
  [ -f project_release.zip ] || $PY -m gdown 1vtGQnMpvHH_mGBs_fZvIOKK5yrLA5K0Q -O project_release.zip
  echo "sha256: $(sha256sum project_release.zip | cut -d' ' -f1)"
  echo "expect: a0be0faad4ec2d5a40a58974ef8d439606faf49b5ca09e597fbc2f538c85b318"
  unzip -q -o project_release.zip -d data/raw
fi
ls -la data/raw/project_release
nvidia-smi --query-gpu=name,memory.total --format=csv
$PY -c "import torch,transformers;print('torch',torch.__version__,'cuda',torch.cuda.is_available(),'tf',transformers.__version__)"
