import json
from pathlib import Path

cells = [
    "import sys\n!PY={sys.executable} bash /home/ec2-user/SageMaker/final/aws/setup.sh",
    "import sys\n"
    "import os\nos.environ['HF_HOME']='/home/ec2-user/SageMaker/hf'\n"
    "!cd /home/ec2-user/SageMaker/final/src && {sys.executable} dense_train.py --tag modernbert_v1 --epochs 3 --bs 64 --q_len 512 --d_len 256 --grad_ckpt 2>&1 | grep --line-buffered -v UNEXPECTED | tee ../outputs/modernbert_v1.log",
]
nb = {
    "cells": [{"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": c} for c in cells],
    "metadata": {"kernelspec": {"name": "conda_pytorch", "display_name": "conda_pytorch", "language": "python"}},
    "nbformat": 4, "nbformat_minor": 5,
}
Path(__file__).with_name("run.ipynb").write_text(json.dumps(nb, indent=1), encoding="utf-8")
print("ok")
