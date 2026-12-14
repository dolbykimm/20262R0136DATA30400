import json
from pathlib import Path

PY = "/home/ec2-user/anaconda3/envs/pytorch/bin/python"
L = "/home/ec2-user/SageMaker/final/outputs"
steps = [
    ("bm25", f"{PY} -u bm25_baseline.py"),
    ("v1_enc", f"{PY} -u dense_train.py --model ../outputs/modernbert_v1_ckpt --tag modernbert_v1_enc --epochs 0 --d_len 256 --dump_train_cands"),
    ("fuse_v1", f"{PY} -u fuse.py --runs bm25 modernbert_v1 --pool unseen --out fused_v1"),
    ("fuse_v1_full", f"{PY} -u fuse.py --runs bm25 modernbert_v1 --pool full --out fused_v1"),
    ("rerank_v1", f"{PY} -u rerank_train.py --cands fused_v1 --pool unseen --train_negs modernbert_v1_enc --tag rerank_v1 --epochs 1 --group 8 --rerank_n 50 --depths 20 30 50"),
    ("dense_v2", f"{PY} -u dense_train.py --tag modernbert_v2 --neg_run modernbert_v1_enc --hard_negs 3 --temp 0.03 --epochs 4 --bs 48 --q_len 512 --d_len 384 --grad_ckpt"),
]
src = ["import os\nos.environ['HF_HOME']='/home/ec2-user/SageMaker/hf'\nos.environ['PYTHONUNBUFFERED']='1'\n"]
for name, cmd in steps:
    src.append(f"!cd /home/ec2-user/SageMaker/final/src && {cmd} 2>&1 | grep --line-buffered -v -E 'UNEXPECTED|Writing model' > {L}/{name}.log; echo {name} exit $? >> {L}/job2_progress.txt\n")
nb = {
    "cells": [{"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": "".join(src)}],
    "metadata": {"kernelspec": {"name": "conda_pytorch", "display_name": "conda_pytorch", "language": "python"}},
    "nbformat": 4, "nbformat_minor": 5,
}
Path(__file__).with_name("job2.ipynb").write_text(json.dumps(nb, indent=1), encoding="utf-8")
print("ok")
