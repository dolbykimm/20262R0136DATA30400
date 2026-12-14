import json
from pathlib import Path

PY = "/home/ec2-user/anaconda3/envs/pytorch/bin/python"
L = "/home/ec2-user/SageMaker/final/outputs"
steps = [
    ("fuse_v2", f"{PY} -u fuse.py --runs bm25 modernbert_v1 modernbert_v2 --pool unseen --out fused_v2"),
    ("fuse_v2_full", f"{PY} -u fuse.py --runs bm25 modernbert_v1 modernbert_v2 --pool full --out fused_v2"),
    ("fuse_v2b", f"{PY} -u fuse.py --runs bm25 modernbert_v2 --pool unseen --out fused_v2b"),
    ("rerank_v1_on_v2", f"{PY} -u rerank_train.py --cands fused_v2 --pool unseen --init_ckpt ../outputs/rerank_v1_ckpt --epochs 0 --tag rerank_v1_on_v2 --rerank_n 100 --depths 30 50 100 --infer_bs 256 --train_negs modernbert_v1_enc"),
    ("rerank_v2", f"{PY} -u rerank_train.py --cands fused_v2 --pool unseen --train_negs modernbert_v1_enc --tag rerank_v2 --epochs 2 --group 16 --bs 2 --accum 8 --rerank_n 100 --depths 30 50 100 --infer_bs 256"),
]
src = ["import os\nos.environ['HF_HOME']='/home/ec2-user/SageMaker/hf'\nos.environ['PYTHONUNBUFFERED']='1'\n"]
for name, cmd in steps:
    src.append(f"!cd /home/ec2-user/SageMaker/final/src && {cmd} 2>&1 | grep --line-buffered -v -E 'UNEXPECTED|Writing model' > {L}/{name}.log; echo {name} exit $? >> {L}/job3_progress.txt\n")
nb = {
    "cells": [{"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": "".join(src)}],
    "metadata": {"kernelspec": {"name": "conda_pytorch", "display_name": "conda_pytorch", "language": "python"}},
    "nbformat": 4, "nbformat_minor": 5,
}
Path(__file__).with_name("job3.ipynb").write_text(json.dumps(nb, indent=1), encoding="utf-8")
Path(__file__).with_name("job3_cell.py").write_text("".join(src), encoding="utf-8")
print("ok")
