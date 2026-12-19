#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
PY="${PY:-python}"
export PYTHONPATH=.
export PYTHONUNBUFFERED=1
export PYTHONIOENCODING=utf-8
if [ -n "${OUT_DIR:-}" ]; then
  mkdir -p "$OUT_DIR"
  OUT_DIR="$(cd "$OUT_DIR" && pwd)"
  export OUT_DIR
fi
OUT="${OUT_DIR:-$ROOT/outputs}"
mkdir -p "$OUT"

if [ ! -f data/raw/project_release/catalog.json ]; then
  mkdir -p data/raw
  $PY -m gdown 1vtGQnMpvHH_mGBs_fZvIOKK5yrLA5K0Q -O data/raw/project_release.zip
  unzip -q -o data/raw/project_release.zip -d data/raw/
fi
cd src
rm -f "$OUT/skip_tags.txt"

$PY -u bm25_baseline.py

$PY -u dense_train.py --tag modernbert_v1 --epochs 3 --bs 64 --q_len 512 --d_len 256 --grad_ckpt

$PY -u dense_train.py --model "$OUT/modernbert_v1_ckpt" --tag modernbert_v1_enc --epochs 0 --d_len 256 --dump_train_cands

$PY -u fuse.py --runs bm25 modernbert_v1 --pool unseen --out fused_v1

$PY -u rerank_train.py --cands fused_v1 --pool unseen --train_negs modernbert_v1_enc --tag rerank_v1 --epochs 1 --group 8 --rerank_n 50 --depths 20 30 50

$PY -u dense_train.py --tag modernbert_v2 --neg_run modernbert_v1_enc --hard_negs 3 --temp 0.03 --epochs 4 --bs 48 --q_len 512 --d_len 384 --grad_ckpt

$PY -u fuse.py --runs bm25 modernbert_v1 modernbert_v2 --pool full --out fused_v2

CUDA_VISIBLE_DEVICES= $PY -u category_feat.py --tag v1

$PY -u hub_norm.py --run modernbert_v2 --skip_eval --save_lam 0.5
$PY -u hub_norm.py --run modernbert_v1 --skip_eval --save_lam 0.5

$PY -u rerank_train.py --cands fused_v2 --pool full --init_ckpt "$OUT/rerank_v1_ckpt" --epochs 0 --tag rerank_v1_full --rerank_n 100 --depths 30 50 100 --infer_bs 256 --train_negs modernbert_v1_enc

$PY -u dense_train.py --model answerdotai/ModernBERT-large --tag mbl_v3 --neg_run modernbert_v1_enc --hard_negs 3 --temp 0.03 --epochs 3 --bs 32 --lr 2e-5 --q_len 512 --d_len 384 --grad_ckpt --dump_train_cands

$PY hub_norm.py --run mbl_v3 --lams 0.25 0.5 --temps 0.02 --save_lam 0.5

$PY fuse.py --runs bm25 modernbert_v1c modernbert_v2c mbl_v3c --pool full --out fused_v3

$PY -u rerank_train.py --cands fused_v3 --pool full --init_ckpt "$OUT/rerank_v1_ckpt" --epochs 0 --tag rerank_v1_full3 --rerank_n 100 --depths 50 100 --infer_bs 256 --train_negs modernbert_v1_enc --reuse_ce rerank_v1_full

$PY stack_ltr.py --cands fused_v3 --pool full --ce rerank_v1_full3 --runs bm25 modernbert_v1c modernbert_v2c mbl_v3c --cat v1 --out stack_full3

PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
$PY -u dense_train.py --model "$OUT/mbl_v3_ckpt" --tag mbl_x --epochs 1 --bs 32 --lr 1e-5 --d_len 512 --expand_p 0.5 --neg_run mbl_v3 --neg_lo 3 --neg_hi 30 --grad_ckpt

$PY stack_ltr.py --cands fused_v3 --pool full --ce rerank_v1_full3 --runs bm25 modernbert_v1c modernbert_v2c mbl_v3c mbl_x --cat v1 --out stack_full5

$PY -u qq_embed.py --ckpt "$OUT/mbl_v3_ckpt" --tag mbl_v3

$PY -u qq_bm25.py --k 300

$PY -u ce_large.py --tag cel --epochs 1 --bs 1 --accum 16 --n 20 --log_every 500 --save_every 3200

$PY -u seen_ce.py --tag sce --k 20 --splits proxy

$PY -u seen_ce.py --tag sce2 --init_from sce --plan_seed 1 --lr 5e-6 --k 20 --splits proxy test --infer_bs 32 --mem_frac 1

$PY seen_ce.py --tag sceL --init_from sce2 --plan_seed 3 --lr 5e-6 --max_len 1024 --side_chars 2000 --meta_chars 400 --infer_bs 24 --splits proxy

$PY seen_ce.py --tag sceL --skip_train --max_len 1024 --side_chars 2000 --meta_chars 400 --infer_bs 24 --splits val test

$PY ce_large2.py --tag celL --init_from cel --plan_seed 3 --lr 5e-6 --max_len 1024 --rev_chars 500 --infer_bs 24 --splits val

$PY ce_large2.py --tag celL --skip_train --max_len 1024 --rev_chars 500 --infer_bs 24 --splits test

C2K="--tag cel2k --init_from celL --plan_seed 12 --lr 5e-6 --max_len 2048 --rev_chars 1500 --bs 1 --accum 16 --p_null 0.0 --infer_bs 12 --save_every 1600"
HFOFF="env HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1"
$HFOFF $PY ce_null.py $C2K --max_steps 6000 --out_tag cel2kp --splits val
$HFOFF $PY ce_null.py $C2K --resume --out_tag cel2kf --splits val
for t in $(seq 1 41); do
  [ -e "$OUT/cel2kf_test_unseen_ce.pkl" ] && break
  IB=8; [ "$t" = 1 ] && IB=12
  $HFOFF $PY ce_null.py $C2K --infer_bs $IB --skip_train --out_tag cel2kf --splits test \
    || { echo "cel2kf test try $t failed (rc $?); the next try resumes from cel2kf_test_partial.pkl"; sleep 60; }
done
[ -e "$OUT/cel2kf_test_unseen_ce.pkl" ]

S2K="--tag sce2k --init_from sceL --p_null 0.0 --plan_seed 13 --lr 5e-6 --bs 1 --accum 16 --max_len 2048 --side_chars 5000 --meta_chars 1000 --save_every 400 --part_every 25 --infer_bs 12 --log_every 100"
$PY seen_ce_null2.py $S2K --max_steps 6000 --out_tag sce2kp --splits proxy
$PY seen_ce_null2.py $S2K --resume --out_tag sce2kf --splits proxy
for t in $(seq 1 41); do
  [ -e "$OUT/sce2kf_test_seen_ce.pkl" ] && break
  IB=8; [ "$t" = 1 ] && IB=12
  $PY seen_ce_null2.py --tag sce2k --skip_train --max_len 2048 --side_chars 5000 --meta_chars 1000 --infer_bs $IB --part_every 25 --out_tag sce2kf --splits test \
    || { echo "sce2kf test try $t failed (rc $?); the next try resumes from sce2kf_test_seen_partial.pkl"; sleep 60; }
done
[ -e "$OUT/sce2kf_test_seen_ce.pkl" ]

$PY -u deep_pool.py --score

[ -e "$OUT/hnr27neg_train_cands.pkl" ] || $PY -u hn_mine.py
[ -e "$OUT/hnr27_val_unseen.pkl" ] || $PY -u hn_train.py --model answerdotai/ModernBERT-large --tag hnr27 --neg_run hnr27neg --neg_lo 0 --neg_hi 60 --hard_negs 3 --temp 0.03 --epochs 3 --bs 32 --lr 2e-5 --q_len 512 --d_len 384 --grad_ckpt --chunk 8 --skip_test
[ -e "$OUT/hnr27_test_unseen.pkl" ] || $PY -u hn_train.py --model "$OUT/hnr27_ckpt" --tag hnr27 --epochs 0 --q_len 512 --d_len 384
for T in cel2kf celL cel; do
  $PY -u pool_union.py --tag $T
done

SL="--skip_train --max_len 1024 --side_chars 2000 --meta_chars 400 --k 40 --mem_frac 0.75 --infer_bs 16 --part_every 100"
S2="--skip_train --max_len 2048 --side_chars 5000 --meta_chars 1000 --k 40 --mem_frac 0.75 --infer_bs 8 --part_every 100"
[ -e "$OUT/sceLk40_test_seen_ce.pkl" ] || $PY seen_ce_null2.py --tag sceL $SL --reuse sceL --out_tag sceLk40 --splits test
[ -e "$OUT/sceLk40_val_seen_ce.pkl" ] || $PY seen_ce_null2.py --tag sceL $SL --reuse sceL --out_tag sceLk40 --splits val
[ -e "$OUT/sce2kfk40_test_seen_ce.pkl" ] || $PY seen_ce_null2.py --tag sce2k $S2 --reuse sce2kf --out_tag sce2kfk40 --splits test
[ -e "$OUT/sce2kfk40_val_seen_ce.pkl" ] || $PY seen_ce_null2.py --tag sce2k $S2 --out_tag sce2kfk40 --splits val

export CUDA_VISIBLE_DEVICES=-1
$PY seen_share.py --seen sceL --unseen celL
P=$($PY -c "import json; from common import OUT_DIR; print(json.load(open(OUT_DIR / 'safe' / 'seen_share.json'))['p_hat'])")
$PY mix_time.py --score_runs mbl_v3 stack_full5 --rank_run stack_full5 --seen_run stack_full3 --p $P --out mixtS
$PY wild_r12_era_llr.py --tag cel2kE
$PY wild_r25_clstack_nq.py --tags cel celL cel2kf --name cu4 --publish
B=$($PY -c "import json; from common import OUT_DIR; print(json.load(open(OUT_DIR / 'wild/r25/nq/stack/cu4_params.json'))['beta'])")
$PY wild_r13_era_llr.py --base cu4o --base_beta $B --tag cu4E --w_scale 1
$PY final_assemble.py --post mixtS_d_time_post.npy --U cu4E --beta $B --S sceL sce2kf --c 1.0 --name safe_cu4E
$PY deep_pool.py --publish
$PY wild_r25_clstack_nq.py --tags cel celL cel2kf --name cu4d40 --publish --depth 40
B40=$($PY -c "import json; from common import OUT_DIR; print(json.load(open(OUT_DIR / 'wild/r25/nq/stack/cu4d40_params.json'))['beta'])")
$PY wild_r13_era_llr.py --base cu4d40o --base_beta $B40 --tag cu4d40E --w_scale 1
$PY final_assemble.py --post mixtS_d_time_post.npy --U cu4d40E --beta $B40 --S sceL sce2kf --c 1.0 --name deep40_cu4E
$PY wild_r25_clstack_nq.py --tags cel celL cel2kf --name cu4u50 --publish --depth 50
B50=$($PY -c "import json; from common import OUT_DIR; print(json.load(open(OUT_DIR / 'wild/r25/nq/stack/cu4u50_params.json'))['beta'])")
$PY wild_r13_era_llr.py --base cu4u50o --base_beta $B50 --tag cu4u50E --w_scale 1
$PY final_assemble.py --post mixtS_d_time_post.npy --U cu4u50E --beta $B50 --S sceLk40 sce2kfk40 --c 1.0 --name pu50sd40
$PY post_refresh.py --stage S1 --seen "sceL=sceLk40_{split}_seen_ce.pkl" "sce2kf=sce2kfk40_{split}_seen_ce.pkl" --width 40 --p $P --save
$PY final_assemble.py --post mixtS2_S1_post.npy --U cu4u50E --beta $B50 --S sceLk40 sce2kfk40 --c 1.0 --name r28
cp "$OUT/safe/sub_pu50sd40.csv" "$OUT/2020170359_final.csv"
