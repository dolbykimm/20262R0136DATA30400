# Review-to-Product Retrieval (Recall@10)

Given 5 user reviews, identify which 1 of 50,000 catalog products they belong to; the metric is Recall@10. The pipeline is a multi-stage retriever: BM25 and fine-tuned ModernBERT bi-encoders, RRF fusion, a cross-encoder reranker and LightGBM LambdaMART stacks. On top of that, a per-query probability that the answer is a training item ("seen") decides how many of the 10 slots go to training items vs. other items. Each side is reordered by its own ModernBERT-large cross-encoders, and a capacity-1 Sinkhorn / belief-propagation step keeps one training item from being given to many queries.

## Repository layout

```
src/
  common.py           shared utilities (paths, data loading, metrics, seeding; env DATA_DIR / OUT_DIR)
  bm25_baseline.py    BM25 lexical baseline
  dense_train.py      bi-encoder training, retrieval, train-candidate dumps
  fuse.py             RRF fusion of first-stage runs
  hub_norm.py         CSLS hub correction of dense runs
  rerank_train.py     ModernBERT-base cross-encoder reranker (listwise)
  category_feat.py    category classifier features for the stacks (trained on train labels)
  stack_ltr.py        LightGBM LambdaMART stack over all runs
  qq_embed.py         query-format embeddings of train records / test queries
  qq_bm25.py          review-to-review BM25 between test queries and train records
  ce_large.py         unseen-side ModernBERT-large cross-encoder (cel)
  ce_large2.py        same, with longer inputs / init from a checkpoint (celL)
  ce_null.py          unseen CE cel2k, 2048 tokens, init from celL
  seen_ce.py          seen-side cross-encoder over train-item candidates (sce, sce2, sceL)
  seen_ce_null2.py    seen CE sce2k, 2048 tokens, init from sceL
  seen_share.py       estimate of the seen share p of the test set from val labels and model scores
  mix_time.py         seen/unseen posterior per test query for a given p (mixtS_d_time_post.npy)
  wild_r12_era_llr.py ridge / TF-IDF caches used by wild_r13_era_llr.py
  deep_pool.py        unseen CE scores for first-stage unseen ranks 21-40 (pool depth 40)
  hn_mine.py          hard negatives for the hnr27 bi-encoder (mbl_v3 train candidates plus same-store items)
  hn_train.py         hnr27 bi-encoder (ModernBERT-large, mined negatives, gradient caching), val/test unseen lists
  pool_union.py       unseen pool union: depth-40 pool plus 10 new hnr27 items per query, scored by cel, celL, cel2kf
  wild_r25_clstack_nq.py conditional-logit stack of the unseen CEs cel, celL, cel2kf (cu4o, depth 20, 40 or 50)
  wild_r13_era_llr.py ridge-based rescoring of the stack with review timestamps (cu4E)
  seen_rank_sink.py   assembly step 1: seen key, capacity-1 Sinkhorn, lists + dumps
  seen_rank_alloc.py  calibrated per-query unseen rank-hit curve (used by seen_rank_ac6x.py)
  seen_rank_ac6x.py   per-query seen slot counts (expected-recall argmax)
  seen_rank_meta2.py  optional review-set features for seen_rank_sink.py --meta2 (not used by the final)
  seen_rank_build2.py CSV from the slot counts and the two dumps
  final_assemble.py   runs the four steps above, then the belief-propagation reorder of the unseen slots; writes the final file
scripts/              data inspection scripts
aws/                  SageMaker setup and job notebooks
run_all.sh            end-to-end reproduction (stages A-G)
```

## Environment

- Python 3.14.7 for stages D-G (the local run). The versions in requirements.txt are the ones in that environment. Stages A-C ran in the SageMaker conda env with transformers 4.48 or newer.
- Packages: see requirements.txt (torch, transformers, bm25s, PyStemmer, numpy, scipy, scikit-learn, lightgbm, bitsandbytes, gdown). bitsandbytes is used only for the 8-bit AdamW optimizer in the cross-encoder training scripts.
- System tools: bash and unzip.
- Original hardware: stages A-C on AWS SageMaker ml.g6.2xlarge (NVIDIA L4 24GB), stages D-F on a local RTX 4070 Ti 12GB, stage G on CPU.

```bash
pip install -r requirements.txt
```

## Models and LLM use

All models are answerdotai/ModernBERT-base or answerdotai/ModernBERT-large, fine-tuned on the provided training data only. No LLM API was called anywhere in this project (0 GPT-4o-mini calls), so there are no prompt or output log files to submit. No review text was sent to any external service.

## Data setup

Download `project_release.zip` from the course Google Drive (file id `1vtGQnMpvHH_mGBs_fZvIOKK5yrLA5K0Q`), e.g. with `gdown`, and unzip into `data/raw/` so the files are at `data/raw/project_release/*.json`:

```bash
python -m gdown 1vtGQnMpvHH_mGBs_fZvIOKK5yrLA5K0Q -O data/raw/project_release.zip
unzip data/raw/project_release.zip -d data/raw/
```

Environment variables `DATA_DIR` (directory containing the JSON files, default `data/raw/project_release`) and `OUT_DIR` (default `outputs/`) override the paths.

## Trained models and intermediate files

The checkpoints and score files are too large for GitHub. They are shared through Google Drive.

Download link (Google Drive folder with `stageG_inputs.zip` and `models.zip`): https://drive.google.com/drive/folders/1IzZ9aOnnhljm_OSeyCXXcJZ8GXZcZZ1d?usp=sharing

The folder has two archives. Unpack both into `outputs/` so the files sit at the paths below.

- `stageG_inputs.zip` (1.5 GB): every score file that stage G reads. With it, run only the commands in "Final submission command" below (stage G, CPU, a few minutes). Do not run the whole `run_all.sh` on top of it, because stages A-E have no skip checks and would retrain the models and overwrite the downloaded files. Stage G outputs (`safe/`, `mixtS_*`, `cu4*` files) are not in the archive because the stage G scripts refuse to overwrite existing outputs.
- `models.zip` (14.5 GB): the trained checkpoints `mbl_v3_ckpt/`, `mbl_x_ckpt/`, `modernbert_v1_ckpt/`, `modernbert_v2_ckpt/`, `rerank_v1_ckpt/` (first stage, trained on AWS), `cel_ckpt/`, `celL_ckpt/`, `cel2k_ckpt/`, `sceL_ckpt/`, `sce2k_ckpt/` (cross-encoders) and `hnr27_ckpt/` (second retriever). They are only needed to re-score with the models; stage G does not load them.

Files in `stageG_inputs.zip`:

- Unseen CE scores: `cel_{val,test}_unseen_ce.pkl`, `celL_{val,test}_unseen_ce.pkl`, `cel2kf_{val,test}_unseen_ce.pkl`, and the rank 21-40 scores `wild/r27/deep40/deep40_{cel,celL,cel2kf}_{val,test}.pkl` (the cel2kf val file is `deep40_val.pkl`).
- Seen CE scores: `sceL_{val,test}_seen_ce.pkl`, `sce2kf_test_seen_ce.pkl`, and the depth-40 scores `sceLk40_{val,test}_seen_ce.pkl`, `sce2kfk40_{val,test}_seen_ce.pkl`.
- Pool union: `hnr27neg_train_cands.pkl`, `hnr27_{val,test}_unseen.pkl`, and the scored union lists `cel_d50_{val,test}_unseen_ce.pkl`, `celL_d50_{val,test}_unseen_ce.pkl`, `cel2kf_d50_{val,test}_unseen_ce.pkl`.
- First-stage and stack runs: `stack_full3_*`, `stack_full5_*`, `mbl_v3_*`, `mbl_x_*`, `mbl_v3_qemb_*.npy`, `qq_bm25.pkl`.
- Ridge caches: `wild/r12/era_llr/ridge_tr.npz`, `wild/r12/era_llr/ridge_all.npz`, `wild/r12/era_llr/X_tfidf.pkl`.

## Reproduction

```bash
bash run_all.sh
```

This downloads the data if missing and runs every step from `src/` in dependency order. All intermediate files go to `outputs/`. Training scripts call `set_seed(42)` (random, numpy, torch); the other steps use fixed local seeds, so every step is deterministic. The GPU stages A-F take tens of hours in total; stage G runs on CPU (final_assemble.py about 4 minutes).

| stage | what | main outputs | where it ran |
|-------|------|--------------|--------------|
| A1-A14 | BM25, bi-encoders modernbert_v1/v2 and mbl_v3 (ModernBERT-large), category features, CSLS, RRF fusions, rerank_v1 cross-encoder scores | `fused_v3_*`, `rerank_v1_full3_*`, `mbl_v3_train_cands.pkl`, `cat_v1.npz`, CSLS runs `*c_*_full.pkl` | AWS L4 |
| B1-B3 | LambdaMART stacks, review-expanded bi-encoder mbl_x | `stack_full3_*`, `stack_full5_*`, `mbl_x_*` | AWS L4 / CPU |
| C1-C2 | query-query embeddings and BM25 | `mbl_v3_qemb_*.npy`, `qq_bm25.pkl` | AWS (qq_embed.py needs a GPU) |
| D1-D7 | unseen CEs cel and celL, seen CEs sce, sce2, sceL, with val/test scores | `cel*_{val,test}_unseen_ce.pkl`, `sceL_{val,test}_seen_ce.pkl` | local RTX 4070 Ti |
| E | unseen CE cel2k (+18,000 micro-steps from celL, 2048 tokens) | `cel2kf_{val,test}_unseen_ce.pkl` | local RTX 4070 Ti, about 5 h plus test scoring |
| F | seen CE sce2k (2048 tokens, init sceL) and its test scores | `sce2kf_test_seen_ce.pkl` | local RTX 4070 Ti |
| F2 | unseen ranks 21-40 scored with cel, celL, cel2kf (`deep_pool.py --score`) | `wild/r27/deep40/deep40_*.pkl` | local RTX 4070 Ti, about 5 h |
| F3 | HN retriever: hard-negative mining (CPU), hnr27 bi-encoder training (3 epochs, val lists), then test encoding from the saved checkpoint | `hnr27neg_train_cands.pkl`, `hnr27_ckpt/`, `hnr27_{val,test}_unseen.pkl` | local RTX 4070 Ti, about 3 h |
| F4 | pool union: the first 10 hnr27 unseen items per query that are not in the depth-40 pool are scored with cel, celL, cel2kf (`pool_union.py`) | `{cel,celL,cel2kf}_d50_{val,test}_unseen_ce.pkl` | local RTX 4070 Ti, about 3 h |
| F5 | seen depth 40: sceL and sce2kf score seen candidates 1-40, ranks 1-20 copied from the depth-20 files (`seen_ce_null2.py --k 40 --reuse`) | `sceLk40_*`, `sce2kfk40_*` | local RTX 4070 Ti, about 4 h |
| G | seen share p, seen/unseen posterior and its refresh with the depth-40 seen CE scores, stack of cel, celL, cel2kf, ridge rescoring, assemblies | `safe/seen_share.json`, `mixtS_d_time_post.npy`, `cu4E_*`, `cu4d40E_*`, `cu4u50E_*`, `safe/sub_deep40_cu4E.csv`, `safe/sub_pu50sd40.csv`, `2020170359_final.csv`, `mixtS2_S1_post.npy`, `safe/sub_r28.csv` | CPU |

Test scoring of cel2kf and sce2kf can stop with CUDA out-of-memory errors; the script retries up to 41 times with `--infer_bs 8`, resuming from the partial file. The F2-F5 steps skip when their output files already exist. Stages A-F do not, so with the downloaded files use the stage G commands below instead of `run_all.sh`.

The notebooks in `aws/` are the original launchers for the first stage-A jobs. They also hold a few extra exploratory runs that the final does not use. `run_all.sh` is the reference for the order of the steps. The `/home/ec2-user/SageMaker` paths in them are the default SageMaker notebook paths.

## Final submission command

Final file: `outputs/2020170359_final.csv` = `outputs/safe/sub_pu50sd40.csv` (md5 `e2ff93274cb016388bd7cfa06bb3777b`). The second selected Kaggle file is `outputs/safe/sub_r28.csv` (md5 `dbb4921b8b8bc6680b68f60d20380f5a`): the same assembly with the seen/unseen posterior refreshed by `post_refresh.py`, which adds the depth-40 seen CE scores (top score, margin, rank of the top) to the val-vs-test classifier of `mix_time.py`. Given the stage A-F files in `outputs/`, stage G runs on CPU (from `src/`):

```bash
cd src
export PYTHONPATH=. CUDA_VISIBLE_DEVICES=-1
python seen_share.py --seen sceL --unseen celL
python mix_time.py --score_runs mbl_v3 stack_full5 --rank_run stack_full5 --seen_run stack_full3 --p 0.466 --out mixtS
python wild_r12_era_llr.py --tag cel2kE
python wild_r25_clstack_nq.py --tags cel celL cel2kf --name cu4 --publish
python wild_r13_era_llr.py --base cu4o --base_beta 1.7706 --tag cu4E --w_scale 1
python final_assemble.py --post mixtS_d_time_post.npy --U cu4E --beta 1.7706 --S sceL sce2kf --c 1.0 --name safe_cu4E
python deep_pool.py --publish
python wild_r25_clstack_nq.py --tags cel celL cel2kf --name cu4d40 --publish --depth 40
python wild_r13_era_llr.py --base cu4d40o --base_beta 1.5252 --tag cu4d40E --w_scale 1
python final_assemble.py --post mixtS_d_time_post.npy --U cu4d40E --beta 1.5252 --S sceL sce2kf --c 1.0 --name deep40_cu4E
python wild_r25_clstack_nq.py --tags cel celL cel2kf --name cu4u50 --publish --depth 50
python wild_r13_era_llr.py --base cu4u50o --base_beta 1.4037 --tag cu4u50E --w_scale 1
python final_assemble.py --post mixtS_d_time_post.npy --U cu4u50E --beta 1.4037 --S sceLk40 sce2kfk40 --c 1.0 --name pu50sd40
python post_refresh.py --stage S1 --seen "sceL=sceLk40_{split}_seen_ce.pkl" "sce2kf=sce2kfk40_{split}_seen_ce.pkl" --width 40 --p 0.466 --save
python final_assemble.py --post mixtS2_S1_post.npy --U cu4u50E --beta 1.4037 --S sceLk40 sce2kfk40 --c 1.0 --name r28
cp ../outputs/safe/sub_pu50sd40.csv ../outputs/2020170359_final.csv
```

`0.466` is `p_hat` from `outputs/safe/seen_share.json`, `1.7706` is `beta` from `outputs/wild/r25/nq/stack/cu4_params.json`, `1.5252` is `beta` from `cu4d40_params.json` and `1.4037` is `beta` from `cu4u50_params.json`; run_all.sh reads them from those files. The depth-20 build (safe_cu4E) and the depth-40 build (deep40_cu4E) are kept because they were earlier finals and the later builds reuse their posterior and caches.

The `wild_rNN` file names and folders are round numbers from my experiment history. The scripts are ordinary training and inference steps. Run names: mixtS is the seen/unseen posterior, cel2kE the ridge caches, cu4o the stack of the three unseen CEs, cu4E that stack after time rescoring, cu4d40o / cu4d40E the same with the depth-40 pool, cu4u50o / cu4u50E the same with the union pool (depth 40 plus 10 hnr27 items), hnr27 the hard-negative bi-encoder, sceLk40 / sce2kfk40 the seen CE scores at depth 40, mixtS2_S1 the refreshed posterior, safe_cu4E the depth-20 assembly, deep40_cu4E the depth-40 assembly, pu50sd40 the final assembly and r28 the second selected assembly.

## How the final file is built

1. Unseen side. The first-stage stack gives each query a list of non-training items. The pool is its top 40 plus the first 10 items of the hnr27 bi-encoder's unseen list that are not already in it (up to 50 items). The three unseen CEs (cel, celL, cel2kf) score this pool, are stacked by a conditional-logit model fitted on the 2000 val queries with equal weight per query, then rescored with a ridge model on review-timestamp features (cu4u50E). Val unseen R@1 / R@5 / R@10 = 0.5620 / 0.8035 / 0.8845 (top 40 only: 0.5620 / 0.8020 / 0.8800; top 20 only: 0.5575 / 0.7960 / 0.8680). The union adds the gold to the list for 22 of the 2000 val queries.
   Seen side. The seen CEs sceL and sce2kf score the top 40 training-item candidates of each query instead of the top 20.
2. Seen share. `seen_share.py` estimates the share p of test queries whose answer is a training item. A logistic model on the unseen CE scores is fitted on val (each val query once with its gold in the list, once with it removed); its mean test output, corrected for list difficulty with the seen CE scores, gives p = 0.466 (raw 0.452; 95% bootstrap over val queries 0.404-0.521). I fixed this rule before looking at how it changed the output. It uses no test labels and no leaderboard scores.
3. Posterior. `mix_time.py` turns a val-vs-test density ratio of model scores into a per-query probability of "seen" for the given p.
4. Slot counts. For each query the number of seen slots k maximises the model's own expected recall, pq * rs[k] + (1 - pq) * U_q[10 - k], with no target on the mean (mean k = 4.806 in the final, 4.834 at depth 40, 4.891 at depth 20).
5. Capacity-1 Sinkhorn / belief propagation. Seen candidates are reweighted by a capacity-1 Sinkhorn step, and the unseen slots are reordered by belief propagation over the same capacity-1 constraint (converged, max change 2.9e-9 after 200 iterations).

## Assumptions and hand-set constants

- The test set is assumed to be a mixture: a share p of queries whose answer is a training item and 1 - p queries drawn like the val queries (whose answers are not training items). p is estimated in step 2 above.
- The capacity-1 Sinkhorn / belief-propagation step is transductive: it uses all test queries together and assumes each catalog item is the answer of at most one test query. It uses the model scores, the posterior from step 3 and the val-calibrated rank-hit curve only; it does not use category counts, test ids, row order or labels.
- The capacity-1 assumption comes from the labelled data: in train_gold.json every item is the answer of exactly one query (20,000 queries, 20,000 distinct items). Nothing about the test file or its order is used.
- Constants not fitted on val: gamma 0.5, sink_unseen 4.0, post_sharp 0.7, rs10 0.80 and the outside-list mass 0.1 were first chosen in early rounds, partly by comparing two or three public leaderboard scores; they were kept unchanged in the final and checked afterwards on val (below). pi_c 0.3 was set by hand. The list: pi_c 0.3 (prior that the top seen candidate is correct, used by the label-free time/meta likelihood ratio), rs10 0.80 (assumed seen-side R@10 that sets the seen rank-hit curve), post_sharp 0.7 (temper on the posterior), gamma 0.5, sink_unseen 4.0, sink_tau 1.0 and an outside-list mass of 0.1 in the belief-propagation step. alpha 0.25 (weight of the time likelihood ratio) is also the best value on the labelled seen proxy.
- After building the final file I checked these constants on val. None were changed, so the CSV is the same. Method: labelled val queries implanted into the test-side assignment, unweighted recall, paired bootstrap over the 2,000 val queries. The check scripts are not in this repository.
  - slot scale c = 1: c from 0.9 to 1.4 stays within 0.001 of c = 1, so 1 is on the val plateau.
  - outside-list mass 0.1: the measured miss rate of the unseen CE list on val is 0.0945 (95% CI 0.082-0.108).
  - sink_unseen 4.0: 2 and 8 move val recall by less than 0.001. sink_tau 1.0: a max-likelihood fit on the labelled seen proxy gives 1.5, one grid step away; the grid gain at 2 comes only from the seen side at the grid edge and is not used.
  - belief-propagation unseen reorder: turning it off loses 0.004 on val, so it stays.
  - post_sharp 0.7: a val balance check prefers 1.0, but switching shows no expected gain and can lose 0.002; 0.7 is kept as shrinkage of the posterior.
  - rs10 0.80 and the curve shape: a seen curve measured on the labelled proxy, mixed with a per-row softmax curve, was tested with a rule written beforehand and failed (unseen hit went down), so the original curve stays.
  - p (0.466): seen_share.py with other raw CE score sets gives 0.40 to 0.48, all inside the shipped 95% interval 0.404-0.521. Scores fitted on val labels (stacked CE outputs) are not used for p because they are not comparable between val and test; an earlier "narrowest interval" selection rule would have picked them and was dropped for that reason.
  - pi_c 0.3, gamma 0.5, alpha 0.25: cannot be checked this way (the proxy has no retrieval score and the implanted prior is drawn from the posterior itself).

## Results

| method | val unseen R@10 | Kaggle public | Kaggle private |
|--------|-----------------|---------------|----------------|
| final (first Kaggle selection, `2020170359_final.csv`): unseen pool union (depth 40 plus 10 hnr27 items, cu4u50E), seen CEs sceL + sce2kf at depth 40, p from seen_share.py, Sinkhorn / BP | 0.8845 | 0.86665 | TBD |
| second Kaggle selection (`safe/sub_r28.csv`): same plus a posterior refreshed with depth-40 seen CE features (post_refresh.py), built by the commands above | 0.8845 | 0.86443 | TBD |
| unseen pool depth 40 (cu4d40E), seen CEs at depth 20 | 0.8800 | 0.86494 | TBD |
| same with unseen pool depth 20 (cu4E) | 0.8680 | 0.85849 | TBD |

The files in the first two rows both passed their validation checks (val recall and the val assignment check described above). The version with the refreshed posterior was uploaded first and scored 0.86443; the version without it scored 0.86665 and is the primary final file. Both are the two Kaggle final selections: they differ only at the posterior step, but about 73% of test rows differ (top-10 overlap 8.90 of 10), and the private score is the better of the two. Ordering the two checked files by public score is the only use of public scores for the final code after the depth-20 build (last row).

Two early diagnostic submissions restricted to training items or to non-training items (public 0.42421 and 0.37345) showed that many test answers are training items; the final code does not use these scores, and the same fact follows from val labels and model scores alone (seen_share.py, p = 0.466). Earlier submissions used a seen share taken from the leaderboard, a fixed mean seen-slot count and category-count constraints. None of these are in the final code: p comes only from seen_share.py (val labels and model scores), the slot counts come from the expected-recall rule, and there is no category constraint.

## Reproduction notes

- Stage G was re-run on CPU into a separate folder from the same inputs, using only the files in this repository and running the stage G lines of `run_all.sh` as they are. It gave byte-identical files for all three builds: depth 20 (md5 `4f10ebafa939ab850a7bb715cb7912a0`), depth 40 (md5 `3bfdf4395da45dbc65ad6a89abd92280`) and the final pool-union file (md5 `e2ff93274cb016388bd7cfa06bb3777b`), 2026-12-18. In the same run the F2-F5 lines found their outputs and skipped.
- For union lists the unseen tail after the CE-scored items is the stack order minus those items. When the CE list is a prefix of the stack order (depth 20 or 40) this is the same as before, which is why the earlier builds keep their bytes.
- The hnr27 test lists come from a separate `--epochs 0` run on the saved checkpoint, as in run_all.sh. A CPU re-run of `hn_mine.py` gave a byte-identical negatives file. `final_assemble.py` also checks that its steps reproduce the step dumps, that the belief-propagation step turned off gives back the step-4 file bytes, and the file format (19,858 rows, 10 unique ids per row).
- `wild_r13_era_llr.py` loads the ridge caches in `outputs/wild/r12/era_llr/` when they exist. Rebuilt caches (4 BLAS threads) differed from the originals by up to 1e-3 in an earlier check, which moves a small number of rows; keep the original caches to get the same bytes.
- Stages A-F were not re-run. GPU training is not bit-reproducible across machines and library versions (an early local re-run of mix_time.py against the AWS-built inputs gave corr 0.998; the stage G re-run above, from the same inputs, is byte-identical), so a full re-run should give a close but not identical CSV.
- Two details I could not fully confirm: A2 batch size (`--bs 64` from the AWS notebook), and D1 run as a single command (originally a training run plus a separate rerank run after a crash fix).
- `final_assemble.py`, `wild_r25_clstack_nq.py`, `wild_r13_era_llr.py` and `seen_share.py` refuse to overwrite their outputs; use a new `--name` / `--tag` or a fresh `OUT_DIR` to re-run.
