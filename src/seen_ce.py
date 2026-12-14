import argparse
import pickle
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from common import OUT_DIR, SEED, item_text, load_all, set_seed, split_train

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="answerdotai/ModernBERT-large")
ap.add_argument("--tag", default="sce")
ap.add_argument("--seen_run", default="stack_full3")
ap.add_argument("--doc", default="meta_rev", choices=["meta_rev", "rev"], help="document = metadata + reviews, or reviews only")
ap.add_argument("--epochs", type=int, default=1)
ap.add_argument("--group", type=int, default=8)
ap.add_argument("--bs", type=int, default=1)
ap.add_argument("--accum", type=int, default=16)
ap.add_argument("--lr", type=float, default=1e-5)
ap.add_argument("--optim", default="adamw8bit", choices=["adamw", "fused", "adamw8bit"])
ap.add_argument("--max_len", type=int, default=512)
ap.add_argument("--side_chars", type=int, default=900, help="character budget per review side (split evenly over its reviews)")
ap.add_argument("--meta_chars", type=int, default=300)
ap.add_argument("--neg_depth", type=int, default=30)
ap.add_argument("--k", type=int, default=20)
ap.add_argument("--extra_qq", type=int, default=0, help="also score the top-N review-BM25 training-item neighbours not already in the --seen_run top-k")
ap.add_argument("--reuse", default=None, help="tag of an earlier *_seen_ce.pkl from the same checkpoint: copy its pair scores")
ap.add_argument("--out_tag", default=None, help="output tag (default --tag)")
ap.add_argument("--infer_bs", type=int, default=64)
ap.add_argument("--log_every", type=int, default=500)
ap.add_argument("--save_every", type=int, default=3200)
ap.add_argument("--resume", action="store_true")
ap.add_argument("--skip_train", action="store_true")
ap.add_argument("--splits", nargs="+", default=["proxy", "val", "test"])
ap.add_argument("--mem_frac", type=float, default=0.85)
ap.add_argument("--smoke", action="store_true")
ap.add_argument("--init_from", default=None, help="start training from this tag's checkpoint (e.g. a second epoch)")
ap.add_argument("--plan_seed", type=int, default=0, help="offset for the training-plan RNG (different review splits/negatives)")
args = ap.parse_args()

set_seed(SEED)
torch.backends.cuda.matmul.allow_tf32 = True
dev = "cuda"
if args.mem_frac < 1:
    torch.cuda.set_per_process_memory_fraction(args.mem_frac)
catalog, train, test = load_all()
cat_ids = np.array([it["item_id"] for it in catalog]); id2idx = {c: i for i, c in enumerate(cat_ids)}
meta = [item_text(it, max_desc=args.meta_chars)[:args.meta_chars] for it in catalog]
tr, va = split_train(train)
sv = np.zeros(len(cat_ids), bool); sv[[id2idx[q["item_id"]] for q in tr]] = True
st = np.zeros(len(cat_ids), bool); st[[id2idx[q["item_id"]] for q in train]] = True
rec = {id2idx[q["item_id"]]: [r["text"] for r in q["reviews"]] for q in train}
qmap = {q["query_id"]: q for q in train + test}
gold = {q["query_id"]: id2idx[q["item_id"]] for q in train}
qq = pickle.load(open(OUT_DIR / "qq_bm25.pkl", "rb"))


def side(texts):
    per = max(80, args.side_chars // max(1, len(texts)))
    return " | ".join(t[:per] for t in texts)


def doc(item, texts):
    return side(texts) if args.doc == "rev" else meta[item] + " || " + side(texts)


def neighbours(qid, own, mask, depth):
    d = qq.get(qid, {})
    return [i for i, _ in sorted(d.items(), key=lambda kv: -kv[1]) if mask[i] and i != own][:depth]


tr_items = [id2idx[q["item_id"]] for q in tr]
neg_pool = [neighbours(q["query_id"], it, sv, args.neg_depth) for q, it in zip(tr, tr_items)]
if args.smoke:
    tr = tr[:256]; tr_items = tr_items[:256]; neg_pool = neg_pool[:256]; args.save_every = 10 ** 9; args.log_every = 20
print(f"train items {len(tr)}, neg pool median {int(np.median([len(n) for n in neg_pool]))}", flush=True)

ckdir = OUT_DIR / f"{args.tag}_ckpt"
state_path = OUT_DIR / f"{args.tag}_state.pt"
src = str(ckdir) if (args.skip_train or (args.resume and state_path.exists())) else (str(OUT_DIR / f"{args.init_from}_ckpt") if args.init_from else args.model)
tok = AutoTokenizer.from_pretrained(src)
model = AutoModelForSequenceClassification.from_pretrained(src, num_labels=1).to(dev)


def score(qs, ds):
    b = tok(qs, ds, padding=True, truncation="longest_first", max_length=args.max_len, return_tensors="pt").to(dev)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return model(**b).logits.squeeze(-1).float()


t0 = time.time()
if not args.skip_train and args.epochs > 0:
    model.gradient_checkpointing_enable()
    model.train()
    if args.optim == "adamw8bit":
        import bitsandbytes as bnb
        opt = bnb.optim.AdamW8bit(model.parameters(), lr=args.lr, weight_decay=0.01)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, fused=args.optim == "fused")
    rng = random.Random(SEED + args.plan_seed)
    plan = []
    for ep in range(args.epochs):
        order = list(range(len(tr))); rng.shuffle(order)
        for s in range(0, len(order) - args.bs + 1, args.bs):
            mb = []
            for i in order[s:s + args.bs]:
                kq = rng.choice([2, 3])
                perm = list(range(5)); rng.shuffle(perm)
                pool = neg_pool[i] if len(neg_pool[i]) >= args.group - 1 else neg_pool[i] + rng.sample([x for x in tr_items if x != tr_items[i]], args.group - 1)
                negs = rng.sample(pool[:args.neg_depth], args.group - 1)
                neg_sub = [rng.sample(range(5), 5 - kq) for _ in negs]
                mb.append((i, perm[:kq], perm[kq:], negs, neg_sub))
            plan.append(mb)
    n_upd = len(plan) // args.accum
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * n_upd), max(1, n_upd))
    start = 0
    if args.resume and state_path.exists():
        stt = torch.load(state_path, weights_only=False)
        opt.load_state_dict(stt["opt"]); sched.load_state_dict(stt["sched"]); start = stt["step"]
        print(f"resumed at micro-step {start}/{len(plan)}", flush=True)
    run_loss = []
    for m in range(start, len(plan)):
        qs, ds = [], []
        for i, qi, di, negs, neg_sub in plan[m]:
            it = tr_items[i]; R = rec[it]
            qt = side([R[j] for j in qi])
            qs.append(qt); ds.append(doc(it, [R[j] for j in di]))
            for n, sub in zip(negs, neg_sub):
                qs.append(qt); ds.append(doc(n, [rec[n][j] for j in sub]))
        logits = score(qs, ds).view(len(plan[m]), args.group)
        loss = F.cross_entropy(logits, torch.zeros(len(plan[m]), dtype=torch.long, device=dev)) / args.accum
        loss.backward(); run_loss.append(loss.item() * args.accum)
        if (m + 1) % args.accum == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        if (m + 1) % args.log_every == 0:
            el = time.time() - t0
            print(f"step {m + 1}/{len(plan)} loss {np.mean(run_loss[-args.log_every:]):.4f} {el:.0f}s "
                  f"(eta {(len(plan) - m - 1) * el / (m + 1 - start) / 3600:.2f}h) mem {torch.cuda.max_memory_allocated() / 2**30:.1f}G", flush=True)
        if (m + 1) % args.save_every == 0 and (m + 1) % args.accum == 0:
            model.save_pretrained(ckdir); tok.save_pretrained(ckdir)
            torch.save({"opt": opt.state_dict(), "sched": sched.state_dict(), "step": m + 1}, state_path)
            print(f"checkpoint at {m + 1}", flush=True)
    model.save_pretrained(ckdir); tok.save_pretrained(ckdir)
    del opt, sched
    torch.cuda.empty_cache()
model.eval(); model.to(torch.bfloat16)


@torch.no_grad()
def score_pairs(pairs, label):
    order = sorted(range(len(pairs)), key=lambda p: len(pairs[p][0]) + len(pairs[p][1]))
    out = np.zeros(len(pairs), np.float32)
    for s in range(0, len(order), args.infer_bs):
        ch = order[s:s + args.infer_bs]
        out[ch] = score([pairs[p][0] for p in ch], [pairs[p][1] for p in ch]).cpu().numpy()
        if (s // args.infer_bs) % 500 == 0:
            print(f"  {label} {s}/{len(pairs)} pairs {time.time() - t0:.0f}s", flush=True)
    return out


def run_proxy():
    rng = random.Random(SEED + 1)
    rows, pairs = [], []
    for q in (va[:60] if args.smoke else va):
        it = id2idx[q["item_id"]]; R = rec[it]
        perm = list(range(5)); rng.shuffle(perm)
        negs = neighbours(q["query_id"], it, sv, 19)
        cands = [it] + negs
        qt = side([R[j] for j in perm[:3]])
        for c in cands:
            texts = [R[j] for j in perm[3:]] if c == it else [rec[c][j] for j in rng.sample(range(5), 2)]
            pairs.append((qt, doc(c, texts)))
        rows.append((q["query_id"], cands))
    sc = score_pairs(pairs, "proxy")
    k = 0; ranks, out = [], []
    for qid, cands in rows:
        s = sc[k:k + len(cands)]; k += len(cands)
        ranks.append(int((s > s[0]).sum())); out.append((qid, cands, s))
    ranks = np.array(ranks)
    print(f"proxy-seen (val items, 1 positive + 19 BM25 neighbours): CE R@1 {np.mean(ranks == 0):.4f} R@3 {np.mean(ranks < 3):.4f} "
          f"MRR {np.mean(1 / (ranks + 1)):.4f}; BM25 order R@1 = share of positives ranked first by BM25 is n/a (positive not in BM25 list)", flush=True)
    pickle.dump(out, open(OUT_DIR / f"{args.tag}_proxy.pkl", "wb"))
    return out


def run_split(split):
    run = pickle.load(open(OUT_DIR / f"{args.seen_run}_{split}_full.pkl", "rb"))
    mask = sv if split == "val" else st
    qids = list(run["query_ids"])
    if args.smoke:
        qids = qids[:40]
    W = args.k + args.extra_qq
    cand = np.full((len(qids), W), -1, np.int64)
    known = {}
    if args.reuse:
        old = pickle.load(open(OUT_DIR / f"{args.reuse}_{split}_seen_ce.pkl", "rb"))
        for q, c, e in zip(old["query_ids"], old["cand"], old["ce"]):
            for x, v in zip(c, e):
                if x >= 0:
                    known[(q, int(x))] = float(v)
    pairs, where = [], []
    ce = np.full((len(qids), W), -1e4, np.float32)
    n_new = 0
    for a, q in enumerate(qids):
        c = [int(x) for x in run["cand"][a] if mask[x]][:args.k]
        if args.extra_qq:
            cs = set(c)
            c += [x for x in neighbours(q, -1, mask, 3 * args.extra_qq) if x not in cs][:args.extra_qq]
        cand[a, :len(c)] = c
        qt = side([r["text"] for r in qmap[q]["reviews"]])
        for j, x in enumerate(c):
            if (q, x) in known:
                ce[a, j] = known[(q, x)]
            else:
                pairs.append((qt, doc(x, rec[x]))); where.append((a, j)); n_new += 1
    print(f"{split}: {n_new} new pairs, {len(known)} reused", flush=True)
    sc = score_pairs(pairs, split) if pairs else []
    for (a, j), v in zip(where, sc):
        ce[a, j] = v
    pickle.dump({"query_ids": qids, "cand": cand, "ce": ce}, open(OUT_DIR / f"{args.out_tag or args.tag}_{split}_seen_ce.pkl", "wb"))
    top = ce.max(1); top = top[top > -1e3]
    print(f"{split}: {len(qids)} queries, max seen-CE score quantiles 10/50/90 = "
          + " ".join(f"{np.percentile(top, p):.2f}" for p in (10, 50, 90)), flush=True)


proxy = None
for split in args.splits:
    if split == "proxy":
        proxy = run_proxy()
    else:
        run_split(split)
if proxy is not None:
    pos = np.array([s[0] for _, _, s in proxy]); neg = np.concatenate([s[1:] for _, _, s in proxy])
    print(f"proxy positive score quantiles 10/50/90 = {np.percentile(pos, 10):.2f} {np.percentile(pos, 50):.2f} {np.percentile(pos, 90):.2f}; "
          f"negatives 50/90/99 = {np.percentile(neg, 50):.2f} {np.percentile(neg, 90):.2f} {np.percentile(neg, 99):.2f}")
print("done", f"{time.time() - t0:.0f}s")
