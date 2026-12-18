import argparse, os, pickle, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from common import OUT_DIR, item_text, load_all, split_train

ap = argparse.ArgumentParser()
ap.add_argument("--score", action="store_true")
ap.add_argument("--publish", action="store_true")
ap.add_argument("--tags", nargs="+", default=["cel", "celL", "cel2kf"])
ap.add_argument("--splits", nargs="+", default=["val", "test"])
ap.add_argument("--bs", type=int, default=16)
A = ap.parse_args()
D = 40
OD = OUT_DIR / "wild/r27/deep40"; OD.mkdir(parents=True, exist_ok=True)
CFG = {"cel2kf": ("cel2k_ckpt", 2048, 1500), "celL": ("celL_ckpt", 1024, 500), "cel": ("cel_ckpt", 512, 300)}


def deep_path(t, sp):
    p = OD / f"deep40_{t}_{sp}.pkl"
    return OD / "deep40_val.pkl" if (t, sp) == ("cel2kf", "val") and not p.exists() else p


def score(tag, split):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.cuda.set_per_process_memory_fraction(0.75)
    CK, ML, RC = CFG[tag]
    catalog, train, test = load_all()
    cat_ids = np.array([it["item_id"] for it in catalog]); id2idx = {c: i for i, c in enumerate(cat_ids)}
    tr, va = split_train(train)
    sv = np.zeros(len(cat_ids), bool); sv[[id2idx[q["item_id"]] for q in (tr if split == "val" else train)]] = True
    qmap = {q["query_id"]: q for q in (va if split == "val" else test)}
    E = pickle.load(open(OUT_DIR / f"{tag}_{split}_unseen_ce.pkl", "rb"))
    run = pickle.load(open(OUT_DIR / f"stack_full5_{split}_full.pkl", "rb"))
    qids = list(E["query_ids"]); assert qids == list(run["query_ids"]); nq = len(qids)
    cand = np.full((nq, D), -1, np.int64); base = np.zeros((nq, D), np.float32); ce = np.full((nq, D), np.nan, np.float32)
    for k in range(nq):
        c = np.asarray(run["cand"][k]); s = np.asarray(run["score"][k], np.float32); keep = ~sv[c]
        cu, su = c[keep][:D], s[keep][:D]
        n0 = int((E["cand"][k] >= 0).sum()); assert (cu[:n0] == E["cand"][k][:n0]).all()
        cand[k, :len(cu)], base[k, :len(cu)] = cu, su
        ce[k, :n0] = E["ce"][k][:n0]
    ce[cand < 0] = -1e4
    part = OD / f"deep40_{tag}_{split}_partial.pkl"
    if part.exists():
        old = pickle.load(open(part, "rb")); assert old["query_ids"] == qids and (old["cand"] == cand).all(); ce = old["ce"]
    pairs = list(zip(*np.where(np.isnan(ce))))
    tok = AutoTokenizer.from_pretrained(str(OUT_DIR / CK))
    model = AutoModelForSequenceClassification.from_pretrained(str(OUT_DIR / CK), num_labels=1, attn_implementation="sdpa").to("cuda").eval().to(torch.bfloat16)
    docs = {}
    doc = lambda c: docs.setdefault(c, item_text(catalog[c], max_desc=1000))
    qtx = lambda i: " | ".join(r["text"][:RC] for r in qmap[qids[i]]["reviews"])
    pairs.sort(key=lambda p: len(qtx(p[0])) + len(doc(int(cand[p]))))
    t0 = time.time()
    with torch.no_grad():
        for s in range(0, len(pairs), A.bs):
            ch = pairs[s:s + A.bs]
            b = tok([qtx(i) for i, _ in ch], [doc(int(cand[i, j])) for i, j in ch], padding=True, truncation="longest_first", max_length=ML, return_tensors="pt").to("cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(**b).logits.squeeze(-1).float().cpu().numpy()
            for (i, j), v in zip(ch, out): ce[i, j] = v
            if (s // A.bs) % 100 == 0:
                print(f"  {s}/{len(pairs)} pairs {time.time() - t0:.0f}s", flush=True)
                pickle.dump({"query_ids": qids, "cand": cand, "ce": ce}, open(part, "wb"))
    assert np.isfinite(ce).all()
    pickle.dump({"query_ids": qids, "cand": cand, "base": base, "ce": ce}, open(OD / f"deep40_{tag}_{split}.pkl", "wb"))


def publish(tag, split):
    o = pickle.load(open(OUT_DIR / f"{tag}_{split}_unseen_ce.pkl", "rb")); d = pickle.load(open(deep_path(tag, split), "rb"))
    oc, c = o["cand"], d["cand"]; n0 = oc.shape[1]; v = oc >= 0
    assert list(d["query_ids"]) == list(o["query_ids"]) and c.shape == (len(oc), D)
    assert np.array_equal(np.where(v, c[:, :n0], -1), oc)
    assert np.array_equal(d["base"][:, :n0][v], o["base"][v]) and np.array_equal(d["ce"][:, :n0][v], o["ce"][v])
    m = c >= 0; assert np.isfinite(d["ce"][m]).all()
    cand = c.astype(oc.dtype); base = np.zeros(c.shape, o["base"].dtype); ce = np.full(c.shape, -1e4, o["ce"].dtype)
    base[m], ce[m] = d["base"][m], d["ce"][m]
    p = OUT_DIR / f"{tag}_d{D}_{split}_unseen_ce.pkl"
    pickle.dump({"query_ids": list(o["query_ids"]), "cand": cand, "base": base, "ce": ce}, open(p, "xb"))
    print(f"published {p.name}: rows {len(cand)}, mean list length {m.sum(1).mean():.2f} (depth-20 {v.sum(1).mean():.2f})", flush=True)


for t in A.tags:
    for sp in A.splits:
        if A.score and not deep_path(t, sp).exists():
            score(t, sp)
        if A.publish:
            publish(t, sp)
