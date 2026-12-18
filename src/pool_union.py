import argparse, os, pickle, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault("CE_SAFE_ATTN", "1")
import numpy as np
from common import OUT_DIR, item_text, load_all, split_train

ap = argparse.ArgumentParser()
ap.add_argument("--tag", required=True, choices=["cel2kf", "celL", "cel"])
ap.add_argument("--splits", nargs="+", default=["val", "test"])
ap.add_argument("--hn", default="hnr27")
ap.add_argument("--bs", type=int, default=None)
A = ap.parse_args()
CFG = {"cel2kf": ("cel2k_ckpt", 2048, 1500, 12), "celL": ("celL_ckpt", 1024, 500, 32), "cel": ("cel_ckpt", 512, 300, 32)}
NEW, D0 = 10, 40
D = D0 + NEW
WD = OUT_DIR / "pool_union"; WD.mkdir(parents=True, exist_ok=True)
DEEP = OUT_DIR / "wild/r27/deep40"


def d40(tag, split):
    o = pickle.load(open(OUT_DIR / f"{tag}_{split}_unseen_ce.pkl", "rb"))
    p = DEEP / f"deep40_{tag}_{split}.pkl"
    if (tag, split) == ("cel2kf", "val") and not p.exists():
        p = DEEP / "deep40_val.pkl"
    d = pickle.load(open(p, "rb"))
    oc, c = o["cand"], d["cand"]; n0 = oc.shape[1]; v = oc >= 0
    assert list(d["query_ids"]) == list(o["query_ids"]) and c.shape == (len(oc), D0)
    assert np.array_equal(np.where(v, c[:, :n0], -1), oc)
    m = c >= 0
    cand = c.astype(oc.dtype); base = np.zeros(c.shape, o["base"].dtype); ce = np.full(c.shape, -1e4, o["ce"].dtype)
    base[m], ce[m] = d["base"][m], d["ce"][m]
    return {"query_ids": list(o["query_ids"]), "cand": cand, "base": base, "ce": ce}


def build(split):
    up = WD / f"union_{split}.pkl"
    if up.exists():
        return pickle.load(open(up, "rb"))
    r = d40("cel2kf", split)
    h = pickle.load(open(OUT_DIR / f"{A.hn}_{split}_unseen.pkl", "rb"))
    s5 = pickle.load(open(OUT_DIR / f"stack_full5_{split}_full.pkl", "rb"))
    qids = list(r["query_ids"]); assert list(h["query_ids"]) == qids and list(s5["query_ids"]) == qids
    nq = len(qids); cand = np.full((nq, D), -1, np.int64); base = np.zeros((nq, D), np.float32); isnew = np.zeros((nq, D), bool)
    for k in range(nq):
        m = r["cand"][k] >= 0; c0 = r["cand"][k][m]; n0 = len(c0); assert m[:n0].all()
        cand[k, :n0] = c0; base[k, :n0] = r["base"][k][:n0]
        pool = set(c0.tolist()); new = [int(c) for c in h["cand"][k] if int(c) not in pool][:NEW]
        assert len(new) == NEW
        sc = dict(zip(np.asarray(s5["cand"][k]).tolist(), np.asarray(s5["score"][k], np.float32).tolist())); mn = min(sc.values())
        for j, c in enumerate(new):
            cand[k, n0 + j] = c; base[k, n0 + j] = sc.get(c, mn); isnew[k, n0 + j] = True
    U = {"query_ids": qids, "cand": cand, "base": base, "isnew": isnew}
    pickle.dump(U, open(up, "wb"))
    print(f"built {up.name}: nq {nq} new pairs {isnew.sum()} mean width {(cand >= 0).sum(1).mean():.2f}", flush=True)
    return U


model = tok = None


def score_split(split):
    global model, tok
    out = OUT_DIR / f"{A.tag}_d{D}_{split}_unseen_ce.pkl"
    if out.exists():
        print(f"{out.name} exists, skip", flush=True)
        return
    U = build(split); qids, cand, isnew = U["query_ids"], U["cand"], U["isnew"]; nq = len(qids)
    O = d40(A.tag, split); assert list(O["query_ids"]) == qids
    ce = np.full((nq, D), np.nan, np.float32); ce[cand < 0] = -1e4
    for k in range(nq):
        n0 = int((O["cand"][k] >= 0).sum()); assert (O["cand"][k][:n0] == cand[k, :n0]).all(); ce[k, :n0] = O["ce"][k][:n0]
    assert np.isnan(ce).sum() == isnew.sum()
    part = WD / f"part_{A.tag}_{split}.pkl"
    if part.exists():
        old = pickle.load(open(part, "rb")); assert old["query_ids"] == qids and (old["cand"] == cand).all(); ce = old["ce"]
        print(f"resumed: {np.isnan(ce).sum()} left", flush=True)
    CK, ML, RC, BS = CFG[A.tag]
    bs = A.bs or BS
    catalog, train, test = load_all(); tr, va = split_train(train)
    qmap = {q["query_id"]: q for q in (va if split == "val" else test)}
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    if model is None:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.cuda.set_per_process_memory_fraction(0.75)
        tok = AutoTokenizer.from_pretrained(str(OUT_DIR / CK))
        model = AutoModelForSequenceClassification.from_pretrained(str(OUT_DIR / CK), num_labels=1, attn_implementation="sdpa").to("cuda").eval().to(torch.bfloat16)
    docs, qt = {}, {}
    doc = lambda c: docs.setdefault(c, item_text(catalog[c], max_desc=1000))

    def qtx(i):
        if i not in qt:
            qt[i] = " | ".join(r["text"][:RC] for r in qmap[qids[i]]["reviews"])
        return qt[i]

    @torch.no_grad()
    def score(ch):
        b = tok([qtx(i) for i, _ in ch], [doc(int(cand[i, j])) for i, j in ch], padding=True, truncation="longest_first", max_length=ML, return_tensors="pt").to("cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return model(**b).logits.squeeze(-1).float().cpu().numpy()

    t0 = time.time(); rng = np.random.default_rng(0)
    cp = [(int(i), int(rng.integers(0, 20))) for i in rng.choice(nq, 160)]
    cp = [(i, j) for i, j in cp if not isnew[i, j] and cand[i, j] >= 0][:128]
    got = np.concatenate([score(cp[s:s + bs]) for s in range(0, len(cp), bs)]); ref = np.array([ce[i, j] for i, j in cp])
    rr = np.corrcoef(ref, got)[0, 1]
    print(f"rescore check on {len(cp)} scored pairs: pearson {rr:.5f} mad {np.abs(ref - got).mean():.4f}", flush=True)
    if rr < 0.995:
        sys.stdout.flush(); os._exit(5)
    pairs = list(zip(*np.where(np.isnan(ce)))); pairs.sort(key=lambda p: len(qtx(p[0])) + len(doc(int(cand[p]))))
    print(f"{split}: nq {nq} pairs to score {len(pairs)}", flush=True)
    for s in range(0, len(pairs), bs):
        ch = pairs[s:s + bs]
        for (i, j), v in zip(ch, score(ch)):
            ce[i, j] = v
        if (s // bs) % 200 == 0:
            print(f"  {s}/{len(pairs)} pairs {time.time() - t0:.0f}s", flush=True)
            pickle.dump({"query_ids": qids, "cand": cand, "ce": ce}, open(part, "wb"))
    assert np.isfinite(ce).all()
    pickle.dump({"query_ids": qids, "cand": cand.astype(O["cand"].dtype), "base": U["base"].astype(O["base"].dtype), "ce": ce.astype(O["ce"].dtype)},
                open(out, "wb"))
    print(f"wrote {out.name} {time.time() - t0:.0f}s", flush=True)


for sp in A.splits:
    score_split(sp)
sys.stdout.flush(); os._exit(0)
