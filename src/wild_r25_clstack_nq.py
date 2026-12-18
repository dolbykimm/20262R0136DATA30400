import os, sys, pickle, json, argparse, hashlib, re
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from scipy.optimize import minimize
from common import OUT_DIR, load_all

ap = argparse.ArgumentParser()
ap.add_argument("--tags", nargs="+", required=True)
ap.add_argument("--name", required=True)
ap.add_argument("--publish", action="store_true")
ap.add_argument("--depth", type=int, default=20, choices=[20, 40, 50])
A = ap.parse_args()
TAGS = A.tags
REF = "cel2kf"
SUF = "" if A.depth == 20 else f"_d{A.depth}"
OD = OUT_DIR / "wild/r25/nq/stack"; OD.mkdir(parents=True, exist_ok=True)
fn = OD / f"{A.name}.log"
fh = open(fn, "x", encoding="utf8")
def out(s=""):
    print(s, flush=True); fh.write(s + "\n"); fh.flush()

zs = lambda s: (np.asarray(s, float) - np.mean(s)) / (np.std(s) + 1e-9)
catalog, train, test = load_all()
cat_ids = np.array([it["item_id"] for it in catalog]); id2idx = {c: i for i, c in enumerate(cat_ids)}
gold = {q["query_id"]: id2idx[q["item_id"]] for q in train}
del catalog, train, test


def load(split):
    V = {}
    for t in TAGS + [REF]:
        p = OUT_DIR / f"{t}{SUF}_{split}_unseen_ce.pkl"
        if not p.exists():
            return None, t
        V[t] = pickle.load(open(p, "rb"))
    r = V[REF]
    for t, v in V.items():
        assert v["query_ids"] == r["query_ids"] and np.array_equal(v["cand"], r["cand"]), t
        m = r["cand"] >= 0
        assert np.allclose(v["base"][m], r["base"][m]), t
        assert np.all(np.isfinite(v["ce"][m])), t
    return V, None


def feats(V, qi):
    r = V[REF]; m = r["cand"][qi] >= 0
    zb = zs(r["base"][qi][m])
    return zb, np.c_[zb, np.array([zs(V[t]["ce"][qi][m]) for t in TAGS]).T]


def fit_cl(Xs, Ls, w):
    d = Xs[0].shape[1]
    def f(th):
        tot, gr = 0.0, np.zeros(d)
        for X, l, wi in zip(Xs, Ls, w):
            s = X @ th; s -= s.max(); p = np.exp(s); p /= p.sum()
            tot -= wi * np.log(p[l.argmax()] + 1e-12); gr -= wi * (X[l.argmax()] - p @ X)
        return tot / w.sum() + 1e-3 * th @ th, gr / w.sum() + 2e-3 * th
    return minimize(f, np.zeros(d), jac=True, method="L-BFGS-B").x


VV, miss = load("val"); assert VV is not None, miss
QV = VV[REF]["query_ids"]; NQ = len(QV)
rv_q = list(pickle.load(open(OUT_DIR / "stack_full5_val_full.pkl", "rb"))["query_ids"])
assert rv_q == list(QV), "val qid order differs from stack_full5"
W = np.ones(NQ)
FE, LAB, ZB = [], [], []
for qi, q in enumerate(QV):
    zb, X = feats(VV, qi); c = VV[REF]["cand"][qi]; c = c[c >= 0]
    FE.append(X); LAB.append((c == gold[q]).astype(float)); ZB.append(zb)
inpool = np.array([l.sum() > 0 for l in LAB])
fold = np.arange(NQ) % 5; np.random.default_rng(7).shuffle(fold)
ths = []
for k in range(5):
    tri = [i for i in range(NQ) if fold[i] != k and inpool[i]]
    ths.append(fit_cl([FE[i] for i in tri], [LAB[i] for i in tri], W[tri]))
TH = np.mean(ths, 0)
names = ["zb"] + [f"z_{t}" for t in TAGS]
out(f"tags {TAGS}")
out(f"val queries {NQ}, gold in pool {inpool.sum()} ({inpool.mean():.4f})")
out("fold weights:\n" + "\n".join("  " + " ".join(f"{v:+.3f}" for v in th) for th in ths))
out("CL weights (mean of 5 folds, FIXED): " + " ".join(f"{n}:{v:+.3f}" for n, v in zip(names, TH)))
assert TH[0] > 0.05
thf = fit_cl([FE[i] for i in range(NQ) if inpool[i]], [LAB[i] for i in range(NQ) if inpool[i]], W[inpool])
out("info only, single full fit: " + " ".join(f"{n}:{v:+.3f}" for n, v in zip(names, thf)))


def make_ce(V, th_):
    r = V[REF]; ce = np.full_like(r["ce"], -10000.0); sds, S_all = [], []
    for qi in range(len(r["query_ids"])):
        zb, X = feats(V, qi); S = X @ th_; e = S / th_[0] - zb
        m = r["cand"][qi] >= 0; ce[qi][m] = e.astype(np.float32); sds.append(np.std(e)); S_all.append(S)
    return {"query_ids": list(r["query_ids"]), "cand": r["cand"].copy(), "base": r["base"].copy(), "ce": ce}, np.array(sds), S_all


def agree(d, S_all, beta):
    same, same1 = 0, 0
    for qi in range(len(d["query_ids"])):
        m = d["cand"][qi] >= 0
        key = zs(d["base"][qi][m]) + beta * zs(d["ce"][qi][m])
        a, b = np.argsort(-key, kind="stable")[:10], np.argsort(-S_all[qi], kind="stable")[:10]
        same += np.array_equal(a, b); same1 += a[0] == b[0]
    n = len(d["query_ids"]); return same / n, same1 / n


dv, sdv, Sv = make_ce(VV, TH)
BETA = float(np.round(np.median(sdv), 4))
out(f"sd(ce) over val queries: median {np.median(sdv):.4f} q10 {np.quantile(sdv, .1):.4f} q90 {np.quantile(sdv, .9):.4f} -> BETA {BETA} (fixed)")
ag, ag1 = agree(dv, Sv, BETA)
out(f"val agreement with stack order: identical top-10 order {ag:.4f}, same top-1 {ag1:.4f} (logged only)")
md5 = lambda p: hashlib.md5(Path(p).read_bytes()).hexdigest()
pickle.dump(dv, open(OD / f"{A.name}_val_insample_unseen_ce.pkl", "xb"))

r = VV[REF]; ce = np.full_like(r["ce"], -10000.0)
for qi in range(NQ):
    th = ths[fold[qi]]; S = FE[qi] @ th; m = r["cand"][qi] >= 0
    ce[qi][m] = (S / th[0] - ZB[qi]).astype(np.float32)
pv = OD / f"{A.name}oof_val_unseen_ce.pkl"
pickle.dump({"query_ids": list(QV), "cand": r["cand"].copy(), "base": r["base"].copy(), "ce": ce}, open(pv, "xb"))
out(f"wrote {pv} md5 {md5(pv)}")

TH3 = np.array([float(v) for v in re.search(r"CL weights \(mean of 5 folds, FIXED\): (.*)", fn.read_text(encoding="utf8")).group(1).replace(":", " ").split()[1::2]])
out(f"TH (log, 3 dp) {TH3.tolist()}")
VT, miss = load("test"); assert VT is not None, miss
dt, sdt, St = make_ce(VT, TH3)
out(f"test sd(ce) median {np.median(sdt):.4f}")
ref = pickle.load(open(OUT_DIR / f"{REF}{SUF}_test_unseen_ce.pkl", "rb"))
assert dt["query_ids"] == ref["query_ids"] and np.array_equal(dt["cand"], ref["cand"])
pt = OD / f"{A.name}_test_unseen_ce.pkl"
pickle.dump(dt, open(pt, "xb"))
out(f"wrote {pt} md5 {md5(pt)}")
json.dump({"tags": TAGS, "weights": dict(zip(names, TH.tolist())), "weights_3dp": TH3.tolist(), "beta": BETA, "val_agree_top10": ag},
          open(OD / f"{A.name}_params.json", "x"), indent=1)
if A.publish:
    for src, sp in ((pv, "val"), (pt, "test")):
        d = OUT_DIR / f"{A.name}o_{sp}_unseen_ce.pkl"; open(d, "xb").write(src.read_bytes()); out(f"published {d} md5 {md5(d)}")
out(f"log {fn}")
