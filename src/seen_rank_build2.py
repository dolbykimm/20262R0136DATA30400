import csv, os, pickle, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from common import OUT_DIR, load_all, write_submission
SR = Path(os.environ.get("SCR_DIR", OUT_DIR / "seen_rank")); ksf, bd, sd, name = sys.argv[1:5]
REF = sys.argv[5] if len(sys.argv) > 5 else "sub_sr_meta.csv"; REFKS = sys.argv[6] if len(sys.argv) > 6 else "ac6_ks.pkl"
catalog, _, test = load_all(); cat_ids = np.array([it["item_id"] for it in catalog]); tq = {q["query_id"] for q in test}; del catalog, test
A = pickle.load(open(SR / ksf, "rb")); qids, ks = A["qids"], A["ks"]
D0 = pickle.load(open(SR / bd, "rb"))["q"]; D1 = pickle.load(open(SR / sd, "rb"))["q"]
rows = []
for q, k in zip(qids, ks):
    s_list, u_list = D1[q]["s_list"], D0[q]["u_list"]
    pick = s_list[:k] + u_list[:10 - k]
    for x in s_list[k:] + u_list[10 - k:]:
        if len(pick) >= 10: break
        pick.append(x)
    rows.append(list(cat_ids[pick[:10]]))
p = SR / f"sub_{name}.csv"; write_submission(p, qids, rows, cat_ids)
new = list(csv.reader(open(p))); hdr, new = new[0], {r[0]: r[1:] for r in new[1:]}
ok = len(new) == 19858 and all(len(v) == 10 and len(set(v)) == 10 for v in new.values())
print(f"{p}: header {hdr[:2]}..., rows {len(new)}, format ok {ok}, ids match test {set(new) == tq}, mean ks {ks.mean():.3f}")
if (SR / REF).exists():
    ref_name = REF
    ref = {r[0]: r[1:] for r in list(csv.reader(open(SR / ref_name)))[1:]}
    chs = [q for q in ref if set(ref[q]) != set(new[q])]; cho = [q for q in ref if ref[q] != new[q]]
    nsw = [len(set(new[q]) - set(ref[q])) for q in chs]
    print(f"  vs {ref_name}: top-10 SET changed {len(chs)} (swapped/row mean {np.mean(nsw):.2f}, dist {np.bincount(nsw).tolist()}), order-only {len(cho) - len(chs)}")
    pickle.dump(chs, open(SR / f"{name}_changed_rows.pkl", "wb"))
if (SR / REFKS).exists():
    A0 = pickle.load(open(SR / REFKS, "rb")); k0 = dict(zip(A0["qids"], A0["ks"]))
    d = np.array([k - k0[q] for q, k in zip(qids, ks)])
    print(f"  ks vs {REFKS}: changed {np.mean(d != 0):.3f} (+:{(d > 0).sum()} -:{(d < 0).sum()}), mean {np.mean(list(k0.values())):.3f} -> {ks.mean():.3f}")
