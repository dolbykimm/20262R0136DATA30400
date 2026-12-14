import os, sys, runpy, pickle
import numpy as np
dump, uce, beta, tag = sys.argv[1:5]; c = float(sys.argv[5])
sys.argv = ["seen_rank_alloc.py", "--dump", dump, "--unseen_ce", uce, "--beta", beta, "--out", "acS_" + tag]
G = runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), "seen_rank_alloc.py"), run_name="ac")
Q, qids, rs, ru, UQ, SCR = G["Q"], G["qids"], G["rs"], G["ru"], G["UQ"], G["SCR"]
PQ = np.array([Q[q]["pq"] for q in qids]); UT = np.array([UQ.get(q, ru) for q in qids])
K = np.arange(11)
ks_of = lambda c: np.argmax(PQ[:, None] * c * rs[None, :] + (1 - PQ[:, None]) * UT[:, 10 - K], 1)
ks = ks_of(c)
print(f"ac6x {tag}: c {c:.4f} mean ks {ks.mean():.3f} dist {np.bincount(ks, minlength=11).tolist()}")
pickle.dump({"qids": qids, "ks": ks, "c": c}, open(SCR / f"ac6_ks_{tag}.pkl", "wb"))
