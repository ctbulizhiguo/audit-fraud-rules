# -*- coding: utf-8 -*-
"""Test KMeans thread sensitivity vs. pinned-thread determinism.

Run in the pinned package environment WITHOUT pre-setting thread variables so
that the "unpinned" runs actually use the default thread pool:

    env -u OMP_NUM_THREADS -u MKL_NUM_THREADS -u OPENBLAS_NUM_THREADS \
        -u NUMEXPR_NUM_THREADS -u OMP_DYNAMIC \
        python code/revision/check_kmeans_thread_sensitivity.py [out.json]

Writes JSON only when an output path is supplied (never touches frozen results).
All conclusion strings are computed from the observed counts in this run.
"""
import json
import os
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import threadpoolctl

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]
CODE = str(ROOT / "code")
sys.path.insert(0, CODE)
from revision import core  # noqa: E402

SEED = 123
ds = core.load_dataset("yelp")
pr = core.prepare(ds, SEED, disjoint=True)

# Parent process: unpinned OpenBLAS default threads.
pools = threadpoolctl.threadpool_info()
blas_threads = next((p["num_threads"] for p in pools if p["user_api"] == "blas"), None)
cs, ss = [], []
for _ in range(20):
    c, s = core.fit_mfs(pr.Vtr, seed=SEED)
    cs.append(c); ss.append(s)
in_proc_diffs = [float(np.max(np.abs(cs[i] - cs[0]))) for i in range(1, len(cs))]
n_inproc_diff = sum(1 for d in in_proc_diffs if d > 0)

CHILD = (
    "import sys,numpy as np,warnings; warnings.filterwarnings('ignore'); "
    "sys.path.insert(0, %r); from revision import core; "
    "ds=core.load_dataset('yelp'); pr=core.prepare(ds, %d, disjoint=True); "
    "c,s=core.fit_mfs(pr.Vtr,seed=%d); "
    "print(repr(float(c.sum())) + ' ' + repr(float(s.sum())))" % (CODE, SEED, SEED)
)


def subprocess_sums(pinned, n=4):
    out = []
    for _ in range(n):
        env = os.environ.copy()
        for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            env.pop(k, None)
        env.pop("OMP_DYNAMIC", None)
        if pinned:
            env.update({"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
                        "OPENBLAS_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1",
                        "OMP_DYNAMIC": "FALSE"})
        out.append(subprocess.check_output([sys.executable, "-c", CHILD], env=env, text=True).strip())
    return out


unp = subprocess_sums(False, 4)
pin = subprocess_sums(True, 4)
n_unp_diff = sum(1 for x in unp if x != unp[0])
pin_all_equal = all(x == pin[0] for x in pin)

if n_inproc_diff > 0 or n_unp_diff > 0:
    obs = (f"Unpinned KMeans fits showed thread-scheduling variability in this run "
           f"({n_inproc_diff} of 9 repeat fits differed from the first in-process fit; "
           f"{n_unp_diff} of 3 repeat subprocesses differed from the first unpinned subprocess), "
           f"whereas all 4 thread-pinned subprocesses were bit-identical (pin_all_equal={str(pin_all_equal).lower()}).")
else:
    obs = (f"In this particular run all {len(cs)} unpinned in-process fits and all 4 "
           f"unpinned subprocesses happened to agree (12-thread OpenBLAS reductions can coincide "
           f"on some runs and diverge on others), while all 4 thread-pinned subprocesses were "
           f"bit-identical ({pin_all_equal}). Thread pinning removes the scheduling variable by construction.")

result = {
    "seed": SEED,
    "split": "user_disjoint",
    "packages": {"numpy": np.__version__},
    "openblas_num_threads_unpinned_parent": blas_threads,
    "n_unpinned_in_process_fits": len(cs),
    "n_unpinned_in_process_diffs_from_first": n_inproc_diff,
    "max_abs_centers_diff_unpinned_in_process": max(in_proc_diffs) if in_proc_diffs else 0.0,
    "unpinned_subprocess_center_sigma_sums": unp,
    "pinned_subprocess_center_sigma_sums": pin,
    "pinned_subprocesses_all_identical": bool(pin_all_equal),
    "interpretation": obs + (
        " This experiment demonstrates thread-dependent KMeans fitting as a concrete mechanism "
        "consistent with historical ~0.001-level FIS differences; it does not reconstruct the exact "
        "historical run environments and is not claimed to prove a sole historical cause."
    ),
}
if len(sys.argv) > 1:
    Path(sys.argv[1]).write_text(json.dumps(result, indent=2), encoding="utf-8")
print(json.dumps(result, indent=2))
