"""Baseline scores for the context study (Q5): E1 starting observations and E3 execution traces.

Run from the Q5 working directory (UQ-VLA with q5/ applied, kv_heads at the root) after q5_e1.py and
q5_e3_capture.py, which store the KV-Ctx and KV-Dec embeddings per seed s:
  outputs/q5/seed{s}/e1/{support.npz, support_dense.npz}   support embeddings (initial frames / every 10th frame)
  outputs/q5/seed{s}/e1/features/task*_state*.npz          embeddings of the clean and perturbed starting observations
  outputs/q5/seed{s}/e3_v2/task*_state*_<event>.npz         embeddings along the executions
Each baseline is fitted in the space of the head it is compared with, on the same support as the head. E1 is scored
with both supports, as in data/q5 (e1_scores.csv.gz: initial, e1_scores_dense.csv.gz: dense), E3 with the dense
support, as the paper. Writes data/density/q5_e1_scores.csv.gz, q5_e1_scores_dense.csv.gz and q5_e3_traces.csv.gz.
CPU only.

    python density/score_q5.py --release PATH_TO_THIS_REPOSITORY
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(Path.cwd() / "kv_heads"), str(HERE.parent / "kv_heads")]
from baselines import Baselines  # noqa: E402
from kv_reference import KVCtxHead, KVDecHead  # noqa: E402

SEEDS = (0, 1, 2)
HEADS = ("maha_ctx", "gmm_ctx", "maha_dec", "gmm_dec")


class Space:
    """The preprocessing of one paper head, fitted on a support set."""

    def __init__(self, kind, support):
        self.kind = kind
        self.head = (KVCtxHead() if kind == "ctx" else KVDecHead()).fit(support)

    def __call__(self, x):
        if self.kind == "ctx":
            return self.head._project(x).astype(np.float64)
        return self.head._prepare(torch.as_tensor(np.asarray(x), dtype=torch.float32)).numpy().astype(np.float64)


def fit(seed, support_file):
    s = np.load(Path(f"outputs/q5/seed{seed}/e1/{support_file}"))
    models = {}
    for kind, key in (("ctx", "kv_ctx"), ("dec", "kv_dec")):
        space = Space(kind, s[key])
        models[kind] = (space, Baselines(space(s[key])))
    return models


def scores(models, ctx, dec):
    out = {}
    for kind, x in (("ctx", ctx), ("dec", dec)):
        space, base = models[kind]
        for name, v in base.score(space(x)).items():
            out[f"{name}_{kind}"] = v
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", type=Path, default=HERE.parent, help="this repository (output: data/density)")
    out = ap.parse_args().release / "data" / "density"
    out.mkdir(parents=True, exist_ok=True)
    traces = []
    for support, name, file in (("initial", "q5_e1_scores.csv.gz", "support.npz"),
                                ("dense", "q5_e1_scores_dense.csv.gz", "support_dense.npz")):
        rows = []
        for seed in SEEDS:
            t0 = time.time()
            models = fit(seed, file)
            for path in sorted(Path(f"outputs/q5/seed{seed}/e1/features").glob("task*_state*.npz")):
                d = np.load(path)
                task, state = int(path.stem.split("_")[0][4:]), int(path.stem.split("_")[1][5:])
                sc = scores(models, d["kv_ctx"], d["kv_dec"])
                for i, v in enumerate(d["variants"]):
                    rows.append({"seed": seed, "task": f"libero_10/{task}", "init_state_id": state, "variant": str(v),
                                 **{h: float(sc[h][i]) for h in HEADS}})
            if support == "dense":  # E3 is scored with the dense support, as the paper heads
                for path in sorted(Path(f"outputs/q5/seed{seed}/e3_v2").glob("task*_state*_*.npz")):
                    task_s, state_s, event = path.stem.split("_", 2)
                    task, state = int(task_s[4:]), int(state_s[5:])
                    run = "event" if event != "clean" else ("clean" if state in (0, 1) else "calibration")
                    d = np.load(path)
                    sc = scores(models, d["kv_ctx"], d["kv_dec"])
                    for h in HEADS:
                        for step, v in zip(d["steps"], sc[h]):
                            traces.append((seed, f"libero_10/{task}", state, event, run, int(step), h, float(v), np.nan))
            print(f"{support} support, seed {seed}: GMM components ctx {models['ctx'][1].gmm_k}, "
                  f"dec {models['dec'][1].gmm_k} ({time.time() - t0:.0f}s)", flush=True)
        pd.DataFrame(rows).to_csv(out / name, index=False, float_format="%.9g")
    columns = ["seed", "task", "init_state_id", "event", "run", "env_step", "head", "score", "percentile"]
    pd.DataFrame(traces, columns=columns).to_csv(out / "q5_e3_traces.csv.gz", index=False, float_format="%.9g")
    print(f"wrote {out}/q5_*", flush=True)


if __name__ == "__main__":
    main()
