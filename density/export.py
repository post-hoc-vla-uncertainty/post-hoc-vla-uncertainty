"""Export the main-study baseline scores and the SAVE baseline arms to data/density/ in the formats of
data/final_save_v1. No model, simulator or GPU is used. (score_q5.py writes the Q5 files directly.)

  main_scores.csv            per evaluation condition (score_main_study.py)
  main_pool_task_means.csv   task means over the candidate pool (score_main_study.py)
  acquisition_success.csv    success at rounds 0, 5, 10, 15 (round 0: the shared preparatory policy)
  acquisition_selections.csv the five demonstrations per round with their scores
  acquisition_costs.csv      scoring time per round: end of the previous round to the written selection (file times)

    python density/export.py --project PATH_TO_STUDY_PROJECT
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

RELEASE = Path(__file__).resolve().parents[1]
OUT = RELEASE / "data/density"
HEADS = ["maha_ctx", "gmm_ctx", "maha_dec", "gmm_dec"]
SEEDS, ROUNDS = (1000, 1001, 1002), (0, 10)
TASKS = [f"libero_10/{i}" for i in range(10)]


def main_study(scores_dir):
    cond = pd.read_csv(RELEASE / "data/final_save_v1/conditions.csv")
    exported_pools = pd.read_csv(RELEASE / "data/final_save_v1/pool_task_means.csv")
    rows, pools = [], []
    for s in SEEDS:
        for r in ROUNDS:
            q = json.loads((scores_dir / f"random_{s}_r{r:02d}.json").read_text())
            p = json.loads((scores_dir / f"random_{s}_r{r:02d}_pool.json").read_text())
            pos = {k: i for i, k in enumerate(q["ids"])}
            sub = cond[(cond.seed == s) & (cond["round"] == r)]
            idx = [pos[c] for c in sub.condition]
            for h in ("h1", "h2"):  # same observations and embeddings as the exported paper scores
                assert np.abs(np.asarray(q[h])[idx] - sub[h].values).max() < 1e-5, (s, r, h)
                ref = exported_pools[(exported_pools.seed == s) & (exported_pools["round"] == r) & (exported_pools["head"] == h)]
                assert np.abs(ref.set_index("task").pool_mean.reindex(TASKS).values
                              - np.array([p["task_means"][h][t] for t in TASKS])).max() < 1e-5, (s, r, h, "pool")
            for c, i in zip(sub.condition, idx):
                rows.append(dict(seed=s, round=r, condition=c, **{h: q[h][i] for h in HEADS}))
            for h in HEADS:
                for t in TASKS:
                    pools.append(dict(seed=s, round=r, head=h, task=t, pool_mean=p["task_means"][h][t]))
    pd.DataFrame(rows).to_csv(OUT / "main_scores.csv", index=False, float_format="%.9g")
    pd.DataFrame(pools).to_csv(OUT / "main_pool_task_means.csv", index=False, float_format="%.9g")


def acquisition(runs):
    paper = pd.read_csv(RELEASE / "data/final_save_v1/acquisition_success.csv")
    succ, sel, cost = [], [], []
    for arm in HEADS:
        for s in SEEDS:
            d = runs / arm / f"seed_{s}"
            r0 = paper[(paper.arm == "h1") & (paper.seed == s) & (paper["round"] == 0)].iloc[0]
            succ.append({**r0.to_dict(), "arm": arm, "provenance": "shared_preparatory_policy"})
            for r in (5, 10, 15):
                e = json.loads((d / f"round_{r:03d}/reference_evaluation/reference_evaluation.json").read_text())
                per = {int(t["task_id"]): t["success_rate"] for t in e["per_task"]}
                succ.append(dict(arm=arm, seed=s, round=r, query_slots=5 * r, success=e["macro_avg_success_rate"],
                                 **{f"task_{i}": per[i] for i in range(10)}, rollouts_per_task=e["n_rollouts_per_task"],
                                 provenance="density_baseline_SAVE_evaluation"))
            for r in range(1, 16):
                j = json.loads((d / f"round_{r:03d}/selection.json").read_text())
                for k, demo in enumerate(j["selected_ids"]):
                    sel.append(dict(arm=arm, seed=s, round=r, rank=k, demo_id=demo, task=int(demo.split("/")[1]),
                                    preparatory=int(demo in j["prior_pretraining"]),
                                    previously_acquired=int(demo in j["prior_acquisition"]), score=j["scores"][demo]))
                if r > 1:
                    prev = d / f"round_{r - 1:03d}"
                    ends = [p for p in (prev / "reference_evaluation/reference_evaluation.json", prev / "model_0.json") if p.exists()]
                    cost.append(dict(job=f"acquire_{arm}_{s}_{r:02d}", kind="acquire", arm=arm, seed=s, round=r,
                                     seconds=os.path.getmtime(d / f"round_{r:03d}/selection.json") - max(map(os.path.getmtime, ends)),
                                     device="NVIDIA GeForce RTX 3090", source="file_times"))
    pd.DataFrame(succ)[paper.columns].to_csv(OUT / "acquisition_success.csv", index=False)
    pd.DataFrame(sel).to_csv(OUT / "acquisition_selections.csv", index=False, float_format="%.9g")
    pd.DataFrame(cost).to_csv(OUT / "acquisition_costs.csv", index=False, float_format="%.6g")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", type=Path, required=True, help="study project (UQ-VLA with study/ applied)")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    main_study(a.project / "outputs/density/main")
    acquisition(a.project / "storage/extensions/density_save_v1/runs")
    print(f"wrote {OUT}")
