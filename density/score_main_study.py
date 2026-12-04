"""Baseline scores for the main study (Q1, Q4): the six policies behind the calibration and referral numbers (Random
arm, seeds 1000-1002, rounds 0 and 10), on the 500 evaluation conditions and on the candidate pool.

Run from the study project (UQ-VLA with study/ applied, final study in storage/extensions/final_save_v1) with its
Python environment and a GPU. For each policy the support (pretraining demonstrations plus those acquired through that
round) and the query observations come from the study records; KV-Ctx (h1) and KV-Dec (h2) are the study's fitted
heads, loaded, not refitted. The query embeddings are re-extracted with the study's feature code, and h1/h2 are
rescored and checked against the study's exported scores, which confirms the embeddings. The baselines are fitted on
each head's projected support and score the projected queries; KV-Ctx's several probes per observation are averaged
with the head's own probe weights. Writes outputs/density/main/random_<seed>_r<round>{,_pool}.json; density/export.py
turns them into data/density/main_*.csv.

    python /path/to/this/repository/density/score_main_study.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

PROJECT = Path.cwd()
sys.path[:0] = [str(PROJECT / "src"), str(PROJECT / "scripts"), str(Path(__file__).resolve().parent)]
from uq_extensions.common import identity, model_identity, read_json  # noqa: E402
from uq_extensions.config import FeatureConfig  # noqa: E402
from uq_extensions.data import candidate_view  # noqa: E402
from uq_extensions.estimators import flatten_groups, probe_weights  # noqa: E402
from uq_extensions.protocol import Candidate, CandidateView  # noqa: E402
from uq_finalstudy.heads import collaborator_features, collaborator_module  # noqa: E402
from uq_finalstudy.worker import models, support_view  # noqa: E402
from uq_followup.estimators import Estimator  # noqa: E402
from uq_followup.features import cache_bank  # noqa: E402
from baselines import Baselines  # noqa: E402

ROOT = PROJECT / "storage/extensions/final_save_v1"
OUT = PROJECT / "outputs/density/main"
DEVICE = "cuda"


def fit_dir(mh, head, support, row):
    spec = dict(model=mh, support=[(c.id, c.input_hash) for c in support.candidates], recipe=row)
    d = ROOT / "fits" / mh / head / identity(spec)
    if head == "h1" and not (d / "estimator.npz").exists():  # head reused from the follow-up study
        d = Path(read_json(d / "reuse.json")["source"]).parent if (d / "reuse.json").exists() else d
        d = d if (d / "estimator.npz").exists() else d / "estimator"
    return d


def score_view(seed, round_, view, role):
    """h1, h2 and the four baselines for the observations of a candidate view."""
    declaration = read_json(ROOT / "declaration.json")
    job = dict(arm="random", seed=seed, round=round_, policy_id=f"random_{seed}_r{round_:02d}")
    manifest, support = support_view(ROOT, declaration, job, round_)
    if view is None:  # the candidate pool (LIBERO-10 demonstration starts)
        view = candidate_view(manifest, manifest["target_ids"])
    model = models(ROOT, "random", seed, round_)[0]
    mh = model_identity(model)
    features = OUT / "features" / mh
    out = {}
    # KV-Ctx (h1): the study's fitted estimator, queries re-embedded
    row = declaration["recipes"]["h1"]
    est = Estimator.load(row, fit_dir(mh, "h1", support, row), DEVICE)
    config = FeatureConfig(**row["features"])
    x = cache_bank(features, model, view, config, (config.bank,), role=role, device=DEVICE, batch_size=4)[config.bank]
    out["h1"] = est.score(x)
    flat, probes = flatten_groups(x)
    base = Baselines(est.model.z.detach().cpu().numpy())
    for name, v in base.score(np.asarray(est.model.projection.transform(flat))).items():
        out[f"{name}_ctx"] = v.reshape(-1, probes) @ probe_weights(probes, config)
    # KV-Dec (h2): the study's fitted kernel, queries re-embedded
    row2 = declaration["recipes"]["h2"]
    kv = collaborator_module(declaration["project"]).KernelVariance.load(fit_dir(mh, "h2", support, row2) / "kernel.pt", device=DEVICE)
    q = torch.as_tensor(collaborator_features(features, model, view, device=DEVICE), device=DEVICE)
    out["h2"] = kv.score(q).cpu().numpy()
    base2 = Baselines(kv.support.detach().cpu().numpy())
    for name, v in base2.score(kv._prepare(q.to(kv.support.dtype)).detach().cpu().numpy()).items():
        out[f"{name}_dec"] = v
    info = dict(support_episodes=len(support.ids), gmm_components=[int(base.gmm_k), int(base2.gmm_k)])
    return view, out, info


def policy(seed, round_):
    pid = f"random_{seed}_r{round_:02d}"
    path = OUT / f"{pid}.json"
    if path.exists():
        return
    t0 = time.time()
    query = CandidateView([Candidate(**r) for r in read_json(ROOT / f"evaluations/{pid}/initial_inputs.json")])
    _, scores, info = score_view(seed, round_, query, "query")
    out = {"ids": query.ids, "tasks": list(query.tasks), **info, **{h: np.asarray(v).tolist() for h, v in scores.items()}}
    for head in ("h1", "h2"):  # the re-extracted embeddings reproduce the study's exported scores
        exported = read_json(ROOT / f"scores/{pid}/{head}/scores.json")
        ref = dict(zip(exported["ids"], exported["scores"]))
        out[f"{head}_max_abs_diff_vs_export"] = float(np.abs(np.array(out[head]) - np.array([ref[i] for i in query.ids])).max())
        assert out[f"{head}_max_abs_diff_vs_export"] < 1e-5, (pid, head, out[f"{head}_max_abs_diff_vs_export"])
    OUT.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out))
    print(f"{pid}: support {info['support_episodes']}, GMM components {info['gmm_components']} ({time.time() - t0:.0f}s)", flush=True)


def pool(seed, round_):
    """Task means over the candidate pool, which the calibration correlates with task success."""
    pid = f"random_{seed}_r{round_:02d}"
    path = OUT / f"{pid}_pool.json"
    if path.exists():
        return
    view, scores, info = score_view(seed, round_, None, "pool")
    tasks = np.asarray(view.tasks)
    means = {h: {t: float(np.mean(np.asarray(v)[tasks == t])) for t in sorted(set(tasks))} for h, v in scores.items()}
    OUT.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"task_means": means, "pool_size": len(view.ids), **info}))
    print(f"{pid} pool: {len(view.ids)} observations", flush=True)


if __name__ == "__main__":
    for s in (1000, 1001, 1002):
        for r in (0, 10):
            policy(s, r)
            pool(s, r)
