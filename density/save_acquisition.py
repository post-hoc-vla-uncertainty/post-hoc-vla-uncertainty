"""SAVE demonstration acquisition guided by a baseline (Q2, Q3), with the final study's protocol and code.

Arms (study folder storage/extensions/density_save_v1; the final study is only read):
  maha_ctx / gmm_ctx  Mahalanobis distance / GMM negative log-likelihood in the space of KV-Ctx (h1): its projection,
                      its support, its probes averaged with its probe weights
  maha_dec / gmm_dec  the same in the space of KV-Dec (h2), Ledoit-Wolf-whitened pooled decoder features
Each round r = 1..15, as the final study's h1/h2 arms: the study's score_head fits the round's head on the current
support (pretraining demonstrations + those acquired so far) and caches the features of the 379 candidates; the
baseline scores them in that head's space; SAVE's own selection (worker.upstream_select: task weights U^2.5, top-k
within the task, the seed's selection stream) picks five; worker.train fine-tunes the previous policy (4,000 updates);
worker.reference evaluates rounds 5, 10 and 15 (30 rollouts per task). Round 0 is the shared preparatory policy.

Run from the study project with its environment (scripts/extensions_env.sh) and one GPU:

    python /path/to/this/repository/density/save_acquisition.py ARM SEED
"""
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

PROJECT = Path.cwd()
sys.path[:0] = [str(PROJECT / "src"), str(PROJECT / "scripts"), str(Path(__file__).resolve().parent)]
from uq_extensions.common import atomic_json, identity, model_identity, read_json  # noqa: E402
from uq_extensions.config import FeatureConfig  # noqa: E402
from uq_extensions.data import candidate_view  # noqa: E402
from uq_extensions.estimators import flatten_groups, probe_weights  # noqa: E402
from uq_finalstudy.design import round_dir  # noqa: E402
from uq_finalstudy.heads import collaborator_features, collaborator_module, score_head  # noqa: E402
from uq_finalstudy.worker import acquired, group_for, models, reference, support_view, train, upstream_select  # noqa: E402
from uq_followup.estimators import Estimator  # noqa: E402
from uq_followup.features import cache_bank  # noqa: E402
from baselines import Baselines  # noqa: E402

PAPER = PROJECT / "storage/extensions/final_save_v1"
ROOT = PROJECT / "storage/extensions/density_save_v1"
ARMS = {"maha_ctx": "h1", "maha_dec": "h2", "gmm_ctx": "h1", "gmm_dec": "h2"}
EVAL_ROUNDS = (5, 10, 15)
DEVICE = "cuda"


def setup(arm, seed):
    ROOT.mkdir(parents=True, exist_ok=True)
    if not (ROOT / "declaration.json").exists():
        shutil.copy2(PAPER / "declaration.json", ROOT / "declaration.json")
    first = round_dir(ROOT, arm, seed, 0)
    if not (first / "model_0.json").exists():  # the shared preparatory policy, as the final study's KV arms
        first.mkdir(parents=True, exist_ok=True)
        shutil.copy2(round_dir(PAPER, ARMS[arm], seed, 0) / "model_0.json", first / "model_0.json")


def fit_dir(mh, head, support, row):
    spec = dict(model=mh, support=[(c.id, c.input_hash) for c in support.candidates], recipe=row)
    d = ROOT / "fits" / mh / head / identity(spec)
    if head == "h1" and not (d / "estimator.npz").exists():
        source = Path(read_json(d / "reuse.json")["source"])
        d = source if (source / "estimator.npz").exists() else source / "estimator"
    return d


def baseline(arm, support_z, query_z):
    base = Baselines(support_z)
    print(f"{arm}: GMM {base.gmm_k} components on {base.pca.n_components_} dims, {len(support_z)} support rows", flush=True)
    return base.score(query_z)[arm.split("_")[0]]


def acquire(arm, seed, r, declaration):
    head = ARMS[arm]
    manifest, support = support_view(ROOT, declaration, dict(arm=arm, seed=seed, round=r), r - 1)
    pool = candidate_view(manifest, manifest["target_ids"])
    model = models(ROOT, arm, seed, r - 1)[0]
    mh = model_identity(model)
    score_head(ROOT, declaration, head, model, support, {"pool": pool}, device=DEVICE)  # fits the head, caches features
    features = ROOT / "features" / mh
    row = declaration["recipes"][head]
    if head == "h1":
        est = Estimator.load(row, fit_dir(mh, "h1", support, row), DEVICE)
        config = FeatureConfig(**row["features"])
        x = cache_bank(features, model, pool, config, (config.bank,), role="query", device=DEVICE, batch_size=4)[config.bank]
        flat, probes = flatten_groups(x)
        raw = baseline(arm, est.model.z.detach().cpu().numpy(), np.asarray(est.model.projection.transform(flat)))
        values = raw.reshape(-1, probes) @ probe_weights(probes, config)
    else:
        kv = collaborator_module(declaration["project"]).KernelVariance.load(fit_dir(mh, "h2", support, row) / "kernel.pt", device=DEVICE)
        q = torch.as_tensor(collaborator_features(features, model, pool, device=DEVICE), device=DEVICE)
        values = baseline(arm, kv.support.detach().cpu().numpy(), kv._prepare(q.to(kv.support.dtype)).detach().cpu().numpy())
    scores = dict(zip(pool.ids, map(float, values)))
    group = group_for(declaration, seed)
    ids = upstream_select(pool, scores, arm, group["selection_seed"], r)
    if len(ids) != 5 or len(set(ids)) != 5:
        raise ValueError("Acquisition must reveal exactly five distinct demonstrations")
    old, known = set(acquired(ROOT, arm, seed, r - 1)), set(manifest["pretraining_ids"])
    atomic_json(round_dir(ROOT, arm, seed, r) / "selection.json", dict(
        selected_ids=ids, scores=scores, support_ids=support.ids, policy_hashes=[mh], head_space=head,
        new_unique_ids=[i for i in ids if i not in old | known], prior_acquisition=[i for i in ids if i in old],
        prior_pretraining=[i for i in ids if i in known], selection_seed=group["selection_seed"],
        provenance=f"density_baseline_acquisition_{arm}", rule="upstream_SAVE"))
    print(f"ACQUIRED {arm} seed {seed} round {r}: {ids}; new={len(set(ids) - old - known)}", flush=True)


def stage(name, arm, seed, r):
    """One step in this (fresh) process, as the final study's launcher runs one job per process."""
    declaration = read_json(ROOT / "declaration.json")
    d = round_dir(ROOT, arm, seed, r)
    if name == "acquire":
        acquire(arm, seed, r, declaration)
    elif name == "train":
        train(ROOT, declaration, dict(arm=arm, seed=seed, round=r, member=0, output=str(d / "model_0.json")))
    elif name == "reference":
        reference(ROOT, declaration, dict(arm=arm, seed=seed, round=r, output=str(d / "reference.json")), DEVICE)


def run(arm, seed, attempts=4, wait=600):
    """Each step in its own process, so no GPU memory carries over; a step that fails with a CUDA out-of-memory
    error (e.g. another job on the GPU) is retried after a pause."""
    setup(arm, seed)
    for r in range(1, read_json(ROOT / "declaration.json")["rounds"] + 1):
        d = round_dir(ROOT, arm, seed, r)
        t0 = time.time()
        steps = [("acquire", d / "selection.json"), ("train", d / "model_0.json")]
        if r in EVAL_ROUNDS:
            steps.append(("reference", d / "reference.json"))
        for name, done in steps:
            for attempt in range(1, attempts + 1):
                if done.exists():
                    break
                p = subprocess.run([sys.executable, "-u", __file__, "--stage", name, arm, str(seed), str(r)],
                                   capture_output=True, text=True)
                sys.stdout.write(p.stdout[-20000:]); sys.stdout.write(p.stderr[-20000:]); sys.stdout.flush()
                if p.returncode == 0 and done.exists():
                    break
                oom = "out of memory" in p.stderr.lower() or "CUBLAS_STATUS_ALLOC_FAILED" in p.stderr or \
                      "reference evaluation failed" in p.stderr.lower()
                if not oom or attempt == attempts:
                    raise RuntimeError(f"{name} failed for {arm} seed {seed} round {r} (attempt {attempt})")
                print(f"RETRY {name} {arm} seed {seed} round {r}: GPU memory error, attempt {attempt}; waiting {wait}s", flush=True)
                time.sleep(wait)
        print(f"ROUND DONE {arm} seed {seed} round {r} ({time.time() - t0:.0f}s)", flush=True)
    print(f"ARM DONE {arm} seed {seed}", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "--stage":
        stage(sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]))
    else:
        run(sys.argv[1], int(sys.argv[2]))
