"""Mahalanobis and Gaussian-mixture baselines: every number of the paper, from the scores in data/density/.

The baselines score the same policy embeddings as the kernel heads, each in the preprocessed space of the head it is
compared with (subscript Ctx: the KV-Ctx projection, Dec: the KV-Dec whitening); see density/ for how the scores were
produced. Mahal.: squared Mahalanobis distance to the support mean (Ledoit-Wolf covariance). GMM: negative
log-likelihood of a full-covariance Gaussian mixture on the first 64 principal components, components chosen by BIC.

  main study (Q1, Q4)  calibration, referral and per-round rows, within-task failure AUROC (Figure 4b), computed
                       with the functions of analysis.py on data/final_save_v1/conditions.csv
  acquisition (Q2, Q3) SAVE arms guided by each baseline, as the paper's arms (data/density/acquisition_*.csv)
  context study (Q5)   detection AUROCs (S1-S17, E1-E12) and referral under perturbations, with q5_analysis.py
                       run on data/q5 extended by the baseline scores

Writes data/derived/density_*.csv and .json and tables/generated/density_*.tex, and checks every table row against
the values printed in the paper (data/density/paper_values.json); stops on a mismatch. Run analysis.py first.
Needs numpy, pandas, scipy and matplotlib; the context study takes about half an hour on one CPU core.

    python scripts/density_baselines.py [--skip-q5]
"""
import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analysis as paper  # noqa: E402
from analysis import DERIVED, ROOT, ROUNDS, SEEDS, TABLES, TASKS, pm  # noqa: E402

DENSITY = ROOT/'data/density'
HEADS = ['maha_ctx', 'gmm_ctx', 'maha_dec', 'gmm_dec']
LABEL = {'maha_ctx': r'Mahal.$_{\rm Ctx}$', 'gmm_ctx': r'GMM$_{\rm Ctx}$',
         'maha_dec': r'Mahal.$_{\rm Dec}$', 'gmm_dec': r'GMM$_{\rm Dec}$'}
CHECKS = {}


def emit(name, lines):
    (TABLES/f'density_{name}.tex').write_text('\n'.join(lines)+'\n')
    CHECKS[name] = lines


def main_study():
    conditions = pd.read_csv(paper.DATA/'conditions.csv').merge(
        pd.read_csv(DENSITY/'main_scores.csv'), on=['seed', 'round', 'condition'], how='left', validate='one_to_one')
    assert not conditions[HEADS].isna().any().any()
    pools = pd.read_csv(DENSITY/'main_pool_task_means.csv')
    rows = []
    for seed in SEEDS:
        for rnd in ROUNDS:
            d = paper.cohort(conditions, seed, rnd); tasks, p, s = d.task.values, d.primary.values, d.supervisor.values
            rates = d.groupby('task').primary.mean().reindex(TASKS).values
            for head in HEADS:
                x = d[head].values
                pool = pools[(pools.seed == seed) & (pools['round'] == rnd) & (pools['head'] == head)]
                rho, r = paper.task_correlations(pool.set_index('task').pool_mean.reindex(TASKS).values, rates)
                ref, _, _ = paper.referral(x, p, s, tasks)
                rows.append(dict(head=head, seed=seed, round=rnd, neg_spearman=rho, neg_pearson=r,
                                 global_nauc=ref['global_nauc'], within_nauc=ref['within_nauc'],
                                 automation=ref['automation'], within_failure_auroc=paper.within_failure_auroc(x, p, tasks)))
    by_seed = pd.DataFrame(rows)
    by_seed.to_csv(DERIVED/'density_main_by_seed.csv', index=False, float_format='%.6g')
    mean_0_10 = by_seed.groupby(['head', 'seed']).mean(numeric_only=True)  # average of rounds 0 and 10 per seed
    stat = lambda frame, h, m: (frame.loc[h][m].mean(), frame.loc[h][m].std(ddof=1))
    per_round = {rnd: by_seed[by_seed['round'] == rnd].set_index(['head', 'seed']) for rnd in ROUNDS}
    emit('calibration', [f"{LABEL[h]} & 1 & D & {pm(*stat(mean_0_10, h, 'neg_spearman'))} & "
                         f"{pm(*stat(mean_0_10, h, 'neg_pearson'))} & -- & --\\\\" for h in HEADS])
    emit('referral', [f"{LABEL[h]} & {pm(*stat(mean_0_10, h, 'global_nauc'))} & {pm(*stat(per_round[10], h, 'within_nauc'))} & "
                      f"{pm(*stat(mean_0_10, h, 'automation'))}\\\\" for h in HEADS])
    emit('per_round', [f"{LABEL[h]} & " + ' & '.join(pm(*stat(per_round[rnd], h, m)) for rnd in ROUNDS
                                                    for m in ('neg_spearman', 'neg_pearson', 'global_nauc', 'within_nauc'))
                       + r'\\' for h in HEADS])
    within_task_intervals(conditions)


def within_task_intervals(conditions):
    """Figure 4b: within-task failure AUROC with the evaluation-plus-seed interval, on the bootstrap draws of
    analysis.within_task (same generator, same order), so the intervals are comparable with the other scores."""
    rng = np.random.default_rng(20261011)
    rows, draws = [], {}
    for seed in SEEDS:
        for rnd in ROUNDS:
            d = paper.cohort(conditions, seed, rnd); tasks, p = d.task.values, d.primary.values
            idx = paper.boot_indices(tasks, rng)
            for head in HEADS + ['h1', 'h2']:  # h1/h2 only to check the draws against analysis.py
                x = d[head].values
                rows.append(dict(head=head, seed=seed, round=rnd, within_failure_auroc=paper.within_failure_auroc(x, p, tasks)))
                draws[(head, seed, rnd)] = np.array([paper.within_failure_auroc(x[i], p[i], tasks[i]) for i in idx])
    within = pd.DataFrame(rows)
    ref = pd.read_csv(DERIVED/'within_task.csv').set_index(['head', 'seed', 'round']).within_failure_auroc
    for _, r in within[within['head'].isin(['h1', 'h2'])].iterrows():
        assert abs(ref[(r['head'], r.seed, r['round'])]-r.within_failure_auroc) < 1e-5, r  # the CSV keeps 6 digits
    within = within[within['head'].isin(HEADS)]
    rng = np.random.default_rng(7)
    summary = []
    for head in HEADS:
        for rnd in ROUNDS:
            w = within[(within['head'] == head) & (within['round'] == rnd)].sort_values('seed')
            auc = paper.summarize(w.within_failure_auroc.values, [draws[(head, s, rnd)] for s in SEEDS], rng)
            summary.append(dict(head=head, round=rnd, within_failure_auroc=auc['mean'], sd=auc['sd'], lo=auc['lo'], hi=auc['hi']))
    within.to_csv(DERIVED/'within_task_density.csv', index=False, float_format='%.6g')
    pd.DataFrame(summary).to_csv(DERIVED/'within_task_density_summary.csv', index=False, float_format='%.6g')


def acquisition():
    success = pd.read_csv(DENSITY/'acquisition_success.csv')
    acq = paper.acquisition(success, pd.read_csv(DENSITY/'acquisition_selections.csv'))
    costs = pd.read_csv(DENSITY/'acquisition_costs.csv')
    acq.to_csv(DERIVED/'density_acquisition_by_seed.csv', index=False, float_format='%.6g')
    lines = []
    for h in HEADS:
        a = acq[acq.arm == h]
        cells = [pm(100*a[c].mean(), 100*a[c].std(ddof=1), 1) for c in ('success_r5', 'success_r10', 'success_r15', 'auc')]
        overhead = costs[(costs.arm == h) & (costs['round'] > 0)].seconds.median()/60
        lines.append(f"{LABEL[h]} & 1 & " + ' & '.join(cells)
                     + f" & {pm(a.new_demos.mean(), a.new_demos.std(ddof=1), 1)} & {paper.num(overhead, 1)}\\\\")
    emit('acquisition', lines)


def context_study():
    import q5_analysis as qa
    import q5_results as qr
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for f in qa.DATA.iterdir():
            shutil.copy2(f, tmp/f.name)
        key = ['seed', 'task', 'init_state_id', 'variant']
        for name in ('e1_scores.csv.gz', 'e1_scores_dense.csv.gz'):
            base = pd.read_csv(qa.DATA/name, keep_default_na=False)
            extra = pd.read_csv(DENSITY/f'q5_{name}', keep_default_na=False)
            merged = base.merge(extra, on=key, how='left', validate='one_to_one')
            assert len(merged) == len(base) and not merged[HEADS].isna().any().any(), name
            merged.to_csv(tmp/name, index=False)
        pd.concat([pd.read_csv(qa.DATA/'e3_traces.csv.gz'), pd.read_csv(DENSITY/'q5_e3_traces.csv.gz')]) \
            .to_csv(tmp/'e3_traces.csv.gz', index=False)
        qa.DATA = tmp
        qa.INPUTS = (*qa.INPUTS, *HEADS)
        qa.HEADS = (*qa.INPUTS, 'comb', 'vfd')
        qa.E2_SCORES = ('kv_ctx', 'kv_dec', *HEADS, 'vfd', 'cross_replicate')
        e1, _ = qa.e1(ties=True)
        print('context study: E1 done', flush=True)
        e3 = qa.e3(ties=True)
        print('context study: E3 done', flush=True)
        e2, _ = qa.e2(ties=True)
        print('context study: E2 done', flush=True)
    for name, obj in (('e1', e1), ('e3', e3), ('e2', e2)):
        (DERIVED/f'density_q5_{name}_summary.json').write_text(json.dumps(obj, indent=1, default=float))
    s = e2['supports']['dense']
    emit('context_referral', [f"{LABEL[h]} & " + ' & '.join(qr.fmt(s[h][m]) for m in
                                                         ('within_nauc', 'global_nauc', 'automation', 'failure_auroc'))
                              + r'\\' for h in HEADS])
    cols = ['kv_ctx', 'maha_ctx', 'gmm_ctx', 'kv_dec', 'maha_dec', 'gmm_dec', 'vfd']
    start, execution = e1['variants']['dense'], e3['events']
    lines = []
    for keys, get, prefix in ((qr.E1_ROWS, lambda k, h: start[k][h]['auroc'], 'S'),
                              (qr.E3_ROWS, lambda k, h: execution[k]['heads'][h]['auroc'], 'E')):
        lines += [f"{prefix}{i+1} & " + ' & '.join(f'{get(k, h):.2f}' for h in cols) + r'\\' for i, k in enumerate(keys)]
        lines.append('Mean & ' + ' & '.join(f'{np.mean([get(k, h) for k in keys]):.2f}' for h in cols) + r'\\')
    emit('context_density_baselines', lines)


def check():
    expected = json.loads((DENSITY/'paper_values.json').read_text())
    bad = [(name, got, want) for name, lines in CHECKS.items()
           for got, want in zip(lines, expected[name]) if got != want]
    bad += [(name, len(lines), len(expected[name])) for name, lines in CHECKS.items() if len(lines) != len(expected[name])]
    for name, got, want in bad:
        print(f'MISMATCH {name}:\n  recomputed {got}\n  paper      {want}')
    if bad:
        sys.exit(1)
    print(f"All {sum(len(v) for v in CHECKS.values())} density-baseline rows match the paper ({', '.join(CHECKS)}).")


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--skip-q5', action='store_true', help='skip the context study (about half an hour)')
    args = ap.parse_args()
    TABLES.mkdir(parents=True, exist_ok=True); DERIVED.mkdir(parents=True, exist_ok=True)
    main_study()
    acquisition()
    if not args.skip_q5:
        context_study()
    check()
