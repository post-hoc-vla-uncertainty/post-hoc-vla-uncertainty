# Post-hoc Epistemic Uncertainty for Vision–Language–Action Policies

Code and data for the paper.

| Folder | Content |
|---|---|
| `scripts/`, `data/` | Paper tables and figures from the exported results |
| `study/` | Main study (Q1–Q4): training, SAVE acquisition, scoring |
| `q5/` | Context-head study (Q5) |
| `kv_heads/` | Reference implementation of the KV-Ctx and KV-Dec heads |
| `density/` | Mahalanobis and GMM baselines |

Reproduce all numbers, tables and figures (no GPU needed):

```bash
python scripts/analysis.py
python scripts/q5_analysis.py && python scripts/q5_results.py
python scripts/density_baselines.py
python scripts/figures.py
```

Each script checks its results against the paper and stops on a mismatch.

The experiments themselves need GPUs, LIBERO and SmolVLA, and build on
[UQ-VLA](https://github.com/learnsyslab/uq_vla) (commit `daffea8`).

Licensed under Apache 2.0.
