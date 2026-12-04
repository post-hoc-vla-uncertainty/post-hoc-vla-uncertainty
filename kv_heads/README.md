# Kernel heads: reference implementation

| File | Content |
|---|---|
| `kv_reference.py` | The two kernel heads, `KVCtxHead` and `KVDecHead` |
| `kv_features_reference.py` | Extraction of the head inputs from a SmolVLA policy |
| `kv_fixture.npz` | Test features with the expected scores |
| `perturbations.json` | Perturbation library of the Q5 experiments |

Check the implementation with `python kv_reference.py kv_fixture.npz`; it prints `PASS`.

- **KV-Ctx:** final prefix states (workspace camera, wrist camera, instruction) plus the robot state; PCA, whitening,
  exact GP with ridge 1e-3.
- **KV-Dec:** final hidden state of the action expert; whitening, exact GP with ridge 1e-2.
