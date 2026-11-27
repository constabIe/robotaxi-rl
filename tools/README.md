# Tools

Scripts that produce the data of the report. They write to `runs/` and `report/data/`, which are
not in git. Run them from the repository root.

| Script | Output |
|---|---|
| `train_all.sh` | the six training runs of the report: BC → PPO and PPO from scratch, seeds 0 to 2; checkpoints in `results/checkpoints/`, metrics and logs in `runs/` |
| `report/export_env.py` | `report/data/env_eval.json` for Chapter 1: braking test, autopilot and random returns, environment throughput |
| `report/export_rl.py` | `report/data/rl.json` for Chapter 2: throughput of the step variants, learning curves, evaluation from random, canonical and mixed starts, per-seed summary |

```bash
uv run python tools/report/export_env.py
sh tools/train_all.sh
uv run python tools/report/export_rl.py
```

`export_rl.py` reads `runs/*/metrics.json` and `results/checkpoints/*.msgpack`, so it runs after the
training. The grey curve of the learning-curve figure is one more BC → PPO run with $\gamma = 0.99$
(set `gamma` in `PPOConfig` of `src/algorithms/ppo.py`) saved as `runs/bc_ppo_gamma099_seed0/`.

After the export, build the report as described in [../report/README.md](../report/README.md).
