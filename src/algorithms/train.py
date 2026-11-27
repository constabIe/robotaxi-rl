"""Train a driving policy: behaviour cloning + PPO, or PPO from scratch.

    uv run python src/algorithms/train.py --mode bc_ppo --seed 0
    uv run python src/algorithms/train.py --mode ppo --seed 0

Writes
    results/checkpoints/<mode>_seed<k>.msgpack   final actor + observation statistics
    results/checkpoints/bc_seed<k>.msgpack       BC actor (mode bc_ppo)
    runs/<mode>_seed<k>/metrics.json             per-iteration training metrics
"""

import argparse
import dataclasses
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import jax
import numpy as np
from jax import numpy as jnp

from algorithms import bc, ppo
from algorithms.envs import VecEnv
from algorithms.evaluate import save_policy

CHUNK = 10  # iterations per compiled call (progress output in between)


def run_ppo(
    env, cfg, key, actor_params=None, norm=None, log=lambda *a: print(*a, flush=True)
):
    init, run, *_ = ppo.make(env, cfg)
    ts = init(key, actor_params, norm)
    history, done = [], 0
    best = (
        -1.0,
        None,
        None,
        0,
    )  # (mean training success of a chunk, actor, norm, iteration)
    t0 = time.perf_counter()
    while done < cfg.iterations:
        k = min(CHUNK, cfg.iterations - done)
        ts, m = run(ts, k)
        m = jax.tree.map(np.asarray, m)
        for i in range(k):
            history.append(
                {name: float(v[i]) for name, v in m.items()} | {"iteration": done + i}
            )
        done += k
        success = float(m["success"].mean())
        if success > best[0]:
            best = (
                success,
                jax.tree.map(np.asarray, ts.actor),
                jax.tree.map(np.asarray, ts.norm),
                done,
            )
        last = history[-1]
        elapsed = time.perf_counter() - t0
        log(
            f"iter {done:4d}  return {last['return']:7.1f}  success {last['success']:.2f}  "
            f"crash {last['crash']:.2f}  std {last['std']:.3f}  kl {last['approx_kl']:.4f}  "
            f"ev {last['explained_variance']:.2f}  {elapsed:6.0f}s"
        )
    wall = time.perf_counter() - t0
    steps = cfg.iterations * cfg.num_steps * env.num_envs
    log(f"best chunk: success {best[0]:.2f} after iteration {best[3]}")
    speed = {
        "seconds": wall,
        "env_steps": steps,
        "steps_per_second": steps / wall,
        "best_iteration": best[3],
        "best_success": best[0],
    }
    return ts, best, history, speed


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--mode", choices=("bc_ppo", "ppo", "bc"), default="bc_ppo")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--iterations", type=int, default=ppo.PPOConfig.iterations)
    parser.add_argument("--envs-per-group", type=int, default=128)
    args = parser.parse_args()

    name = f"{args.mode}_seed{args.seed}"
    run_dir = ROOT / "runs" / name
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = ROOT / "results" / "checkpoints"
    key = jax.random.PRNGKey(args.seed)
    env = VecEnv(envs_per_group=args.envs_per_group, seed=args.seed)
    print(f"{name}: {env.num_envs} environments in {len(env.groups)} groups")

    out = {"mode": args.mode, "seed": args.seed, "num_envs": env.num_envs}
    actor_params, norm = None, None
    if args.mode in ("bc", "bc_ppo"):
        bc_cfg = bc.BCConfig()
        key, k_bc = jax.random.split(key)
        t0 = time.perf_counter()
        actor_params, norm, bc_metrics = bc.train(env, bc_cfg, k_bc)
        out["bc"] = {
            "config": dataclasses.asdict(bc_cfg),
            "metrics": bc_metrics,
            "seconds": time.perf_counter() - t0,
        }
        save_policy(ckpt_dir / f"bc_seed{args.seed}.msgpack", actor_params, norm)
        # Keep exploring after BC: σ is raised to at least SIGMA_MIN.
        log_std = actor_params["params"]["log_std"]
        actor_params = jax.tree.map(lambda x: x, actor_params)
        actor_params["params"]["log_std"] = jnp.maximum(log_std, math.log(SIGMA_MIN))

    if args.mode in ("ppo", "bc_ppo"):
        if args.mode == "bc_ppo":
            cfg = ppo.PPOConfig(
                iterations=args.iterations, critic_warmup=20, kl_coef=1.0
            )
        else:
            cfg = ppo.PPOConfig(iterations=args.iterations)
        key, k_ppo = jax.random.split(key)
        ts, best, history, speed = run_ppo(env, cfg, k_ppo, actor_params, norm)
        out["ppo"] = {"config": dataclasses.asdict(cfg), "metrics": history, **speed}
        # The policy of the chunk with the highest training success is kept (late PPO
        # iterations can trade success for speed); the last one is saved as well.
        save_policy(ckpt_dir / f"{name}.msgpack", best[1], best[2])
        save_policy(ROOT / "runs" / name / "last.msgpack", ts.actor, ts.norm)

    (run_dir / "metrics.json").write_text(json.dumps(out, indent=1))
    print("wrote", run_dir / "metrics.json")


SIGMA_MIN = 0.2

if __name__ == "__main__":
    main()
