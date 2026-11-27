"""Export training and evaluation data used by the report (Part II) to report/data/rl.json.

    uv run python tools/report/export_rl.py

Needs the runs of src/algorithms/train.py (runs/*/metrics.json and
results/checkpoints/*.msgpack). Writes:
    curves      per mode and seed: return, success and crash rate per PPO iteration
    bc          BC metrics per DAgger iteration
    eval        policies on all (map, μ) pairs: random starts and the canonical start
    speed       environment throughput of three step variants and training throughput
"""

import contextlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import jax
import jax.numpy as jnp

from algorithms.envs import EVAL_GROUPS, TRAIN_GROUPS, VecEnv
from algorithms.evaluate import (
    autopilot_policy,
    evaluate,
    load_policy,
    network_policy,
    random_policy,
)
from env.robotaxi import RobotaxiEnv
from utils.autoreset import AutoResetWrapper

OUT = ROOT / "report" / "data" / "rl.json"
RUNS = ROOT / "runs"
CKPT = ROOT / "results" / "checkpoints"
KEY = jax.random.PRNGKey(1000)
EVAL_SEED = 1000  # start pool not used in training


@contextlib.contextmanager
def silent_stdout():
    """The core AutoResetWrapper prints on every reset; hide it while benchmarking."""
    sys.stdout.flush()
    saved = os.dup(1)
    with open(os.devnull, "w") as devnull:
        os.dup2(devnull.fileno(), 1)
        try:
            yield
        finally:
            sys.stdout.flush()
            os.dup2(saved, 1)
            os.close(saved)


def timed(fn, *args):
    jax.block_until_ready(fn(*args))
    t0 = time.perf_counter()
    jax.block_until_ready(fn(*args))
    return time.perf_counter() - t0


def speed(n: int = 768, steps: int = 150) -> list[dict]:
    params, s0 = RobotaxiEnv.init_params(KEY, map_id=1, max_steps=900, path_length=100)
    states = jax.tree.map(lambda x: jnp.broadcast_to(x, (n, *jnp.shape(x))), s0)
    actions = jnp.zeros((n, 2))
    keys = jax.random.split(KEY, steps)
    rows = []

    wrapper = AutoResetWrapper(RobotaxiEnv, params, s0)
    core = jax.vmap(wrapper.step, in_axes=(None, 0, 0))

    @jax.jit
    def run_core(s):
        return jax.lax.scan(lambda s, k: (core(k, s, actions)[1], None), s, keys)[0]

    with silent_stdout():
        dt = timed(run_core, states)
    rows.append(
        {
            "variant": "core AutoResetWrapper + per-env re-planning",
            "sps": n * steps / dt,
        }
    )

    per_env = jax.vmap(RobotaxiEnv.step, in_axes=(None, 0, 0, None))

    @jax.jit
    def run_per_env(s):
        return jax.lax.scan(
            lambda s, k: (per_env(k, s, actions, params)[1], None), s, keys
        )[0]

    rows.append(
        {
            "variant": "per-env re-planning, no reset",
            "sps": n * steps / timed(run_per_env, states),
        }
    )

    shared = jax.vmap(RobotaxiEnv.step_replan, in_axes=(None, 0, 0, None, None))

    @jax.jit
    def run_shared(s):
        def body(s, i):
            return shared(
                KEY, s, actions, params, jnp.mod(i + 1, params.replan_every) == 0
            )[1], None

        return jax.lax.scan(body, s, jnp.arange(steps))[0]

    rows.append(
        {
            "variant": "shared re-planning, no reset",
            "sps": n * steps / timed(run_shared, states),
        }
    )

    env = VecEnv(envs_per_group=n // len(TRAIN_GROUPS), seed=0)
    _, vs = env.reset(KEY)

    @jax.jit
    def run_vec(vs):
        return jax.lax.scan(
            lambda s, k: (env.step(k, s, jnp.zeros((env.num_envs, 2)))[1], None),
            vs,
            keys,
        )[0]

    rows.append(
        {
            "variant": "shared re-planning + pooled reset (VecEnv)",
            "sps": env.num_envs * steps / timed(run_vec, vs),
        }
    )
    return rows


def curves() -> tuple[dict, dict, list]:
    out, bc, training = {}, {}, []
    for path in sorted(RUNS.glob("*/metrics.json")):
        d = json.loads(path.read_text())
        if "ppo" in d:
            m = d["ppo"]["metrics"]
            out.setdefault(d["mode"], []).append(
                {
                    "seed": d["seed"],
                    "iteration": [r["iteration"] + 1 for r in m],
                    "return": [r["return"] for r in m],
                    "success": [r["success"] for r in m],
                    "crash": [r["crash"] for r in m],
                    "std": [r["std"] for r in m],
                }
            )
            training.append(
                {
                    "mode": d["mode"],
                    "seed": d["seed"],
                    "seconds": d["ppo"]["seconds"],
                    "env_steps": d["ppo"]["env_steps"],
                    "sps": d["ppo"]["steps_per_second"],
                }
            )
        if "bc" in d:
            bc[d["seed"]] = d["bc"]
    return out, bc, training


def evaluation() -> list[dict]:
    policies = {"random": random_policy, "autopilot": autopilot_policy}
    for path in sorted(CKPT.glob("*.msgpack")):
        policies[path.stem] = network_policy(*load_policy(path))
    random_starts = VecEnv(
        groups=EVAL_GROUPS, envs_per_group=64, canonical_prob=0.0, seed=EVAL_SEED
    )
    canonical = VecEnv(
        groups=EVAL_GROUPS, envs_per_group=1, canonical_prob=1.0, seed=EVAL_SEED
    )
    # Same start distribution as in training (half canonical), unseen pool.
    mixed = VecEnv(
        groups=TRAIN_GROUPS, envs_per_group=64, canonical_prob=0.5, seed=EVAL_SEED
    )
    rows = []
    for name, policy in policies.items():
        for setting, env in (
            ("random_starts", random_starts),
            ("canonical", canonical),
            ("mixed_starts", mixed),
        ):
            for r in evaluate(env, policy, KEY):
                rows.append({"policy": name, "setting": setting, **r})
        print("evaluated", name)
    return rows


def family(policy: str) -> str:
    """bc_ppo_seed0 -> bc_ppo; random -> random."""
    return policy.split("_seed")[0]


def mean(xs):
    return sum(xs) / len(xs)


def std(xs):
    """Sample standard deviation; 0 for a single value (random, autopilot)."""
    if len(xs) < 2:
        return 0.0
    m = mean(xs)
    return (sum((x - m) ** 2 for x in xs) / (len(xs) - 1)) ** 0.5


def seed_stats(rows: list[dict], key: str) -> dict:
    """Mean over the rows of each policy (seed), then mean and std over seeds."""
    per_seed = [
        mean([r[key] for r in rows if r["policy"] == p])
        for p in sorted({r["policy"] for r in rows})
    ]
    return {key: mean(per_seed), key + "_std": std(per_seed)}


def summarize(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    """Random-start results averaged over maps and seeds (per μ) and over seeds (per map)."""
    rs = [r for r in rows if r["setting"] == "random_starts"]
    summary, by_map = [], []
    for fam in sorted({family(r["policy"]) for r in rs}):
        sel = [r for r in rs if family(r["policy"]) == fam]
        for mu in sorted({r["mu"] for r in sel}):
            group = [r for r in sel if r["mu"] == mu]
            summary.append(
                {
                    "family": fam,
                    "mu": mu,
                    "runs": len({r["policy"] for r in group}),
                    **{
                        k: v
                        for key in ("success", "crash", "timeout", "return", "length")
                        for k, v in seed_stats(group, key).items()
                    },
                }
            )
        for m in sorted({r["map"] for r in sel}):
            group = [r for r in sel if r["map"] == m and r["mu"] == 1.0]
            by_map.append(
                {
                    "family": fam,
                    "map": m,
                    **seed_stats(group, "success"),
                    **seed_stats(group, "return"),
                }
            )
    mixed = []
    ms = [r for r in rows if r["setting"] == "mixed_starts"]
    for fam in sorted({family(r["policy"]) for r in ms}):
        group = [r for r in ms if family(r["policy"]) == fam]
        mixed.append({"family": fam, **seed_stats(group, "success")})
    return summary, by_map, mixed


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    c, bc, training = curves()
    rows = evaluation()
    summary, by_map, mixed = summarize(rows)
    data = {
        "curves": c,
        "bc": bc,
        "training": training,
        "eval": rows,
        "summary": summary,
        "by_map": by_map,
        "mixed": mixed,
        "speed": speed(),
    }
    OUT.write_text(json.dumps(data, indent=1))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
