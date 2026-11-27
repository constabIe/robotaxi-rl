"""Export environment data used by the report (Part I) to report/data/.

    uv run python tools/report/export_env.py

Writes:
    report/data/env_eval.json  braking distances, episode returns of the autopilot and a
                               random policy, environment throughput
"""

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import jax
import jax.numpy as jnp

from agents.autopilot import autopilot
from env.robotaxi import RobotaxiEnv
from env.vehicle import GRAVITY, Control, VehicleParams, VehicleState, simulate

OUT = ROOT / "report" / "data"
KEY = jax.random.PRNGKey(0)
MAX_STEPS = 900


def braking() -> list[dict]:
    z = jnp.asarray(0.0)
    rows = []
    for mu in (1.0, 0.5, 0.1):
        p = VehicleParams(mu=mu)
        s = simulate(
            VehicleState(z, z, z, jnp.asarray(10.0), z, z, z),
            Control(jnp.asarray(-p.max_brake), z),
            15.0,
            3600,
            p,
        )
        rows.append(
            {
                "mu": mu,
                "simulated": float(s.x),
                "closed_form": 100 / (2 * min(p.max_brake, mu * GRAVITY)),
            }
        )
    return rows


def episode(params, s0, policy) -> dict:
    def body(carry, key):
        s, ret, alive, length = carry
        _, s2, r, d, info = RobotaxiEnv.step(key, s, policy(s, key), params)
        out = (info["goal"] & alive, info["collision"] & alive)
        return (s2, ret + alive * r, alive & ~d, length + alive), out

    keys = jax.random.split(KEY, MAX_STEPS)
    init = (s0, jnp.asarray(0.0), jnp.asarray(True), jnp.asarray(0))
    (_, ret, _, length), (goal, crash) = jax.lax.scan(body, init, keys)
    outcome = (
        "goal" if bool(goal.any()) else "crash" if bool(crash.any()) else "timeout"
    )
    return {"return": float(ret), "steps": int(length), "outcome": outcome}


def episodes() -> list[dict]:
    rows = []
    for map_id in (0, 1, 2):
        for mu in (1.0, 0.5, 0.1):
            params, s0 = RobotaxiEnv.init_params(
                KEY,
                map_id=map_id,
                max_steps=MAX_STEPS,
                path_length=100,
                vehicle=VehicleParams(mu=mu),
            )
            policies = {
                "autopilot": lambda s, k, p=params: autopilot(s, p),
                "random": lambda s, k: jax.random.uniform(k, (2,), minval=-1, maxval=1),
            }
            for name, policy in policies.items():
                rows.append(
                    {
                        "map": map_id,
                        "mu": mu,
                        "policy": name,
                        **episode(params, s0, policy),
                    }
                )
    return rows


def throughput(n_envs: int = 1024, steps: int = 200) -> dict:
    params, s0 = RobotaxiEnv.init_params(
        KEY, map_id=1, max_steps=MAX_STEPS, path_length=100
    )
    states = jax.tree.map(lambda x: jnp.broadcast_to(x, (n_envs, *jnp.shape(x))), s0)
    step = jax.vmap(RobotaxiEnv.step, in_axes=(None, 0, 0, None))

    @jax.jit
    def run(states, key):
        def body(s, k):
            a = jax.random.uniform(k, (n_envs, 2), minval=-1, maxval=1)
            return step(k, s, a, params)[1], None

        return jax.lax.scan(body, states, jax.random.split(key, steps))[0]

    jax.block_until_ready(run(states, KEY))
    t0 = time.perf_counter()
    jax.block_until_ready(run(states, jax.random.PRNGKey(1)))
    dt = time.perf_counter() - t0
    return {
        "backend": jax.default_backend(),
        "envs": n_envs,
        "steps": steps,
        "seconds": dt,
        "steps_per_second": n_envs * steps / dt,
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    data = {"braking": braking(), "episodes": episodes(), "throughput": throughput()}
    (OUT / "env_eval.json").write_text(json.dumps(data, indent=1))
    print("wrote", OUT / "env_eval.json")


if __name__ == "__main__":
    main()
