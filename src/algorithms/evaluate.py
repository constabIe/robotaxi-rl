"""Evaluation of policies on groups of (map, μ): first episode of every environment."""

from pathlib import Path

import flax.serialization
import jax
import numpy as np
from jax import numpy as jnp

from algorithms.envs import VecEnv
from algorithms.networks import Actor, ObsNorm, normalize


def save_policy(path: Path, actor_params, norm: ObsNorm) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    blob = {"actor": actor_params, "norm": norm._asdict()}
    path.write_bytes(flax.serialization.to_bytes(blob))


def load_policy(path: Path):
    """Returns (actor params, ObsNorm) from a checkpoint written by ``save_policy``."""
    actor = Actor()
    template = {
        "actor": actor.init(jax.random.PRNGKey(0), jnp.zeros((1, 39))),
        "norm": {"mean": jnp.zeros(39), "var": jnp.ones(39), "count": jnp.asarray(0.0)},
    }
    blob = flax.serialization.from_bytes(template, Path(path).read_bytes())
    return blob["actor"], ObsNorm(**blob["norm"])


def network_policy(actor_params, norm: ObsNorm):
    """Deterministic policy a = μ_θ(o)."""
    actor = Actor()

    def act(obs, state, key, env):
        return actor.apply(actor_params, normalize(norm, obs))[0]

    return act


def random_policy(obs, state, key, env):
    return jax.random.uniform(key, (obs.shape[0], 2), minval=-1.0, maxval=1.0)


def autopilot_policy(obs, state, key, env):
    return env.expert(state)


def evaluate(env: VecEnv, policy, key, steps: int = 900) -> list[dict]:
    """Per group: success / crash / timeout rates and mean return of the first episodes."""
    k_reset, k_run = jax.random.split(key)
    obs, state = env.reset(k_reset)

    @jax.jit
    def run(obs, state):
        def body(carry, key):
            obs, state, alive, ret, length, goal, crash = carry
            k_pol, k_env = jax.random.split(key)
            action = policy(obs, state, k_pol, env)
            obs, state, r, term, trunc, _, info = env.step(k_env, state, action)
            ret = ret + alive * r
            length = length + alive
            goal = goal | (alive & info["goal"])
            crash = crash | (alive & info["crash"])
            alive = alive & ~(term | trunc)
            return (obs, state, alive, ret, length, goal, crash), None

        n = env.num_envs
        init = (
            obs,
            state,
            jnp.ones(n, bool),
            jnp.zeros(n),
            jnp.zeros(n, jnp.int32),
            jnp.zeros(n, bool),
            jnp.zeros(n, bool),
        )
        out, _ = jax.lax.scan(body, init, jax.random.split(k_run, steps))
        return out[3:]

    ret, length, goal, crash = (np.asarray(x) for x in run(obs, state))
    rows, start = [], 0
    for g in env.groups:
        sl = slice(start, start + g.num_envs)
        start += g.num_envs
        rows.append(
            {
                "map": g.map_id,
                "mu": g.mu,
                "episodes": g.num_envs,
                "return": float(ret[sl].mean()),
                "return_std": float(ret[sl].std()),
                "length": float(length[sl].mean()),
                "success": float(goal[sl].mean()),
                "crash": float(crash[sl].mean()),
                "timeout": float(1.0 - goal[sl].mean() - crash[sl].mean()),
            }
        )
    return rows
