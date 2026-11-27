"""Batched training environment around ``RobotaxiEnv``.

* Several *groups* (map, road grip μ) run side by side; each group is one
  ``jax.vmap`` over its environments, because the map and μ are static
  parameters of ``RobotaxiEnv``.
* Start states are drawn from a precomputed *pool* per group: the canonical
  start of the map plus random free cells with random phases of the moving
  obstacles. Paths of the pool are planned once, so a reset costs one gather
  and one ``jnp.where`` instead of a path search.
* Path re-planning uses one scalar flag for all environments
  (``RobotaxiEnv.step_replan``), so under ``vmap`` the planner runs once per
  second instead of on every step (see the report, Computation).
* ``step`` returns the observation *before* an automatic reset as
  ``final_obs``; PPO needs it to bootstrap the value at a time-limit cut.
"""

from typing import NamedTuple

import equinox
import jax
import numpy as np
from jax import numpy as jnp

from agents.autopilot import autopilot
from env.base import BaseEnv
from env.robotaxi import RobotaxiEnv, RobotaxiState, _heading_towards_path
from env.tasks import MAPS
from env.vehicle import VehicleParams
from utils.utils import convert_to_world_view

TRAIN_GROUPS = ((0, 1.0), (0, 0.5), (1, 1.0), (1, 0.5), (2, 1.0), (2, 0.5))
EVAL_GROUPS = tuple((m, mu) for m in (0, 1, 2) for mu in (1.0, 0.5, 0.1))


class Group(NamedTuple):
    map_id: int
    mu: float
    params: object  # RobotaxiParams (static, hashable)
    pool: RobotaxiState  # batched over the pool
    pool_obs: jax.Array  # (P, obs_dim)
    num_envs: int


class VecState(NamedTuple):
    groups: tuple  # one batched RobotaxiState per group
    step: jax.Array  # global step counter, drives re-planning


def _broadcast_where(cond, a, b):
    return jax.tree.map(
        lambda x, y: jnp.where(cond.reshape(cond.shape + (1,) * (x.ndim - 1)), x, y),
        a,
        b,
    )


def _free_cells(map_id: int) -> np.ndarray:
    rows = MAPS[map_id]
    return np.array(
        [(y, x) for y, row in enumerate(rows) for x, c in enumerate(row) if c in ".S"]
    )


def make_pool(
    map_id: int,
    mu: float,
    pool_size: int,
    max_steps: int,
    seed: int,
) -> tuple[object, RobotaxiState, jax.Array]:
    """Canonical start + ``pool_size - 1`` random starts, with planned paths."""
    key = jax.random.PRNGKey(seed)
    params, s0 = RobotaxiEnv.init_params(
        key,
        map_id=map_id,
        max_steps=max_steps,
        path_length=100,
        vehicle=VehicleParams(mu=mu),
    )
    h, w = params.map_height_width
    rng = np.random.default_rng(seed + 1000 * map_id)
    cells = np.asarray(
        jax.vmap(lambda c: convert_to_world_view(c, (h, w)))(
            jnp.asarray(_free_cells(map_id))
        )
    )
    goal = np.asarray(s0.goal_pos)
    obst0 = np.asarray(s0.kinematic_obstacles)
    vel = np.asarray(s0.kinematic_obst_velocities)
    static = np.asarray(s0.static_obstacles)

    starts, phases = [np.asarray(s0.agent_pos)], [0]
    while len(starts) < pool_size:
        pos = cells[rng.integers(len(cells))]
        k = int(rng.integers(max_steps))
        moving = np.mod(obst0 + k * params.step_size * vel, [w, h])
        obstacles = np.concatenate([static, moving])
        if np.linalg.norm(pos - goal) < 3.0:
            continue
        if np.min(np.linalg.norm(obstacles - pos, axis=-1)) < 1.5:
            continue
        starts.append(pos)
        phases.append(k)

    starts = jnp.asarray(np.stack(starts), dtype=jnp.float32)
    phases = jnp.asarray(phases, dtype=jnp.float32)

    @jax.jit
    def build(pos, phase):
        moving = jnp.mod(
            s0.kinematic_obstacles
            + phase * params.step_size * s0.kinematic_obst_velocities,
            jnp.asarray([w, h], dtype=jnp.float32),
        )
        obstacles = jnp.concatenate([s0.static_obstacles, moving])
        path = BaseEnv._find_path(pos, s0.goal_pos, obstacles, params)
        yaw = _heading_towards_path(pos, path)
        s = equinox.tree_at(
            lambda t: (
                t.agent_pos,
                t.kinematic_obstacles,
                t.path_array,
                t.yaw,
                t.agent_forward_dir,
            ),
            s0,
            (pos, moving, path, yaw, jnp.stack([jnp.cos(yaw), jnp.sin(yaw)])),
        )
        return s, RobotaxiEnv.get_observation(s, params).as_vector()

    pool, pool_obs = jax.vmap(build)(starts, phases)
    return params, pool, pool_obs


class VecEnv:
    """Groups of vmapped ``RobotaxiEnv`` with pooled resets and shared re-planning."""

    def __init__(
        self,
        groups=TRAIN_GROUPS,
        envs_per_group: int = 128,
        pool_size: int = 64,
        canonical_prob: float = 0.5,
        max_steps: int = 900,
        seed: int = 0,
    ):
        self.canonical_prob = canonical_prob
        self.groups = []
        for map_id, mu in groups:
            params, pool, pool_obs = make_pool(map_id, mu, pool_size, max_steps, seed)
            self.groups.append(
                Group(map_id, mu, params, pool, pool_obs, envs_per_group)
            )
        self.num_envs = envs_per_group * len(self.groups)
        self.obs_dim = int(self.groups[0].pool_obs.shape[-1])
        self.replan_every = self.groups[0].params.replan_every

    def _sample(self, key, g: Group):
        k1, k2 = jax.random.split(key)
        p = g.pool_obs.shape[0]
        idx = jax.random.randint(k1, (g.num_envs,), 1, p)
        idx = jnp.where(
            jax.random.uniform(k2, (g.num_envs,)) < self.canonical_prob, 0, idx
        )
        return jax.tree.map(lambda x: x[idx], g.pool), g.pool_obs[idx]

    def reset(self, key):
        keys = jax.random.split(key, len(self.groups))
        states, obs = zip(*(self._sample(k, g) for k, g in zip(keys, self.groups)))
        return jnp.concatenate(obs), VecState(tuple(states), jnp.asarray(0))

    def step(self, key, state: VecState, action):
        """Returns obs, state, reward, terminated, truncated, final_obs, info (all batched)."""
        replan = jnp.mod(state.step + 1, self.replan_every) == 0
        keys = jax.random.split(key, len(self.groups))
        out = {
            k: []
            for k in (
                "obs",
                "state",
                "reward",
                "term",
                "trunc",
                "final",
                "goal",
                "crash",
            )
        }
        start = 0
        for key_g, g, s in zip(keys, self.groups, state.groups):
            a = action[start : start + g.num_envs]
            start += g.num_envs
            obs, s2, r, done, info = jax.vmap(
                RobotaxiEnv.step_replan, in_axes=(None, 0, 0, None, None)
            )(key_g, s, a, g.params, replan)
            final = obs.as_vector()
            reset_s, reset_obs = self._sample(key_g, g)
            out["state"].append(_broadcast_where(done, reset_s, s2))
            out["obs"].append(jnp.where(done[:, None], reset_obs, final))
            out["final"].append(final)
            out["reward"].append(r)
            out["term"].append(info["terminated"])
            out["trunc"].append(info["truncated"])
            out["goal"].append(info["goal"])
            out["crash"].append(info["collision"])
        cat = {k: jnp.concatenate(v) for k, v in out.items() if k != "state"}
        new_state = VecState(tuple(out["state"]), state.step + 1)
        info = {"goal": cat["goal"], "crash": cat["crash"]}
        return (
            cat["obs"],
            new_state,
            cat["reward"],
            cat["term"],
            cat["trunc"],
            cat["final"],
            info,
        )

    def expert(self, state: VecState):
        """Autopilot action for every environment, (N, 2)."""
        acts = [
            jax.vmap(lambda s, p=g.params: autopilot(s, p))(s)
            for g, s in zip(self.groups, state.groups)
        ]
        return jnp.clip(jnp.concatenate(acts), -1.0, 1.0)
