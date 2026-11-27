"""Behaviour cloning of the autopilot with DAgger.

Iteration i rolls out the mixture policy "expert with probability β_i, else the
current policy" (β_0 = 1, β_i = β_decay^i), labels every visited state with the
autopilot action and aggregates the data. The actor is trained by maximum
likelihood, L_BC = E[-log π_θ(a^E | o)].
"""

from dataclasses import dataclass
from typing import NamedTuple

import jax
import optax
from jax import numpy as jnp

from algorithms.envs import VecEnv
from algorithms.networks import (
    Actor,
    ObsNorm,
    log_prob,
    normalize,
    obs_norm_init,
    obs_norm_update,
)


@dataclass(frozen=True)
class BCConfig:
    iterations: int = 5  # DAgger iterations (the first one is pure expert data)
    rollout_steps: int = 128  # steps per environment per iteration
    beta_decay: float = 0.5
    grad_steps: int = 2000  # actor updates per iteration
    batch_size: int = 2048
    lr: float = 1e-3
    init_log_std: float = -1.0


class Buffer(NamedTuple):
    obs: jax.Array  # raw observations (capacity, dim)
    act: jax.Array  # expert labels (capacity, 2)
    size: jax.Array


def collect(env: VecEnv, actor: Actor, params, norm: ObsNorm, key, beta, steps: int):
    """Roll out the β-mixture and return raw observations and expert labels."""
    key, k_reset = jax.random.split(key)
    obs, state = env.reset(k_reset)

    def body(carry, key):
        obs, state = carry
        k_mix, k_noise, k_env = jax.random.split(key, 3)
        expert = env.expert(state)
        mean, log_std = actor.apply(params, normalize(norm, obs))
        own = mean + jnp.exp(log_std) * jax.random.normal(k_noise, mean.shape)
        use_expert = jax.random.uniform(k_mix, (env.num_envs, 1)) < beta
        action = jnp.where(use_expert, expert, own)
        obs2, state2, *_ = env.step(k_env, state, action)
        return (obs2, state2), (obs, expert)

    _, (o, a) = jax.lax.scan(body, (obs, state), jax.random.split(key, steps))
    return o.reshape(-1, o.shape[-1]), a.reshape(-1, 2)


def train(env: VecEnv, cfg: BCConfig, key, log=print):
    """Returns (actor params, observation statistics, per-iteration metrics)."""
    actor = Actor(init_log_std=cfg.init_log_std)
    key, k_init = jax.random.split(key)
    params = actor.init(k_init, jnp.zeros((1, env.obs_dim)))
    opt = optax.adam(cfg.lr)
    opt_state = opt.init(params)
    norm = obs_norm_init(env.obs_dim)
    per_iter = env.num_envs * cfg.rollout_steps
    cap = per_iter * cfg.iterations
    buf = Buffer(jnp.zeros((cap, env.obs_dim)), jnp.zeros((cap, 2)), jnp.asarray(0))

    collect_jit = jax.jit(
        lambda p, n, k, beta: collect(env, actor, p, n, k, beta, cfg.rollout_steps)
    )

    @jax.jit
    def fit(params, opt_state, buf, norm, key):
        def loss_fn(p, o, a):
            mean, log_std = actor.apply(p, normalize(norm, o))
            return -log_prob(mean, log_std, a).mean(), jnp.mean((mean - a) ** 2)

        def body(carry, key):
            params, opt_state = carry
            idx = jax.random.randint(key, (cfg.batch_size,), 0, buf.size)
            (loss, mse), g = jax.value_and_grad(loss_fn, has_aux=True)(
                params, buf.obs[idx], buf.act[idx]
            )
            upd, opt_state = opt.update(g, opt_state)
            return (optax.apply_updates(params, upd), opt_state), (loss, mse)

        (params, opt_state), (loss, mse) = jax.lax.scan(
            body, (params, opt_state), jax.random.split(key, cfg.grad_steps)
        )
        return params, opt_state, loss[-100:].mean(), mse[-100:].mean()

    metrics = []
    for i in range(cfg.iterations):
        beta = cfg.beta_decay**i
        key, k_col, k_fit = jax.random.split(key, 3)
        o, a = collect_jit(params, norm, k_col, beta)
        norm = obs_norm_update(norm, o)
        start = int(buf.size)
        buf = Buffer(
            jax.lax.dynamic_update_slice(buf.obs, o, (start, 0)),
            jax.lax.dynamic_update_slice(buf.act, a, (start, 0)),
            buf.size + o.shape[0],
        )
        params, opt_state, loss, mse = fit(params, opt_state, buf, norm, k_fit)
        m = {
            "iteration": i,
            "beta": beta,
            "samples": int(buf.size),
            "nll": float(loss),
            "mse": float(mse),
        }
        metrics.append(m)
        log(
            f"BC iter {i}: beta={beta:.3f} samples={m['samples']} nll={m['nll']:.3f} mse={m['mse']:.4f}"
        )
    return params, norm, metrics
