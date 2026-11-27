"""PPO with GAE, written as one jitted program (rollout, GAE and updates in lax.scan).

Optional hand-over from behaviour cloning:
* ``critic_warmup``: the first iterations update only the critic;
* ``kl_coef``: penalty α_k KL(π_θ ‖ π_ref) towards the initial (BC) policy,
  α_k = kl_coef · kl_decay^k.
"""

from dataclasses import dataclass
from typing import NamedTuple

import jax
import optax
from jax import numpy as jnp

from algorithms.envs import VecEnv, VecState
from algorithms.networks import (
    Actor,
    Critic,
    ObsNorm,
    entropy,
    kl,
    log_prob,
    normalize,
    obs_norm_init,
    obs_norm_update,
)


@dataclass(frozen=True)
class PPOConfig:
    num_steps: int = 128  # T, rollout length per environment
    iterations: int = 300
    epochs: int = 4  # K
    minibatches: int = 8  # M
    gamma: float = 0.995
    lam: float = 0.95
    clip_eps: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.0
    lr: float = 3e-4
    max_grad_norm: float = 0.5
    reward_scale: float = 0.1
    init_log_std: float = -0.5
    critic_warmup: int = 0
    kl_coef: float = 0.0
    kl_decay: float = 0.98


class Transition(NamedTuple):
    obs: jax.Array  # raw observation
    action: jax.Array
    logp: jax.Array
    value: jax.Array
    reward: jax.Array  # scaled, with γ V(final obs) added at time-limit cuts
    done: jax.Array


class TrainState(NamedTuple):
    actor: dict
    critic: dict
    ref_actor: dict
    actor_opt: optax.OptState
    critic_opt: optax.OptState
    norm: ObsNorm
    env_state: VecState
    obs: jax.Array
    ep_return: jax.Array
    ep_length: jax.Array
    iteration: jax.Array
    key: jax.Array


def make(env: VecEnv, cfg: PPOConfig):
    actor, critic = Actor(init_log_std=cfg.init_log_std), Critic()
    n = env.num_envs
    batch = n * cfg.num_steps
    mb = batch // cfg.minibatches
    total_updates = cfg.iterations * cfg.epochs * cfg.minibatches
    sched = optax.linear_schedule(cfg.lr, 0.0, total_updates)
    tx = optax.chain(
        optax.clip_by_global_norm(cfg.max_grad_norm), optax.adam(sched, eps=1e-5)
    )

    def init(key, actor_params=None, norm: ObsNorm | None = None) -> TrainState:
        k_a, k_c, k_env, key = jax.random.split(key, 4)
        dummy = jnp.zeros((1, env.obs_dim))
        a_params = actor_params if actor_params is not None else actor.init(k_a, dummy)
        c_params = critic.init(k_c, dummy)
        obs, env_state = env.reset(k_env)
        if norm is None:
            norm = obs_norm_update(obs_norm_init(env.obs_dim), obs)
        return TrainState(
            a_params,
            c_params,
            a_params,
            tx.init(a_params),
            tx.init(c_params),
            norm,
            env_state,
            obs,
            jnp.zeros(n),
            jnp.zeros(n, jnp.int32),
            jnp.asarray(0),
            key,
        )

    def rollout(ts: TrainState):
        def body(carry, key):
            env_state, obs, ep_ret, ep_len = carry
            k_act, k_env = jax.random.split(key)
            x = normalize(ts.norm, obs)
            mean, log_std = actor.apply(ts.actor, x)
            value = critic.apply(ts.critic, x)
            action = mean + jnp.exp(log_std) * jax.random.normal(k_act, mean.shape)
            logp = log_prob(mean, log_std, action)
            obs2, env_state2, r, term, trunc, final_obs, info = env.step(
                k_env, env_state, action
            )
            v_final = critic.apply(ts.critic, normalize(ts.norm, final_obs))
            done = term | trunc
            reward = cfg.reward_scale * r + cfg.gamma * trunc * v_final
            ep_ret, ep_len = ep_ret + r, ep_len + 1
            stats = (
                done,
                jnp.where(done, ep_ret, 0.0),
                jnp.where(done, ep_len, 0),
                info["goal"] & done,
                info["crash"] & done,
                trunc,
            )
            ep_ret, ep_len = jnp.where(done, 0.0, ep_ret), jnp.where(done, 0, ep_len)
            tr = Transition(obs, action, logp, value, reward, done)
            return (env_state2, obs2, ep_ret, ep_len), (tr, stats)

        keys = jax.random.split(jax.random.fold_in(ts.key, ts.iteration), cfg.num_steps)
        carry, (traj, stats) = jax.lax.scan(
            body, (ts.env_state, ts.obs, ts.ep_return, ts.ep_length), keys
        )
        return carry, traj, stats

    def gae(traj: Transition, last_value):
        def body(carry, tr):
            adv, next_value = carry
            delta = tr.reward + cfg.gamma * next_value * (1 - tr.done) - tr.value
            adv = delta + cfg.gamma * cfg.lam * (1 - tr.done) * adv
            return (adv, tr.value), adv

        _, adv = jax.lax.scan(
            body, (jnp.zeros_like(last_value), last_value), traj, reverse=True
        )
        return adv, adv + traj.value

    def loss_fn(params, ref_actor, norm, tr, adv, target, kl_alpha):
        a_params, c_params = params
        x = normalize(norm, tr.obs)
        mean, log_std = actor.apply(a_params, x)
        logp = log_prob(mean, log_std, tr.action)
        ratio = jnp.exp(logp - tr.logp)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        pg = -jnp.minimum(
            ratio * adv, jnp.clip(ratio, 1 - cfg.clip_eps, 1 + cfg.clip_eps) * adv
        ).mean()
        ent = entropy(log_std).mean()
        ref_mean, ref_log_std = actor.apply(ref_actor, x)
        kl_ref = kl(mean, log_std, ref_mean, ref_log_std).mean()
        value = critic.apply(c_params, x)
        v_loss = 0.5 * ((value - target) ** 2).mean()
        total = pg + cfg.vf_coef * v_loss - cfg.ent_coef * ent + kl_alpha * kl_ref
        aux = {
            "policy_loss": pg,
            "value_loss": v_loss,
            "entropy": ent,
            "kl_ref": kl_ref,
            "approx_kl": ((ratio - 1) - jnp.log(ratio)).mean(),
            "clip_frac": (jnp.abs(ratio - 1) > cfg.clip_eps).mean(),
        }
        return total, aux

    def update(ts: TrainState, traj: Transition, adv, target):
        actor_on = ts.iteration >= cfg.critic_warmup
        kl_alpha = cfg.kl_coef * cfg.kl_decay ** ts.iteration.astype(jnp.float32)
        flat = jax.tree.map(
            lambda x: x.reshape((batch,) + x.shape[2:]), (traj, adv, target)
        )

        def minibatch(carry, idx):
            a_p, c_p, a_o, c_o = carry
            tr, ad, tg = jax.tree.map(lambda x: x[idx], flat)
            (_, aux), (g_a, g_c) = jax.value_and_grad(loss_fn, has_aux=True)(
                (a_p, c_p), ts.ref_actor, ts.norm, tr, ad, tg, kl_alpha
            )
            u_a, a_o2 = tx.update(g_a, a_o, a_p)
            u_c, c_o2 = tx.update(g_c, c_o, c_p)
            a_p = jax.tree.map(lambda p, u: p + actor_on * u, a_p, u_a)
            a_o = jax.tree.map(
                lambda new, old: jnp.where(actor_on, new, old), a_o2, a_o
            )
            return (a_p, optax.apply_updates(c_p, u_c), a_o, c_o2), aux

        def epoch(carry, key):
            perm = jax.random.permutation(key, batch).reshape(cfg.minibatches, mb)
            return jax.lax.scan(minibatch, carry, perm)

        key = jax.random.fold_in(jax.random.fold_in(ts.key, ts.iteration), 1)
        carry = (ts.actor, ts.critic, ts.actor_opt, ts.critic_opt)
        carry, aux = jax.lax.scan(epoch, carry, jax.random.split(key, cfg.epochs))
        return carry, jax.tree.map(jnp.mean, aux)

    def iteration(ts: TrainState, _):
        (env_state, obs, ep_ret, ep_len), traj, stats = rollout(ts)
        last_value = critic.apply(ts.critic, normalize(ts.norm, obs))
        adv, target = gae(traj, last_value)
        (a_p, c_p, a_o, c_o), aux = update(ts, traj, adv, target)
        norm = obs_norm_update(ts.norm, traj.obs)
        done, ret, length, goal, crash, trunc = stats
        episodes = done.sum()
        safe = jnp.maximum(episodes, 1)
        value = traj.value.reshape(-1)
        explained = 1 - jnp.var(target.reshape(-1) - value) / (
            jnp.var(target.reshape(-1)) + 1e-8
        )
        metrics = {
            **aux,
            "episodes": episodes,
            "return": ret.sum() / safe,
            "length": length.sum() / safe,
            "success": goal.sum() / safe,
            "crash": crash.sum() / safe,
            "timeout": trunc.sum() / safe,
            "explained_variance": explained,
            "std": jnp.exp(a_p["params"]["log_std"]).mean(),
        }
        new = ts._replace(
            actor=a_p,
            critic=c_p,
            actor_opt=a_o,
            critic_opt=c_o,
            norm=norm,
            env_state=env_state,
            obs=obs,
            ep_return=ep_ret,
            ep_length=ep_len,
            iteration=ts.iteration + 1,
        )
        return new, metrics

    def run(ts: TrainState, num_iterations: int):
        return jax.lax.scan(iteration, ts, None, length=num_iterations)

    return init, jax.jit(run, static_argnums=1), actor, critic
