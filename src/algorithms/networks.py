"""Actor, critic, Gaussian policy helpers and running observation normalisation."""

import math
from typing import NamedTuple

import flax.linen as nn
import jax
import numpy as np
from flax.linen.initializers import constant, orthogonal
from jax import numpy as jnp

HIDDEN = 256
LOG_2PI = math.log(2 * math.pi)


class Actor(nn.Module):
    """Mean μ_θ(o) of a diagonal Gaussian; log σ is a state-independent parameter."""

    action_dim: int = 2
    init_log_std: float = -0.5

    @nn.compact
    def __call__(self, x):
        for _ in range(2):
            x = nn.tanh(
                nn.Dense(
                    HIDDEN, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0)
                )(x)
            )
        mean = nn.Dense(
            self.action_dim, kernel_init=orthogonal(0.01), bias_init=constant(0.0)
        )(x)
        log_std = self.param("log_std", constant(self.init_log_std), (self.action_dim,))
        return mean, jnp.broadcast_to(log_std, mean.shape)


class Critic(nn.Module):
    """State value V_φ(o)."""

    @nn.compact
    def __call__(self, x):
        for _ in range(2):
            x = nn.tanh(
                nn.Dense(
                    HIDDEN, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0)
                )(x)
            )
        return nn.Dense(1, kernel_init=orthogonal(1.0), bias_init=constant(0.0))(x)[
            ..., 0
        ]


def log_prob(mean, log_std, a):
    z = (a - mean) / jnp.exp(log_std)
    return jnp.sum(-0.5 * z**2 - log_std - 0.5 * LOG_2PI, axis=-1)


def entropy(log_std):
    return jnp.sum(log_std + 0.5 * (LOG_2PI + 1.0), axis=-1)


def kl(mean1, log_std1, mean2, log_std2):
    """KL(N1 ‖ N2) of diagonal Gaussians."""
    var1, var2 = jnp.exp(2 * log_std1), jnp.exp(2 * log_std2)
    return jnp.sum(
        log_std2 - log_std1 + (var1 + (mean1 - mean2) ** 2) / (2 * var2) - 0.5, axis=-1
    )


class ObsNorm(NamedTuple):
    mean: jax.Array
    var: jax.Array
    count: jax.Array


def obs_norm_init(dim: int) -> ObsNorm:
    return ObsNorm(jnp.zeros(dim), jnp.ones(dim), jnp.asarray(1e-4))


def obs_norm_update(n: ObsNorm, batch: jax.Array) -> ObsNorm:
    """Merge the statistics of ``batch`` (M, dim) (Chan et al. parallel update)."""
    batch = batch.reshape(-1, batch.shape[-1])
    m = batch.shape[0]
    b_mean, b_var = batch.mean(0), batch.var(0)
    delta = b_mean - n.mean
    total = n.count + m
    mean = n.mean + delta * m / total
    m2 = n.var * n.count + b_var * m + delta**2 * n.count * m / total
    return ObsNorm(mean, m2 / total, total)


def normalize(n: ObsNorm, x: jax.Array) -> jax.Array:
    return jnp.clip((x - n.mean) / jnp.sqrt(n.var + 1e-8), -10.0, 10.0)
