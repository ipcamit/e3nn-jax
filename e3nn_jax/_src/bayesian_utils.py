"""Utilities for Bayesian e3nn layers.

Provides tree-walking KL collection so that BayesianLinear can return a plain
IrrepsArray from __call__ (no signature change vs deterministic Linear).
"""

import jax
import jax.numpy as jnp
import equinox as eqx

from .posteriors import WeightPosterior


def collect_kl(model: eqx.Module) -> jnp.ndarray:
    """Sum KL divergence from all WeightPosterior leaves in a model tree.

    Walks the pytree of an equinox model, finds all WeightPosterior instances,
    and sums their KL divergences. This decouples KL collection from the
    forward pass — BayesianLinear.__call__ returns a plain IrrepsArray.

    Args:
        model: Any equinox Module (e.g. a full NequIP model). Can contain
            any mix of BayesianLinear and deterministic Linear layers.

    Returns:
        Scalar total KL divergence. Returns 0.0 if no posteriors found.

    Examples:
        >>> import e3nn_jax as e3nn
        >>> import jax
        >>>
        >>> # After forward pass:
        >>> # output = model(input, key=key)
        >>> # kl = e3nn.equinox.collect_kl(model)
        >>> # loss = nll + kl_weight * kl / num_datapoints
    """
    leaves = jax.tree_util.tree_leaves(
        model, is_leaf=lambda x: isinstance(x, WeightPosterior)
    )
    kl = jnp.array(0.0)
    for leaf in leaves:
        if isinstance(leaf, WeightPosterior):
            kl = kl + leaf.kl_divergence()
    return kl

