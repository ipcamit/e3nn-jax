"""Bayesian equivariant linear layer for Equinox (Bayes by Backprop).

Drop-in Bayesian replacement for e3nn.equinox.Linear. Stores per-instruction
weight posteriors instead of point estimates. Equivariance is preserved because
the FunctionalLinear block-diagonal structure is reused as-is.

Currently supports only linear_type="vanilla".
"""

from typing import Optional, Union, Dict

import equinox as eqx
import jax
import jax.numpy as jnp

import e3nn_jax as e3nn
from e3nn_jax._src.utils.dtype import get_pytree_dtype

from .linear import (
    FunctionalLinear,
    linear_vanilla,
)
from .posteriors import (MeanFieldPosterior,
                         WeightPosterior,
                         LowRankMultivariatePosterior,
                         PointEstimatePosterior,
                         LorentzianMeanFieldPosterior,
                         )


class BayesianLinear(eqx.Module):
    r"""Bayesian Equivariant Linear layer (Bayes by Backprop).

    Mirrors ``e3nn.equinox.Linear`` but stores weight posteriors instead of
    point estimates. At each forward pass, weights are sampled from the
    posteriors using the reparameterization trick. Equivariance is preserved
    because the underlying ``FunctionalLinear`` block-diagonal einsum structure
    is reused unchanged. Only vanilla linear_type is supported.

    The forward pass includes per-instruction variance correction to maintain
    the e3nn normalization chain (output variance ≈ 1 when input variance ≈ 1).

    KL divergence is collected via the ``collect_kl()`` utility by walking the
    model tree. No change to the ``__call__`` return signature.

    Args:
        irreps_out: Output representations.
        irreps_in: Input representations.
        biases: Whether to add a bias to scalar outputs.
        path_normalization: Normalization of the paths, ``"element"`` or ``"path"``.
        gradient_normalization: Normalization of the gradients.
        force_irreps_out: Whether to force output irreps (even if not reachable).
        input_dtype: dtype for weight initialization.
        posterior_type: Type of posterior, currently only ``"mean_field"``.
        log_sigma_init: Initial log(sigma) for the posterior. Default -5.0.
        prior_log_sigma: Log of the prior std. Default 0.0 → N(0, 1).
        key: PRNG key for initialization.

    Examples:
        Vanilla Bayesian Linear::

            >>> import e3nn_jax as e3nn
            >>> import jax

            >>> x = e3nn.normal("0e + 1o", jax.random.PRNGKey(0))
            >>> layer = e3nn.equinox.BayesianLinear(
            ...     irreps_out="2x0e + 1o",
            ...     irreps_in=x.irreps,
            ...     key=jax.random.PRNGKey(1),
            ... )
            >>> y = layer(x, key=jax.random.PRNGKey(2))
            >>> y.irreps
            2x0e+1x1o
    """

    # --- Static fields (not optimized) ---
    irreps_out: e3nn.Irreps = eqx.field(static=True)
    irreps_in: e3nn.Irreps = eqx.field(static=True)
    gradient_normalization: float = eqx.field(static=True)
    path_normalization: Optional[Union[float, str]] = eqx.field(static=True)
    biases: bool = eqx.field(static=True)
    force_irreps_out: bool = eqx.field(static=True)
    posterior_type: str = eqx.field(static=True)
    low_rank_multivariate_rank: int = eqx.field(static=True)
    low_rank_multivariate_init_scale: float = eqx.field(static=True)
    _input_dtype: jnp.dtype = eqx.field(static=True)

    _linear: FunctionalLinear = eqx.field(static=True)
    # Per-instruction weight_std values from FunctionalLinear, needed for
    # variance correction at forward time.
    _instruction_weight_stds: Dict[str, float] = eqx.field(static=True)

    # --- Trainable fields (pytree leaves) ---
    _posteriors: Dict[str, WeightPosterior]

    def __init__(
        self,
        *,
        irreps_out: e3nn.Irreps,
        irreps_in: e3nn.Irreps,
        biases: bool = False,
        path_normalization: Optional[Union[str, float]] = None,
        gradient_normalization: Optional[Union[str, float]] = None,
        force_irreps_out: bool = False,
        input_dtype: jnp.dtype = jnp.float32,
        posterior_type: str = "mean_field",
        log_sigma_init: float = -5.0,
        prior_log_sigma: float = 0.0,
        key: jax.Array,
        low_rank_multivariate_rank: int = 10,
        low_rank_multivariate_init_scale: float = 1e-4,
    ):
        """Initialize BayesianLinear.

        Builds the same FunctionalLinear as the deterministic Linear, then
        creates a WeightPosterior for each instruction instead of a point weight.
        """
        irreps_in_regrouped = e3nn.Irreps(irreps_in).regroup()
        irreps_out = e3nn.Irreps(irreps_out)

        self.irreps_in = irreps_in_regrouped
        self.biases = biases
        self.path_normalization = path_normalization
        self._input_dtype = input_dtype
        self.force_irreps_out = force_irreps_out
        self.posterior_type = posterior_type
        self.low_rank_multivariate_rank = low_rank_multivariate_rank
        self.low_rank_multivariate_init_scale = low_rank_multivariate_init_scale

        if gradient_normalization is None:
            self.gradient_normalization = e3nn.config("gradient_normalization")
        elif isinstance(gradient_normalization, str):
            self.gradient_normalization = {"element": 0.0, "path": 1.0}[gradient_normalization]
        else:
            self.gradient_normalization = gradient_normalization

        if not self.force_irreps_out:
            irreps_out = irreps_out.filter(keep=irreps_in_regrouped)
            irreps_out = irreps_out.simplify()
        self.irreps_out = irreps_out

        # Build the same FunctionalLinear as deterministic Linear
        self._linear = FunctionalLinear(
            irreps_in_regrouped,
            irreps_out,
            biases=self.biases,
            path_normalization=self.path_normalization,
            gradient_normalization=self.gradient_normalization,
        )

        # Create posteriors and record weight_stds
        self._posteriors, self._instruction_weight_stds = self._init_posteriors(
            key, log_sigma_init, prior_log_sigma
        )

    def _init_posteriors(
        self,
        key: jax.Array,
        log_sigma_init: float,
        prior_log_sigma: float,
    ):
        """Create a WeightPosterior for each instruction.

        Mirrors the weight creation logic of Linear._get_weights(), but creates
        posterior objects instead of point weight arrays.

        Args:
            key: PRNG key for mu initialization.
            log_sigma_init: Initial log(sigma) for all posteriors.
            prior_log_sigma: Log of the prior std.

        Returns:
            Tuple of (posteriors dict, weight_stds dict).
        """
        irreps_in = self._linear.irreps_in
        irreps_out = self._linear.irreps_out

        posteriors = {}
        weight_stds = {}

        for ins in self._linear.instructions:
            key, mu_key, posterior_key = jax.random.split(key, 3)

            if ins.i_in == -1:
                name = f"b[{ins.i_out}] {irreps_out[ins.i_out]}"
            else:
                name = (
                    f"w[{ins.i_in},{ins.i_out}] "
                    f"{irreps_in[ins.i_in]},{irreps_out[ins.i_out]}"
                )

            weight_shape = ins.path_shape
            weight_std = ins.weight_std

            # Initialize mu the same way as deterministic Linear
            mu_init = weight_std * jax.random.normal(
                mu_key, weight_shape, self._input_dtype
            )

            weight_stds[name] = weight_std

            # TODO: support other posterior types (e.g. LowRankPosterior)
            if self.posterior_type == "mean_field":
                posteriors[name] = MeanFieldPosterior(
                    mu_init=mu_init,
                    log_sigma_init=log_sigma_init,
                    prior_log_sigma=prior_log_sigma,
                )
            elif self.posterior_type == "low_rank_multivariate":
                posteriors[name] = LowRankMultivariatePosterior(
                    mu_init=mu_init,
                    rank=self.low_rank_multivariate_rank,
                    log_diag_sigma_init=log_sigma_init,
                    prior_log_sigma=prior_log_sigma,
                    low_rank_factor_init_scale=self.low_rank_multivariate_init_scale,
                    key=posterior_key,
                )
            elif self.posterior_type == "point_estimate":
                posteriors[name] = PointEstimatePosterior(
                    mu_init=mu_init,
                )
            elif self.posterior_type == "lorentzian_mean_field":
                posteriors[name] = LorentzianMeanFieldPosterior(
                    mu_init=mu_init, log_sigma_init=log_sigma_init, prior_log_gamma=0.0
                )
            else:
                raise ValueError(
                    f"Unknown posterior_type: {self.posterior_type}. "
                    f"Supported: 'mean_field', 'low_rank_multivariate', 'point_estimate', 'lorentzian_mean_field'."
                )

        return posteriors, weight_stds

    def __call__(self, input: e3nn.IrrepsArray, *, key: jax.Array) -> e3nn.IrrepsArray:
        """Forward pass: sample weights, apply variance correction, compute output.

        Args:
            input: Input IrrepsArray of shape ``(..., irreps_in.dim)``.
            key: PRNG key for weight sampling. Required at every forward call.

        Returns:
            IrrepsArray: Output of shape ``(..., irreps_out.dim)``.
                Equivariance is preserved. Output variance is corrected to match
                what the e3nn normalization chain expects.
        """
        input = e3nn.as_irreps_array(input)

        dtype = get_pytree_dtype(input)
        if dtype.kind == "i":
            dtype = jnp.float32
        input = input.astype(dtype)

        if self.irreps_in != input.irreps.regroup():
            raise ValueError(
                f"e3nn.equinox.BayesianLinear: The input irreps ({input.irreps}) "
                f"do not match the expected irreps ({self.irreps_in})."
            )

        input = input.remove_zero_chunks().regroup()

        # --- Step 1: Sample weights from posteriors ---
        sampled_weights = {}
        variance_corrections = {}

        for name, posterior in self._posteriors.items():
            key, sample_key = jax.random.split(key)
            sampled_weights[name] = posterior.sample(sample_key)

            # --- Step 2: Per-instruction variance correction ---
            # The e3nn normalization chain assumes Var(w) = weight_std^2.
            weight_std = self._instruction_weight_stds[name]

            # Use EMPIRICAL variance from the actual sampled weights, not the
            # analytical E[w^2] = mu^2 + sigma^2. For small weight matrices
            # (e.g. 2x2), a single large epsilon draw can produce weights far
            # from the analytical mean, causing tensor product explosions.
            # stop_gradient is critical: without it, the data loss becomes
            # scale-invariant w.r.t. mu and sigma (scaling both by alpha
            # leaves correction * w unchanged). The KL term would then
            # dominate and crush the posteriors to the prior.


            if self.posterior_type == "point_estimate":
                correction = jnp.array(1.0, dtype=sampled_weights[name].dtype)
            else:
                actual_var = jnp.mean(sampled_weights[name] ** 2)
                safe_actual_var = jax.lax.stop_gradient(actual_var)
                correction = weight_std / jnp.sqrt(safe_actual_var + 1e-8)

            variance_corrections[name] = correction

        # --- Step 3: Build get_parameter closure with corrected weights ---
        def get_parameter(
            name: str,
            path_shape,
            weight_std: float,
            dtype: jnp.dtype = jnp.float32,
        ):
            """Return variance-corrected sampled weight for this instruction."""
            del path_shape, weight_std, dtype
            return variance_corrections[name] * sampled_weights[name]

        # --- Step 4: Dispatch to FunctionalLinear ---
        output = linear_vanilla(input, self._linear, get_parameter)

        return output.rechunk(self.irreps_out)

