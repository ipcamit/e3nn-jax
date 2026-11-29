"""Weight posterior distributions for Bayesian e3nn layers.

Strategy Pattern: each posterior is its own eqx.Module with clean pytree leaves,
so it works seamlessly with eqx.partition / eqx.tree_at / collect_kl.
"""

from typing import Optional

import equinox as eqx
import jax
import jax.numpy as jnp
import math


class WeightPosterior(eqx.Module):
    """Abstract base for weight distributions.

    Subclasses must implement sample() and kl_divergence().
    Each instance wraps the parameters for a single instruction's weight block.
    """

    def sample(self, key: jax.Array) -> jax.Array:
        """Sample weights using the reparameterization trick.

        Args:
            key: PRNG key for sampling.

        Returns:
            Sampled weight array with the same shape as mu.
        """
        raise NotImplementedError

    def kl_divergence(self) -> jax.Array:
        """Compute KL(q(w) || p(w)) analytically.

        Returns:
            Scalar KL divergence for this weight block.
        """
        raise NotImplementedError

    def effective_variance(self) -> jax.Array:
        """Compute E[w^2] = mean(mu^2 + sigma^2) over the weight block.

        Used for per-instruction variance correction in BayesianLinear.

        Returns:
            Scalar effective variance.
        """
        raise NotImplementedError


class MeanFieldPosterior(WeightPosterior):
    """Independent Gaussian posterior per weight element.

    Each weight w_ij ~ N(mu_ij, sigma_ij^2) independently.
    Prior: p(w) = N(0, prior_sigma^2).

    Args:
        mu: Mean of the posterior. Shape matches the instruction's path_shape.
        log_sigma: Log of the posterior std. Same shape as mu.
            Initialized to a small constant (e.g. -5.0) so sigma starts ~0.007.
        prior_log_sigma: Log of the prior std. Static scalar.
    """

    mu: jax.Array
    log_sigma: jax.Array
    prior_log_sigma: float = eqx.field(static=True)

    def __init__(
        self,
        mu_init: jax.Array,
        log_sigma_init: float = -5.0,
        prior_log_sigma: float = 0.0,
    ):
        """Initialize the mean-field posterior.

        Args:
            mu_init: Initial mean values. Shape should match the e3nn instruction's
                path_shape (e.g. (mul_in, mul_out) for a vanilla linear instruction).
                Typically initialized to weight_std * normal(key, shape).
            log_sigma_init: Initial value for log(sigma). Default -5.0 gives
                sigma ≈ 0.007, so the posterior starts near-deterministic.
            prior_log_sigma: Log of the prior standard deviation. Default 0.0
                gives prior N(0, 1).
        """
        self.mu = mu_init
        self.log_sigma = jnp.full_like(mu_init, log_sigma_init)
        self.prior_log_sigma = prior_log_sigma

    @property
    def sigma(self) -> jax.Array:
        """Posterior standard deviation."""
        return jnp.exp(self.log_sigma)

    @property
    def prior_sigma(self) -> float:
        """Prior standard deviation."""
        return jnp.exp(self.prior_log_sigma)

    def sample(self, key: jax.Array) -> jax.Array:
        """Sample via reparameterization: w = mu + sigma * epsilon.

        Args:
            key: PRNG key.

        Returns:
            Sampled weight array, same shape as self.mu.
        """
        epsilon = jax.random.normal(key, self.mu.shape, dtype=self.mu.dtype)
        return self.mu + self.sigma * epsilon

    def kl_divergence(self) -> jax.Array:
        """Analytic KL(N(mu, sigma^2) || N(0, prior_sigma^2)).

        KL = 0.5 * sum(sigma_q^2 / sigma_p^2 + mu^2 / sigma_p^2 - 1 + log(sigma_p^2 / sigma_q^2))

        Returns:
            Scalar KL divergence summed over all weight elements.
        """
        var_q = self.sigma ** 2
        var_p = self.prior_sigma ** 2
        return 0.5 * jnp.sum( var_q / var_p + self.mu ** 2 / var_p - 1.0 + jnp.log(var_p) - jnp.log(var_q))

    def effective_variance(self) -> jax.Array:
        """E[w^2] = mean(mu^2 + sigma^2) over all elements.

        Returns:
            Scalar effective variance for variance correction.
        """
        return jnp.mean(self.mu ** 2 + self.sigma ** 2)


class LowRankMultivariatePosterior(WeightPosterior):
    """Low-rank multivariate Gaussian posterior for one instruction block.

    Flattened posterior:

        q(w) = N(mu, D + U U^T)

    where:
        D = diag(diag_sigma^2)
        U has shape (num_weights, rank)

    This captures correlations between weights inside one instruction block while
    keeping KL and sampling cheap for rank << num_weights.

    Prior:
        p(w) = N(0, prior_sigma^2 I)
    """

    mu: jax.Array
    log_diag_sigma: jax.Array
    low_rank_factor: jax.Array

    rank: int = eqx.field(static=True)
    prior_log_sigma: float = eqx.field(static=True)

    def __init__(
        self,
        mu_init: jax.Array,
        rank: int = 10,
        log_diag_sigma_init: float = -5.0,
        prior_log_sigma: float = 0.0,
        low_rank_factor_init_scale: float = 1e-4,
        key: Optional[jax.Array] = None,
    ):
        """Initialize a low-rank multivariate posterior.

        Args:
            mu_init:
                Initial posterior mean. Shape matches the e3nn instruction's
                path_shape.
            rank:
                Low-rank covariance rank. Automatically clipped to num_weights.
            log_diag_sigma_init:
                Initial log standard deviation for the diagonal covariance.
            prior_log_sigma:
                Log std of the isotropic Gaussian prior.
            low_rank_factor_init_scale:
                Std used to initialize the low-rank factor U.
            key:
                Optional PRNG key for initializing U. If None, U is initialized
                to zeros.
        """
        num_weights = int(mu_init.size)
        rank = int(min(max(rank, 0), num_weights))

        self.mu = mu_init
        self.log_diag_sigma = jnp.full_like(mu_init, log_diag_sigma_init)
        self.rank = rank
        self.prior_log_sigma = prior_log_sigma

        if rank == 0:
            self.low_rank_factor = jnp.zeros(
                (num_weights, 0),
                dtype=mu_init.dtype,
            )
        elif key is None:
            self.low_rank_factor = jnp.zeros(
                (num_weights, rank),
                dtype=mu_init.dtype,
            )
        else:
            self.low_rank_factor = low_rank_factor_init_scale * jax.random.normal(
                key,
                (num_weights, rank),
                dtype=mu_init.dtype,
            )

    @property
    def diag_sigma(self) -> jax.Array:
        """Diagonal posterior std."""
        return jnp.exp(self.log_diag_sigma)

    @property
    def prior_sigma(self) -> jax.Array:
        """Prior std."""
        return jnp.exp(self.prior_log_sigma)

    def sample(self, key: jax.Array) -> jax.Array:
        """Sample using the reparameterization trick.

        For flattened weights:

            w = mu + diag_sigma * eps_diag + U eps_rank

        Args:
            key: PRNG key.

        Returns:
            Sampled weight array with the same shape as self.mu.
        """
        diag_key, rank_key = jax.random.split(key)

        mu_flat = self.mu.reshape(-1)
        diag_sigma_flat = self.diag_sigma.reshape(-1)

        eps_diag = jax.random.normal(
            diag_key,
            mu_flat.shape,
            dtype=self.mu.dtype,
        )

        if self.rank == 0:
            low_rank_noise = jnp.zeros_like(mu_flat)
        else:
            eps_rank = jax.random.normal( rank_key, (self.rank,), dtype=self.mu.dtype)
            low_rank_noise = self.low_rank_factor @ eps_rank

        sample_flat = mu_flat + diag_sigma_flat * eps_diag + low_rank_noise
        return sample_flat.reshape(self.mu.shape)

    def kl_divergence(self) -> jax.Array:
        """Analytic KL(q(w) || p(w)).

        q(w) = N(mu, D + U U^T)
        p(w) = N(0, prior_sigma^2 I)

        KL = 0.5 * (tr(Sigma_p^-1 Sigma_q) + mu^T Sigma_p^-1 mu - n + log|Sigma_p| - log|Sigma_q|)

        Uses the matrix determinant lemma:
            log|D + U U^T| = log|D| + log|I + U^T D^-1 U|

        Returns:
            Scalar KL divergence.
        """
        mu_flat = self.mu.reshape(-1)
        log_diag_sigma_flat = self.log_diag_sigma.reshape(-1)

        diag_var = jnp.exp(2.0 * log_diag_sigma_flat)
        prior_var = self.prior_sigma**2

        num_weights = mu_flat.shape[0]
        U = self.low_rank_factor

        trace_cov = jnp.sum(diag_var) + jnp.sum(U**2)
        trace_term = trace_cov / prior_var

        mean_term = jnp.sum(mu_flat**2) / prior_var

        logdet_diag = jnp.sum(jnp.log(diag_var))

        if self.rank == 0:
            logdet_correction = jnp.array(0.0, dtype=self.mu.dtype)
        else:
            # U^T D^-1 U
            D_inv_U = U / diag_var[:, None]
            small_matrix = jnp.eye(self.rank, dtype=self.mu.dtype) + U.T @ D_inv_U

            sign, logdet_correction = jnp.linalg.slogdet(small_matrix)

            # The matrix should be positive definite. This protects against
            # tiny numerical sign issues without changing the intended formula.
            logdet_correction = jnp.where(
                sign > 0,
                logdet_correction,
                jnp.array(-jnp.inf, dtype=self.mu.dtype),
            )

        logdet_q = logdet_diag + logdet_correction
        logdet_p = num_weights * jnp.log(prior_var)

        return 0.5 * (trace_term + mean_term - num_weights + logdet_p - logdet_q)

    def effective_variance(self) -> jax.Array:
        """Compute mean E[w^2] over the block.

        For q(w) = N(mu, D + U U^T):

            E[w_i^2] = mu_i^2 + D_ii + sum_k U_ik^2

        Returns:
            Scalar average second moment over all weights.
        """
        mu_flat = self.mu.reshape(-1)
        diag_var_flat = jnp.exp(2.0 * self.log_diag_sigma.reshape(-1))

        if self.rank == 0:
            low_rank_diag = jnp.zeros_like(mu_flat)
        else:
            low_rank_diag = jnp.sum(self.low_rank_factor**2, axis=-1)

        return jnp.mean(mu_flat**2 + diag_var_flat + low_rank_diag)


class PointEstimatePosterior(WeightPosterior):
    """Deterministic point-estimate weights.

    This is useful for running BayesianLinear as a plain deterministic neural
    network while keeping the same interface as Bayesian posteriors.

    The posterior is treated as a point mass:

        q(w) = delta(w - mu)

    For optimization purposes, KL is defined as zero.
    """

    mu: jax.Array

    def __init__(self, mu_init: jax.Array):
        """Initialize deterministic weights.

        Args:
            mu_init: Initial weight values. Shape matches the e3nn instruction's
                path_shape.
        """
        self.mu = mu_init

    def sample(self, key: jax.Array) -> jax.Array:
        """Return deterministic weights.

        Args:
            key: Ignored. Included only to match the WeightPosterior interface.

        Returns:
            The deterministic weight array.
        """
        del key
        return self.mu

    def kl_divergence(self) -> jax.Array:
        """Return zero KL.

        This makes the layer behave like a standard neural network.
        """
        return jnp.array(0.0, dtype=self.mu.dtype)

    def effective_variance(self) -> jax.Array:
        """Return mean squared weight magnitude.

        Since there is no posterior variance:

            E[w^2] = mu^2
        """
        return jnp.mean(self.mu**2)


class LorentzianMeanFieldPosterior(WeightPosterior):
    """Independent Gaussian posterior with a Lorentzian (Cauchy) prior.

    Each weight w_ij ~ N(mu_ij, sigma_ij^2) independently.
    Prior: p(w) = Cauchy(0, gamma) = 1 / (pi * gamma * [1 + (w/gamma)^2]).
    
    This uses Jensen's inequality to approximate the intractable KL divergence,
    creating a heavy-tailed penalty that strongly encourages weight sparsity.

    Args:
        mu: Mean of the posterior.
        log_sigma: Log of the posterior std.
        prior_log_gamma: Log of the scale parameter (gamma) for the Lorentzian prior.
            A smaller gamma enforces tighter sparsity.
    """

    mu: jax.Array
    log_sigma: jax.Array
    prior_log_gamma: float = eqx.field(static=True)

    def __init__(
        self,
        mu_init: jax.Array,
        log_sigma_init: float = -5.0,
        prior_log_gamma: float = -3.0,  # log(1.0) = 0.0 standard Cauchy
    ):
        self.mu = mu_init
        self.log_sigma = jnp.full_like(mu_init, log_sigma_init)
        self.prior_log_gamma = prior_log_gamma

    @property
    def sigma(self) -> jax.Array:
        """Posterior standard deviation."""
        return jnp.exp(self.log_sigma)

    @property
    def prior_gamma(self) -> float:
        """Prior scale parameter."""
        return jnp.exp(self.prior_log_gamma)

    def sample(self, key: jax.Array) -> jax.Array:
        """Sample via reparameterization: w = mu + sigma * epsilon."""
        epsilon = jax.random.normal(key, self.mu.shape, dtype=self.mu.dtype)
        return self.mu + self.sigma * epsilon

    def kl_divergence(self) -> jax.Array:
        """Approximate KL( N(mu, sigma^2) || Cauchy(0, gamma) ) via Jensen's Inequality.

        Returns:
            Scalar KL divergence summed over all weight elements.
        """
        var_q = jnp.exp(2.0 * self.log_sigma)
        gamma_sq = jnp.exp(2.0 * self.prior_log_gamma)

        # 1. Entropy of the Gaussian posterior H(q)
        # H(q) = 0.5 * sum(1 + ln(2*pi) + ln(sigma^2))
        entropy = 0.5 * jnp.sum(
            1.0 + math.log(2.0 * math.pi) + 2.0 * self.log_sigma
        )

        # 2. Approximate Cross-Entropy -E_q[log p(w)] using Jensen's inequality
        # -E_q[log p(w)] \approx sum( ln(pi) + ln(gamma) + ln(1 + (mu^2 + sigma^2) / gamma^2) )
        expected_sq = self.mu**2 + var_q
        
        cross_entropy = jnp.sum( math.log(math.pi)  + self.prior_log_gamma  + jnp.log(1.0 + expected_sq / gamma_sq))

        # KL(q || p) = Cross_Entropy - Entropy
        return cross_entropy - entropy

    def effective_variance(self) -> jax.Array:
        """E[w^2] = mean(mu^2 + sigma^2) over all elements."""
        return jnp.mean(self.mu ** 2 + self.sigma ** 2)