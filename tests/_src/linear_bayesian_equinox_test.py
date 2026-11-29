"""Smoke tests for BayesianLinear, MeanFieldPosterior, and collect_kl."""

import jax
import jax.numpy as jnp
import pytest

import e3nn_jax as e3nn
from e3nn_jax._src.posteriors import MeanFieldPosterior
from e3nn_jax._src.bayesian_utils import collect_kl


# ---------------------------------------------------------------------------
# MeanFieldPosterior unit tests
# ---------------------------------------------------------------------------


class TestMeanFieldPosterior:
    """Tests for the MeanFieldPosterior weight distribution."""

    def test_sample_shape(self):
        """Sampled weights have the same shape as mu."""
        mu = jnp.ones((3, 4))
        p = MeanFieldPosterior(mu_init=mu)
        w = p.sample(jax.random.PRNGKey(0))
        assert w.shape == (3, 4)

    def test_sample_stochastic(self):
        """Different keys produce different samples."""
        mu = jnp.ones((3, 4))
        p = MeanFieldPosterior(mu_init=mu)
        w1 = p.sample(jax.random.PRNGKey(0))
        w2 = p.sample(jax.random.PRNGKey(1))
        assert not jnp.allclose(w1, w2)

    def test_sample_near_deterministic_at_init(self):
        """With default log_sigma_init=-5.0, samples are near mu."""
        mu = jnp.ones((5, 5)) * 2.0
        p = MeanFieldPosterior(mu_init=mu, log_sigma_init=-5.0)
        w = p.sample(jax.random.PRNGKey(0))
        assert jnp.allclose(w, mu, atol=0.1)

    def test_kl_divergence_positive(self):
        """KL divergence is non-negative."""
        mu = jnp.ones((3, 4)) * 0.5
        p = MeanFieldPosterior(mu_init=mu)
        kl = p.kl_divergence()
        assert float(kl) >= 0.0

    def test_kl_divergence_zero_at_prior(self):
        """KL is zero when posterior == prior (mu=0, sigma=prior_sigma)."""
        shape = (3, 4)
        # prior is N(0, 1), so set mu=0 and log_sigma=0 (sigma=1)
        p = MeanFieldPosterior(
            mu_init=jnp.zeros(shape),
            log_sigma_init=0.0,
            prior_log_sigma=0.0,
        )
        kl = p.kl_divergence()
        assert jnp.allclose(kl, 0.0, atol=1e-6)

    def test_kl_increases_with_mu_shift(self):
        """KL increases as mu moves away from zero."""
        shape = (3, 4)
        p_close = MeanFieldPosterior(mu_init=jnp.ones(shape) * 0.1)
        p_far = MeanFieldPosterior(mu_init=jnp.ones(shape) * 5.0)
        assert float(p_far.kl_divergence()) > float(p_close.kl_divergence())

    def test_effective_variance_shape(self):
        """Effective variance is a scalar."""
        mu = jnp.ones((3, 4))
        p = MeanFieldPosterior(mu_init=mu)
        ev = p.effective_variance()
        assert ev.shape == ()

    def test_effective_variance_value(self):
        """E[w^2] = mean(mu^2 + sigma^2) matches manual computation."""
        mu = jnp.array([[1.0, 2.0], [3.0, 4.0]])
        p = MeanFieldPosterior(mu_init=mu, log_sigma_init=0.0)  # sigma = 1.0
        ev = p.effective_variance()
        expected = jnp.mean(mu ** 2 + 1.0)  # mu^2 + sigma^2
        assert jnp.allclose(ev, expected, atol=1e-6)


# ---------------------------------------------------------------------------
# BayesianLinear unit tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "irreps_in", ["5x0e", "1e + 2e + 4x1e + 3x3o", "2x1o + 0x3e"]
)
@pytest.mark.parametrize(
    "irreps_out", ["5x0e", "1e + 2e + 3x3o + 3x1e", "2x1o + 0x3e"]
)
class TestBayesianLinear:
    """Tests for BayesianLinear with various irrep combinations."""

    def test_output_shape(self, keys, irreps_in, irreps_out):
        """Output has correct batch shape and irreps dim."""
        layer = e3nn.equinox.BayesianLinear(
            irreps_in=irreps_in, irreps_out=irreps_out, key=next(keys)
        )
        x = e3nn.normal(irreps_in, next(keys), (128,))
        y = layer(x, key=next(keys))
        assert y.shape == (128, y.irreps.dim)

    def test_stochasticity(self, keys, irreps_in, irreps_out):
        """Different forward keys produce different outputs."""
        layer = e3nn.equinox.BayesianLinear(
            irreps_in=irreps_in, irreps_out=irreps_out, key=next(keys)
        )
        x = e3nn.normal(irreps_in, next(keys))
        y1 = layer(x, key=jax.random.PRNGKey(0))
        y2 = layer(x, key=jax.random.PRNGKey(1))

        if y1.irreps.dim > 0:
            assert not jnp.allclose(y1.array, y2.array)

    def test_equivariance(self, keys, irreps_in, irreps_out):
        """Rotating input then forward == forward then rotating output."""
        layer = e3nn.equinox.BayesianLinear(
            irreps_in=irreps_in, irreps_out=irreps_out, key=next(keys)
        )
        x = e3nn.normal(irreps_in, next(keys))

        if x.irreps.dim == 0 or layer.irreps_out.dim == 0:
            pytest.skip("Zero-dim irreps, nothing to test.")

        # Random rotation
        angles = e3nn.matrix_to_angles(e3nn.rand_matrix(next(keys)))
        sample_key = jax.random.PRNGKey(42)

        # Path A: rotate -> forward
        y1 = layer(x.transform_by_angles(*angles), key=sample_key)

        # Path B: forward -> rotate
        y2 = layer(x, key=sample_key).transform_by_angles(*angles)

        assert jnp.allclose(y1.array, y2.array, atol=1e-5), (
            f"Equivariance broken: max diff = {jnp.max(jnp.abs(y1.array - y2.array))}"
        )

    def test_kl_positive(self, keys, irreps_in, irreps_out):
        """KL divergence collected from the layer is non-negative."""
        layer = e3nn.equinox.BayesianLinear(
            irreps_in=irreps_in, irreps_out=irreps_out, key=next(keys)
        )
        kl = collect_kl(layer)
        assert float(kl) >= 0.0

    def test_posteriors_accessible(self, keys, irreps_in, irreps_out):
        """All instructions have a corresponding posterior."""
        layer = e3nn.equinox.BayesianLinear(
            irreps_in=irreps_in, irreps_out=irreps_out, key=next(keys)
        )
        assert len(layer._posteriors) == len(layer._linear.instructions)
        for name, p in layer._posteriors.items():
            assert isinstance(p, MeanFieldPosterior)


# ---------------------------------------------------------------------------
# BayesianLinear with biases
# ---------------------------------------------------------------------------


def test_bayesian_linear_with_bias(keys):
    """BayesianLinear supports biases on scalar outputs."""
    layer = e3nn.equinox.BayesianLinear(
        irreps_in="0e + 1o",
        irreps_out="2x0e + 1o",
        biases=True,
        key=next(keys),
    )
    x = e3nn.normal("0e + 1o", next(keys))
    y = layer(x, key=next(keys))
    assert y.irreps == e3nn.Irreps("2x0e + 1o")

    # Should have bias posteriors (i_in == -1)
    bias_names = [n for n in layer._posteriors if n.startswith("b[")]
    assert len(bias_names) > 0


# ---------------------------------------------------------------------------
# BayesianLinear with force_irreps_out
# ---------------------------------------------------------------------------


def test_bayesian_linear_force_irreps_out(keys):
    """Force irreps_out preserves unreachable irreps as zeros."""
    layer = e3nn.equinox.BayesianLinear(
        irreps_in="0e + 1o",
        irreps_out="0e + 1o + 2e",
        force_irreps_out=True,
        key=next(keys),
    )
    x = e3nn.normal("0e + 1o", next(keys))
    y = layer(x, key=next(keys))
    assert y.irreps == e3nn.Irreps("0e + 1o + 2e")


# ---------------------------------------------------------------------------
# Variance correction test
# ---------------------------------------------------------------------------


def test_output_variance_reasonable(keys):
    """Output variance stays in a reasonable range with variance correction."""
    layer = e3nn.equinox.BayesianLinear(
        irreps_in="4x0e + 4x1o",
        irreps_out="4x0e + 4x1o",
        key=next(keys),
    )

    # Many samples to estimate output variance
    x = e3nn.normal(layer.irreps_in, next(keys))
    outputs = []
    for i in range(200):
        y = layer(x, key=jax.random.PRNGKey(i))
        outputs.append(y.array)

    outputs = jnp.stack(outputs)
    mean_var = jnp.mean(jnp.var(outputs, axis=0))

    # With variance correction, mean output variance should be order 1,
    # not exploding. We use a loose bound since this is a statistical test.
    assert mean_var < 10.0, f"Output variance too high: {mean_var}"


# ---------------------------------------------------------------------------
# collect_kl tests
# ---------------------------------------------------------------------------


def test_collect_kl_deterministic_model(keys):
    """collect_kl returns 0.0 for a purely deterministic model."""
    linear = e3nn.equinox.Linear(
        irreps_in="0e + 1o", irreps_out="2x0e", key=next(keys)
    )
    kl = collect_kl(linear)
    assert float(kl) == 0.0


def test_collect_kl_nested_model(keys):
    """collect_kl sums KL from multiple BayesianLinear layers in a nested model."""

    class TwoLayerModel(e3nn_jax.equinox.Module if False else __import__("equinox").Module):
        layer1: e3nn.equinox.BayesianLinear
        layer2: e3nn.equinox.BayesianLinear

        def __init__(self, key):
            k1, k2 = jax.random.split(key)
            self.layer1 = e3nn.equinox.BayesianLinear(
                irreps_in="0e + 1o", irreps_out="2x0e + 1o", key=k1
            )
            self.layer2 = e3nn.equinox.BayesianLinear(
                irreps_in="2x0e + 1o", irreps_out="0e + 1o", key=k2
            )

    model = TwoLayerModel(next(keys))
    kl_total = collect_kl(model)
    kl_1 = collect_kl(model.layer1)
    kl_2 = collect_kl(model.layer2)

    assert float(kl_total) > 0.0
    assert jnp.allclose(kl_total, kl_1 + kl_2, atol=1e-5)


# ---------------------------------------------------------------------------
# JIT compatibility
# ---------------------------------------------------------------------------


def test_bayesian_linear_jit(keys):
    """BayesianLinear works under jax.jit."""
    layer = e3nn.equinox.BayesianLinear(
        irreps_in="0e + 1o", irreps_out="2x0e + 1o", key=next(keys)
    )
    x = e3nn.normal("0e + 1o", next(keys))

    @jax.jit
    def forward(x, key):
        return layer(x, key=key)

    y = forward(x, jax.random.PRNGKey(0))
    assert y.shape == (y.irreps.dim,)


def test_bayesian_linear_grad(keys):
    """Gradients flow through BayesianLinear (needed for BBB training)."""
    layer = e3nn.equinox.BayesianLinear(
        irreps_in="0e + 1o", irreps_out="2x0e + 1o", key=next(keys)
    )
    x = e3nn.normal("0e + 1o", next(keys))

    @jax.jit
    @jax.grad
    def loss_fn(layer):
        y = layer(x, key=jax.random.PRNGKey(0))
        kl = collect_kl(layer)
        return jnp.sum(y.array ** 2) + 0.001 * kl

    grads = loss_fn(layer)

    # Check that at least some posterior parameters have non-zero gradients
    has_grad = False
    for p in grads._posteriors.values():
        if jnp.any(p.mu != 0.0) or jnp.any(p.log_sigma != 0.0):
            has_grad = True
    assert has_grad, "No gradients flowed to posterior parameters"
