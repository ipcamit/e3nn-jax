try:
    import equinox

    del equinox
except ImportError:
    pass
else:
    from e3nn_jax._src.linear_equinox import Linear
    from e3nn_jax._src.linear_bayesian_equinox import BayesianLinear
    from e3nn_jax._src.posteriors import MeanFieldPosterior, WeightPosterior, PointEstimatePosterior, LowRankMultivariatePosterior
    from e3nn_jax._src.bayesian_utils import collect_kl

    __all__ = [
        "Linear",
        "BayesianLinear",
        "LowRankMultivariatePosterior",
        "PointEstimatePosterior",
        "MeanFieldPosterior",
        "WeightPosterior",
        "collect_kl",
    ]
