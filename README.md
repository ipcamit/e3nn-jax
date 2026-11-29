# E3NN-B3: Equivariant Neural Networks with Uncertainty Quantification Using Bayes-By-Backpropogation

This is a fork of e3nn-jax that implements necessary changes to support Bayes-By-Backpropogation (BBB) for uncertainty quantification in equivariant neural networks.
Please see the AI generated preview paper for more details (./E3NN-B3.pdf). A more detailed proper paper will be released soon.
Right now out of the box, only the equinox layers are supported, and support for other libraries will be added in the future if needed.

# Usage
```python
import jax
import e3nn_jax as e3nn
from e3nn_jax.equinox import BayesianLinear, collect_kl

data_key, init_key, draw_key = jax.random.split(jax.random.PRNGKey(0), 3)
x = e3nn.normal("4x0e + 2x1o", data_key)
layer = BayesianLinear(
    irreps_in=x.irreps, irreps_out="8x0e + 4x1o",
    posterior_type="low_rank_multivariate", key=init_key,
)
y = layer(x, key=draw_key)
kl = collect_kl(layer)
```

Here `posterior_type` can be one of `point_estimate`, `mean_field`, `low_rank_multivariate`, or `lorentzian_mean_field`. The default is `mean_field`,
`kl` is the KL divergence of the layer's posterior with respect to its prior, which can be used in the loss function for training.

# AI Declaration
This idea was conceptualized and implemented by the author. AI was used to help scale and transform the codebase for parallel 
TPU usage, and job management on Google Cloud Platform. The AI was also used to help with code refactoring, documenting and cleanup 
for this repo. AI was also used to generate smoke tests for sanity check.

# Funding
This work was funded majorly by the Google TPU Research Cloud (TRC) program.
