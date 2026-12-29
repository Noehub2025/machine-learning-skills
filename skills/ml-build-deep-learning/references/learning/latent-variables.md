# Latent-variable generation and inference

## Starting point

For latent-variable generation, define the prior, inference network, decoder and divergence term together. Specify which information is available to the encoder during training and how a new sample will be produced at inference.

## 4.1 Latent-variable generation and inference

Consider a variational autoencoder (VAE) when latent variables should organize variation in the data and the task calls for both inference from observations and generation from those variables.

In training, an inference network maps an observation to a latent distribution. A generative network maps a latent sample to a distribution over the data. The evidence lower bound (ELBO) combines two requirements:

- A reconstruction term rewards latent information that explains the observation.
- A Kullback–Leibler (KL) divergence term relates the inferred latent distribution to the prior used for generation.

For continuous latent variables, reparameterization can incorporate sampling into gradient-based training. Other latent variables require suitable differentiation methods. [Kingma and Welling, 2014][kingma-and-welling-2014]

Choose the latent variables, observation distribution, inference procedure, and objective weights together. Changing the relative influence of the observation term and the distribution constraint changes information transfer and generation, as when a β-VAE increases the weight on the KL term.

**Final use.** Draw latent variables from the specified distribution and generate with the generative network. Retain the inference path if use includes inference or reconstruction from observations.

[kingma-and-welling-2014]: https://arxiv.org/abs/1312.6114
