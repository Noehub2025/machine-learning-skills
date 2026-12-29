# Adversarial learning with a learned discriminator

## Starting point

Use a learned discriminator when its comparison supplies a training signal for the generator. Specify both update objectives, which parameters each step can change, and which network remains at prediction.

## 4.3 Adversarial learning with a learned discriminator

Where real samples are available but individual generated samples lack a unique paired target, consider learning the distribution. Adversarial learning trains a criterion that changes as the generator changes and uses its feedback to improve generation.

The generator produces samples. The discriminator learns to distinguish generated samples from real ones. Discriminator feedback trains the generator. The two networks have distinct objectives and update steps. [Goodfellow et al., 2014][goodfellow-et-al-2014]

Specify what differences the discriminator should detect, what signal the generator receives, which parameters each step updates and in what order, and whether the task also needs direct supervision or a fixed feature constraint. A fixed feature loss and adversarial feedback can coexist. The former uses a predetermined feature computation. The latter learns the criterion itself.

**Final use.** Usually retain the generator and its required conditions. The discriminator primarily serves training. Preserve the separate objectives and update directions.

[goodfellow-et-al-2014]: https://arxiv.org/abs/1406.2661
