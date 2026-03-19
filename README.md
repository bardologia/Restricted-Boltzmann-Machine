# Restricted Boltzmann Machine

## Table of Contents

1. [Abstract](#abstract)
2. [Model Definition & Energy Function](#1-model-definition--energy-function)
3. [Training: Contrastive Divergence](#2-training-contrastive-divergence)
4. [Dataset: UCI Handwritten Digits](#3-dataset-uci-handwritten-digits)
5. [Weight Matrix & Receptive Fields](#4-weight-matrix--receptive-fields)
6. [Reconstruction Quality](#5-reconstruction-quality)
7. [Generative Sampling](#6-generative-sampling)
8. [Gibbs Chain Dynamics](#7-gibbs-chain-dynamics)
9. [Free Energy Landscape](#8-free-energy-landscape)
10. [Hidden Unit Activation Analysis](#9-hidden-unit-activation-analysis)
11. [CD-k Comparison](#10-cd-k-comparison)
12. [Per-Class Free Energy Analysis](#11-per-class-free-energy-analysis)
13. [Reconstruction from Noisy Input](#12-reconstruction-from-noisy-input)
14. [Hidden Unit Scaling](#13-hidden-unit-scaling)
15. [Learning Rate Sensitivity](#14-learning-rate-sensitivity)
16. [Class-Conditional Generation](#15-class-conditional-generation)
17. [Hidden Representation Geometry](#16-hidden-representation-geometry)
18. [Mixing Diagnostics](#17-mixing-diagnostics)
19. [Fantasy Particles](#18-fantasy-particles)
20. [Temperature-Scaled Sampling](#19-temperature-scaled-sampling)
21. [Project Structure & Usage](#project-structure--usage)
22. [References](#references)

---

## Abstract

This repository provides a self-contained implementation of the **Restricted Boltzmann Machine** (RBM), one of the foundational energy-based generative models (Smolensky, 1986; Hinton, 2002). The codebase implements Contrastive Divergence (CD-$k$) training with mini-batches, momentum, and weight decay, along with comprehensive analysis tools for free energy landscapes, receptive field visualisation, class-conditional analysis, and mixing diagnostics.

All figures below were generated from the interactive notebook using **UCI Handwritten Digits** — 1,797 binarised $8 \times 8$ images ($n_v = 64$) across 10 digit classes, with $n_h = 100$ hidden units, trained for 100 epochs with CD-1, $\eta = 0.01$, and seed $= 42$.

---

## 1. Model Definition & Energy Function

A Restricted Boltzmann Machine consists of $n_v$ **visible** units $\mathbf{v} \in \{0,1\}^{n_v}$ and $n_h$ **hidden** units $\mathbf{h} \in \{0,1\}^{n_h}$, connected by a weight matrix $W \in \mathbb{R}^{n_v \times n_h}$ with no intra-layer connections (bipartite graph).

### Joint Energy

$$
E(\mathbf{v}, \mathbf{h}) = -\mathbf{b}^\top \mathbf{v} - \mathbf{c}^\top \mathbf{h} - \mathbf{v}^\top W \mathbf{h}
$$

where $\mathbf{b} \in \mathbb{R}^{n_v}$ and $\mathbf{c} \in \mathbb{R}^{n_h}$ are bias vectors.

### Joint and Marginal Distributions

$$
p(\mathbf{v}, \mathbf{h}) = \frac{1}{Z} \exp\!\big(-E(\mathbf{v}, \mathbf{h})\big), \qquad Z = \sum_{\mathbf{v}, \mathbf{h}} \exp\!\big(-E(\mathbf{v}, \mathbf{h})\big)
$$

### Free Energy

Marginalising over hidden units analytically:

$$
F(\mathbf{v}) = -\log \sum_{\mathbf{h}} \exp\!\big(-E(\mathbf{v}, \mathbf{h})\big) = -\mathbf{b}^\top \mathbf{v} - \sum_{j=1}^{n_h} \log\!\left(1 + \exp\!\left(c_j + \sum_i w_{ij}\, v_i\right)\right)
$$

so that $p(\mathbf{v}) = \exp(-F(\mathbf{v})) / Z$.

### Conditional Independence

The bipartite structure yields factorial conditionals:

$$
p(h_j = 1 \mid \mathbf{v}) = \sigma\!\left(c_j + \sum_i w_{ij}\, v_i\right), \qquad
p(v_i = 1 \mid \mathbf{h}) = \sigma\!\left(b_i + \sum_j w_{ij}\, h_j\right)
$$

where $\sigma(x) = 1/(1 + e^{-x})$ is the logistic sigmoid. This enables efficient **block Gibbs sampling**: all hidden units are sampled in parallel given the visible layer, and vice versa.

<p align="center">
  <img src="figures/01_digit_data.png" width="80%" />
</p>

---

## 2. Training: Contrastive Divergence

Maximum likelihood learning requires the gradient:

$$
\frac{\partial \log p(\mathbf{v})}{\partial w_{ij}} = \langle v_i h_j \rangle_{\text{data}} - \langle v_i h_j \rangle_{\text{model}}
$$

The model expectation $\langle \cdot \rangle_{\text{model}}$ sums over all $2^{n_v + n_h}$ configurations — intractable. **Contrastive Divergence** (Hinton, 2002) approximates it by running $k$ steps of block Gibbs sampling starting from the data:

$$
\mathbf{v}^{(0)} \to \mathbf{h}^{(0)} \to \mathbf{v}^{(1)} \to \cdots \to \mathbf{v}^{(k)}
$$

The CD-$k$ update rule is:

$$
\Delta w_{ij} = \eta \left( \langle v_i h_j \rangle_{\text{data}} - \langle v_i h_j \rangle_{\text{CD-}k} \right)
$$

Training includes:
- **Momentum** ($\gamma = 0.5$): exponential moving average of gradients
- **Weight decay** ($\lambda = 10^{-4}$): L2 regularisation to prevent weight divergence
- **Mini-batches** ($m = 32$): variance reduction and computational efficiency

<p align="center">
  <img src="figures/02_training_curves.png" width="85%" />
</p>

---

## 3. Dataset: UCI Handwritten Digits

The **UCI Optical Recognition of Handwritten Digits** dataset (Alpaydin & Kaynak, 1998) contains 1,797 images of handwritten digits 0–9, each an $8 \times 8$ greyscale image with pixel intensities in $[0, 16]$.

For the binary RBM we **binarise** each pixel at threshold $\tau = 8$:

$$
v_i = \begin{cases} 1 & \text{if pixel}_i \ge \tau \\ 0 & \text{otherwise} \end{cases}
$$

This yields $n_v = 64$ binary visible units per image, with an 80/20 train/test split.

---

## 4. Weight Matrix & Receptive Fields

Column $j$ of the weight matrix $W$ — the **receptive field** of hidden unit $j$ — reveals the visual feature that unit has learned to detect. In a well-trained RBM on digit data, receptive fields should correspond to strokes, curves, and other digit sub-components.

<p align="center">
  <img src="figures/03_weight_matrix.png" width="55%" />
</p>

<p align="center">
  <img src="figures/04_receptive_fields.png" width="60%" />
</p>

---

## 5. Reconstruction Quality

The one-step reconstruction $\mathbf{v} \to \hat{\mathbf{h}} \to \hat{\mathbf{v}}$ tests whether the model preserves input information through the hidden layer bottleneck:

$$
\hat{h}_j = \sigma\left(c_j + \sum_i w_{ij} v_i\right), \qquad \hat{v}_i = \sigma\left(b_i + \sum_j w_{ij} \hat{h}_j\right)
$$

We evaluate reconstruction on one example from each digit class (test set).

<p align="center">
  <img src="figures/05_reconstruction.png" width="85%" />
</p>

---

## 6. Generative Sampling

New samples are drawn from $p(\mathbf{v})$ by running a Gibbs chain for $T = 2000$ steps starting from random initialisations. If the model has learned the digit distribution, generated samples should resemble recognisable digits.

<p align="center">
  <img src="figures/06_generated_samples.png" width="85%" />
</p>

---

## 7. Gibbs Chain Dynamics

The filmstrip below shows the visible state $\mathbf{v}^{(t)}$ at selected time steps along a single Gibbs chain, starting from a random initialisation. The chain settles into the learned distribution as noise sharpens into digit-like patterns.

<p align="center">
  <img src="figures/07_gibbs_chain.png" width="85%" />
</p>

---

## 8. Free Energy Landscape

The free energy $F(\mathbf{v})$ serves as a scoring function: configurations consistent with the training data should have **lower** free energy than random configurations.

$$
p(\mathbf{v}) = \frac{\exp(-F(\mathbf{v}))}{Z}
$$

A well-trained model produces a clear separation in the free energy histogram between real digits and random noise.

<p align="center">
  <img src="figures/08_free_energy_histogram.png" width="60%" />
</p>

---

## 9. Hidden Unit Activation Analysis

Each hidden unit $j$ responds to data with activation probability $P(h_j = 1 \mid \mathbf{v})$. The activation profile characterises learned features:

- **Selective** units (mean $\approx 0$ or $\approx 1$): respond to specific digit features
- **Non-selective** units (mean $\approx 0.5$): respond to many patterns equally
- **Dead** units (mean $\approx 0$): never activate; wasted capacity

We also examine class-conditional hidden activation profiles to identify which units are most discriminative across digit classes.

<p align="center">
  <img src="figures/09_hidden_activations.png" width="60%" />
</p>

---

## 10. CD-$k$ Comparison

| CD-$k$ | Gradient quality | Computational cost | Practical use |
|---|---|---|---|
| CD-1 | Biased but low-variance | Cheapest | Default for most tasks |
| CD-3 | Less biased | 3× cost | Moderate improvement |
| CD-5 | Less biased | 5× cost | Moderate improvement |
| CD-10 | Near-unbiased | 10× cost | Diminishing returns |

<p align="center">
  <img src="figures/10_cd_k_comparison.png" width="60%" />
</p>

---

## 11. Per-Class Free Energy Analysis

Since $n_v = 64$, exact computation of the partition function ($2^{64}$ states) is infeasible. Instead, we analyse the **free energy distribution per digit class**. Digits that the model has learned well should exhibit lower (more negative) free energy on average.

$$
\langle F(\mathbf{v}) \rangle_{\text{class } d} = \frac{1}{|C_d|} \sum_{\mathbf{v} \in C_d} F(\mathbf{v})
$$

<p align="center">
  <img src="figures/11_per_class_free_energy.png" width="75%" />
</p>

---

## 12. Reconstruction from Noisy Input

A key capability of RBMs is **denoising**: given a corrupted input $\tilde{\mathbf{v}}$, the model can recover the clean pattern through its learned energy landscape. Corruption is applied by randomly flipping a fraction of bits.

We evaluate reconstruction quality at noise levels $p \in \{10\%, 20\%, 30\%, 40\%\}$ across all ten digit classes.

<p align="center">
  <img src="figures/12_noisy_reconstruction.png" width="80%" />
</p>

---

## 13. Hidden Unit Scaling

The number of hidden units $n_h$ controls the model's capacity. With too few hidden units, the model cannot represent the full digit distribution; with too many, it may overfit or waste capacity on redundant features. For $8 \times 8$ digits with 10 classes, $n_h \approx 64$–128 provides a good balance.

<p align="center">
  <img src="figures/13_hidden_unit_scaling.png" width="80%" />
</p>

---

## 14. Learning Rate Sensitivity

The learning rate $\eta$ balances convergence speed against stability:
- $\eta < 0.005$: slow convergence
- $\eta \approx 0.005$–$0.01$: optimal range
- $\eta > 0.05$: potential oscillations or divergence

<p align="center">
  <img src="figures/14_learning_rate_comparison.png" width="60%" />
</p>

---

## 15. Class-Conditional Generation

Although an RBM is an unsupervised model, we can examine class-conditional behaviour by **seeding** the Gibbs chain with an example from a particular digit class and observing how the chain evolves. This reveals the model's attractor basins — which configurations are stable under the learned energy landscape.

<p align="center">
  <img src="figures/15_class_conditional_chains.png" width="70%" />
</p>

<p align="center">
  <img src="figures/16_class_seeded_generation.png" width="70%" />
</p>

---

## 16. Hidden Representation Geometry

The hidden layer $\mathbf{h} = P(\mathbf{h}|\mathbf{v})$ maps each $n_v$-dimensional input to an $n_h$-dimensional distributed representation. We use **PCA** and **t-SNE** to project these representations to 2-D and examine whether the RBM has learned a meaningful manifold structure that separates digit classes — even though training was entirely unsupervised.

<p align="center">
  <img src="figures/17_hidden_representation_geometry.png" width="85%" />
</p>

---

## 17. Mixing Diagnostics

The autocorrelation function (ACF) of a Gibbs chain scalar summary quantifies mixing speed:

$$
\rho(\tau) = \frac{\text{Cov}(x_t, x_{t+\tau})}{\text{Var}(x_t)}
$$

Fast ACF decay → good mixing → independent samples in fewer Gibbs steps.

<p align="center">
  <img src="figures/18_autocorrelation.png" width="60%" />
</p>

---

## 18. Fantasy Particles

Persistent Gibbs chains reveal what the model "dreams" — the digit configurations it assigns high probability to.

<p align="center">
  <img src="figures/19_fantasy_particles.png" width="80%" />
</p>

---

## 19. Temperature-Scaled Sampling

A temperature parameter $T$ scales the energy:

$$
p_T(\mathbf{v}, \mathbf{h}) \propto \exp\!\left(-\frac{E(\mathbf{v}, \mathbf{h})}{T}\right)
$$

| Temperature | Effect |
|---|---|
| $T \to 0$ | Collapses to modes (sharpest digits) |
| $T = 1$ | Learned distribution |
| $T \to \infty$ | Uniform noise |

<p align="center">
  <img src="figures/20_temperature_sampling.png" width="75%" />
</p>

---

## Project Structure & Usage

```
Boltzmann-Machine/
├── boltzmann/                     # Python package
│   ├── __init__.py                # Public API exports
│   ├── network.py                 # RestrictedBoltzmannMachine (CD-k training, sampling)
│   ├── energy.py                  # EnergyAnalyzer — free energy, KL, exact distribution
│   ├── visualization.py           # BoltzmannVisualizer — publication-quality plots
│   └── utils.py                   # Data generators, noise, metrics
├── notebooks/
│   └── boltzmann_demo.ipynb       # Interactive experiments & figures
├── figures/                       # Pre-rendered experiment figures
├── scripts/
│   └── export_figures.py          # Extract PNGs from executed notebook
├── requirements.txt               # Pinned Python dependencies
└── README.md                      # This document
```

### Implementation Summary

| Class / Module | Key Methods |
|---|---|
| `RestrictedBoltzmannMachine` | `train()`, `reconstruct()`, `generate()`, `daydream()`, `energy()`, `free_energy()`, `hidden_probabilities()` |
| `EnergyAnalyzer` | `hidden_activation_stats()`, `autocorrelation_chain()` |
| `BoltzmannVisualizer` | Training curves, weight heatmaps, receptive fields, reconstruction grids, Gibbs filmstrips, CD-$k$ comparison |
| `utils` | `load_digits_binary`, `add_noise`, `overlap` |

### Quick Start

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch the notebook
jupyter notebook notebooks/boltzmann_demo.ipynb
```

### Programmatic Usage

```python
import numpy as np
from boltzmann import RestrictedBoltzmannMachine, EnergyAnalyzer, BoltzmannVisualizer
from boltzmann import load_digits_binary

# Load and binarise UCI digits
data, labels = load_digits_binary(threshold=8.0, seed=42)

# Train RBM
rbm = RestrictedBoltzmannMachine(n_visible=64, n_hidden=100)
rbm.train(data, n_epochs=100, learning_rate=0.01, k=1)

# Reconstruct
reconstructed = rbm.reconstruct(data[:5])

# Generate new samples
samples = rbm.generate(n_samples=10, n_gibbs=2000)

# Free energy analysis
analyzer = EnergyAnalyzer(rbm)
fe = rbm.free_energy(data)
```

---

## References

1. Ackley, D. H., Hinton, G. E., & Sejnowski, T. J. (1985). A learning algorithm for Boltzmann machines. *Cognitive Science*, 9(1), 147–169.
2. Hinton, G. E. (2002). Training products of experts by minimizing contrastive divergence. *Neural Computation*, 14(8), 1771–1800.
3. Hinton, G. E. (2010). A practical guide to training restricted Boltzmann machines. In *Neural Networks: Tricks of the Trade* (pp. 599–619). Springer.
4. Smolensky, P. (1986). Information processing in dynamical systems: Foundations of harmony theory. In *Parallel Distributed Processing* (Vol. 1, pp. 194–281). MIT Press.
5. Alpaydin, E., & Kaynak, C. (1998). Optical Recognition of Handwritten Digits. *UCI Machine Learning Repository*.
6. Carreira-Perpiñán, M. A., & Hinton, G. E. (2005). On contrastive divergence learning. *Proceedings of AISTATS*.
7. Salakhutdinov, R., & Hinton, G. E. (2009). Deep Boltzmann machines. *Proceedings of AISTATS*.
8. Fischer, A., & Igel, C. (2014). Training restricted Boltzmann machines: An introduction. *Pattern Recognition*, 47(1), 25–39.
