"""Core Restricted Boltzmann Machine — CD-k training, Gibbs sampling, free energy."""

from __future__ import annotations
import numpy as np
from typing import List, Tuple, Optional


class RestrictedBoltzmannMachine:
    """Restricted Boltzmann Machine with binary visible and hidden units.

    Parameters
    ----------
    n_visible : int
        Number of visible units.
    n_hidden : int
        Number of hidden units.
    """

    def __init__(self, n_visible: int, n_hidden: int) -> None:
        if n_visible < 1 or n_hidden < 1:
            raise ValueError("n_visible and n_hidden must be positive.")
        self.n_visible = n_visible
        self.n_hidden = n_hidden

        # Xavier initialisation scaled for binary units
        self.weights = np.random.randn(n_visible, n_hidden) * 0.01
        self.visible_bias = np.zeros(n_visible)
        self.hidden_bias = np.zeros(n_hidden)

        # Training history
        self.train_history: dict = {
            "reconstruction_error": [],
            "free_energy": [],
            "weight_norm": [],
            "pseudo_likelihood": [],
        }

    def _sigmoid(self, x: np.ndarray) -> np.ndarray:
        """Numerically stable sigmoid."""
        return np.where(
            x >= 0,
            1.0 / (1.0 + np.exp(-x)),
            np.exp(x) / (1.0 + np.exp(x)),
        )

    def hidden_probabilities(self, v: np.ndarray) -> np.ndarray:
        """P(h_j = 1 | v) = sigma(c_j + sum_i w_ij v_i)."""
        return self._sigmoid(v @ self.weights + self.hidden_bias)

    def sample_hidden(self, v: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Sample hidden units given visible. Returns (probabilities, samples)."""
        p_h = self.hidden_probabilities(v)
        h = (np.random.random(p_h.shape) < p_h).astype(np.float64)
        return p_h, h

    def visible_probabilities(self, h: np.ndarray) -> np.ndarray:
        """P(v_i = 1 | h) = sigma(b_i + sum_j w_ij h_j)."""
        return self._sigmoid(h @ self.weights.T + self.visible_bias)

    def sample_visible(self, h: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Sample visible units given hidden. Returns (probabilities, samples)."""
        p_v = self.visible_probabilities(h)
        v = (np.random.random(p_v.shape) < p_v).astype(np.float64)
        return p_v, v

    def contrastive_divergence(self, v0: np.ndarray, k: int = 1) -> Tuple[np.ndarray, np.ndarray]:
        """Run k steps of Gibbs sampling starting from v0.

        Returns (v_k, h_k_prob) — the visible sample after k steps
        and the hidden probabilities at step k.
        """
        v = v0.copy()
        for _ in range(k):
            p_h, h = self.sample_hidden(v)
            p_v, v = self.sample_visible(h)
        p_h_k = self.hidden_probabilities(v)
        return v, p_h_k

    def train(
        self,
        data: np.ndarray,
        n_epochs: int = 50,
        learning_rate: float = 0.01,
        k: int = 1,
        batch_size: int = 32,
        momentum: float = 0.5,
        weight_decay: float = 1e-4,
        verbose: bool = True,
    ) -> dict:
        """Train using CD-k with mini-batches, momentum, and weight decay.

        Parameters
        ----------
        data : (N, n_visible) array
            Training data with binary entries in {0, 1}.
        n_epochs : int
            Number of training epochs.
        learning_rate : float
            Learning rate η.
        k : int
            Number of Gibbs sampling steps in CD-k.
        batch_size : int
            Mini-batch size.
        momentum : float
            Momentum coefficient (0–1).
        weight_decay : float
            L2 regularisation strength.
        verbose : bool
            Print progress every 10 epochs.

        Returns
        -------
        dict : Training history.
        """
        data = np.atleast_2d(data).astype(np.float64)
        n_samples = data.shape[0]

        # Velocity terms for momentum
        dw = np.zeros_like(self.weights)
        dvb = np.zeros_like(self.visible_bias)
        dhb = np.zeros_like(self.hidden_bias)

        for epoch in range(1, n_epochs + 1):
            # Shuffle data
            perm = np.random.permutation(n_samples)
            epoch_error = 0.0

            for start in range(0, n_samples, batch_size):
                batch = data[perm[start : start + batch_size]]
                m = batch.shape[0]

                # Positive phase
                p_h0 = self.hidden_probabilities(batch)

                # Negative phase (CD-k)
                v_k, p_hk = self.contrastive_divergence(batch, k=k)

                # Gradients
                grad_w = (batch.T @ p_h0 - v_k.T @ p_hk) / m
                grad_vb = np.mean(batch - v_k, axis=0)
                grad_hb = np.mean(p_h0 - p_hk, axis=0)

                # Update with momentum and weight decay
                dw = momentum * dw + learning_rate * (grad_w - weight_decay * self.weights)
                dvb = momentum * dvb + learning_rate * grad_vb
                dhb = momentum * dhb + learning_rate * grad_hb

                self.weights += dw
                self.visible_bias += dvb
                self.hidden_bias += dhb

                epoch_error += np.sum((batch - v_k) ** 2) / m

            n_batches = int(np.ceil(n_samples / batch_size))
            mse = epoch_error / n_batches

            # Compute diagnostics
            fe = np.mean(self.free_energy(data))
            wn = np.linalg.norm(self.weights)
            pll = self.pseudo_log_likelihood(data)

            self.train_history["reconstruction_error"].append(mse)
            self.train_history["free_energy"].append(fe)
            self.train_history["weight_norm"].append(wn)
            self.train_history["pseudo_likelihood"].append(pll)

            if verbose and (epoch % 10 == 0 or epoch == 1):
                print(f"  Epoch {epoch:4d}/{n_epochs}  |  MSE = {mse:.4f}  |  "
                      f"F = {fe:.2f}  |  PLL = {pll:.2f}")

        return self.train_history

    def energy(self, v: np.ndarray, h: np.ndarray) -> np.ndarray:
        """Joint energy E(v, h) = -b^T v - c^T h - v^T W h.

        Supports batched inputs: v (m, n_v), h (m, n_h) → (m,).
        """
        v = np.atleast_2d(v)
        h = np.atleast_2d(h)
        return -(v @ self.visible_bias + h @ self.hidden_bias +
                 np.sum((v @ self.weights) * h, axis=1))

    def free_energy(self, v: np.ndarray) -> np.ndarray:
        """Free energy F(v) = -b^T v - sum_j log(1 + exp(c_j + W_j^T v)).

        Marginalises over hidden units analytically.
        """
        v = np.atleast_2d(v)
        wx_b = v @ self.weights + self.hidden_bias
        return -(v @ self.visible_bias + np.sum(np.logaddexp(0, wx_b), axis=1))

    def pseudo_log_likelihood(self, v: np.ndarray, n_flip: int = 10) -> float:
        """Estimate pseudo-log-likelihood by random bit flipping.

        For each sample, flip n_flip random visible units and compute
        the mean log-sigmoid of the free energy difference.
        """
        v = np.atleast_2d(v)
        fe_v = self.free_energy(v)
        pll = 0.0
        for _ in range(n_flip):
            idx = np.random.randint(0, self.n_visible)
            v_flip = v.copy()
            v_flip[:, idx] = 1.0 - v_flip[:, idx]
            fe_flip = self.free_energy(v_flip)
            pll += np.mean(np.logaddexp(0, -(fe_flip - fe_v)))
        return float(self.n_visible * pll / n_flip)

    def reconstruct(self, v: np.ndarray) -> np.ndarray:
        """One-step reconstruction: v → h → v'."""
        p_h = self.hidden_probabilities(v)
        p_v = self.visible_probabilities(p_h)
        return p_v

    def generate(self, n_samples: int = 1, n_gibbs: int = 1000,
                 init: Optional[np.ndarray] = None) -> np.ndarray:
        """Generate samples via Gibbs sampling (persistent chain).

        Parameters
        ----------
        n_samples : int
            Number of independent samples to generate.
        n_gibbs : int
            Number of Gibbs steps per sample (burn-in).
        init : optional array
            Initial visible state. If None, sample uniformly.

        Returns
        -------
        (n_samples, n_visible) array of binary samples.
        """
        samples = []
        for _ in range(n_samples):
            if init is not None:
                v = init.copy().astype(np.float64)
                if v.ndim == 1:
                    v = v.reshape(1, -1)
            else:
                v = (np.random.random((1, self.n_visible)) > 0.5).astype(np.float64)

            for _ in range(n_gibbs):
                _, h = self.sample_hidden(v)
                _, v = self.sample_visible(h)
            samples.append(v.flatten())

        return np.array(samples)

    def daydream(self, v0: np.ndarray, n_steps: int = 50) -> List[np.ndarray]:
        """Run a Gibbs chain and record every visible state (for filmstrip)."""
        v = np.atleast_2d(v0.copy()).astype(np.float64)
        history = [v.flatten().copy()]
        for _ in range(n_steps):
            _, h = self.sample_hidden(v)
            _, v = self.sample_visible(h)
            history.append(v.flatten().copy())
        return history

    @property
    def n_parameters(self) -> int:
        return self.n_visible * self.n_hidden + self.n_visible + self.n_hidden

    def __repr__(self) -> str:
        return (f"RestrictedBoltzmannMachine(n_visible={self.n_visible}, "
                f"n_hidden={self.n_hidden}, params={self.n_parameters})")
