"""Energy landscape and statistical analysis for Restricted Boltzmann Machines."""

from __future__ import annotations
import numpy as np
from itertools import product as iter_product
from typing import List, Tuple, TYPE_CHECKING

if TYPE_CHECKING:
    from boltzmann.network import RestrictedBoltzmannMachine


class EnergyAnalyzer:
    """Analyse free energy landscape, receptive fields, and learned features of an RBM."""

    def __init__(self, rbm: "RestrictedBoltzmannMachine") -> None:
        self.rbm = rbm

    # ── Energy computations ──────────────────────────────────────────

    def free_energy(self, v: np.ndarray) -> np.ndarray:
        """Free energy F(v) for one or more visible configurations."""
        return self.rbm.free_energy(v)

    def free_energy_gap(self, data: np.ndarray, n_random: int = 500) -> Tuple[float, float]:
        """Mean free energy of data vs. random configurations.

        A well-trained RBM assigns lower free energy to data.
        Returns (mean_F_data, mean_F_random).
        """
        fe_data = float(np.mean(self.rbm.free_energy(data)))
        rand = (np.random.random((n_random, self.rbm.n_visible)) > 0.5).astype(float)
        fe_rand = float(np.mean(self.rbm.free_energy(rand)))
        return fe_data, fe_rand

    def reconstruction_error(self, data: np.ndarray) -> float:
        """Mean squared reconstruction error over the dataset."""
        v_recon = self.rbm.reconstruct(data)
        return float(np.mean((data - v_recon) ** 2))

    # ── Receptive fields ─────────────────────────────────────────────

    def receptive_fields(self) -> np.ndarray:
        """Weight columns reshaped — each column j of W is the receptive field of hidden unit j.

        Returns (n_hidden, n_visible) array.
        """
        return self.rbm.weights.T.copy()

    def top_features(self, n: int = 10) -> np.ndarray:
        """Indices of the n hidden units with largest weight norm (most selective)."""
        norms = np.linalg.norm(self.rbm.weights, axis=0)
        return np.argsort(norms)[::-1][:n]

    # ── Hidden activation statistics ─────────────────────────────────

    def hidden_activation_stats(self, data: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Mean and std of P(h_j=1|v) across the dataset.

        Returns (mean_per_unit, std_per_unit) each of shape (n_hidden,).
        """
        p_h = self.rbm.hidden_probabilities(data)
        return np.mean(p_h, axis=0), np.std(p_h, axis=0)

    def hidden_correlation_matrix(self, data: np.ndarray) -> np.ndarray:
        """Correlation matrix of hidden activation probabilities."""
        p_h = self.rbm.hidden_probabilities(data)
        return np.corrcoef(p_h.T)

    # ── Full enumeration (small models) ──────────────────────────────

    def enumerate_visible_energies(self) -> Tuple[np.ndarray, np.ndarray]:
        """Enumerate all 2^n_visible configurations and their free energies.

        Only feasible for n_visible ≤ 20.
        """
        nv = self.rbm.n_visible
        if nv > 20:
            raise RuntimeError(f"n_visible={nv} too large for full enumeration.")
        configs = np.array(list(iter_product([0, 1], repeat=nv)), dtype=float)
        energies = self.rbm.free_energy(configs)
        return configs, energies

    def exact_log_partition(self) -> float:
        """Compute log Z exactly by summing over all visible configurations.

        Only feasible for small n_visible (≤ 20).
        """
        _, energies = self.enumerate_visible_energies()
        log_z = np.logaddexp.reduce(-energies)
        return float(log_z)

    def exact_log_likelihood(self, data: np.ndarray) -> float:
        """Exact average log-likelihood per sample (small models only).

        log p(v) = -F(v) - log Z
        """
        log_z = self.exact_log_partition()
        fe = self.rbm.free_energy(data)
        return float(np.mean(-fe - log_z))

    def exact_visible_distribution(self) -> Tuple[np.ndarray, np.ndarray]:
        """Exact probability of every visible configuration (small models).

        Returns (configs, probabilities) both sorted by probability descending.
        """
        configs, energies = self.enumerate_visible_energies()
        log_z = np.logaddexp.reduce(-energies)
        log_p = -energies - log_z
        probs = np.exp(log_p)
        order = np.argsort(probs)[::-1]
        return configs[order], probs[order]

    # ── KL divergence ────────────────────────────────────────────────

    def kl_divergence_empirical(self, data: np.ndarray) -> float:
        """KL(p_data || p_model) estimated from data frequencies.

        Only accurate for small n_visible where exact distribution is feasible.
        """
        configs, model_probs = self.exact_visible_distribution()
        config_keys = [tuple(c.astype(int)) for c in configs]
        model_dict = dict(zip(config_keys, model_probs))

        # Empirical distribution
        unique, counts = np.unique(data, axis=0, return_counts=True)
        emp_probs = counts / counts.sum()

        kl = 0.0
        for u, p in zip(unique, emp_probs):
            key = tuple(u.astype(int))
            q = model_dict.get(key, 1e-12)
            if p > 0:
                kl += p * np.log(p / max(q, 1e-12))
        return float(kl)

    # ── Mixing diagnostics ───────────────────────────────────────────

    def autocorrelation_chain(self, n_steps: int = 200, lag_max: int = 50) -> np.ndarray:
        """Run a Gibbs chain and compute autocorrelation of mean visible activation.

        Returns autocorrelation values for lags 0..lag_max.
        """
        v = (np.random.random((1, self.rbm.n_visible)) > 0.5).astype(float)
        means = []
        for _ in range(n_steps):
            _, h = self.rbm.sample_hidden(v)
            _, v = self.rbm.sample_visible(h)
            means.append(np.mean(v))
        means = np.array(means)
        means -= means.mean()
        var = np.var(means)
        if var < 1e-12:
            return np.zeros(lag_max + 1)
        acf = np.correlate(means, means, mode="full")
        acf = acf[len(acf) // 2:]
        acf = acf[:lag_max + 1] / (var * len(means))
        return acf

    def __repr__(self) -> str:
        return f"EnergyAnalyzer(rbm={self.rbm!r})"
