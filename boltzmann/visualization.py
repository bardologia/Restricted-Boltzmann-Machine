"""Plotting utilities for Restricted Boltzmann Machine analysis."""

from __future__ import annotations
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.gridspec as gridspec
from typing import List, Tuple, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from boltzmann.network import RestrictedBoltzmannMachine

_BINARY_CMAP = mcolors.ListedColormap(["#f5f5f5", "#1a1a1a"])
_BINARY_NORM = mcolors.BoundaryNorm([0, 0.5, 1], _BINARY_CMAP.N)

# Academic palette
_PALETTE = ["#1f77b4", "#d62728", "#2ca02c", "#7f7f7f", "#9467bd", "#8c564b"]
_MARKERS = ["o", "s", "^", "D", "v", "p"]


class BoltzmannVisualizer:
    """Visualisation suite for a Restricted Boltzmann Machine."""

    def __init__(self, rbm: "RestrictedBoltzmannMachine",
                 grid_shape: Tuple[int, int] | None = None) -> None:
        self.rbm = rbm
        if grid_shape is None:
            side = int(np.sqrt(rbm.n_visible))
            if side * side == rbm.n_visible:
                grid_shape = (side, side)
        self.grid_shape = grid_shape

    # ── Pattern display ──────────────────────────────────────────────

    def show_patterns(self, patterns, titles=None, suptitle=None,
                      figsize=None, threshold: float = 0.5) -> plt.Figure:
        """Display binary patterns as grid images."""
        if isinstance(patterns, np.ndarray) and patterns.ndim == 1:
            patterns = [patterns]
        patterns = [np.asarray(p) for p in patterns]
        n = len(patterns)

        fig, axes = plt.subplots(1, n, figsize=figsize or (2.2 * n, 2.6))
        if n == 1:
            axes = [axes]
        for idx, (ax, pat) in enumerate(zip(axes, patterns)):
            grid = self._to_grid(pat)
            # Binarise probabilities for display
            disp = (grid >= threshold).astype(float)
            ax.imshow(disp, cmap=_BINARY_CMAP, norm=_BINARY_NORM,
                      interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(True); spine.set_linewidth(0.4)
                spine.set_color("0.5")
            if titles and idx < len(titles):
                ax.set_title(titles[idx], fontsize=9)
        if suptitle:
            fig.suptitle(suptitle, fontsize=11)
        return fig

    def show_probabilities(self, patterns, titles=None, suptitle=None,
                           figsize=None) -> plt.Figure:
        """Display continuous [0,1] patterns as grayscale heatmaps."""
        if isinstance(patterns, np.ndarray) and patterns.ndim == 1:
            patterns = [patterns]
        patterns = [np.asarray(p) for p in patterns]
        n = len(patterns)

        fig, axes = plt.subplots(1, n, figsize=figsize or (2.5 * n, 2.8))
        if n == 1:
            axes = [axes]
        for idx, (ax, pat) in enumerate(zip(axes, patterns)):
            grid = self._to_grid(pat)
            ax.imshow(grid, cmap="gray_r", vmin=0, vmax=1,
                      interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(True); spine.set_linewidth(0.4)
                spine.set_color("0.5")
            if titles and idx < len(titles):
                ax.set_title(titles[idx], fontsize=9)
        if suptitle:
            fig.suptitle(suptitle, fontsize=11)
        return fig

    # ── Training curves ──────────────────────────────────────────────

    def plot_training_curves(self, history: dict,
                             figsize: Tuple = (10, 7)) -> plt.Figure:
        """Plot training diagnostics: MSE, free energy, weight norm, PLL."""
        fig, axes = plt.subplots(2, 2, figsize=figsize)

        epochs = np.arange(1, len(history["reconstruction_error"]) + 1)
        _lw = 1.2

        panels = [
            (axes[0, 0], history["reconstruction_error"], _PALETTE[0],
             "Epoch", "MSE", "Reconstruction error"),
            (axes[0, 1], history["free_energy"], _PALETTE[1],
             "Epoch", r"$\langle F(\mathbf{v}) \rangle$",
             "Mean free energy (training data)"),
            (axes[1, 0], history["weight_norm"], _PALETTE[2],
             "Epoch", r"$\|W\|_F$", "Weight matrix Frobenius norm"),
            (axes[1, 1], history["pseudo_likelihood"], _PALETTE[4],
             "Epoch", "PLL", "Pseudo-log-likelihood"),
        ]
        for ax, vals, col, xlab, ylab, title in panels:
            ax.plot(epochs, vals, color=col, linewidth=_lw)
            ax.set_xlabel(xlab, fontsize=9)
            ax.set_ylabel(ylab, fontsize=9)
            ax.set_title(title, fontsize=11)
            ax.tick_params(labelsize=8)

        fig.suptitle("Training diagnostics", fontsize=12)
        fig.tight_layout(rect=[0, 0, 1, 0.95])
        return fig

    # ── Weight visualisation ─────────────────────────────────────────

    def show_weight_matrix(self, figsize=(5.5, 4.5), cmap="RdBu_r") -> plt.Figure:
        """Weight matrix heatmap."""
        fig, ax = plt.subplots(figsize=figsize)
        vmax = np.abs(self.rbm.weights).max()
        im = ax.imshow(self.rbm.weights.T, cmap=cmap, vmin=-vmax, vmax=vmax,
                       aspect="auto", interpolation="nearest")
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label(r"$w_{ij}$", fontsize=9)
        cbar.ax.tick_params(labelsize=8)
        ax.set_title(r"Weight matrix $W$", fontsize=11)
        ax.set_xlabel(r"Visible unit $i$", fontsize=9)
        ax.set_ylabel(r"Hidden unit $j$", fontsize=9)
        ax.tick_params(labelsize=8)
        return fig

    def show_receptive_fields(self, n_units: int = 16, figsize=None) -> plt.Figure:
        """Grid of hidden unit receptive fields (weight columns)."""
        n = min(n_units, self.rbm.n_hidden)
        cols = int(np.ceil(np.sqrt(n)))
        rows = int(np.ceil(n / cols))
        fig, axes = plt.subplots(rows, cols,
                                 figsize=figsize or (1.8 * cols, 1.8 * rows))
        if rows == 1 and cols == 1:
            axes = np.array([[axes]])
        elif rows == 1 or cols == 1:
            axes = axes.reshape(rows, cols)

        vmax = np.abs(self.rbm.weights).max()
        for idx in range(rows * cols):
            ax = axes[idx // cols, idx % cols]
            if idx < n:
                rf = self.rbm.weights[:, idx]
                grid = self._to_grid(rf)
                ax.imshow(grid, cmap="RdBu_r", vmin=-vmax, vmax=vmax,
                          interpolation="nearest")
                ax.set_title(f"$h_{{{idx}}}$", fontsize=9)
            else:
                ax.set_visible(False)
            ax.set_xticks([]); ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(True); spine.set_linewidth(0.4)
                spine.set_color("0.5")

        fig.suptitle("Hidden unit receptive fields", fontsize=11)
        fig.tight_layout(rect=[0, 0, 1, 0.94])
        return fig

    # ── Reconstruction ───────────────────────────────────────────────

    def show_reconstruction(self, originals, reconstructions,
                            n_show: int = 8, figsize=None) -> plt.Figure:
        """Side-by-side original vs reconstruction."""
        n = min(n_show, len(originals))
        fig, axes = plt.subplots(2, n, figsize=figsize or (2.2 * n, 4.5))
        if n == 1:
            axes = axes.reshape(2, 1)

        for i in range(n):
            for row, (data, label) in enumerate(
                [(originals, "Original"), (reconstructions, "Reconstructed")]):
                ax = axes[row, i]
                grid = self._to_grid(data[i])
                disp = (grid >= 0.5).astype(float) if row == 0 else grid
                cmap = _BINARY_CMAP if row == 0 else "gray_r"
                norm = _BINARY_NORM if row == 0 else None
                kw = {"cmap": cmap, "interpolation": "nearest"}
                if norm is not None:
                    kw["norm"] = norm
                else:
                    kw["vmin"] = 0
                    kw["vmax"] = 1
                ax.imshow(disp, **kw)
                ax.set_xticks([]); ax.set_yticks([])
                for spine in ax.spines.values():
                    spine.set_visible(True); spine.set_linewidth(0.4)
                    spine.set_color("0.5")
                if i == 0:
                    ax.set_ylabel(label, fontsize=9)

        fig.suptitle("Original vs. reconstructed", fontsize=11)
        fig.tight_layout(rect=[0, 0, 1, 0.94])
        return fig

    # ── Generated samples ────────────────────────────────────────────

    def show_generated_samples(self, samples, suptitle="Generated samples",
                               figsize=None) -> plt.Figure:
        """Display generated samples in a grid."""
        return self.show_patterns(
            [s for s in samples],
            titles=[f"Sample {i+1}" for i in range(len(samples))],
            suptitle=suptitle, figsize=figsize,
        )

    # ── Gibbs chain filmstrip ────────────────────────────────────────

    def show_gibbs_chain(self, chain_history: List[np.ndarray],
                         step_indices=None, suptitle="Gibbs sampling chain",
                         figsize=None) -> plt.Figure:
        """Show visible state snapshots along a Gibbs chain."""
        total = len(chain_history)
        if step_indices is None:
            step_indices = np.linspace(0, total - 1, min(10, total),
                                       dtype=int).tolist()
        return self.show_patterns(
            [chain_history[i] for i in step_indices],
            titles=[f"$t = {i}$" for i in step_indices],
            suptitle=suptitle, figsize=figsize,
        )

    # ── Energy landscape ─────────────────────────────────────────────

    def plot_free_energy_histogram(self, data_energies, random_energies=None,
                                   figsize=(5.5, 3.5)) -> plt.Figure:
        """Histogram of free energies for data (and optionally random configs)."""
        fig, ax = plt.subplots(figsize=figsize)
        ax.hist(data_energies, bins=30, alpha=0.75, color=_PALETTE[0],
                edgecolor="white", linewidth=0.5, label="Data", density=True)
        if random_energies is not None:
            ax.hist(random_energies, bins=30, alpha=0.55, color=_PALETTE[1],
                    edgecolor="white", linewidth=0.5, label="Random",
                    density=True)
            ax.legend(frameon=True, fontsize=8, edgecolor="0.8")
        ax.set_xlabel(r"Free energy $F(\mathbf{v})$", fontsize=9)
        ax.set_ylabel("Density", fontsize=9)
        ax.set_title("Free energy distribution", fontsize=11)
        ax.tick_params(labelsize=8)
        return fig

    # ── Hidden activation profile ────────────────────────────────────

    def plot_hidden_activations(self, data: np.ndarray,
                                figsize=(6, 3.2)) -> plt.Figure:
        """Bar chart of mean P(h_j=1|v) across the dataset."""
        p_h = self.rbm.hidden_probabilities(data)
        mean_act = np.mean(p_h, axis=0)
        std_act = np.std(p_h, axis=0)

        fig, ax = plt.subplots(figsize=figsize)
        x = np.arange(self.rbm.n_hidden)
        ax.bar(x, mean_act, yerr=std_act, color=_PALETTE[0],
               edgecolor="white", linewidth=0.5, width=0.65,
               error_kw={"lw": 0.6, "capsize": 2, "capthick": 0.6})
        ax.set_xlabel(r"Hidden unit $j$", fontsize=9)
        ax.set_ylabel(r"$\langle P(h_j=1|\mathbf{v})\rangle$", fontsize=9)
        ax.set_title("Hidden unit activation profile", fontsize=11)
        ax.set_ylim(0, 1.05)
        ax.tick_params(labelsize=8)
        return fig

    # ── Log-likelihood / KL curves ───────────────────────────────────

    def plot_metric_vs_epochs(self, values: List[float], ylabel: str,
                              title: str, figsize=(5.5, 3.2)) -> plt.Figure:
        """Generic metric-over-epochs curve."""
        fig, ax = plt.subplots(figsize=figsize)
        epochs = np.arange(1, len(values) + 1)
        ax.plot(epochs, values, "-", color=_PALETTE[0], marker="o",
                markersize=3, markerfacecolor="white", markeredgewidth=0.8,
                markeredgecolor=_PALETTE[0], linewidth=1.2)
        ax.set_xlabel("Epoch", fontsize=9)
        ax.set_ylabel(ylabel, fontsize=9)
        ax.set_title(title, fontsize=11)
        ax.tick_params(labelsize=8)
        return fig

    # ── Comparison plots ─────────────────────────────────────────────

    def plot_hyperparameter_comparison(self, results: dict,
                                       xlabel: str, ylabel: str,
                                       title: str,
                                       figsize=(5.5, 3.5)) -> plt.Figure:
        """Plot multiple curves (one per hyperparameter setting)."""
        fig, ax = plt.subplots(figsize=figsize)
        for idx, (label, (x_vals, y_vals)) in enumerate(results.items()):
            c = _PALETTE[idx % len(_PALETTE)]
            mk = _MARKERS[idx % len(_MARKERS)]
            ax.plot(x_vals, y_vals, linestyle="-", marker=mk, color=c,
                    markersize=3, markerfacecolor="white",
                    markeredgewidth=0.7, markeredgecolor=c, label=str(label))
        ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=11)
        ax.legend(frameon=True, fontsize=8)
        return fig

    def plot_cd_k_comparison(self, k_values: List[int],
                              error_curves: dict,
                              figsize=(5.5, 3.5)) -> plt.Figure:
        """Compare reconstruction error curves for different CD-k."""
        fig, ax = plt.subplots(figsize=figsize)
        for idx, k in enumerate(k_values):
            c = _PALETTE[idx % len(_PALETTE)]
            errors = error_curves[k]
            ax.plot(range(1, len(errors) + 1), errors, color=c,
                    label=f"CD-{k}", linewidth=1.2)
        ax.set_xlabel("Epoch"); ax.set_ylabel("MSE")
        ax.set_title(r"Contrastive divergence: CD-$k$ comparison", fontsize=11)
        ax.legend(frameon=True, fontsize=8)
        return fig

    # ── Bars-and-Stripes specific ────────────────────────────────────

    def plot_learned_distribution(self, configs: np.ndarray,
                                  model_probs: np.ndarray,
                                  data_probs: np.ndarray,
                                  n_show: int = 20,
                                  figsize=(8, 3.5)) -> plt.Figure:
        """Bar chart comparing data frequency vs model probability for top configs."""
        n = min(n_show, len(configs))
        fig, ax = plt.subplots(figsize=figsize)
        x = np.arange(n)
        width = 0.35

        ax.bar(x - width / 2, data_probs[:n], width, color=_PALETTE[0],
               edgecolor="white", linewidth=0.5, label="Data")
        ax.bar(x + width / 2, model_probs[:n], width, color=_PALETTE[1],
               edgecolor="white", linewidth=0.5, label="Model")

        ax.set_xlabel("Configuration rank", fontsize=9)
        ax.set_ylabel("Probability", fontsize=9)
        ax.set_title("Learned vs. empirical distribution (top configs)", fontsize=11)
        ax.set_xticks(x)
        ax.set_xticklabels([str(i + 1) for i in range(n)], fontsize=7)
        ax.legend(frameon=True, fontsize=8, edgecolor="0.8")
        ax.tick_params(labelsize=8)
        return fig

    # ── Autocorrelation ──────────────────────────────────────────────

    def plot_autocorrelation(self, acf: np.ndarray, n_chain: int = 500,
                              figsize=(5.5, 3.2)) -> plt.Figure:
        """Plot autocorrelation function of the Gibbs chain."""
        fig, ax = plt.subplots(figsize=figsize)
        lags = np.arange(len(acf))
        markerline, stemlines, baseline = ax.stem(
            lags, acf, linefmt="-", markerfmt="o", basefmt="k-")
        markerline.set_markersize(3)
        markerline.set_color(_PALETTE[0])
        stemlines.set_linewidth(0.8)
        stemlines.set_color(_PALETTE[0])
        baseline.set_linewidth(0.5)
        ax.axhline(0, color="0.5", ls="--", lw=0.6)
        ci = 1.96 / np.sqrt(n_chain)
        ax.axhline(ci, color="0.7", ls=":", lw=0.6, label="95% CI")
        ax.axhline(-ci, color="0.7", ls=":", lw=0.6)
        ax.set_xlabel(r"Lag $\tau$", fontsize=9)
        ax.set_ylabel(r"$\rho(\tau)$", fontsize=9)
        ax.set_title("Gibbs chain autocorrelation", fontsize=11)
        ax.legend(frameon=True, fontsize=7, edgecolor="0.8")
        ax.tick_params(labelsize=8)
        return fig

    # ── Helpers ───────────────────────────────────────────────────────

    def _to_grid(self, pattern: np.ndarray) -> np.ndarray:
        if self.grid_shape:
            return pattern.reshape(self.grid_shape)
        side = int(np.sqrt(len(pattern)))
        if side * side == len(pattern):
            return pattern.reshape(side, side)
        return pattern.reshape(1, -1)
