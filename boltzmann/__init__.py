"""Boltzmann Machine Library — RBM training, sampling, energy analysis, and visualisation."""

from boltzmann.network import RestrictedBoltzmannMachine
from boltzmann.energy import EnergyAnalyzer
from boltzmann.visualization import BoltzmannVisualizer
from boltzmann.utils import (
    load_digits_binary,
    generate_binary_data,
    make_bars_and_stripes,
    make_letter_patterns,
    add_noise,
    sigmoid,
    binary_to_bipolar,
    bipolar_to_binary,
)

__version__ = "2.0.0"

__all__ = [
    "RestrictedBoltzmannMachine",
    "EnergyAnalyzer",
    "BoltzmannVisualizer",
    "load_digits_binary",
    "generate_binary_data",
    "make_bars_and_stripes",
    "make_letter_patterns",
    "add_noise",
    "sigmoid",
    "binary_to_bipolar",
    "bipolar_to_binary",
]
