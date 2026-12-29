"""Thermodynamic cycle and Boltzmann conformer-ensemble free energy aggregation."""

from __future__ import annotations

import numpy as np
from scipy.special import logsumexp

from tautbench.constants import DEFAULT_TEMPERATURE_K, rt_kcal


def boltzmann_free_energy(
    energies_kcal: list[float] | np.ndarray,
    temperature_k: float = DEFAULT_TEMPERATURE_K,
) -> float:
    """Compute conformer-ensemble free energy via numerically stable Boltzmann sum.

        G_ens(T) = -R * T * ln( sum_i exp(-E_i / (R * T)) )

    For two degenerate conformers at energy E0, returns E0 - R*T*ln(2).
    """
    arr = np.asarray(energies_kcal, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan")
    rt = rt_kcal(temperature_k)
    return float(-rt * logsumexp(-arr / rt))


def boltzmann_weights(
    energies_kcal: list[float] | np.ndarray,
    temperature_k: float = DEFAULT_TEMPERATURE_K,
) -> np.ndarray:
    """Return normalized Boltzmann population weights p_i at temperature T."""
    arr = np.asarray(energies_kcal, dtype=float)
    rt = rt_kcal(temperature_k)
    scaled = -arr / rt
    log_z = logsumexp(scaled)
    return np.exp(scaled - log_z)


def compute_tautomer_dg(
    t1_energies_kcal: list[float] | np.ndarray,
    t2_energies_kcal: list[float] | np.ndarray,
    temperature_k: float = DEFAULT_TEMPERATURE_K,
) -> float:
    """Compute dG_taut = G_ens(T2) - G_ens(T1) in kcal/mol."""
    g1 = boltzmann_free_energy(t1_energies_kcal, temperature_k=temperature_k)
    g2 = boltzmann_free_energy(t2_energies_kcal, temperature_k=temperature_k)
    return float(g2 - g1)


def combine_gas_and_solvation(
    gas_energies_kcal: list[float | None],
    solv_corrections_kcal: list[float | None],
) -> list[float]:
    """Compute per-conformer hybrid aqueous energies: G_i^aq = E_i^gas + dG_i^solv.

    Per-conformer addition MUST happen before Boltzmann ensemble aggregation so
    conformers stabilized by polar solvation (e.g., open conformers vs. intramolecular
    H-bonded conformers) are properly reweighted in water.
    """
    if len(gas_energies_kcal) != len(solv_corrections_kcal):
        raise ValueError(
            f"Length mismatch: {len(gas_energies_kcal)} gas vs {len(solv_corrections_kcal)} solv"
        )
    out: list[float] = []
    for e_gas, dg_solv in zip(gas_energies_kcal, solv_corrections_kcal):
        if e_gas is not None and dg_solv is not None and np.isfinite(e_gas) and np.isfinite(dg_solv):
            out.append(float(e_gas + dg_solv))
    return out
