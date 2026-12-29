"""Physical constants, unit conversions, and sign conventions for tautbench.

Sign convention (matching choderalab/tautomer-data and Tautobase):
    Equilibrium:  T1  <==>  T2
    K_eq       = [T2] / [T1]
    dG_taut    = G(T2) - G(T1) = -R * T * ln(K_eq) = -2.302585 * R * T * log10(K_eq)

    Therefore:
      * dG_taut < 0  =>  T2 is thermodynamically favored (more stable than T1).
      * dG_taut > 0  =>  T1 is thermodynamically favored (more stable than T2).

Reference sanity check (2-hydroxypyridine [T1] <-> 2-pyridone [T2]):
    * In gas phase: 2-hydroxypyridine (T1) is slightly favored (dE_gas ~ +0.5 to +1.0 kcal/mol).
    * In water:     2-pyridone (T2) is strongly favored (dG_aq_exp ~ -3.5 to -4.1 kcal/mol).
"""

from __future__ import annotations

import math

# Exact CODATA / thermochemical conversion factors
HARTREE_TO_KCAL: float = 627.5094740631
EV_TO_KCAL: float = 23.06054783061903
HARTREE_TO_EV: float = 27.211386245988
R_KCAL_MOL_K: float = 0.00198720425864083  # Gas constant in kcal / (mol * K)
DEFAULT_TEMPERATURE_K: float = 298.15
LN10: float = math.log(10.0)


def rt_kcal(temperature_k: float = DEFAULT_TEMPERATURE_K) -> float:
    """Return R * T in kcal/mol."""
    return R_KCAL_MOL_K * temperature_k


def log10_k_to_dg_kcal(log10_k: float, temperature_k: float = DEFAULT_TEMPERATURE_K) -> float:
    """Convert log10([T2]/[T1]) to dG = G(T2) - G(T1) in kcal/mol."""
    return -rt_kcal(temperature_k) * LN10 * log10_k


def dg_kcal_to_log10_k(dg_kcal: float, temperature_k: float = DEFAULT_TEMPERATURE_K) -> float:
    """Convert dG = G(T2) - G(T1) in kcal/mol to log10([T2]/[T1])."""
    return -dg_kcal / (rt_kcal(temperature_k) * LN10)


def ev_to_kcal(energy_ev: float) -> float:
    """Convert energy from eV to kcal/mol."""
    return energy_ev * EV_TO_KCAL


def hartree_to_kcal(energy_hartree: float) -> float:
    """Convert energy from Hartree to kcal/mol."""
    return energy_hartree * HARTREE_TO_KCAL
