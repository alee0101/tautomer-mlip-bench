"""Physics, thermodynamics, and statistical unit tests for tautbench."""

from __future__ import annotations

import math

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes

from tautbench.calculators import verify_calculator_gradients
from tautbench.conformers import check_connectivity_preserved
from tautbench.constants import (
    DEFAULT_TEMPERATURE_K,
    EV_TO_KCAL,
    HARTREE_TO_KCAL,
    dg_kcal_to_log10_k,
    log10_k_to_dg_kcal,
    rt_kcal,
)
from tautbench.drug_discovery import (
    FDA_DRUG_TAUTOMER_PANEL,
    compute_sbdd_metrics,
    enumeration_tradeoff_curve,
    state_penalties_kcal,
    two_state_populations,
)
from tautbench.evaluate import bootstrap_ci, compute_method_metrics
from tautbench.thermo import (
    boltzmann_free_energy,
    boltzmann_weights,
    combine_gas_and_solvation,
    compute_tautomer_dg,
)


class _HarmonicTestCalculator(Calculator):
    """Exact analytical harmonic potential E = 0.5 * k * sum(|r_i|^2) for gradient tests."""

    implemented_properties = ["energy", "forces"]

    def __init__(self, k: float = 2.5) -> None:
        super().__init__()
        self.k = k

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes) -> None:
        super().calculate(atoms, properties, system_changes)
        pos = atoms.get_positions()
        self.results["energy"] = float(0.5 * self.k * np.sum(pos**2))
        self.results["forces"] = -self.k * pos


def test_thermodynamic_constants_and_sign_convention() -> None:
    # 1 log10 unit at 298.15 K = -1.364 kcal/mol (T2 favored => K > 1 => dG < 0)
    dg = log10_k_to_dg_kcal(1.0, temperature_k=DEFAULT_TEMPERATURE_K)
    assert math.isclose(dg, -1.3642, abs_tol=1e-3)
    assert math.isclose(dg_kcal_to_log10_k(dg), 1.0, abs_tol=1e-9)

    # Known physical constants sanity checks
    assert math.isclose(HARTREE_TO_KCAL, 627.5095, abs_tol=1e-3)
    assert math.isclose(EV_TO_KCAL, 23.0605, abs_tol=1e-3)


def test_boltzmann_ensemble_exact_limits() -> None:
    rt = rt_kcal(298.15)
    # Two degenerate conformers at E0 = 10.0 => G = E0 - RT * ln(2)
    g_deg = boltzmann_free_energy([10.0, 10.0], temperature_k=298.15)
    assert math.isclose(g_deg, 10.0 - rt * math.log(2.0), abs_tol=1e-9)

    # Single dominant conformer (10 kcal/mol gap => weight ~ 1.0)
    w = boltzmann_weights([0.0, 10.0], temperature_k=298.15)
    assert math.isclose(float(w.sum()), 1.0, abs_tol=1e-12)
    assert w[0] > 0.999999

    # dG_taut = G(T2) - G(T1): T2 lower in energy => negative dG
    dg = compute_tautomer_dg(t1_energies_kcal=[5.0], t2_energies_kcal=[1.1])
    assert math.isclose(dg, -3.9, abs_tol=1e-9)


def test_hybrid_solvation_reweighting_flips_conformer_preference() -> None:
    # Conformer 0: intramolecular H-bond (favored in gas by 2 kcal/mol, poorly solvated)
    # Conformer 1: open polar conformer (disfavored in gas, strongly stabilized in water)
    gas = [0.0, 2.0]
    solv = [-1.0, -7.0]
    hybrid = combine_gas_and_solvation(gas, solv)
    assert hybrid == [-1.0, -5.0]
    w_gas = boltzmann_weights(gas)
    w_aq = boltzmann_weights(hybrid)
    assert w_gas[0] > 0.95  # H-bonded conformer dominates in vacuum
    assert w_aq[1] > 0.99   # Open polar conformer dominates in water


def test_connectivity_preservation_detects_bond_break() -> None:
    water_ok = Atoms("OH2", positions=[[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]])
    water_slightly_relaxed = Atoms(
        "OH2", positions=[[0.0, 0.0, 0.0], [0.98, 0.0, 0.0], [-0.25, 0.95, 0.0]]
    )
    water_dissociated = Atoms(
        "OH2", positions=[[0.0, 0.0, 0.0], [2.50, 0.0, 0.0], [-0.24, 0.93, 0.0]]
    )

    ok, n_diff = check_connectivity_preserved(water_ok, water_slightly_relaxed)
    assert ok is True
    assert n_diff == 0

    broken, n_diff_broken = check_connectivity_preserved(water_ok, water_dissociated)
    assert broken is False
    assert n_diff_broken == 1


def test_finite_difference_gradient_checker() -> None:
    atoms = Atoms("H2", positions=[[0.1, -0.2, 0.3], [-0.4, 0.5, -0.1]])
    passed, max_diff = verify_calculator_gradients(atoms, _HarmonicTestCalculator(k=3.0), eps=1e-4)
    assert passed is True
    assert max_diff < 1e-6


def test_metrics_and_bootstrap_ci() -> None:
    y_true = np.array([-4.0, -2.5, 1.5, 3.0, -0.5])
    # Flip the sign on the 3rd molecule by > 2 kcal/mol (catastrophic flip)
    y_pred = np.array([-3.8, -2.0, -1.5, 2.8, -0.4])

    m = compute_method_metrics(y_true, y_pred, n_boot=500, dominant_thresh=1.0, catastrophic_err=2.0)
    assert m["n_pairs"] == 5
    assert m["mae_ci_lo"] <= m["mae_kcal"] <= m["mae_ci_hi"]
    # 3 of 4 unambiguous pairs (|dG| >= 1.0) have matching signs => 75%
    assert math.isclose(m["dominant_acc_pct"], 75.0, abs_tol=1e-6)
    # 1 of 5 pairs has wrong sign AND |err| = 3.0 >= 2.0 => 20%
    assert math.isclose(m["catastrophic_flip_pct"], 20.0, abs_tol=1e-6)

    pt, lo, hi = bootstrap_ci(np.array([1.0, 2.0, 3.0, 4.0]), np.mean, n_boot=500)
    assert lo <= pt <= hi


def test_sbdd_state_penalties_and_enumeration_metrics() -> None:
    # At dG = 0 => 50/50 split => state penalty = RT * ln(2) ~ 0.41 kcal/mol for both states
    p1, p2 = two_state_populations(0.0, temperature_k=298.15)
    assert math.isclose(float(p1), 0.5, abs_tol=1e-9)
    assert math.isclose(float(p2), 0.5, abs_tol=1e-9)
    pen1, pen2 = state_penalties_kcal(0.0, temperature_k=298.15)
    assert math.isclose(float(pen1), rt_kcal(298.15) * math.log(2.0), abs_tol=1e-9)
    assert math.isclose(float(pen2), float(pen1), abs_tol=1e-9)

    # Strong bias dG = -6 kcal/mol => T2 ~ 100% (penalty ~ 0), T1 penalty ~ 6 kcal/mol
    pen1_s, pen2_s = state_penalties_kcal(-6.0, temperature_k=298.15)
    assert float(pen2_s) < 1e-4
    assert math.isclose(float(pen1_s), 6.0, abs_tol=1e-3)

    # Perfect predictions => 0 state penalty MAE, 100% bioactive recall, 0% pharmacophore flip err
    yt = np.array([-4.0, -0.5, 2.5, 5.0])
    pf = np.array([True, True, True, False])
    dt = np.array([12.0, 8.0, -10.0, 0.0])
    sbdd = compute_sbdd_metrics(yt, yt.copy(), pharmacophore_flip=pf, delta_tpsa=dt)
    assert math.isclose(sbdd["state_penalty_mae_kcal"], 0.0, abs_tol=1e-9)
    assert math.isclose(sbdd["bioactive_state_recall_pct"], 100.0, abs_tol=1e-9)
    assert math.isclose(sbdd["pharmacophore_inversion_pct"], 0.0, abs_tol=1e-9)
    assert math.isclose(sbdd["mean_tpsa_error_A2"], 0.0, abs_tol=1e-9)

    curve = enumeration_tradeoff_curve(yt, yt.copy())
    assert len(curve) > 0
    assert len(FDA_DRUG_TAUTOMER_PANEL) == 10
