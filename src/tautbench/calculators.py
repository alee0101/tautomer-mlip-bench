"""Unified quantum chemistry and MLIP calculator wrappers (xTB, MACE-OFF, AIMNet2)."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from ase import Atoms
from ase.io import read as ase_read
from ase.io import write as ase_write
from ase.optimize import LBFGS

from tautbench.conformers import check_connectivity_preserved
from tautbench.constants import EV_TO_KCAL, HARTREE_TO_KCAL

# Elements supported by MACE-OFF23 organic force fields
MACE_OFF_SUPPORTED_ELEMENTS = {"H", "C", "N", "O", "F", "P", "S", "Cl", "Br", "I"}

# Regex patterns for parsing xtb stdout
_XTB_TOTAL_E_RE = re.compile(r"\|\s*TOTAL ENERGY\s+([+-]?\d+\.\d+)\s+Eh")
_XTB_GSOLV_RE = re.compile(r"::\s*->\s*Gsolv\s+([+-]?\d+\.\d+)\s+Eh")


@dataclass
class CalcResult:
    """Standardized output for a single conformer calculation."""

    energy_kcal: float | None
    solv_energy_kcal: float | None = None
    converged: bool = False
    connectivity_preserved: bool = True
    n_changed_bonds: int = 0
    wall_time_s: float = 0.0
    atoms_opt: Atoms | None = None
    error: str | None = None

    def to_metadata_dict(self) -> dict[str, Any]:
        return {
            "energy_kcal": self.energy_kcal,
            "solv_energy_kcal": self.solv_energy_kcal,
            "converged": self.converged,
            "connectivity_preserved": self.connectivity_preserved,
            "n_changed_bonds": self.n_changed_bonds,
            "wall_time_s": round(self.wall_time_s, 4),
            "error": self.error,
        }


def resolve_device(device: str = "auto") -> str:
    """Resolve torch device ('cuda' if available when device='auto', else 'cpu')."""
    if device != "auto":
        return device
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def verify_calculator_gradients(
    atoms: Atoms,
    calc: Any,
    eps: float = 1e-4,
    atol: float = 1e-2,
) -> tuple[bool, float]:
    """Finite-difference check verifying analytical forces match -dE/dx (in eV/A).

    Returns:
        (passed, max_abs_diff_ev_per_A)
    """
    test_atoms = atoms.copy()
    test_atoms.calc = calc
    f_analytic = np.asarray(test_atoms.get_forces(), dtype=float)
    f_numeric = np.zeros_like(f_analytic)

    pos0 = test_atoms.get_positions().copy()
    for i in range(len(test_atoms)):
        for j in range(3):
            pos_plus = pos0.copy()
            pos_plus[i, j] += eps
            test_atoms.set_positions(pos_plus)
            e_plus = float(test_atoms.get_potential_energy())

            pos_minus = pos0.copy()
            pos_minus[i, j] -= eps
            test_atoms.set_positions(pos_minus)
            e_minus = float(test_atoms.get_potential_energy())

            f_numeric[i, j] = -(e_plus - e_minus) / (2.0 * eps)

    test_atoms.set_positions(pos0)
    max_diff = float(np.max(np.abs(f_analytic - f_numeric)))
    return (max_diff <= atol), max_diff


class XTBRunner:
    """Subprocess wrapper around the `xtb` CLI (avoids Python/C++ ABI conflicts).

    Computes GFN2-xTB energies, optional ALPB continuum solvation, and geometry relaxation.
    """

    def __init__(
        self,
        gfn_version: int = 2,
        solvent: str | None = "water",
        solvation_model: str = "alpb",
        opt_level: str = "normal",
        threads: int = 2,
        stacksize: str = "4G",
    ) -> None:
        self.gfn_version = gfn_version
        self.solvent = solvent
        self.solvation_model = solvation_model
        self.opt_level = opt_level
        self.threads = threads
        self.stacksize = stacksize
        self.xtb_bin = shutil.which("xtb")

    def _run_xtb_once(
        self,
        atoms: Atoms,
        solvent: str | None,
        optimize: bool,
    ) -> CalcResult:
        if self.xtb_bin is None:
            return CalcResult(
                energy_kcal=None,
                error="xtb binary not found on PATH (install via `conda install -c conda-forge xtb`).",
            )

        t0 = time.perf_counter()
        charge = int(atoms.info.get("charge", 0))
        uhf = max(0, int(atoms.info.get("spin", 1)) - 1)

        with tempfile.TemporaryDirectory(prefix="tautbench_xtb_") as tmpdir:
            tmp = Path(tmpdir)
            in_xyz = tmp / "input.xyz"
            ase_write(in_xyz, atoms, format="xyz")

            cmd = [
                self.xtb_bin,
                str(in_xyz),
                "--gfn",
                str(self.gfn_version),
                "--chrg",
                str(charge),
                "--uhf",
                str(uhf),
                "--parallel",
                str(self.threads),
            ]
            if solvent:
                cmd.extend([f"--{self.solvation_model}", solvent])
            if optimize:
                cmd.extend(["--opt", self.opt_level])

            env = os.environ.copy()
            env["OMP_NUM_THREADS"] = f"{self.threads},1"
            env["MKL_NUM_THREADS"] = str(self.threads)
            env["OMP_STACKSIZE"] = self.stacksize

            proc = subprocess.run(
                cmd,
                cwd=tmp,
                env=env,
                capture_output=True,
                text=True,
                timeout=300,
                check=False,
            )
            elapsed = time.perf_counter() - t0

            stdout = proc.stdout
            m_tot = _XTB_TOTAL_E_RE.findall(stdout)
            if proc.returncode != 0 or not m_tot:
                err_tail = (proc.stderr or stdout)[-300:].strip()
                return CalcResult(
                    energy_kcal=None,
                    converged=False,
                    wall_time_s=elapsed,
                    error=f"xtb exit={proc.returncode}: {err_tail}",
                )

            e_tot_kcal = float(m_tot[-1]) * HARTREE_TO_KCAL
            m_gsolv = _XTB_GSOLV_RE.findall(stdout)
            gsolv_kcal = float(m_gsolv[-1]) * HARTREE_TO_KCAL if m_gsolv else None

            atoms_out = atoms.copy()
            opt_xyz = tmp / "xtbopt.xyz"
            if optimize and opt_xyz.exists():
                atoms_out = ase_read(opt_xyz, format="xyz")
                atoms_out.info.update(atoms.info)

            preserved, n_changed = check_connectivity_preserved(atoms, atoms_out)
            return CalcResult(
                energy_kcal=e_tot_kcal,
                solv_energy_kcal=gsolv_kcal,
                converged=True,
                connectivity_preserved=preserved,
                n_changed_bonds=n_changed,
                wall_time_s=elapsed,
                atoms_opt=atoms_out,
            )

    def evaluate_conformer(self, atoms: Atoms, optimize: bool = True) -> dict[str, CalcResult]:
        """Run ALPB-solvated (opt or SP) AND gas-phase SP on the same geometry.

        Computing `dG_solv = E_alpb(R) - E_gas(R)` at the identical geometry R gives
        an exact vertical solvation free energy correction for hybrid MLIP+ALPB cycles.
        """
        res_alpb = self._run_xtb_once(atoms, solvent=self.solvent, optimize=optimize)
        geom_for_gas = res_alpb.atoms_opt if res_alpb.atoms_opt is not None else atoms
        res_gas_sp = self._run_xtb_once(geom_for_gas, solvent=None, optimize=False)

        if res_alpb.energy_kcal is not None and res_gas_sp.energy_kcal is not None:
            res_alpb.solv_energy_kcal = res_alpb.energy_kcal - res_gas_sp.energy_kcal

        return {"xtb_alpb": res_alpb, "xtb_gas_sp": res_gas_sp}


class ASEMLIPRunner:
    """Generic ASE MLIP runner supporting single-point and LBFGS geometry optimization."""

    def __init__(
        self,
        name: str,
        calc_factory: Any,
        supported_elements: set[str] | None = None,
        allow_charged: bool = True,
        opt_fmax: float = 0.02,
        opt_max_steps: int = 250,
    ) -> None:
        self.name = name
        self._calc_factory = calc_factory
        self.supported_elements = supported_elements
        self.allow_charged = allow_charged
        self.opt_fmax = opt_fmax
        self.opt_max_steps = opt_max_steps

    def evaluate_conformer(self, atoms: Atoms, optimize: bool = False) -> CalcResult:
        t0 = time.perf_counter()
        charge = int(atoms.info.get("charge", 0))
        elements = set(atoms.get_chemical_symbols())

        if not self.allow_charged and charge != 0:
            return CalcResult(
                energy_kcal=None,
                error=f"{self.name} does not support non-zero net charge (q={charge}).",
            )
        if self.supported_elements is not None:
            unsupported = elements - self.supported_elements
            if unsupported:
                return CalcResult(
                    energy_kcal=None,
                    error=f"{self.name} unsupported elements: {sorted(unsupported)}",
                )

        work_atoms = atoms.copy()
        try:
            calc = self._calc_factory(charge=charge, spin=int(atoms.info.get("spin", 1)))
            work_atoms.calc = calc
            converged = True

            if optimize:
                opt = LBFGS(work_atoms, logfile=None)
                converged = bool(opt.run(fmax=self.opt_fmax, steps=self.opt_max_steps))

            energy_ev = float(work_atoms.get_potential_energy())
            energy_kcal = energy_ev * EV_TO_KCAL
            elapsed = time.perf_counter() - t0
            preserved, n_changed = check_connectivity_preserved(atoms, work_atoms)

            return CalcResult(
                energy_kcal=energy_kcal,
                converged=converged,
                connectivity_preserved=preserved,
                n_changed_bonds=n_changed,
                wall_time_s=elapsed,
                atoms_opt=work_atoms,
            )
        except Exception as exc:
            elapsed = time.perf_counter() - t0
            return CalcResult(
                energy_kcal=None,
                converged=False,
                wall_time_s=elapsed,
                error=f"{type(exc).__name__}: {exc}",
            )


def build_mace_off_runner(
    model: str = "medium",
    device: str = "auto",
    default_dtype: str = "float64",
    opt_fmax: float = 0.02,
    opt_max_steps: int = 250,
) -> ASEMLIPRunner:
    """Create a lazy-loaded MACE-OFF23 ASE runner (caches model weights in memory)."""
    dev = resolve_device(device)
    cached: dict[str, Any] = {}

    def _factory(charge: int = 0, spin: int = 1) -> Any:
        if "calc" not in cached:
            from mace.calculators import mace_off

            cached["calc"] = mace_off(model=model, device=dev, default_dtype=default_dtype)
        return cached["calc"]

    return ASEMLIPRunner(
        name=f"mace_off23_{model}",
        calc_factory=_factory,
        supported_elements=MACE_OFF_SUPPORTED_ELEMENTS,
        allow_charged=False,
        opt_fmax=opt_fmax,
        opt_max_steps=opt_max_steps,
    )


def build_aimnet2_runner(
    model: str = "aimnet2",
    device: str = "auto",
    opt_fmax: float = 0.02,
    opt_max_steps: int = 250,
) -> ASEMLIPRunner:
    """Create a lazy-loaded AIMNet2 ASE runner supporting neutral & charged molecules."""
    _ = resolve_device(device)
    cached: dict[str, Any] = {}

    def _factory(charge: int = 0, spin: int = 1) -> Any:
        key = (charge, spin)
        if key not in cached:
            try:
                from aimnet.calculators import AIMNet2ASE

                cached[key] = AIMNet2ASE(base_calc=model, charge=charge, mult=spin)
            except ImportError:
                # Fallback for older aimnet2calc package naming
                from aimnet2calc import AIMNet2ASE  # type: ignore[import-not-found]

                calc = AIMNet2ASE(model)
                calc.set_charge(charge)
                cached[key] = calc
        return cached[key]

    return ASEMLIPRunner(
        name=model,
        calc_factory=_factory,
        supported_elements=None,  # AIMNet2 covers H,B,C,N,O,F,Si,P,S,Cl,As,Se,Br,I
        allow_charged=True,
        opt_fmax=opt_fmax,
        opt_max_steps=opt_max_steps,
    )
