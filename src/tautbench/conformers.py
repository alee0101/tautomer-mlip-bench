"""Conformer ensemble generation, RMSD pruning, and covalent connectivity checks."""

from __future__ import annotations

from typing import Any

import numpy as np
from ase import Atoms
from ase.data import covalent_radii


def build_connectivity_matrix(atoms: Atoms, scale: float = 1.25) -> np.ndarray:
    """Return symmetric boolean adjacency matrix based on scaled covalent radii."""
    numbers = atoms.get_atomic_numbers()
    radii = np.array([covalent_radii[z] for z in numbers], dtype=float)
    pos = atoms.get_positions()
    diff = pos[:, None, :] - pos[None, :, :]
    dist = np.linalg.norm(diff, axis=-1)
    cutoff = scale * (radii[:, None] + radii[None, :])
    adj = (dist > 0.4) & (dist <= cutoff)
    np.fill_diagonal(adj, False)
    return adj


def check_connectivity_preserved(
    atoms_before: Atoms,
    atoms_after: Atoms,
    scale: float = 1.25,
) -> tuple[bool, int]:
    """Check whether covalent bond graph is unchanged after geometry optimization.

    Detects bond breaking, ring collapse, or unintended barrierless proton transfers
    during MLIP or semi-empirical geometry relaxation.

    Returns:
        (is_preserved, n_changed_bonds)
    """
    adj_before = build_connectivity_matrix(atoms_before, scale=scale)
    adj_after = build_connectivity_matrix(atoms_after, scale=scale)
    diff = np.triu(adj_before ^ adj_after, k=1)
    n_changed = int(diff.sum())
    return (n_changed == 0), n_changed


def generate_conformers_ase(
    smiles: str,
    num_generate: int = 25,
    rmsd_prune_thresh: float = 0.35,
    max_keep: int = 5,
    energy_window_kcal: float = 5.0,
    seed: int = 42,
) -> list[Atoms]:
    """Generate a deduplicated, MMFF94s-ranked conformer ensemble as ASE Atoms.

    Each returned `Atoms` object stores:
      - `atoms.info["smiles"]`: input SMILES
      - `atoms.info["charge"]`: net formal charge
      - `atoms.info["spin"]`: spin multiplicity (1 for closed-shell organic molecules)
      - `atoms.info["conf_id"]`: 0-indexed conformer rank
      - `atoms.info["mmff_energy_kcal"]`: MMFF94s (or UFF fallback) energy in kcal/mol
    """
    from rdkit import Chem
    from rdkit.Chem import AllChem, rdMolAlign

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")

    charge = int(Chem.GetFormalCharge(mol))
    mol_h = Chem.AddHs(mol)

    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    params.pruneRmsThresh = rmsd_prune_thresh
    params.useSmallRingTorsions = True
    params.numThreads = 0

    conf_ids = list(AllChem.EmbedMultipleConfs(mol_h, numConfs=num_generate, params=params))
    if not conf_ids:
        # Fallback 1: relax torsion/knowledge constraints with random coordinates
        params_fb = AllChem.ETKDGv3()
        params_fb.randomSeed = seed
        params_fb.useRandomCoords = True
        params_fb.useBasicKnowledge = False
        params_fb.useExpTorsionAnglePrefs = False
        params_fb.maxIterations = 500
        params_fb.pruneRmsThresh = rmsd_prune_thresh
        params_fb.numThreads = 0
        conf_ids = list(AllChem.EmbedMultipleConfs(mol_h, numConfs=num_generate, params=params_fb))
    if not conf_ids:
        # Fallback 2: classic distance-geometry single embed with random coordinates
        cid = AllChem.EmbedMolecule(mol_h, randomSeed=seed, useRandomCoords=True, maxAttempts=500)
        if cid >= 0:
            conf_ids = [cid]
    if not conf_ids:
        raise RuntimeError(f"RDKit failed to embed any conformers for SMILES: {smiles}")

    # Minimize with MMFF94s (fallback to UFF if parameters unavailable)
    mmff_props = AllChem.MMFFGetMoleculeProperties(mol_h, mmffVariant="MMFF94s")
    scored: list[tuple[float, int]] = []
    for cid in conf_ids:
        if mmff_props is not None:
            ff = AllChem.MMFFGetMoleculeForceField(mol_h, mmff_props, confId=cid)
            if ff is not None:
                ff.Minimize(maxIts=500)
                energy = float(ff.CalcEnergy())
            else:
                energy = float("nan")
        else:
            ff = AllChem.UFFGetMoleculeForceField(mol_h, confId=cid)
            if ff is not None:
                ff.Minimize(maxIts=500)
                energy = float(ff.CalcEnergy())
            else:
                energy = float("nan")
        scored.append((energy, cid))

    # Sort by energy (putting NaNs last)
    scored.sort(key=lambda x: (np.isnan(x[0]), x[0]))
    valid_energies = [e for e, _ in scored if not np.isnan(e)]
    e_min = valid_energies[0] if valid_energies else 0.0

    # Heavy-atom RMSD deduplication after minimization
    mol_no_h = Chem.RemoveHs(mol_h)
    kept: list[tuple[float, int]] = []
    for energy, cid in scored:
        if not np.isnan(energy) and (energy - e_min) > energy_window_kcal and len(kept) >= 1:
            continue
        is_dup = False
        for _, kept_cid in kept:
            try:
                rms = rdMolAlign.GetBestRMS(mol_no_h, mol_no_h, prbId=cid, refId=kept_cid)
            except Exception:
                rms = rdMolAlign.AlignMol(mol_no_h, mol_no_h, prbCid=cid, refCid=kept_cid)
            if rms < rmsd_prune_thresh:
                is_dup = True
                break
        if not is_dup:
            kept.append((energy, cid))
        if len(kept) >= max_keep:
            break

    symbols = [atom.GetSymbol() for atom in mol_h.GetAtoms()]
    ase_confs: list[Atoms] = []
    for rank, (energy, cid) in enumerate(kept):
        conf = mol_h.GetConformer(cid)
        positions = np.array(
            [[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z] for i in range(len(symbols))],
            dtype=float,
        )
        atoms = Atoms(symbols=symbols, positions=positions)
        atoms.info["smiles"] = smiles
        atoms.info["charge"] = charge
        atoms.info["spin"] = 1
        atoms.info["conf_id"] = rank
        if energy is not None and not np.isnan(energy):
            atoms.info["mmff_energy_kcal"] = float(energy)
        ase_confs.append(atoms)

    return ase_confs
