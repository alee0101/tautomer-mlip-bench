"""End-to-end benchmark runner with per-pair checkpoint/resume and geometry caching.

Workflow:
  1. Stage `xtb` (also produces `mmff` baseline):
       Generates RDKit ETKDGv3 conformers, optimizes with GFN2-xTB(ALPB=water),
       computes gas-phase SP for exact vertical dG_solv, and saves optimized
       conformers to `results/geometries/<pair_id>_{t1,t2}.extxyz`.
  2. Stage `mace_off` / `aimnet2`:
       Loads the cached xTB(ALPB) conformers for apples-to-apples scoring:
         - Single-point (`*_gas_sp`) + hybrid (`*_alpb_sp`)
         - Optional full MLIP relaxation (`--relax`) with automatic covalent
           connectivity / proton-transfer detection (`*_gas_opt`, `*_alpb_opt`).
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import pandas as pd
import yaml
from ase import Atoms
from ase.io import read as ase_read
from ase.io import write as ase_write
from tqdm import tqdm

from tautbench.calculators import (
    ASEMLIPRunner,
    XTBRunner,
    build_aimnet2_runner,
    build_mace_off_runner,
)
from tautbench.conformers import generate_conformers_ase
from tautbench.thermo import combine_gas_and_solvation, compute_tautomer_dg


def _save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)


def _geom_paths(results_dir: Path, pair_id: str) -> tuple[Path, Path]:
    gdir = results_dir / "geometries"
    gdir.mkdir(parents=True, exist_ok=True)
    return gdir / f"{pair_id}_t1.extxyz", gdir / f"{pair_id}_t2.extxyz"


def _run_xtb_for_pair(
    row: dict[str, Any],
    cfg: dict[str, Any],
    results_dir: Path,
    overwrite: bool = False,
) -> dict[str, Any]:
    pair_id = str(row["pair_id"])
    ckpt_path = results_dir / "raw" / "xtb" / f"{pair_id}.json"
    t1_xyz, t2_xyz = _geom_paths(results_dir, pair_id)

    if ckpt_path.exists() and t1_xyz.exists() and t2_xyz.exists() and not overwrite:
        return json.loads(ckpt_path.read_text(encoding="utf-8"))

    t_start = time.perf_counter()
    conf_cfg = cfg["conformers"]
    xtb_cfg = cfg["xtb"]
    temp_k = float(cfg["temperature_K"])

    runner = XTBRunner(
        gfn_version=int(xtb_cfg["gfn_version"]),
        solvent=str(xtb_cfg["solvent"]),
        solvation_model=str(xtb_cfg["solvation_model"]),
        opt_level=str(xtb_cfg["opt_level"]),
        threads=int(xtb_cfg["threads"]),
        stacksize=str(xtb_cfg["stacksize"]),
    )

    out: dict[str, Any] = {
        "pair_id": pair_id,
        "dg_exp_kcal": float(row["dg_exp_kcal"]),
        "tautomer_class": row.get("tautomer_class", "unknown"),
        "charge": int(row.get("charge", 0)),
        "t1_confs": [],
        "t2_confs": [],
    }

    for label, smi_key, xyz_path in (
        ("t1", "t1_smiles_canon", t1_xyz),
        ("t2", "t2_smiles_canon", t2_xyz),
    ):
        smiles = row.get(smi_key) or row[f"{label}_smiles"]
        try:
            confs = generate_conformers_ase(
                smiles=smiles,
                num_generate=int(conf_cfg["num_generate"]),
                rmsd_prune_thresh=float(conf_cfg["rmsd_prune_thresh"]),
                max_keep=int(conf_cfg["max_keep"]),
                energy_window_kcal=float(conf_cfg["energy_window_kcal"]),
                seed=int(cfg["random_seed"]),
            )
        except Exception as exc:
            out["error"] = f"{label} conformer generation failed: {type(exc).__name__}: {exc}"
            out["wall_time_s"] = round(time.perf_counter() - t_start, 4)
            _save_json(ckpt_path, out)
            return out

        opt_geoms: list[Atoms] = []
        conf_records: list[dict[str, Any]] = []
        for idx, atoms in enumerate(confs):
            res = runner.evaluate_conformer(atoms, optimize=True)
            alpb = res["xtb_alpb"]
            gas = res["xtb_gas_sp"]
            geom = alpb.atoms_opt if alpb.atoms_opt is not None else atoms
            geom.info["conf_id"] = idx
            if alpb.energy_kcal is not None:
                geom.info["xtb_alpb_kcal"] = float(alpb.energy_kcal)
            if gas.energy_kcal is not None:
                geom.info["xtb_gas_kcal"] = float(gas.energy_kcal)
            if alpb.solv_energy_kcal is not None:
                geom.info["xtb_dG_solv_kcal"] = float(alpb.solv_energy_kcal)
            opt_geoms.append(geom)

            conf_records.append(
                {
                    "conf_id": idx,
                    "mmff_kcal": atoms.info.get("mmff_energy_kcal"),
                    "xtb_alpb_kcal": alpb.energy_kcal,
                    "xtb_gas_kcal": gas.energy_kcal,
                    "xtb_dG_solv_kcal": alpb.solv_energy_kcal,
                    "converged": alpb.converged and gas.converged,
                    "connectivity_preserved": alpb.connectivity_preserved,
                    "n_changed_bonds": alpb.n_changed_bonds,
                    "wall_time_s": round(alpb.wall_time_s + gas.wall_time_s, 4),
                    "error": alpb.error or gas.error,
                }
            )

        ase_write(xyz_path, opt_geoms, format="extxyz")
        out[f"{label}_confs"] = conf_records

    # Aggregate Boltzmann dG for MMFF, GFN2-xTB (gas), and GFN2-xTB (ALPB)
    def _valid(confs: list[dict[str, Any]], key: str) -> list[float]:
        return [
            float(c[key])
            for c in confs
            if c.get("connectivity_preserved", True) and c.get(key) is not None
        ]

    out["dg_mmff_kcal"] = compute_tautomer_dg(
        [float(c["mmff_kcal"]) for c in out["t1_confs"] if c.get("mmff_kcal") is not None],
        [float(c["mmff_kcal"]) for c in out["t2_confs"] if c.get("mmff_kcal") is not None],
        temperature_k=temp_k,
    )
    out["dg_xtb_gas_kcal"] = compute_tautomer_dg(
        _valid(out["t1_confs"], "xtb_gas_kcal"),
        _valid(out["t2_confs"], "xtb_gas_kcal"),
        temperature_k=temp_k,
    )
    out["dg_xtb_alpb_kcal"] = compute_tautomer_dg(
        _valid(out["t1_confs"], "xtb_alpb_kcal"),
        _valid(out["t2_confs"], "xtb_alpb_kcal"),
        temperature_k=temp_k,
    )
    out["n_broken_confs"] = sum(
        1 for c in (out["t1_confs"] + out["t2_confs"]) if not c.get("connectivity_preserved", True)
    )
    out["wall_time_s"] = round(time.perf_counter() - t_start, 4)

    _save_json(ckpt_path, out)
    return out


def _run_mlip_for_pair(
    row: dict[str, Any],
    method_key: str,
    runner: ASEMLIPRunner,
    cfg: dict[str, Any],
    results_dir: Path,
    relax: bool = False,
    overwrite: bool = False,
) -> dict[str, Any]:
    pair_id = str(row["pair_id"])
    tag = f"{method_key}_opt" if relax else f"{method_key}_sp"
    ckpt_path = results_dir / "raw" / tag / f"{pair_id}.json"
    if ckpt_path.exists() and not overwrite:
        return json.loads(ckpt_path.read_text(encoding="utf-8"))

    t1_xyz, t2_xyz = _geom_paths(results_dir, pair_id)
    if not (t1_xyz.exists() and t2_xyz.exists()):
        out_skip = {
            "pair_id": pair_id,
            "method": tag,
            "dg_exp_kcal": float(row["dg_exp_kcal"]),
            "error": "Skipped: missing cached xTB geometries (upstream embed/xTB failed).",
            "wall_time_s": 0.0,
        }
        _save_json(ckpt_path, out_skip)
        return out_skip

    t_start = time.perf_counter()
    temp_k = float(cfg["temperature_K"])
    out: dict[str, Any] = {
        "pair_id": pair_id,
        "method": tag,
        "dg_exp_kcal": float(row["dg_exp_kcal"]),
        "t1_confs": [],
        "t2_confs": [],
    }

    for label, xyz_path in (("t1", t1_xyz), ("t2", t2_xyz)):
        confs = ase_read(xyz_path, index=":", format="extxyz")
        if isinstance(confs, Atoms):
            confs = [confs]

        records: list[dict[str, Any]] = []
        for idx, atoms in enumerate(confs):
            res = runner.evaluate_conformer(atoms, optimize=relax)
            dg_solv_raw = atoms.info.get("xtb_dG_solv_kcal")
            try:
                dg_solv = None if dg_solv_raw is None else float(dg_solv_raw)
            except (TypeError, ValueError):
                dg_solv = None
            rec = res.to_metadata_dict()
            rec["conf_id"] = idx
            rec["xtb_dG_solv_kcal"] = dg_solv
            records.append(rec)
        out[f"{label}_confs"] = records

    # Gas-phase MLIP dG and Hybrid MLIP + xTB-ALPB dG
    def _extract_valid(confs: list[dict[str, Any]]) -> tuple[list[float], list[float]]:
        gas_e: list[float] = []
        solv_c: list[float] = []
        for c in confs:
            if not c.get("connectivity_preserved", True):
                continue
            if c.get("energy_kcal") is None:
                continue
            gas_e.append(float(c["energy_kcal"]))
            solv_c.append(
                float("nan") if c.get("xtb_dG_solv_kcal") is None else float(c["xtb_dG_solv_kcal"])
            )
        return gas_e, solv_c

    t1_gas, t1_solv = _extract_valid(out["t1_confs"])
    t2_gas, t2_solv = _extract_valid(out["t2_confs"])

    out[f"dg_{tag}_gas_kcal"] = compute_tautomer_dg(t1_gas, t2_gas, temperature_k=temp_k)
    t1_hyb = combine_gas_and_solvation(t1_gas, t1_solv)
    t2_hyb = combine_gas_and_solvation(t2_gas, t2_solv)
    out[f"dg_{tag}_alpb_kcal"] = compute_tautomer_dg(t1_hyb, t2_hyb, temperature_k=temp_k)
    out["n_broken_confs"] = sum(
        1 for c in (out["t1_confs"] + out["t2_confs"]) if not c.get("connectivity_preserved", True)
    )
    out["wall_time_s"] = round(time.perf_counter() - t_start, 4)

    _save_json(ckpt_path, out)
    return out


def aggregate_summary_table(
    dataset_df: pd.DataFrame,
    results_dir: Path,
) -> pd.DataFrame:
    """Merge all completed per-pair JSON checkpoints into a unified summary table."""
    summary = dataset_df.copy()
    raw_dir = results_dir / "raw"
    if not raw_dir.exists():
        return summary

    for method_dir in sorted(p for p in raw_dir.iterdir() if p.is_dir()):
        method_name = method_dir.name
        rows: list[dict[str, Any]] = []
        for fp in sorted(method_dir.glob("*.json")):
            data = json.loads(fp.read_text(encoding="utf-8"))
            entry: dict[str, Any] = {"pair_id": str(data["pair_id"])}
            for k, v in data.items():
                if k.startswith("dg_") and k != "dg_exp_kcal":
                    entry[k] = v
            entry[f"time_{method_name}_s"] = data.get("wall_time_s")
            entry[f"broken_{method_name}"] = data.get("n_broken_confs", 0)
            rows.append(entry)
        if rows:
            mdf = pd.DataFrame(rows)
            summary = summary.merge(mdf, on="pair_id", how="left")

    out_csv = results_dir / "benchmark_summary.csv"
    out_parquet = results_dir / "benchmark_summary.parquet"
    summary.to_csv(out_csv, index=False)
    summary.to_parquet(out_parquet, index=False)
    print(f"Wrote aggregated benchmark summary ({len(summary)} pairs) -> {out_csv}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run tautomer benchmark calculations.")
    parser.add_argument("--config", type=Path, default=Path("configs/benchmark.yaml"))
    parser.add_argument("--dataset", type=Path, default=None, help="Curated CSV/Parquet dataset.")
    parser.add_argument(
        "--methods",
        type=str,
        default="xtb",
        help="Comma-separated methods to run: xtb, mace_off, aimnet2",
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--relax",
        action="store_true",
        help="Also perform LBFGS geometry relaxation for MLIPs (default: single-point on xTB-ALPB geoms).",
    )
    parser.add_argument("--workers", type=int, default=1, help="Parallel workers for CPU xTB stage.")
    parser.add_argument("--limit", type=int, default=None, help="Run only first N pairs (debugging).")
    parser.add_argument("--overwrite", action="store_true", help="Recompute existing checkpoints.")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    root = args.config.resolve().parent.parent
    dataset_path = args.dataset or (root / cfg["data"]["curated_csv"])
    results_dir = args.output_dir or (root / cfg["evaluation"]["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)

    df = (
        pd.read_parquet(dataset_path)
        if dataset_path.suffix == ".parquet"
        else pd.read_csv(dataset_path)
    )
    if args.limit is not None:
        df = df.iloc[: args.limit].copy()

    methods = [m.strip().lower() for m in args.methods.split(",") if m.strip()]
    records = df.to_dict(orient="records")

    for method in methods:
        print(f"\n=== Running stage: {method} ({len(records)} pairs) ===")
        if method == "xtb":
            if args.workers > 1:
                with ProcessPoolExecutor(max_workers=args.workers) as pool:
                    futs = [
                        pool.submit(_run_xtb_for_pair, row, cfg, results_dir, args.overwrite)
                        for row in records
                    ]
                    for fut in tqdm(as_completed(futs), total=len(futs), desc="xtb"):
                        fut.result()
            else:
                for row in tqdm(records, desc="xtb"):
                    _run_xtb_for_pair(row, cfg, results_dir, args.overwrite)
        elif method == "mace_off":
            mlip_cfg = cfg["mlip"]
            runner = build_mace_off_runner(
                model=str(mlip_cfg["mace_model"]),
                device=str(mlip_cfg["device"]),
                default_dtype=str(mlip_cfg["mace_dtype"]),
                opt_fmax=float(mlip_cfg["opt_fmax"]),
                opt_max_steps=int(mlip_cfg["opt_max_steps"]),
            )
            for row in tqdm(records, desc=f"mace_off({'opt' if args.relax else 'sp'})"):
                _run_mlip_for_pair(
                    row, "mace_off", runner, cfg, results_dir, relax=args.relax, overwrite=args.overwrite
                )
        elif method == "aimnet2":
            mlip_cfg = cfg["mlip"]
            runner = build_aimnet2_runner(
                model=str(mlip_cfg["aimnet_model"]),
                device=str(mlip_cfg["device"]),
                opt_fmax=float(mlip_cfg["opt_fmax"]),
                opt_max_steps=int(mlip_cfg["opt_max_steps"]),
            )
            for row in tqdm(records, desc=f"aimnet2({'opt' if args.relax else 'sp'})"):
                _run_mlip_for_pair(
                    row, "aimnet2", runner, cfg, results_dir, relax=args.relax, overwrite=args.overwrite
                )
        else:
            raise ValueError(f"Unknown method: {method}. Expected xtb, mace_off, or aimnet2.")

    aggregate_summary_table(df, results_dir)


if __name__ == "__main__":
    main()
