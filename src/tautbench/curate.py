"""Dataset download, validation, chemical motif annotation, and smoke-test curation.

Supports:
  1. Full dataset from choderalab/tautomer-data (`b3lyp_tautobase_subset.txt` + optional `results.csv`)
  2. Built-in 6-pair canonical smoke-test set (offline-ready, including 2-hydroxypyridine <-> 2-pyridone)
"""

from __future__ import annotations

import argparse
import re
import urllib.request
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from tautbench.drug_discovery import FDA_DRUG_TAUTOMER_PANEL, compute_medchem_descriptors

# Built-in canonical smoke-test pairs (well-established experimental aqueous dG values, kcal/mol)
# Convention: dG_exp = G(t2) - G(t1). Negative => t2 is favored in water.
CANONICAL_SMOKE_PAIRS: list[dict[str, Any]] = [
    {
        "pair_id": "smoke_2pyridone",
        "t1_smiles": "Oc1ccccn1",              # 2-hydroxypyridine (lactim, slightly favored in gas)
        "t2_smiles": "O=c1cccc[nH]1",          # 2-pyridone (lactam, strongly favored in water)
        "dg_exp_kcal": -3.9,
        "notes": "Classic gas-to-water tautomer inversion benchmark (lactam/lactim)",
    },
    {
        "pair_id": "smoke_4pyridone",
        "t1_smiles": "Oc1ccncc1",              # 4-hydroxypyridine
        "t2_smiles": "O=c1cc[nH]cc1",          # 4-pyridone
        "dg_exp_kcal": -4.5,
        "notes": "Long-range dipole lactam/lactim inversion in water",
    },
    {
        "pair_id": "smoke_2pyrimidone",
        "t1_smiles": "Oc1ncccn1",              # 2-hydroxypyrimidine
        "t2_smiles": "O=c1nccc[nH]1",          # 2-pyrimidone
        "dg_exp_kcal": -2.7,
        "notes": "Diazine lactam/lactim tautomerism",
    },
    {
        "pair_id": "smoke_acetylacetone",
        "t1_smiles": "CC(=O)CC(=O)C",          # diketo (favored in water: ~85%)
        "t2_smiles": "CC(=O)/C=C(/O)C",        # cis-enol (intramolecular H-bond, favored in gas)
        "dg_exp_kcal": 1.0,
        "notes": "Keto-enol with strong intramolecular H-bond; reverses between gas and water",
    },
    {
        "pair_id": "smoke_2hydroxyquinoline",
        "t1_smiles": "Oc1ccc2ccccc2n1",        # 2-hydroxyquinoline (SAMPLmol2)
        "t2_smiles": "O=c1ccc2ccccc2[nH]1",    # 2-quinolone
        "dg_exp_kcal": -6.1,
        "notes": "SAMPLmol2 fused-ring lactam/lactim",
    },
    {
        "pair_id": "smoke_123triazole",
        "t1_smiles": "c1cn[nH]n1",             # 1H-1,2,3-triazole
        "t2_smiles": "c1c[nH]nn1",             # 2H-1,2,3-triazole
        "dg_exp_kcal": 0.4,
        "notes": "Heteroaromatic N-H prototropic shift; 1H slightly favored in water, 2H in gas",
    },
]


def _download_file(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists() or dest.stat().st_size == 0:
        print(f"Downloading {url} -> {dest}")
        urllib.request.urlretrieve(url, dest)
    return dest


def _parse_tautobase_subset(path: Path) -> pd.DataFrame:
    """Parse choderalab/tautomer-data `b3lyp_tautobase_subset.txt` cleanly."""
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for idx, raw_line in enumerate(fh):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            parts = [p.strip() for p in line.split(",")]
            if idx == 0 and any(tok.lower() in {"name", "t1-smiles", "t1_smiles"} for tok in parts):
                continue
            if len(parts) < 4:
                continue
            try:
                dg_val = float(parts[3])
            except ValueError:
                continue
            rows.append(
                {
                    "pair_id": parts[0],
                    "t1_smiles": parts[1],
                    "t2_smiles": parts[2],
                    "dg_exp_kcal": dg_val,
                }
            )
    if not rows:
        raise ValueError(f"No valid tautomer pairs parsed from {path}")
    return pd.DataFrame(rows)


def _merge_chodera_dft_reference(df: pd.DataFrame, results_csv: Path) -> pd.DataFrame:
    """Attach precomputed B3LYP/aug-cc-pVTZ/SMD DFT & ANI-1ccx columns from choderalab `results.csv`.

    CRITICAL PER-ROW SIGN ALIGNMENT:
      `b3lyp_tautobase_subset.txt` preserves original Tautobase (t1, t2) order so `dg_exp_kcal`
      can be positive or negative. In contrast, `chodera_results.csv` reorders (tautomer1, tautomer2)
      per pair so its `exp` column is always positive (e.g., SAMPLmol2 = +6.1 vs -6.1).
      Therefore we align sign PER ROW by checking `ref_exp_check` against `dg_exp_kcal`!
    """
    if not results_csv.exists() or results_csv.stat().st_size == 0:
        return df

    raw = pd.read_csv(results_csv, header=[0, 1])
    flat_cols: list[str] = []
    for top, sub in raw.columns:
        t = "" if str(top).startswith("Unnamed:") else str(top).strip()
        s = "" if str(sub).startswith("Unnamed:") else str(sub).strip()
        flat_cols.append(f"{t}__{s}".strip("_"))
    raw.columns = flat_cols

    name_col = next((c for c in raw.columns if c.lower().startswith("name")), raw.columns[0])
    ref = pd.DataFrame({"pair_id": raw[name_col].astype(str).str.strip()})

    col_lookup = {
        "ref_exp_check": lambda c: c.lower().endswith("__exp") or c.lower() == "exp",
        "ref_b3lyp_smd_kcal": lambda c: "b3lyp/aug-cc-pvtz/smd__weighted" in c.lower(),
        "ref_b3lyp_smd_min_kcal": lambda c: "b3lyp/aug-cc-pvtz/smd__min" in c.lower(),
        "ref_ani1ccx_vac_kcal": lambda c: "rfe-ani1ccx__dg(theta)_{vac}" in c.lower(),
    }
    for out_col, matcher in col_lookup.items():
        match = next((c for c in raw.columns if matcher(c)), None)
        if match is not None:
            ref[out_col] = pd.to_numeric(raw[match], errors="coerce")

    ref = ref.drop_duplicates(subset=["pair_id"])
    merged = df.merge(ref, on="pair_id", how="left")

    # Align sign PER ROW so ref_exp_check matches the exact sign of dg_exp_kcal
    if "ref_exp_check" in merged.columns:
        sign_mult = pd.Series(1.0, index=merged.index)
        for idx, row in merged.iterrows():
            exp_main = row.get("dg_exp_kcal")
            exp_ref = row.get("ref_exp_check")
            if pd.notna(exp_main) and pd.notna(exp_ref) and exp_main != 0 and exp_ref != 0:
                if (exp_main * exp_ref) < 0:
                    sign_mult.at[idx] = -1.0
        for col in ("ref_b3lyp_smd_kcal", "ref_b3lyp_smd_min_kcal", "ref_ani1ccx_vac_kcal"):
            if col in merged.columns:
                merged[col] = merged[col] * sign_mult
        merged = merged.drop(columns=["ref_exp_check"])

    return merged


def _classify_tautomer_motif(mol1: Any, mol2: Any) -> str:
    """Assign a chemically meaningful tautomer class label using RDKit SMARTS."""
    from rdkit import Chem

    def has_smarts(mol: Any, smarts: str) -> bool:
        patt = Chem.MolFromSmarts(smarts)
        return patt is not None and mol.HasSubstructMatch(patt)

    def has_zwitterion(mol: Any) -> bool:
        charges = [a.GetFormalCharge() for a in mol.GetAtoms()]
        return any(c > 0 for c in charges) and any(c < 0 for c in charges)

    # 1. Formal charges or zwitterions
    c1 = Chem.GetFormalCharge(mol1)
    c2 = Chem.GetFormalCharge(mol2)
    if c1 != 0 or c2 != 0 or has_zwitterion(mol1) or has_zwitterion(mol2):
        return "charged_or_zwitterion"

    # 2. Lactam / lactim (aromatic hydroxy-azine <-> pyridone/pyrimidone/quinolone)
    amide_like = "[#6](=[O,S])[#7;H1,H2]"
    imidic_like = "[#6]([O,S;H1])=[#7;H0]"
    aro_lactam = "[c](=[O,S])[nH]"
    aro_lactim = "[c]([O,S;H1]):[n;H0]"
    is_lactam_pair = (
        (has_smarts(mol1, aro_lactim) and has_smarts(mol2, aro_lactam))
        or (has_smarts(mol2, aro_lactim) and has_smarts(mol1, aro_lactam))
        or (has_smarts(mol1, imidic_like) and has_smarts(mol2, amide_like))
        or (has_smarts(mol2, imidic_like) and has_smarts(mol1, amide_like))
    )
    if is_lactam_pair:
        return "lactam_lactim"

    # 3. Keto / enol
    keto = "[#6;X3](=O)[#6;X4;H1,H2,H3]"
    enol = "[#6]=[#6][O;H1]"
    if (has_smarts(mol1, keto) and has_smarts(mol2, enol)) or (
        has_smarts(mol2, keto) and has_smarts(mol1, enol)
    ):
        return "keto_enol"

    # 4. Amino-heterocycle / imino-heterocycle (imine-enamine)
    amine_aro = "[c][N;H2,H1]"
    imine_exocyclic = "[#6]=[N;H1]"
    if (has_smarts(mol1, amine_aro) and has_smarts(mol2, imine_exocyclic)) or (
        has_smarts(mol2, amine_aro) and has_smarts(mol1, imine_exocyclic)
    ):
        return "amine_imine"

    # 5. Heteroaromatic N-H prototropic shift (both have aromatic [nH] and same ring count)
    if has_smarts(mol1, "[nH]") and has_smarts(mol2, "[nH]"):
        return "heteroaromatic_NH"

    # 6. Ring-chain tautomerism
    if mol1.GetRingInfo().NumRings() != mol2.GetRingInfo().NumRings():
        return "ring_chain"

    return "other"


def validate_and_annotate(df: pd.DataFrame) -> pd.DataFrame:
    """Validate stoichiometry, charge neutrality/consistency, and add RDKit descriptors."""
    from rdkit import Chem
    from rdkit.Chem import Descriptors, rdMolDescriptors

    records: list[dict[str, Any]] = []
    skipped = 0

    for row in df.to_dict(orient="records"):
        m1 = Chem.MolFromSmiles(row["t1_smiles"])
        m2 = Chem.MolFromSmiles(row["t2_smiles"])
        if m1 is None or m2 is None:
            skipped += 1
            continue

        f1 = rdMolDescriptors.CalcMolFormula(m1)
        f2 = rdMolDescriptors.CalcMolFormula(m2)
        q1 = Chem.GetFormalCharge(m1)
        q2 = Chem.GetFormalCharge(m2)
        if f1 != f2 or q1 != q2:
            skipped += 1
            continue

        # Canonicalize SMILES (preserving stereochemistry)
        row["t1_smiles_canon"] = Chem.MolToSmiles(m1, canonical=True)
        row["t2_smiles_canon"] = Chem.MolToSmiles(m2, canonical=True)
        row["formula"] = f1
        row["charge"] = int(q1)
        row["n_heavy_atoms"] = int(m1.GetNumHeavyAtoms())
        row["n_rotatable_bonds"] = int(
            max(rdMolDescriptors.CalcNumRotatableBonds(m1), rdMolDescriptors.CalcNumRotatableBonds(m2))
        )
        row["mol_wt"] = float(Descriptors.MolWt(m1))
        row["tautomer_class"] = _classify_tautomer_motif(m1, m2)
        row["elements"] = ",".join(sorted({a.GetSymbol() for a in Chem.AddHs(m1).GetAtoms()}))
        row.update(compute_medchem_descriptors(row["t1_smiles_canon"], row["t2_smiles_canon"]))
        records.append(row)

    out = pd.DataFrame(records).drop_duplicates(subset=["t1_smiles_canon", "t2_smiles_canon"])
    if skipped > 0:
        print(f"Filtered out {skipped} invalid or mismatched stoichiometry/charge pairs.")
    return out.reset_index(drop=True)


def curate_dataset(
    config_path: Path,
    smoke: bool = False,
    drugs: bool = False,
    max_pairs: int | None = None,
) -> pd.DataFrame:
    """Download/load, validate, annotate, and persist the curated benchmark table."""
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    data_cfg = cfg["data"]
    root = config_path.resolve().parent.parent

    if smoke:
        df = pd.DataFrame(CANONICAL_SMOKE_PAIRS)
        out_csv = root / "data/curated/smoke_pairs.csv"
        out_parquet = root / "data/curated/smoke_pairs.parquet"
    elif drugs:
        df = pd.DataFrame(FDA_DRUG_TAUTOMER_PANEL)
        out_csv = root / "data/curated/fda_drug_tautomers.csv"
        out_parquet = root / "data/curated/fda_drug_tautomers.parquet"
    else:
        raw_dir = root / data_cfg["raw_dir"]
        subset_path = _download_file(
            data_cfg["tautobase_subset_url"],
            raw_dir / "b3lyp_tautobase_subset.txt",
        )
        df = _parse_tautobase_subset(subset_path)

        # Optionally download Chodera lab precomputed DFT/ANI results table
        try:
            results_path = _download_file(
                data_cfg["chodera_results_url"],
                raw_dir / "chodera_results.csv",
            )
            df = _merge_chodera_dft_reference(df, results_path)
        except Exception as exc:
            print(f"Warning: could not fetch/merge chodera_results.csv ({exc}); continuing without it.")

        out_csv = root / data_cfg["curated_csv"]
        out_parquet = root / data_cfg["curated_parquet"]

    annotated = validate_and_annotate(df)
    if max_pairs is not None and len(annotated) > max_pairs:
        annotated = annotated.iloc[:max_pairs].copy()

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    annotated.to_csv(out_csv, index=False)
    annotated.to_parquet(out_parquet, index=False)

    print(f"\nSaved {len(annotated)} curated tautomer pairs to:\n  - {out_csv}\n  - {out_parquet}")
    print("\nTautomer class breakdown:")
    print(annotated["tautomer_class"].value_counts().to_string())
    return annotated


def main() -> None:
    parser = argparse.ArgumentParser(description="Curate tautomer benchmark dataset.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/benchmark.yaml"),
        help="Path to benchmark YAML config.",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Build the offline 6-pair canonical smoke-test dataset instead of downloading.",
    )
    parser.add_argument(
        "--drugs",
        action="store_true",
        help="Build the curated FDA-approved drug & MedChem tautomer case-study panel.",
    )
    parser.add_argument(
        "--max-pairs",
        type=int,
        default=None,
        help="Optional cap on number of pairs to include.",
    )
    args = parser.parse_args()
    curate_dataset(args.config, smoke=args.smoke, drugs=args.drugs, max_pairs=args.max_pairs)


if __name__ == "__main__":
    main()
