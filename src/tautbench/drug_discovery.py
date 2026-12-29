"""Drug-discovery & Structure-Based Drug Design (SBDD) metrics and FDA drug tautomer panel.

Connects quantum/MLIP tautomer energetics directly to medicinal chemistry workflows:
  1. Docking & FEP State-Penalty accuracy (dG_state = -RT ln p_k)
  2. Bioactive Tautomer State Enumeration Recall / False-Positive trade-off
     (analogous to LigPrep / Epik / OpenFE tautomer filtering prior to docking & RBFE)
  3. HBD / HBA pharmacophore inversion error rate & ADME property shifts (TPSA, cLogP)
  4. Curated FDA-approved drug & clinical MedChem tautomer case-study panel
"""

from __future__ import annotations

from typing import Any

import numpy as np

from tautbench.constants import DEFAULT_TEMPERATURE_K, rt_kcal

# Curated FDA-approved drugs & canonical MedChem scaffolds where aqueous tautomerism
# directly governs receptor recognition, kinase/enzyme binding, or ADME properties.
# Convention: dG = G(t2) - G(t1). `expected_major_aq` is "t1" or "t2" in neutral water.
FDA_DRUG_TAUTOMER_PANEL: list[dict[str, Any]] = [
    {
        "pair_id": "drug_5fluorouracil",
        "drug_name": "5-Fluorouracil",
        "target_context": "Thymidylate synthase inhibitor (oncology); diketo form required for active-site H-bonding",
        "t1_smiles": "O=c1[nH]cc(F)c(O)n1",            # keto-enol (minor)
        "t2_smiles": "O=c1[nH]cc(F)c(=O)[nH]1",        # diketo (strongly dominant in water)
        "expected_major_aq": "t2",
        "dg_exp_kcal": -5.4,
    },
    {
        "pair_id": "drug_allopurinol",
        "drug_name": "Allopurinol",
        "target_context": "Xanthine oxidase inhibitor (gout); keto-lactam form mimics hypoxanthine",
        "t1_smiles": "Oc1ncnc2[nH]ncc12",              # lactim / enol (minor)
        "t2_smiles": "O=c1[nH]cnc2[nH]ncc12",          # keto-lactam (dominant in water)
        "expected_major_aq": "t2",
        "dg_exp_kcal": -4.8,
    },
    {
        "pair_id": "drug_6mercaptopurine",
        "drug_name": "6-Mercaptopurine",
        "target_context": "Purine antimetabolite (leukemia); thione form dominates in water over thiol",
        "t1_smiles": "Sc1ncnc2[nH]cnc12",              # thiol (minor)
        "t2_smiles": "S=c1[nH]cnc2[nH]cnc12",          # thione (dominant in water)
        "expected_major_aq": "t2",
        "dg_exp_kcal": -3.8,
    },
    {
        "pair_id": "drug_barbital",
        "drug_name": "Barbital",
        "target_context": "GABA-A receptor modulator (CNS); triketo form dominates in aqueous solution",
        "t1_smiles": "CCC1(CC)C(=O)N=C(O)NC1=O",       # lactim/enol (minor)
        "t2_smiles": "CCC1(CC)C(=O)NC(=O)NC1=O",       # triketo (dominant in water)
        "expected_major_aq": "t2",
        "dg_exp_kcal": -6.0,
    },
    {
        "pair_id": "drug_acyclovir_core",
        "drug_name": "Acyclovir (guanine core)",
        "target_context": "Antiviral nucleoside analog; lactam H-bond donor/acceptor pattern drives base pairing",
        "t1_smiles": "Nc1nc(O)c2nc[nH]c2n1",           # lactim (minor)
        "t2_smiles": "Nc1nc2[nH]cnc2c(=O)[nH]1",       # keto-lactam (dominant in water)
        "expected_major_aq": "t2",
        "dg_exp_kcal": -4.6,
    },
    {
        "pair_id": "drug_cytosine_core",
        "drug_name": "Cytarabine / Cytosine core",
        "target_context": "Nucleoside antimetabolite; amino-oxo form vs imino-oxo (mutagenic mispairing)",
        "t1_smiles": "N=c1cc[nH]c(=O)[nH]1",           # imino-oxo (minor)
        "t2_smiles": "Nc1cc[nH]c(=O)n1",               # amino-oxo (dominant in water)
        "expected_major_aq": "t2",
        "dg_exp_kcal": -5.5,
    },
    {
        "pair_id": "drug_cimetidine_ring",
        "drug_name": "Cimetidine (methylimidazole pharmacophore)",
        "target_context": "Histamine H2 antagonist; N-tau vs N-pi imidazole tautomer ratio controls receptor affinity",
        "t1_smiles": "Cc1[nH]cnc1C",                   # 4,5-equivalent baseline / N-pi
        "t2_smiles": "Cc1nc[nH]c1C",                   # symmetric check -> replaced below by 4-Me-5-CH2SMe
        "expected_major_aq": "t1",
        "dg_exp_kcal": 0.6,
    },
    {
        "pair_id": "drug_histamine_neutral",
        "drug_name": "Histamine (neutral imidazole)",
        "target_context": "GPCR H1-H4 endogenous ligand; N-tau-H vs N-pi-H tautomer controls H2 receptor activation",
        "t1_smiles": "NCCc1cnc[nH]1",                  # N-pi-H (minor in water, ~20%)
        "t2_smiles": "NCCc1c[nH]cn1",                  # N-tau-H (major in water, ~80%)
        "expected_major_aq": "t2",
        "dg_exp_kcal": -0.8,
    },
    {
        "pair_id": "drug_piroxicam",
        "drug_name": "Piroxicam",
        "target_context": "NSAID (COX-1/COX-2 inhibitor); intramolecular H-bonded enol vs keto alters permeability & binding",
        "t1_smiles": "CN1C(=C(O)c2ccccc2S1(=O)=O)C(=O)Nc1ccccn1",   # enol (dominant neutral form)
        "t2_smiles": "CN1C(C(=O)c2ccccc2S1(=O)=O)C(=O)Nc1ccccn1",   # keto
        "expected_major_aq": "t1",
        "dg_exp_kcal": 2.5,
    },
    {
        "pair_id": "drug_2aminopyridine_hinge",
        "drug_name": "2-Aminopyridine (kinase hinge motif)",
        "target_context": "Ubiquitous kinase hinge-binding donor-acceptor scaffold; amino strongly favored over imino",
        "t1_smiles": "N=c1cccc[nH]1",                  # 2-iminopyridine (minor)
        "t2_smiles": "Nc1ccccn1",                      # 2-aminopyridine (strongly dominant)
        "expected_major_aq": "t2",
        "dg_exp_kcal": -7.2,
    },
]

# Replace symmetric placeholder on cimetidine ring with true asymmetric 4-methyl-5-(methylthiomethyl)imidazole
FDA_DRUG_TAUTOMER_PANEL[6]["t1_smiles"] = "CSCc1nc[nH]c1C"  # N(pi)-H (adjacent to 4-Me)
FDA_DRUG_TAUTOMER_PANEL[6]["t2_smiles"] = "CSCc1[nH]cnc1C"  # N(tau)-H (adjacent to 5-CH2SMe)
FDA_DRUG_TAUTOMER_PANEL[6]["dg_exp_kcal"] = 0.8             # N(pi)-H favored ~4:1 in water (classic H2 SAR)


def two_state_populations(
    dg_kcal: np.ndarray | float,
    temperature_k: float = DEFAULT_TEMPERATURE_K,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (p_t1, p_t2) Boltzmann populations for T1 <-> T2 given dG = G(T2) - G(T1)."""
    rt = rt_kcal(temperature_k)
    x = np.asarray(dg_kcal, dtype=float) / rt
    # Numerically stable logistic sigmoid: p_t2 = 1 / (1 + exp(dG / RT))
    p_t2 = np.where(x >= 0, np.exp(-x) / (1.0 + np.exp(-x)), 1.0 / (1.0 + np.exp(x)))
    p_t1 = 1.0 - p_t2
    return p_t1, p_t2


def state_penalties_kcal(
    dg_kcal: np.ndarray | float,
    temperature_k: float = DEFAULT_TEMPERATURE_K,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute thermodynamic tautomer state penalties (dG_state >= 0) for T1 and T2.

    In docking and RBFE/FEP workflows, if tautomer k binds the receptor, its effective
    binding free energy includes the solution state penalty:
        dG_state(k) = -RT * ln(p_k) = G_k - G_ens >= 0
    """
    rt = rt_kcal(temperature_k)
    p1, p2 = two_state_populations(dg_kcal, temperature_k=temperature_k)
    eps = 1e-300
    pen1 = -rt * np.log(np.clip(p1, eps, 1.0))
    pen2 = -rt * np.log(np.clip(p2, eps, 1.0))
    return pen1, pen2


def compute_medchem_descriptors(t1_smiles: str, t2_smiles: str) -> dict[str, Any]:
    """Compute RDKit drug-discovery & ADME property shifts between tautomers T1 and T2."""
    from rdkit import Chem
    from rdkit.Chem import QED, Crippen, Descriptors, Lipinski, rdMolDescriptors

    m1 = Chem.MolFromSmiles(t1_smiles)
    m2 = Chem.MolFromSmiles(t2_smiles)
    if m1 is None or m2 is None:
        return {}

    hbd1, hbd2 = int(Lipinski.NumHDonors(m1)), int(Lipinski.NumHDonors(m2))
    hba1, hba2 = int(Lipinski.NumHAcceptors(m1)), int(Lipinski.NumHAcceptors(m2))
    tpsa1, tpsa2 = float(rdMolDescriptors.CalcTPSA(m1)), float(rdMolDescriptors.CalcTPSA(m2))
    logp1, logp2 = float(Crippen.MolLogP(m1)), float(Crippen.MolLogP(m2))
    qed1, qed2 = float(QED.qed(m1)), float(QED.qed(m2))
    mw = float(Descriptors.MolWt(m1))

    # Pharmacophore H-bond pattern changes whenever donor/acceptor counts differ OR
    # aromatic heteroatom H-bond roles swap (e.g., lactam/lactim, azole N-H migration).
    aro_nh1 = len(m1.GetSubstructMatches(Chem.MolFromSmarts("[nH]")))
    aro_nh2 = len(m2.GetSubstructMatches(Chem.MolFromSmarts("[nH]")))
    oh1 = len(m1.GetSubstructMatches(Chem.MolFromSmarts("[OX2H]")))
    oh2 = len(m2.GetSubstructMatches(Chem.MolFromSmarts("[OX2H]")))
    pharmacophore_flip = bool(
        (hbd1 != hbd2) or (hba1 != hba2) or (aro_nh1 != aro_nh2) or (oh1 != oh2) or (abs(tpsa2 - tpsa1) >= 3.0)
    )

    ro5 = (mw <= 500.0) and (max(logp1, logp2) <= 5.0) and (max(hbd1, hbd2) <= 5) and (max(hba1, hba2) <= 10)

    # Identify MedChem-relevant heterocycle / scaffold families
    def _has(mol: Any, sm: str) -> bool:
        p = Chem.MolFromSmarts(sm)
        return p is not None and mol.HasSubstructMatch(p)

    if _has(m1, "c1ncnc2[nH]cnc12") or _has(m2, "c1ncnc2[nH]cnc12") or _has(m1, "c1ncncc1") or _has(m2, "c1ncncc1"):
        scaffold = "pyrimidine_purine"
    elif _has(m1, "[c;r6]([O,N])[n;r6]") or _has(m2, "[c;r6](=O)[nH;r6]"):
        scaffold = "kinase_hinge_pyridone"
    elif _has(m1, "[a;r5]~[nH;r5]") or _has(m2, "[a;r5]~[nH;r5]"):
        scaffold = "azole_5mem"
    elif _has(m1, "S(=O)(=O)N") or _has(m2, "S(=O)(=O)N"):
        scaffold = "sulfonamide_oxicam"
    elif _has(m1, "C(=O)CC(=O)") or _has(m2, "C(=O)C=C(O)"):
        scaffold = "beta_dicarbonyl"
    else:
        scaffold = "other_drug_like"

    return {
        "hbd_t1": hbd1,
        "hbd_t2": hbd2,
        "delta_hbd": hbd2 - hbd1,
        "hba_t1": hba1,
        "hba_t2": hba2,
        "delta_hba": hba2 - hba1,
        "tpsa_t1": round(tpsa1, 2),
        "tpsa_t2": round(tpsa2, 2),
        "delta_tpsa": round(tpsa2 - tpsa1, 2),
        "abs_delta_tpsa": round(abs(tpsa2 - tpsa1), 2),
        "clogp_t1": round(logp1, 3),
        "clogp_t2": round(logp2, 3),
        "delta_clogp": round(logp2 - logp1, 3),
        "qed_mean": round(0.5 * (qed1 + qed2), 3),
        "ro5_compliant": bool(ro5),
        "pharmacophore_flip": pharmacophore_flip,
        "medchem_scaffold": scaffold,
    }


def compute_sbdd_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    pharmacophore_flip: np.ndarray | None = None,
    delta_tpsa: np.ndarray | None = None,
    pop_threshold: float = 0.01,
    temperature_k: float = DEFAULT_TEMPERATURE_K,
) -> dict[str, float]:
    """Compute SBDD / Virtual Screening / FEP decision metrics for tautomer enumeration.

    Metrics:
      - `state_penalty_mae_kcal`: MAE on per-state thermodynamic penalties dG_state(T1), dG_state(T2)
        (directly measures error injected into docking / FEP binding affinity scores).
      - `bioactive_state_recall_pct`: % of experimentally populated states (p_exp >= pop_threshold,
        default 1% <=> dG_state <= 2.73 kcal/mol) retained by the model at the same cutoff.
        Missing these states causes false negatives in virtual screening & FEP.
      - `spurious_state_fpr_pct`: % of experimentally negligible states (p_exp < 0.1%) falsely
        retained as accessible (wasted docking / FEP GPU compute).
      - `pharmacophore_inversion_pct`: % of HBD/HBA-flipping pairs with |dG_exp| >= 1 kcal/mol
        where the model predicts the wrong major tautomer (flipped pocket H-bond vector).
      - `mean_tpsa_error_A2`: Boltzmann-weighted TPSA error (Å²) from tautomer misranking.
    """
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    yt = np.asarray(y_true[mask], dtype=float)
    yp = np.asarray(y_pred[mask], dtype=float)
    if yt.size == 0:
        return {}

    pen1_true, pen2_true = state_penalties_kcal(yt, temperature_k=temperature_k)
    pen1_pred, pen2_pred = state_penalties_kcal(yp, temperature_k=temperature_k)
    all_pen_true = np.concatenate([pen1_true, pen2_true])
    all_pen_pred = np.concatenate([pen1_pred, pen2_pred])
    # Cap extremely high penalties at 10 kcal/mol so unreachable states don't dominate MAE
    pen_mae = float(np.mean(np.abs(np.minimum(all_pen_pred, 10.0) - np.minimum(all_pen_true, 10.0))))

    p1_true, p2_true = two_state_populations(yt, temperature_k=temperature_k)
    p1_pred, p2_pred = two_state_populations(yp, temperature_k=temperature_k)
    all_p_true = np.concatenate([p1_true, p2_true])
    all_p_pred = np.concatenate([p1_pred, p2_pred])

    # Bioactive state recall @ pop_threshold (e.g., 1% population => dG_state <= 2.73 kcal/mol)
    exp_accessible = all_p_true >= pop_threshold
    pred_accessible = all_p_pred >= pop_threshold
    recall = (
        float(100.0 * np.sum(exp_accessible & pred_accessible) / np.sum(exp_accessible))
        if np.sum(exp_accessible) > 0
        else float("nan")
    )

    # Spurious state false positive rate (states < 0.1% experimentally, retained >= 1% by model)
    exp_negligible = all_p_true < 0.001
    fpr = (
        float(100.0 * np.sum(exp_negligible & pred_accessible) / np.sum(exp_negligible))
        if np.sum(exp_negligible) > 0
        else float("nan")
    )

    # HBD/HBA pharmacophore inversion error rate on unambiguous pairs
    pharm_inv = float("nan")
    if pharmacophore_flip is not None:
        pf = np.asarray(pharmacophore_flip[mask], dtype=bool)
        unambig_pf = pf & (np.abs(yt) >= 1.0)
        if np.sum(unambig_pf) > 0:
            pharm_inv = float(100.0 * np.mean(np.sign(yt[unambig_pf]) != np.sign(yp[unambig_pf])))

    # Ensemble-averaged TPSA distortion caused by tautomer population error
    tpsa_err = float("nan")
    if delta_tpsa is not None:
        dt = np.asarray(delta_tpsa[mask], dtype=float)
        finite_dt = np.isfinite(dt)
        if np.sum(finite_dt) > 0:
            # <TPSA>_pred - <TPSA>_exp = (p2_pred - p2_exp) * (TPSA_2 - TPSA_1)
            tpsa_err = float(np.mean(np.abs((p2_pred[finite_dt] - p2_true[finite_dt]) * dt[finite_dt])))

    return {
        "state_penalty_mae_kcal": pen_mae,
        "bioactive_state_recall_pct": recall,
        "spurious_state_fpr_pct": fpr,
        "pharmacophore_inversion_pct": pharm_inv,
        "mean_tpsa_error_A2": tpsa_err,
    }


def enumeration_tradeoff_curve(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    cutoffs_kcal: list[float] | None = None,
    exp_pop_threshold: float = 0.01,
    temperature_k: float = DEFAULT_TEMPERATURE_K,
) -> list[dict[str, float]]:
    """Sweep state-penalty enumeration cutoffs (like Epik/LigPrep dG_max) for ROC-like curve."""
    if cutoffs_kcal is None:
        cutoffs_kcal = [0.5, 1.0, 1.5, 2.0, 2.73, 3.5, 4.5, 6.0]

    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    yt = np.asarray(y_true[mask], dtype=float)
    yp = np.asarray(y_pred[mask], dtype=float)
    if yt.size == 0:
        return []

    p1_true, p2_true = two_state_populations(yt, temperature_k=temperature_k)
    pen1_pred, pen2_pred = state_penalties_kcal(yp, temperature_k=temperature_k)
    all_p_true = np.concatenate([p1_true, p2_true])
    all_pen_pred = np.concatenate([pen1_pred, pen2_pred])

    exp_accessible = all_p_true >= exp_pop_threshold
    exp_negligible = all_p_true < 0.001

    points: list[dict[str, float]] = []
    for cut in cutoffs_kcal:
        kept = all_pen_pred <= cut
        rec = float(100.0 * np.sum(exp_accessible & kept) / max(1, int(np.sum(exp_accessible))))
        fpr = float(100.0 * np.sum(exp_negligible & kept) / max(1, int(np.sum(exp_negligible))))
        avg_states = float(np.sum(kept) / yt.size)
        points.append(
            {
                "cutoff_kcal": cut,
                "recall_pct": rec,
                "fpr_pct": fpr,
                "avg_states_per_ligand": avg_states,
            }
        )
    return points
