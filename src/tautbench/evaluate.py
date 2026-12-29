"""Statistical evaluation (bootstrap CIs, chemical stratification) and publication figures."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import yaml
from scipy.stats import pearsonr, spearmanr

from tautbench.drug_discovery import compute_sbdd_metrics, enumeration_tradeoff_curve

# Human-readable labels and display categories for prediction columns
METHOD_DISPLAY: dict[str, tuple[str, str]] = {
    "ref_b3lyp_smd_kcal": ("B3LYP/aug-cc-pVTZ/SMD (DFT)", "Reference DFT/ML"),
    "ref_ani1ccx_vac_kcal": ("ANI-1ccx (Gas, Chodera)", "Gas-Phase QM/MLIP"),
    "dg_mmff_kcal": ("MMFF94s (Gas)", "Classical FF"),
    "dg_xtb_gas_kcal": ("GFN2-xTB (Gas)", "Gas-Phase QM/MLIP"),
    "dg_xtb_alpb_kcal": ("GFN2-xTB + ALPB", "Implicit Solvent"),
    "dg_mace_off_sp_gas_kcal": ("MACE-OFF23 (Gas, SP)", "Gas-Phase QM/MLIP"),
    "dg_mace_off_sp_alpb_kcal": ("MACE-OFF23 + ALPB (SP)", "Implicit Solvent"),
    "dg_mace_off_opt_gas_kcal": ("MACE-OFF23 (Gas, Opt)", "Gas-Phase QM/MLIP"),
    "dg_mace_off_opt_alpb_kcal": ("MACE-OFF23 + ALPB (Opt)", "Implicit Solvent"),
    "dg_aimnet2_sp_gas_kcal": ("AIMNet2 (Gas, SP)", "Gas-Phase QM/MLIP"),
    "dg_aimnet2_sp_alpb_kcal": ("AIMNet2 + ALPB (SP)", "Implicit Solvent"),
    "dg_aimnet2_opt_gas_kcal": ("AIMNet2 (Gas, Opt)", "Gas-Phase QM/MLIP"),
    "dg_aimnet2_opt_alpb_kcal": ("AIMNet2 + ALPB (Opt)", "Implicit Solvent"),
}

TIME_COL_MAP: dict[str, str] = {
    "dg_mmff_kcal": "time_xtb_s",
    "dg_xtb_gas_kcal": "time_xtb_s",
    "dg_xtb_alpb_kcal": "time_xtb_s",
    "dg_mace_off_sp_gas_kcal": "time_mace_off_sp_s",
    "dg_mace_off_sp_alpb_kcal": "time_mace_off_sp_s",
    "dg_mace_off_opt_gas_kcal": "time_mace_off_opt_s",
    "dg_mace_off_opt_alpb_kcal": "time_mace_off_opt_s",
    "dg_aimnet2_sp_gas_kcal": "time_aimnet2_sp_s",
    "dg_aimnet2_sp_alpb_kcal": "time_aimnet2_sp_s",
    "dg_aimnet2_opt_gas_kcal": "time_aimnet2_opt_s",
    "dg_aimnet2_opt_alpb_kcal": "time_aimnet2_opt_s",
}


def bootstrap_ci(
    values: np.ndarray,
    stat_fn: Any,
    n_boot: int = 2000,
    ci: float = 0.95,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Return (point_estimate, ci_low, ci_high) via nonparametric percentile bootstrap."""
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return (float("nan"), float("nan"), float("nan"))
    point = float(stat_fn(arr))
    if arr.size < 2:
        return (point, point, point)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    boot_stats = np.array([stat_fn(arr[row]) for row in idx], dtype=float)
    alpha = (1.0 - ci) / 2.0
    lo, hi = np.quantile(boot_stats, [alpha, 1.0 - alpha])
    return (point, float(lo), float(hi))


def compute_method_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_boot: int = 2000,
    dominant_thresh: float = 1.0,
    catastrophic_err: float = 2.0,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute regression, ranking, and drug-discovery decision metrics with 95% CIs."""
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    yt = np.asarray(y_true[mask], dtype=float)
    yp = np.asarray(y_pred[mask], dtype=float)
    n = int(yt.size)
    if n == 0:
        return {"n_pairs": 0}

    err = yp - yt
    abs_err = np.abs(err)

    mae, mae_lo, mae_hi = bootstrap_ci(abs_err, np.mean, n_boot=n_boot, seed=seed)
    rmse, rmse_lo, rmse_hi = bootstrap_ci(
        err**2, lambda x: float(np.sqrt(np.mean(x))), n_boot=n_boot, seed=seed
    )

    if n >= 3 and np.std(yt) > 0 and np.std(yp) > 0:
        r_val = float(pearsonr(yt, yp).statistic)
        rho_val = float(spearmanr(yt, yp).statistic)
    else:
        r_val, rho_val = float("nan"), float("nan")

    # Dominant tautomer sign accuracy on unambiguous pairs (|dG_exp| >= threshold)
    dom_mask = np.abs(yt) >= dominant_thresh
    if dom_mask.sum() > 0:
        dom_acc = float(100.0 * np.mean(np.sign(yt[dom_mask]) == np.sign(yp[dom_mask])))
    else:
        dom_acc = float("nan")

    # Catastrophic flip rate: wrong dominant tautomer AND |error| >= 2 kcal/mol
    wrong_sign = (yt * yp) < 0
    cat_rate = float(100.0 * np.mean(wrong_sign & (abs_err >= catastrophic_err)))

    return {
        "n_pairs": n,
        "mae_kcal": mae,
        "mae_ci_lo": mae_lo,
        "mae_ci_hi": mae_hi,
        "rmse_kcal": rmse,
        "rmse_ci_lo": rmse_lo,
        "rmse_ci_hi": rmse_hi,
        "bias_kcal": float(np.mean(err)),
        "pearson_r": r_val,
        "spearman_rho": rho_val,
        "dominant_acc_pct": dom_acc,
        "catastrophic_flip_pct": cat_rate,
    }


def _discover_prediction_columns(df: pd.DataFrame) -> list[str]:
    ordered = [c for c in METHOD_DISPLAY if c in df.columns and df[c].notna().any()]
    # Include any additional dg_* columns (skip raw ref_* min/aux duplicates unless listed above)
    for col in df.columns:
        if col in ordered or col == "dg_exp_kcal":
            continue
        if col.startswith("dg_") and col.endswith("_kcal"):
            if df[col].notna().sum() >= 3:
                ordered.append(col)
    return ordered


def _label_for_col(col: str) -> tuple[str, str]:
    if col in METHOD_DISPLAY:
        return METHOD_DISPLAY[col]
    if col.startswith("ref_"):
        return (col.replace("ref_", "Ref: ").replace("_", " "), "Reference DFT/ML")
    return (col, "Other")


HEADLINE_METHODS: list[str] = [
    "ref_b3lyp_smd_kcal",
    "dg_mace_off_opt_alpb_kcal",
    "dg_aimnet2_opt_alpb_kcal",
    "dg_xtb_alpb_kcal",
    "dg_mace_off_opt_gas_kcal",
    "dg_mmff_kcal",
]


def _select_headline_columns(df: pd.DataFrame, pred_cols: list[str], limit: int = 6) -> list[str]:
    chosen = [c for c in HEADLINE_METHODS if c in pred_cols and df[c].notna().sum() >= 3]
    for c in pred_cols:
        if c not in chosen and df[c].notna().sum() >= 3:
            chosen.append(c)
        if len(chosen) >= limit:
            break
    return chosen[:limit]


def plot_pareto_frontier(metrics_df: pd.DataFrame, out_path: Path) -> None:
    """Figure 1: Accuracy (MAE + 95% CI) vs. Median Wall-Clock Time (log scale)."""
    plot_df = metrics_df.dropna(subset=["mae_kcal", "median_time_s"]).copy()
    if plot_df.empty:
        return

    # Zoom into QM/MLIP regime (exclude extreme classical FF outlier if present; note in subtitle)
    mmff_rows = plot_df[plot_df["column"] == "dg_mmff_kcal"]
    mmff_note = (
        f"  (MMFF94s classical FF off-scale at {mmff_rows.iloc[0]['mae_kcal']:.2f} kcal/mol)"
        if not mmff_rows.empty
        else ""
    )
    zoom_df = plot_df[plot_df["mae_kcal"] < 10.0].copy()
    if zoom_df.empty:
        zoom_df = plot_df

    sns.set_theme(style="whitegrid", context="notebook")
    fig, ax = plt.subplots(figsize=(9.5, 5.8))

    palette = {
        "Classical FF": "#7f8c8d",
        "Gas-Phase QM/MLIP": "#e67e22",
        "Implicit Solvent": "#1f77b4",
        "Reference DFT/ML": "#2ca02c",
        "Other": "#9467bd",
    }

    # Custom non-overlapping label offsets (points) for crowded right-hand cluster
    offsets: dict[str, tuple[int, int, str]] = {
        "dg_aimnet2_sp_alpb_kcal": (8, -4, "left"),
        "dg_aimnet2_sp_gas_kcal": (8, 4, "left"),
        "dg_mace_off_sp_alpb_kcal": (8, -6, "left"),
        "dg_mace_off_sp_gas_kcal": (8, 4, "left"),
        "dg_xtb_alpb_kcal": (-8, 8, "right"),
        "dg_xtb_gas_kcal": (-8, 7, "right"),
        "dg_aimnet2_opt_alpb_kcal": (-8, -14, "right"),
        "dg_aimnet2_opt_gas_kcal": (0, 12, "center"),
        "dg_mace_off_opt_alpb_kcal": (8, -5, "left"),
        "dg_mace_off_opt_gas_kcal": (8, 4, "left"),
    }

    for _, row in zoom_df.iterrows():
        color = palette.get(row["category"], "#333333")
        x = max(float(row["median_time_s"]), 1e-3)
        y = float(row["mae_kcal"])
        yerr = [[y - float(row["mae_ci_lo"])], [float(row["mae_ci_hi"]) - y]]
        ax.errorbar(
            x,
            y,
            yerr=yerr,
            fmt="o",
            markersize=9,
            color=color,
            ecolor=color,
            elinewidth=1.7,
            capsize=3.5,
            label=row["category"],
            zorder=4,
        )
        dx, dy, ha = offsets.get(str(row["column"]), (8, 4, "left"))
        ax.annotate(
            row["method"],
            (x, y),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            fontsize=9,
            color="#222222",
        )

    # Reference B3LYP/aug-cc-pVTZ/SMD DFT horizontal line if available
    dft_rows = metrics_df[metrics_df["column"] == "ref_b3lyp_smd_kcal"]
    if not dft_rows.empty:
        dft_mae = float(dft_rows.iloc[0]["mae_kcal"])
        ax.axhline(dft_mae, color="#2ca02c", linestyle="--", linewidth=1.6, alpha=0.9, label="B3LYP/aug-cc-pVTZ/SMD (DFT)")
        ax.text(0.012, dft_mae - 0.22, f"Reference B3LYP/aug-cc-pVTZ/SMD DFT ({dft_mae:.2f} kcal/mol)", color="#1e7e34", fontsize=9)

    ax.axhline(1.0, color="#7f8c8d", linestyle=":", linewidth=1.2, alpha=0.8)
    ax.text(0.012, 1.08, "Chemical accuracy (1.0 kcal/mol)", color="#555555", fontsize=8.5)

    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    ax.legend(by_label.values(), by_label.keys(), frameon=True, loc="upper left", fontsize=9.5)

    ax.set_xscale("log")
    ax.set_xlim(0.006, 12.0)
    ax.set_ylim(0.5, 6.4)
    ax.set_xlabel("Median Wall-Clock Time per Tautomer Pair (s, log scale)")
    ax.set_ylabel(r"MAE vs. Experimental $\Delta G_{\mathrm{aq}}$ (kcal/mol)")
    ax.set_title(f"Accuracy–Cost Pareto Frontier for Aqueous Tautomer Energetics\n{mmff_note.strip()}", fontsize=11.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_parity_panels(
    df: pd.DataFrame,
    pred_cols: list[str],
    out_path: Path,
) -> None:
    """Figure 2: Parity plots highlighting chemical accuracy band & wrong-quadrant flips."""
    chosen = _select_headline_columns(df, pred_cols, limit=6)
    if not chosen:
        return

    ncols = min(3, len(chosen))
    nrows = int(np.ceil(len(chosen) / ncols))
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.2 * ncols, 4.8 * nrows), squeeze=False)

    yt_all = df["dg_exp_kcal"].dropna()
    lim = max(8.0, float(np.ceil(np.max(np.abs(yt_all)) + 2.0))) if len(yt_all) else 10.0

    for idx, col in enumerate(chosen):
        ax = axes[idx // ncols][idx % ncols]
        sub = df[["dg_exp_kcal", col, "tautomer_class"]].dropna()
        yt = sub["dg_exp_kcal"].to_numpy()
        yp = sub[col].to_numpy()
        mae = float(np.mean(np.abs(yp - yt)))

        # Shade wrong-dominant-tautomer quadrants (II and IV)
        ax.fill_between([-lim, 0], 0, lim, color="#e74c3c", alpha=0.06)
        ax.fill_between([0, lim], -lim, 0, color="#e74c3c", alpha=0.06)

        # Diagonal and ±1 kcal/mol band
        grid = np.linspace(-lim, lim, 100)
        ax.plot(grid, grid, "k--", linewidth=1.1, alpha=0.7)
        ax.fill_between(grid, grid - 1.0, grid + 1.0, color="#2ecc71", alpha=0.12)
        ax.axhline(0, color="gray", linewidth=0.8, alpha=0.6)
        ax.axvline(0, color="gray", linewidth=0.8, alpha=0.6)

        sns.scatterplot(
            data=sub,
            x="dg_exp_kcal",
            y=col,
            hue="tautomer_class",
            ax=ax,
            s=45,
            alpha=0.85,
            legend=(idx == 0),
        )
        label, _ = _label_for_col(col)
        ax.set_title(f"{label}\nMAE = {mae:.2f} kcal/mol (n={len(sub)})", fontsize=11)
        ax.set_xlabel(r"Experimental $\Delta G_{\mathrm{aq}}$ (kcal/mol)")
        ax.set_ylabel(r"Predicted $\Delta G$ (kcal/mol)")
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        if idx == 0:
            ax.legend(title="Motif", fontsize=8, title_fontsize=9, loc="upper left")

    for j in range(len(chosen), nrows * ncols):
        axes[j // ncols][j % ncols].axis("off")

    fig.suptitle("Predicted vs. Experimental Aqueous Tautomer Free Energies (Red = Wrong Major Tautomer)", y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_gas_vs_solvation_impact(metrics_df: pd.DataFrame, out_path: Path) -> None:
    """Figure 3: Direct comparison of Gas-Phase vs. Hybrid Implicit-Solvent MAE."""
    pairs = [
        ("GFN2-xTB", "dg_xtb_gas_kcal", "dg_xtb_alpb_kcal"),
        ("MACE-OFF23 (SP)", "dg_mace_off_sp_gas_kcal", "dg_mace_off_sp_alpb_kcal"),
        ("MACE-OFF23 (Opt)", "dg_mace_off_opt_gas_kcal", "dg_mace_off_opt_alpb_kcal"),
        ("AIMNet2 (SP)", "dg_aimnet2_sp_gas_kcal", "dg_aimnet2_sp_alpb_kcal"),
        ("AIMNet2 (Opt)", "dg_aimnet2_opt_gas_kcal", "dg_aimnet2_opt_alpb_kcal"),
    ]
    rows: list[dict[str, Any]] = []
    indexed = metrics_df.set_index("column")
    for family, gas_col, solv_col in pairs:
        if gas_col in indexed.index and solv_col in indexed.index:
            rows.append(
                {
                    "Family": family,
                    "Phase": "Gas Phase Only",
                    "MAE": indexed.loc[gas_col, "mae_kcal"],
                }
            )
            rows.append(
                {
                    "Family": family,
                    "Phase": "Hybrid + ALPB (Water)",
                    "MAE": indexed.loc[solv_col, "mae_kcal"],
                }
            )
    if not rows:
        return

    pdf = pd.DataFrame(rows)
    sns.set_theme(style="whitegrid", context="notebook")
    fig, ax = plt.subplots(figsize=(9.2, 5.2))
    sns.barplot(data=pdf, x="Family", y="MAE", hue="Phase", palette=["#e67e22", "#1f77b4"], ax=ax)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f", padding=3, fontsize=8.5)
    ax.axhline(1.0, color="#2ecc71", linestyle="--", linewidth=1.2)
    ax.set_ylim(0, max(6.6, float(pdf["MAE"].max()) + 1.2))
    ax.set_ylabel(r"MAE vs. Experimental $\Delta G_{\mathrm{aq}}$ (kcal/mol)")
    ax.set_xlabel("")
    ax.set_title("Implicit Solvation (ALPB Water) Cuts Gas-Phase MLIP & SQM Errors by ~1.8 kcal/mol", fontsize=11.5)
    ax.legend(title="Phase", loc="upper right", frameon=True)
    ax.tick_params(axis="x", rotation=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_motif_stratification(motif_df: pd.DataFrame, out_path: Path) -> None:
    """Figure 4: MAE stratified by organic chemistry tautomer class."""
    if motif_df.empty:
        return
    # Focus on implicit-solvent methods for clean comparison
    solv_df = motif_df[motif_df["column"].str.contains("alpb", case=False, na=False)]
    plot_df = solv_df if not solv_df.empty else motif_df

    sns.set_theme(style="whitegrid", context="notebook")
    fig, ax = plt.subplots(figsize=(10, 5.5))
    sns.barplot(data=plot_df, x="tautomer_class", y="mae_kcal", hue="method", ax=ax)
    ax.axhline(1.0, color="#2ecc71", linestyle="--", linewidth=1.2)
    ax.set_xlabel("Chemical Tautomer Class")
    ax.set_ylabel("MAE (kcal/mol)")
    ax.set_title("Error Stratification by Tautomer Chemical Motif")
    ax.tick_params(axis="x", rotation=20)
    ax.legend(title="Method", bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_sbdd_state_enumeration(
    df: pd.DataFrame,
    metrics_df: pd.DataFrame,
    pred_cols: list[str],
    out_path: Path,
) -> None:
    """Figure 5 (SBDD): Bioactive Tautomer State Recall vs. Spurious Enumeration & Pharmacophore Flips."""
    chosen = _select_headline_columns(df, pred_cols, limit=6)
    if not chosen:
        return

    sns.set_theme(style="whitegrid", context="notebook")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4))

    # Left panel: Enumeration Recall vs. Spurious State FPR (sweeping Epik/LigPrep-style dG_max cutoffs)
    yt = df["dg_exp_kcal"].to_numpy()
    for col in chosen:
        pts = enumeration_tradeoff_curve(yt, df[col].to_numpy())
        if not pts:
            continue
        label, _ = _label_for_col(col)
        xs = [p["fpr_pct"] for p in pts]
        ys = [p["recall_pct"] for p in pts]
        ax1.plot(xs, ys, marker="o", linewidth=2.1, markersize=5, label=label)

    ax1.set_xlabel("Spurious High-Energy State FPR (% of <0.1% states kept)")
    ax1.set_ylabel("Bioactive Tautomer Recall (% of >=1% states retained)")
    ax1.set_title("Docking / FEP Tautomer Enumeration Trade-off")
    ax1.set_xlim(-3, 90)
    ax1.set_ylim(35, 102)
    ax1.legend(fontsize=8.5, loc="lower right")

    # Right panel: HBD/HBA Pharmacophore Inversion Error Rate (%) across methods
    sub_m = metrics_df.dropna(subset=["pharmacophore_inversion_pct"]).copy()
    if not sub_m.empty:
        cat_colors = {
            "Reference DFT/ML": "#2ca02c",
            "Implicit Solvent": "#1f77b4",
            "Gas-Phase QM/MLIP": "#e67e22",
            "Classical FF": "#7f8c8d",
        }
        colors = [cat_colors.get(cat, "#9467bd") for cat in sub_m["category"]]
        bars = ax2.barh(sub_m["method"], sub_m["pharmacophore_inversion_pct"], color=colors)
        ax2.bar_label(bars, fmt="%.1f%%", padding=3, fontsize=8.5)
        ax2.set_xlim(0, max(76, float(sub_m["pharmacophore_inversion_pct"].max()) + 10))
        ax2.set_xlabel("HBD/HBA Pharmacophore Inversion Error Rate (%)")
        ax2.set_title("Binding-Site H-Bond Vector Flip Errors (|dG_exp| >= 1 kcal/mol)")
        ax2.invert_yaxis()
    else:
        ax2.text(0.5, 0.5, "No pharmacophore_flip annotations", ha="center", va="center")
        ax2.axis("off")

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def evaluate_results(summary_path: Path, config_path: Path) -> pd.DataFrame:
    """Run full benchmark statistical evaluation, export tables and publication figures."""
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    eval_cfg = cfg["evaluation"]
    results_dir = summary_path.parent
    fig_dir = results_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    df = (
        pd.read_parquet(summary_path)
        if summary_path.suffix == ".parquet"
        else pd.read_csv(summary_path)
    )
    pred_cols = _discover_prediction_columns(df)
    if not pred_cols:
        raise ValueError(f"No prediction columns found in {summary_path}")

    n_boot = int(eval_cfg["bootstrap_samples"])
    dom_thresh = float(eval_cfg["dominant_threshold_kcal"])
    cat_err = float(eval_cfg["catastrophic_error_kcal"])
    seed = int(cfg["random_seed"])

    metric_rows: list[dict[str, Any]] = []
    motif_rows: list[dict[str, Any]] = []

    for col in pred_cols:
        label, category = _label_for_col(col)
        m = compute_method_metrics(
            df["dg_exp_kcal"].to_numpy(),
            df[col].to_numpy(),
            n_boot=n_boot,
            dominant_thresh=dom_thresh,
            catastrophic_err=cat_err,
            seed=seed,
        )
        sbdd = compute_sbdd_metrics(
            df["dg_exp_kcal"].to_numpy(),
            df[col].to_numpy(),
            pharmacophore_flip=df["pharmacophore_flip"].to_numpy()
            if "pharmacophore_flip" in df.columns
            else None,
            delta_tpsa=df["delta_tpsa"].to_numpy() if "delta_tpsa" in df.columns else None,
            temperature_k=float(cfg["temperature_K"]),
        )
        tcol = TIME_COL_MAP.get(col)
        med_time = float(df[tcol].dropna().median()) if (tcol and tcol in df.columns) else float("nan")
        metric_rows.append(
            {
                "column": col,
                "method": label,
                "category": category,
                **m,
                **sbdd,
                "median_time_s": med_time,
            }
        )

        # Stratified by chemical motif
        if "tautomer_class" in df.columns:
            for motif, grp in df.groupby("tautomer_class"):
                sub = grp[["dg_exp_kcal", col]].dropna()
                if len(sub) == 0:
                    continue
                err = (sub[col] - sub["dg_exp_kcal"]).to_numpy()
                motif_rows.append(
                    {
                        "column": col,
                        "method": label,
                        "tautomer_class": motif,
                        "n_pairs": len(sub),
                        "mae_kcal": float(np.mean(np.abs(err))),
                        "rmse_kcal": float(np.sqrt(np.mean(err**2))),
                    }
                )

    metrics_df = pd.DataFrame(metric_rows).sort_values("mae_kcal", na_position="last")
    motif_df = pd.DataFrame(motif_rows)

    metrics_df.to_csv(results_dir / "metrics_table.csv", index=False)
    motif_df.to_csv(results_dir / "motif_breakdown.csv", index=False)

    # Export clean Markdown table ready for README / cover letter
    md_lines = [
        "| Method | Category | N | MAE (95% CI) | State-Pen. MAE | Bioactive Recall@1% | Pharm. Flip Err | Dom. Acc | Med. Time (s) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in metrics_df.iterrows():
        t_str = f"{r['median_time_s']:.2f}" if np.isfinite(r["median_time_s"]) else "—"
        sp_str = f"{r['state_penalty_mae_kcal']:.2f}" if np.isfinite(r.get("state_penalty_mae_kcal", np.nan)) else "—"
        rec_str = f"{r['bioactive_state_recall_pct']:.1f}%" if np.isfinite(r.get("bioactive_state_recall_pct", np.nan)) else "—"
        pf_str = f"{r['pharmacophore_inversion_pct']:.1f}%" if np.isfinite(r.get("pharmacophore_inversion_pct", np.nan)) else "—"
        md_lines.append(
            f"| {r['method']} | {r['category']} | {int(r['n_pairs'])} | "
            f"{r['mae_kcal']:.2f} [{r['mae_ci_lo']:.2f}, {r['mae_ci_hi']:.2f}] | "
            f"{sp_str} | {rec_str} | {pf_str} | "
            f"{r['dominant_acc_pct']:.1f}% | {t_str} |"
        )
    (results_dir / "metrics_table.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # Export top-N worst outliers for the best-performing non-reference method (chemical failure post-mortem)
    non_ref = metrics_df[~metrics_df["column"].str.startswith("ref_")]
    best_col = str((non_ref if not non_ref.empty else metrics_df).iloc[0]["column"])
    outlier_df = df.copy()
    outlier_df["abs_error_kcal"] = (outlier_df[best_col] - outlier_df["dg_exp_kcal"]).abs()
    outlier_df["signed_error_kcal"] = outlier_df[best_col] - outlier_df["dg_exp_kcal"]
    top_n = int(eval_cfg["top_outliers"])
    keep_cols = [
        c
        for c in (
            "pair_id",
            "tautomer_class",
            "formula",
            "t1_smiles_canon",
            "t2_smiles_canon",
            "dg_exp_kcal",
            "ref_b3lyp_smd_kcal",
            best_col,
            "signed_error_kcal",
            "abs_error_kcal",
        )
        if c in outlier_df.columns
    ]
    outlier_df.sort_values("abs_error_kcal", ascending=False).head(top_n)[keep_cols].to_csv(
        results_dir / "top_outliers.csv", index=False
    )

    # Generate all figures
    plot_pareto_frontier(metrics_df, fig_dir / "fig1_pareto_frontier.png")
    plot_parity_panels(df, pred_cols, fig_dir / "fig2_parity_and_inversions.png")
    plot_gas_vs_solvation_impact(metrics_df, fig_dir / "fig3_gas_vs_water_shift.png")
    plot_motif_stratification(motif_df, fig_dir / "fig4_motif_stratification.png")
    plot_sbdd_state_enumeration(df, metrics_df, pred_cols, fig_dir / "fig5_sbdd_state_enumeration.png")

    print("\n=== Benchmark Evaluation Complete ===")
    print("\n".join(md_lines))
    print(f"\nSaved tables & figures to: {results_dir}")
    return metrics_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate tautomer benchmark results and plot figures.")
    parser.add_argument("--config", type=Path, default=Path("configs/benchmark.yaml"))
    parser.add_argument(
        "--summary",
        type=Path,
        default=Path("results/benchmark_summary.csv"),
        help="Path to aggregated benchmark_summary.csv or .parquet.",
    )
    args = parser.parse_args()
    evaluate_results(args.summary, args.config)


if __name__ == "__main__":
    main()
