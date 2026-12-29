# `tautomer-mlip-bench`: Benchmarking MLIPs & Implicit Solvation for Structure-Based Drug Discovery (SBDD)

A drug-discovery–focused quantum chemistry & ML benchmark evaluating modern **Machine-Learned Interatomic Potentials (MLIPs)** (`MACE-OFF23`, `AIMNet2`), semi-empirical QM (`GFN2-xTB`), and hybrid implicit-solvation cycles (`ALPB` water) on **aqueous tautomer enumeration, docking/FEP state penalties, and binding-site pharmacophore fidelity**.

## Why This Matters in Drug Discovery
In lead optimization and structure-based drug design (docking, pharmacophore modeling, RBFE/FEP), getting ligand tautomer states wrong directly breaks predictions:
* **Binding-Site H-Bond Vector Flips:** A lactam–lactim or heteroaromatic N–H shift swaps H-bond donors (`-OH`, `>NH`) and acceptors (`=N-`, `=O`) in kinase hinge or enzyme active sites.
* **FEP / Docking State Penalties:** If a minor tautomer binds the target, it incurs an aqueous thermodynamic state penalty $\Delta G_{\mathrm{state}}(k) = -RT \ln p_k$. A 1.36 kcal/mol error is a **10× error** in tautomer population.
* **Virtual Screening Recall vs. Compute Cost:** Tautomer enumerators (analogous to Epik/LigPrep/OpenFE) must retain all thermally accessible bioactive states ($p_{\mathrm{exp}} \ge 1\%$, $\Delta G_{\mathrm{state}} \le 2.73\text{ kcal/mol}$) without retaining spurious high-energy states that waste docking/FEP GPU budgets.
* **ADME Property Distortion:** Misranking tautomers shifts calculated **TPSA** and **cLogP**, corrupting downstream permeability and solubility models.

---

## Benchmarks Included

1. **Quantitative Experimental Benchmark (`choderalab/tautomer-data` / `Tautobase`):**
   Curated aqueous experimental $\Delta G_{\mathrm{aq}}^{\mathrm{exp}}$ pairs + precomputed DFT references, automatically annotated with RDKit MedChem descriptors (`HBD/HBA` pharmacophore flips, $\Delta\mathrm{TPSA}$, $\Delta\mathrm{cLogP}$, QED, Ro5, and scaffold class).
2. **FDA-Approved Drug & MedChem Case-Study Panel (10 Clinical Scaffolds):**
   5-Fluorouracil, Allopurinol, 6-Mercaptopurine, Barbital, Acyclovir (guanine core), Cytarabine (cytosine core), Cimetidine (methylimidazole H2 pharmacophore), Histamine, Piroxicam, and 2-Aminopyridine (kinase hinge motif).

---

## Sign Convention & Hybrid Thermodynamic Cycle

$$\mathrm{T}_1 \rightleftharpoons \mathrm{T}_2, \qquad \Delta G_{\mathrm{taut}} = G_{\mathrm{ens}}(\mathrm{T}_2) - G_{\mathrm{ens}}(\mathrm{T}_1) = -RT \ln K_{\mathrm{eq}}$$

* **Boltzmann conformer aggregation ($T = 298.15\text{ K}$):** $G_{\mathrm{ens}}(T) = -RT \ln \sum_i \exp(-G_i / RT)$
* **Hybrid per-conformer aqueous free energy:**
  $$G_i^{\mathrm{aq,hybrid}} = E_i^{\mathrm{MLIP,gas}}(\mathbf{R}_i) + \Big(E_i^{\mathrm{xTB,ALPB}}(\mathbf{R}_i) - E_i^{\mathrm{xTB,gas}}(\mathbf{R}_i)\Big)$$
* **Relaxation integrity check:** Automatic covalent bond-graph comparison before and after LBFGS optimization to detect unintended barrierless proton transfers or bond breaking.

---

## Quick Start on Stanford FarmShare

```bash
# 1. Sync to FarmShare (keep outside unrelated lab folders)
rsync -avz "/Users/anthonylee/Desktop/genentech project/tautomer-mlip-bench/" \
  <your_sunet>@rice.stanford.edu:~/genentech_project/tautomer-mlip-bench/

# 2. One-time conda env setup (caches live in /scratch/users/$USER)
cd ~/genentech_project/tautomer-mlip-bench
bash slurm/00_setup_farmshare.sh

# 3. Submit CPU (curation + FDA drugs + GFN2-xTB) -> GPU (MACE-OFF23 + AIMNet2 + SBDD eval)
J1=$(sbatch --parsable slurm/01_curate_and_xtb.sbatch)
sbatch --dependency=afterok:$J1 slurm/02_mlip_gpu.sbatch
```

---

## Key Results (467 Experimental Aqueous Tautomer Pairs)

Evaluated across `N = 467` curated aqueous pairs from `Tautobase` / `choderalab/tautomer-data` (95% nonparametric bootstrap CIs, $n_{\text{boot}} = 2000$):

| Method | Category | N | MAE (95% CI) | FEP State-Pen. MAE | Bioactive Recall@1% | Pharm. Flip Err | Dom. Acc | Med. Time (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **B3LYP/aug-cc-pVTZ/SMD (DFT)** | Reference DFT | 467 | **2.40** [2.19, 2.63] | **0.97** | **87.6%** | **7.5%** | **92.2%** | — |
| **MACE-OFF23 + ALPB (Opt)** | Hybrid MLIP + Solvent | 467 | **2.99** [2.76, 3.22] | **1.17** | **85.2%** | **13.2%** | **86.3%** | 1.83 |
| **AIMNet2 + ALPB (Opt)** | Hybrid MLIP + Solvent | 467 | **3.17** [2.93, 3.41] | **1.21** | **82.6%** | **14.0%** | **85.9%** | 1.32 |
| **MACE-OFF23 + ALPB (SP)** | Hybrid MLIP + Solvent | 467 | **3.21** [2.97, 3.45] | **1.27** | **83.8%** | **15.9%** | **83.9%** | 0.21 |
| **AIMNet2 + ALPB (SP)** | Hybrid MLIP + Solvent | 467 | **3.35** [3.10, 3.60] | **1.31** | **82.3%** | **16.2%** | **83.7%** | **0.01** |
| GFN2-xTB + ALPB | Semi-Empirical QM | 467 | 3.64 [3.40, 3.88] | 1.69 | 81.7% | 29.9% | 70.7% | 1.01 |
| MACE-OFF23 (Gas, Opt) | Gas-Phase MLIP | 467 | 4.85 [4.52, 5.20] | 2.02 | 76.0% | 33.7% | 67.6% | 1.83 |
| ANI-1ccx (Gas, Chodera) | Gas-Phase MLIP | 348 | 4.94 [4.53, 5.34] | 2.06 | 74.8% | 33.3% | 66.8% | — |
| AIMNet2 (Gas, Opt) | Gas-Phase MLIP | 467 | 4.97 [4.64, 5.31] | 2.02 | 76.5% | 31.0% | 69.8% | 1.32 |
| MACE-OFF23 (Gas, SP) | Gas-Phase MLIP | 467 | 5.17 [4.81, 5.54] | 2.13 | 75.4% | 35.0% | 66.3% | 0.21 |
| AIMNet2 (Gas, SP) | Gas-Phase MLIP | 467 | 5.28 [4.92, 5.66] | 2.14 | 74.9% | 32.6% | 68.3% | 0.01 |
| GFN2-xTB (Gas) | Semi-Empirical QM | 467 | 5.36 [5.02, 5.73] | 2.47 | 71.4% | 41.5% | 59.0% | 1.01 |
| MMFF94s (Gas) | Classical FF | 467 | 19.22 [17.81, 20.62] | 5.02 | 47.2% | 66.6% | 34.1% | 1.01 |

### Direct Error Decomposition vs. `B3LYP/aug-cc-pVTZ/SMD` DFT (`N = 467`)
| Method | MAE vs. DFT (kcal/mol) | Pearson $r$ vs. DFT | Broken / Proton-Transfer Confs |
|---|---:|---:|---:|
| **AIMNet2 + ALPB (Opt)** | **2.26** | **0.929** | **0 / 467** |
| **MACE-OFF23 + ALPB (Opt)** | **2.36** | **0.919** | **0 / 467** |
| AIMNet2 + ALPB (SP) | 2.55 | 0.913 | 0 / 467 |
| MACE-OFF23 + ALPB (SP) | 2.63 | 0.903 | 0 / 467 |
| GFN2-xTB + ALPB | 4.27 | 0.708 | 0 / 467 |

### Key Scientific & Drug-Discovery Findings
1. **Gas-phase MLIPs hit a ~5.0 kcal/mol solvation wall:** `MACE-OFF23` (4.85), `ANI-1ccx` (4.94), and `AIMNet2` (4.97) all plateau near ~67–70% dominant-tautomer accuracy in vacuum. Coupling them with vertical `ALPB` implicit solvation slashes MAE by **~1.8 kcal/mol** and cuts binding-site **HBD/HBA pharmacophore flip errors by >55%** (`33.7% → 13.2%` for `MACE-OFF23`; `31.0% → 14.0%` for `AIMNet2`).
2. **Sharp Pareto trade-off between `MACE-OFF23` and `AIMNet2`:**
   * **`MACE-OFF23 + ALPB (Opt)`** achieves the best overall aqueous accuracy (**MAE 2.99 kcal/mol**, **1.17 kcal/mol FEP State-Penalty MAE**, **85.2% Bioactive State Recall@1%**—within 2.4 percentage points of triple-zeta DFT), likely reflecting its $\omega$B97M-D3(BJ)/def2-TZVPPD (SPICE) training level.
   * **`AIMNet2 + ALPB (SP)`** wins on throughput (**0.01 s/pair on GPU**—21× faster than `MACE-OFF23` SP and 100× faster than `GFN2-xTB`) while maintaining **$r = 0.913$** vs. DFT (`0.929` when relaxed) and native support for charged/zwitterionic drug states.
3. **MLIP relaxation improves accuracy with 100% topological stability:** Relaxing conformers with `MACE-OFF23` or `AIMNet2` improves MAE by ~0.20 kcal/mol and dominant-tautomer accuracy by ~2.2–2.4% over single-point scoring on `xTB(ALPB)` geometries, with **0 broken bonds or barrierless proton-transfer artifacts** across all 467 pairs.
4. **FDA-Approved Drug Case-Study Panel (10 Clinical Scaffolds):** Both `MACE-OFF23 + ALPB (SP)` (MAE 3.28 kcal/mol, State-Penalty MAE 1.13) and `AIMNet2 + ALPB (SP)` (MAE 3.31 kcal/mol, State-Penalty MAE 1.11) achieve **100% dominant-tautomer accuracy** and **0% pharmacophore flip error** on all unambiguous clinical drugs. Notably, adding `ALPB` rescues **Acyclovir** from a gas-phase inversion (`+0.08 → -3.19 kcal/mol`, exp `-4.6`) and recovers **6-Mercaptopurine** to within 0.02 kcal/mol (`-0.46 → -3.82 kcal/mol`, exp `-3.80`).
5. **Failure-Mode Post-Mortem (Identifying the True Error Ceiling):**
   * *Dearomatized dihydropyridines (`tp_1559`, `tp_853`) & diaminopyrimidines (`tp_1453`, `tp_1456`):* Both `AIMNet2 + ALPB` (+20–23 kcal/mol) and triple-zeta `B3LYP/aug-cc-pVTZ/SMD` DFT (+14–19 kcal/mol) strongly agree with each other while disagreeing with experimental Tautobase entries (+1.4–7.6 kcal/mol)—demonstrating that the largest residual errors reflect **continuum-solvation / experimental-annotation limits** rather than MLIP electronic breakdown.
   * *Intramolecular H-bond competition (`Histamine`):* Both `GFN2-xTB + ALPB` (+1.01) and `AIMNet2 + ALPB` (+1.22) invert the experimental aqueous preference (`-0.8 kcal/mol`) because continuum solvation over-stabilizes an intramolecular N–H···N hydrogen bond that explicit water molecules disrupt.

---

## Figures (`results/figures/`)

### 1. Accuracy–Cost Pareto Frontier
![Accuracy–Cost Pareto Frontier](results/figures/fig1_pareto_frontier.png)

### 2. Predicted vs. Experimental Aqueous $\Delta G$ (Wrong-Dominant-Tautomer Quadrants Shaded)
![Parity Plots and Gas-to-Water Inversions](results/figures/fig2_parity_and_inversions.png)

### 3. Impact of Implicit Solvation (`ALPB` Water) on Gas-Phase MLIPs
![Gas vs Water Shift](results/figures/fig3_gas_vs_water_shift.png)

### 4. Docking / FEP Bioactive State Enumeration & Pharmacophore Flip Errors
![SBDD State Enumeration and Pharmacophore Flips](results/figures/fig5_sbdd_state_enumeration.png)

### 5. Chemical Motif Error Stratification
![Chemical Motif Stratification](results/figures/fig4_motif_stratification.png)
