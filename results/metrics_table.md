| Method | Category | N | MAE (95% CI) | State-Pen. MAE | Bioactive Recall@1% | Pharm. Flip Err | Dom. Acc | Med. Time (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| B3LYP/aug-cc-pVTZ/SMD (DFT) | Reference DFT/ML | 467 | 2.40 [2.19, 2.63] | 0.97 | 87.6% | 7.5% | 92.2% | — |
| MACE-OFF23 + ALPB (Opt) | Implicit Solvent | 467 | 2.99 [2.76, 3.22] | 1.17 | 85.2% | 13.2% | 86.3% | 1.83 |
| AIMNet2 + ALPB (Opt) | Implicit Solvent | 467 | 3.17 [2.93, 3.41] | 1.21 | 82.6% | 14.0% | 85.9% | 1.32 |
| MACE-OFF23 + ALPB (SP) | Implicit Solvent | 467 | 3.21 [2.97, 3.45] | 1.27 | 83.8% | 15.9% | 83.9% | 0.21 |
| AIMNet2 + ALPB (SP) | Implicit Solvent | 467 | 3.35 [3.10, 3.60] | 1.31 | 82.3% | 16.2% | 83.7% | 0.01 |
| GFN2-xTB + ALPB | Implicit Solvent | 467 | 3.64 [3.40, 3.88] | 1.69 | 81.7% | 29.9% | 70.7% | 1.01 |
| MACE-OFF23 (Gas, Opt) | Gas-Phase QM/MLIP | 467 | 4.85 [4.52, 5.20] | 2.02 | 76.0% | 33.7% | 67.6% | 1.83 |
| ANI-1ccx (Gas, Chodera) | Gas-Phase QM/MLIP | 348 | 4.94 [4.53, 5.34] | 2.06 | 74.8% | 33.3% | 66.8% | — |
| AIMNet2 (Gas, Opt) | Gas-Phase QM/MLIP | 467 | 4.97 [4.64, 5.31] | 2.02 | 76.5% | 31.0% | 69.8% | 1.32 |
| MACE-OFF23 (Gas, SP) | Gas-Phase QM/MLIP | 467 | 5.17 [4.81, 5.54] | 2.13 | 75.4% | 35.0% | 66.3% | 0.21 |
| AIMNet2 (Gas, SP) | Gas-Phase QM/MLIP | 467 | 5.28 [4.92, 5.66] | 2.14 | 74.9% | 32.6% | 68.3% | 0.01 |
| GFN2-xTB (Gas) | Gas-Phase QM/MLIP | 467 | 5.36 [5.02, 5.73] | 2.47 | 71.4% | 41.5% | 59.0% | 1.01 |
| MMFF94s (Gas) | Classical FF | 467 | 19.22 [17.81, 20.62] | 5.02 | 47.2% | 66.6% | 34.1% | 1.01 |
