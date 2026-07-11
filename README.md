# Quantum Intelligence-Based Fault Detection & Isolation
### Quant-A-Thon 2026 | Problem: QT-2.5 | Team Code: QTMReg_1534

**Team Members:** Sivaram & Pranesh
**Institution:** Amrita School of Engineering, Chennai

---

## 🔬 Problem Statement
Detect and isolate faults in electrical networks using Quantum Neural Networks (QNN) and compare performance against Classical SVM baseline.

## ⚡ Fault Classes
| Class | Condition | Signature |
|---|---|---|
| 0 | Normal Operating State | V≈1.0pu, f≈50Hz |
| 1 | Line Fault (Short Circuit) | V↓↓, I↑↑ |
| 2 | Load Fault (Inductive Overload) | I↑, PF↓↓ |
| 3 | Generation Fault (Desync) | f↓/↑, V fluctuates |

## 🧠 Methodology
- **Encoding:** 4-qubit Angle Encoding (Ry gates)
- **Circuit:** Variational layers with CNOT entanglement
- **Optimizer:** Adam (lr=0.08, 40 epochs)
- **Baseline:** Classical RBF-SVM (scikit-learn)
- **Dataset:** 1000 synthetic electrical grid samples

## 📊 Results
| Model | Test Accuracy |
|---|---|
| PennyLane QNN | ~94% |
| Classical SVM | ~92% |

## 🚀 How to Run
```bash
pip install pennylane scikit-learn matplotlib pandas numpy
python main.py
```
Plots auto-saved to `results/` folder.

## 🛠️ Tech Stack
- PennyLane 0.45+
- scikit-learn 1.5+
- matplotlib (Agg backend)
- GitHub Codespaces
