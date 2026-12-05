# RUNNs: Ritz–Uzawa Neural Networks for Solving Variational Problems

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)
[![JAX](https://img.shields.io/badge/Backend-JAX-red.svg)](https://github.com/google/jax)

Official minimalist code repository for **Ritz–Uzawa Neural Networks (RUNNs)**, reproducing all numerical experiments in Section 5 of the paper across **weak**, **ultra-weak ($H^{-2}$)**, and **strong (2D)** variational formulations.

---

## Repository Structure

```plaintext
RUNNs/
├── models.py                          # Neural network architectures (Fourier/Siren/ReLU^k)
├── losses.py                          # Ritz, Weak/Ultra-Weak/Adjoint Uzawa & Hybrid LS/Adam models
├── linear_solvers.py                  # Jacobi-preconditioned least-squares linear solvers
├── integration.py                     # Stratified Monte Carlo quadratures (1D & 2D) and generators
├── importance_sampling.py             # Graded-grid importance sampling quadrature for singular sources
├── equispaced_initializer.py          # Equispaced kernel/bias initializers for ReLU^3 networks
├── fourier_utils.py                   # FFT and Sobolev-weighted NCPSD spectral bandwidth selection
├── callbacks.py                       # Global H1/L2 error and loss/gradient variance callbacks
├── paper_scripts/
│   ├── run_all_experiments.sh         # Runner for the full paper benchmark suite
│   ├── run_exp_1_0_adam.py            # Sec. 5.1.1: 1D Weak Poisson (Pure Adam baseline)
│   ├── run_exp_1_1_lsadam.py          # Sec. 5.1.2: 1D Weak Poisson (Hybrid LS/Adam)
│   ├── run_exp_1_2_highfreq.py        # Sec. 5.1.3: 1D High-frequency Poisson, sin(40*pi*x)
│   ├── run_rho_study.py               # Sec. 5.2:   Step-size rho sensitivity (Hybrid LS/Adam)
│   ├── run_rho_study_no_ls.py         # Sec. 5.2:   Step-size rho sensitivity (Pure Adam)
│   ├── run_exp_1_3_ultraweak.py       # Sec. 5.3:   1D Ultra-weak Poisson with singular H^-2 source
│   └── run_exp_strong_2d.py           # Sec. 5.4:   2D Strong Poisson & passive variance reduction
├── requirements.txt                   # Python dependencies
├── .gitignore
└── README.md
```

---

## Core Modules

The 1D experiments (`5.1`–`5.3`) use **Keras 3 with the JAX backend** in `float64` (`KERAS_BACKEND=jax`), while the 2D strong formulation (`5.4`) is implemented in **pure JAX + Optax** (`float64`).

| Module | Key Components | Role |
| :--- | :--- | :--- |
| `models.py` | `HybridSirenNet`, `u_net`, `L2_net`, `relu_sq`, `relu_cb`, `relu_4` | Trial/test network architectures with smooth boundary cutoffs, Fourier/SIREN embeddings, and $\text{ReLU}^k$ activations. |
| `losses.py` | `RitzLSGDModel`, `WeakUzawaLSGDModel`, `AdjointRitzModel`, `DipoleUltraWeakUzawaLSGDModel` | Variational energy functionals and custom training steps combining closed-form linear least-squares projections with Adam updates. |
| `linear_solvers.py` | `solve_least_squares_jacobi_jitter`, `solve_least_squares_jacobi_svd` | Numerically stable Jacobi-preconditioned solvers for the linear output-layer least-squares subproblem. |
| `integration.py` | `MonteCarlo1D`, `MonteCarlo2D`, `make_data_generator`, `make_dual_data_generator` | Stratified stochastic quadrature rules (1D/2D) and Keras data generators for training and residual evaluation. |
| `importance_sampling.py` | `ImportanceSamplingMC1D`, `make_graded_grid` | Graded-grid importance sampling quadrature concentrated near the singularity for the $H^{-2}$ ultra-weak problem. |
| `equispaced_initializer.py` | `EquispacedKernelInitializer`, `EquispacedBiasInitializer` | Deterministic equispaced initialization for $\text{ReLU}^3$ adjoint networks. |
| `fourier_utils.py` | `dominant_frequency_analysis`, `get_kappa_bounds_cumulative` | FFT and Sobolev-weighted Normalized Cumulative Power Spectral Density (NCPSD) to select Fourier bandwidths $[\omega_{\min}, \omega_{\max}]$ per Uzawa phase. |
| `callbacks.py` | `GlobalH1ErrorCallback`, `LossVarianceCallback`, `GradientVarianceCallback` | Epoch-wise global error tracking and stochastic loss/gradient variance monitoring. |

---

## Paper Experiments & Outputs

All scripts automatically export their CSV results to `./results/` (gitignored):

| Section | Experiment | Script | Output Files (`results/`) |
| :--- | :--- | :--- | :--- |
| **5.1.1** | 1D Weak Poisson — Pure Adam baseline | `paper_scripts/run_exp_1_0_adam.py` | `convergence*_exp_1_0_adam.csv`, `final_error_exp_1_0_adam.csv`, `error_correction_exp_1_0_adam_k*.csv`, `ncpsd_exp_1_0_adam_phase*.csv` |
| **5.1.2** | 1D Weak Poisson — Hybrid LS/Adam | `paper_scripts/run_exp_1_1_lsadam.py` | `convergence*_exp_1_1_lsadam.csv`, `final_error_exp_1_1_lsadam.csv`, `error_correction_exp_1_1_lsadam_k*.csv`, `ncpsd_exp_1_1_lsadam_phase*.csv` |
| **5.1.3** | 1D High-Frequency Poisson ($\sin(40\pi x)$) | `paper_scripts/run_exp_1_2_highfreq.py` | `convergence*_exp_1_2_highfreq.csv`, `final_error_exp_1_2_highfreq.csv`, `error_correction_exp_1_2_highfreq_k*.csv`, `ncpsd_exp_1_2_highfreq_phase*.csv` |
| **5.2** | Uzawa step-size $\rho$ sensitivity | `paper_scripts/run_rho_study.py`<br>`paper_scripts/run_rho_study_no_ls.py` | `convergence_rho_*.csv`<br>`convergence_rho_no_ls_*.csv` |
| **5.3** | 1D Ultra-Weak Poisson ($-u'' = \delta' \in H^{-2}$) | `paper_scripts/run_exp_1_3_ultraweak.py` | `convergence*_exp_1_3_ultraweak.csv`, `final_error_exp_1_3_ultraweak.csv`, `error_correction_exp_1_3_ultraweak_k*.csv`, `ncpsd_exp_1_3_ultraweak_phase*.csv` |
| **5.4** | 2D Strong Poisson & passive variance reduction | `paper_scripts/run_exp_strong_2d.py` | `results/strong_2d/csv_data/{convergence_*,grad_variance*,heatmap_*,solution_final}.csv` and checkpoints in `results/strong_2d/checkpoints/` |

---

## Installation & Usage

### 1. Environment Setup

Requires **Python 3.9+**:

```bash
python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

> **Note:** Each script automatically sets `KERAS_BACKEND=jax` and enables 64-bit precision (`jax_enable_x64=True`).

### 2. Run an Individual Experiment

```bash
cd paper_scripts
python run_exp_1_1_lsadam.py
```

Or for the 2D strong formulation:

```bash
cd paper_scripts
python run_exp_strong_2d.py
```

### 3. Run All Paper Experiments

```bash
cd paper_scripts
bash run_all_experiments.sh
```

---

## Citation

If you use this code in your research, please cite:

```bibtex
@article{herrera2026runns,
  title   = {RUNNs: Ritz--Uzawa Neural Networks for Solving Variational Problems},
  author  = {Herrera, Pablo and Taylor, Jamie M. and Uriarte, Carlos and Muga, Ignacio and Pardo, David and van der Zee, Kristoffer G.},
  journal = {arXiv preprint},
  year    = {2026}
}
```
