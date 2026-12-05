# RUNNs: Ritz–Uzawa Neural Networks for Solving Variational Problems

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)
[![JAX](https://img.shields.io/badge/Backend-JAX-red.svg)](https://github.com/google/jax)

Official implementation of **Ritz–Uzawa Neural Networks (RUNNs)**, an iterative functional-analytic framework for solving Partial Differential Equations (PDEs) across **weak**, **ultra-weak**, and **strong** variational formulations.

---

## Table of Contents

- [Overview & Key Innovations](#overview--key-innovations)
- [Mathematical Framework](#mathematical-framework)
  - [The Inexact Uzawa Scheme](#the-inexact-uzawa-scheme)
  - [Variational Regimes (Weak, Ultra-Weak, Strong)](#variational-regimes)
  - [Passive vs. Persistent Gradient Variance](#passive-vs-persistent-gradient-variance)
- [Data-Driven Spectral Matching (NCPSD)](#data-driven-spectral-matching-ncpsd)
- [Hybrid LS/Adam Optimization](#hybrid-lsadam-optimization)
- [Repository Structure](#repository-structure)
- [Paper Experiments & Figure Mapping](#paper-experiments--figure-mapping)
- [Installation & Quick Start](#installation--quick-start)
- [Citation](#citation)

---

## Overview & Key Innovations

Standard neural network solvers (such as PINNs or the Deep Ritz Method) frequently suffer from optimization instabilities, severe spectral bias towards low-frequency modes, and non-vanishing stochastic gradient variance. 

**RUNNs** overcomes these fundamental limitations through a mathematically sound, iterative functional-analytic architecture:

1. **Inexact Uzawa Iterations:** Formulates PDE solutions as an iterative sequence of energy-minimizing corrections in the dual/trial spaces, guaranteeing geometric error contraction.
2. **Dynamic Spectral Tuning (NCPSD):** Analyzes the Normalized Cumulative Power Spectral Density of residual representations across Sobolev spaces $H^s$ ($s \in \{-2, -1, 0, 1\}$) to automatically initialize optimal Fourier feature bandwidths $[\omega_{\min}, \omega_{\max}]$, eliminating spectral bias.
3. **Hybrid LS/Adam Optimizer:** Combines closed-form linear least-squares projections for output weights with Adam gradient updates for non-linear hidden representations, accelerating convergence by orders of magnitude.
4. **Passive Variance Reduction:** Demonstrates that in strong formulations (S1), stochastic Monte Carlo gradient variance vanishes passively as the solution converges, breaking standard PINN saturation floors.
5. **Universal Variational Support:** Seamlessly handles regular $H^1_0$ problems, highly oscillatory fields ($\sin(40\pi x)$), 2D Poisson systems, and singular distributional $H^{-2}$ source terms ($\delta'$) with discontinuous solutions.

---

## Mathematical Framework

### The Inexact Uzawa Scheme

Let $\mathbb{U}$ (trial space) and $\mathbb{V}$ (test space) be Hilbert spaces, with continuous bilinear form $b: \mathbb{U} \times \mathbb{V} \to \mathbb{R}$ and continuous linear functional $\ell \in \mathbb{V}^*$. The variational problem seeks $u \in \mathbb{U}$ such that:

$$b(u, v) = \ell(v) \quad \forall v \in \mathbb{V}$$

We define the trial-to-test operator $B: \mathbb{U} \to \mathbb{V}^*$ via $\langle Bu, v \rangle_{\mathbb{V}^*, \mathbb{V}} = b(u, v)$. The inexact Uzawa method constructs a sequence of approximations $\{u^k\} \subset \mathbb{U}$ via:

$$u^{k+1} = u^k + \rho \delta^k$$

where $\rho > 0$ is the relaxation step size and $\delta^k \approx B' r^k$ is obtained by approximating the Riesz representative of the weak residual $r^k \in \mathbb{V}$:

$$r^k = \arg\min_{v \in \mathbb{V}} \left( \frac{1}{2}\|v\|_{\mathbb{V}}^2 + b(u^k, v) - \ell(v) \right)$$

Under the graph inner product choice, $\|B\| = 1$, yielding the **optimal theoretical step size $\rho^* = 1$** and guaranteed contraction for any $\rho < 2$.

---

### Variational Regimes

RUNNs provides concrete implementations for three distinct variational formulations:

#### 1. Weak Formulation: Ritz–Uzawa (W1)
* **Spaces:** $\mathbb{U} = \mathbb{V} = H^1_0(\Omega)$
* **Inner Product:** $(u, v)_{\mathbb{U}} = \int_\Omega u' v' \, dx$
* **Ansatz:** $u^0$ minimizes standard Ritz energy; each correction $r^k$ minimizes:
  
  $$\mathcal{L}_k(r_\theta) = \int_\Omega \left[ \frac{1}{2} (r_\theta'(x))^2 + (u^k)'(x) r_\theta'(x) \right] dx - \ell(r_\theta)$$

#### 2. Ultra-Weak Formulation (U1)
* **Spaces:** $\mathbb{U} = L_2(\Omega)$, $\mathbb{V} = H^1_0(\Omega) \cap H^2(\Omega)$
* **Application:** Singular distributional sources, e.g., $-u'' = \delta' \in H^{-2}(\Omega)$ with discontinuous step solution $u^*(x) = \frac{1}{2}(x+1) - H(x)$.
* **Scheme:** Solves for adjoint test functions $v_\theta \in C^2(\Omega)$ (equipped with $\text{ReLU}^3$ activations), recovering primal solutions via $u^0 = -v''$ and updates $u^{k+1} = u^k - (r^k)''$.

#### 3. Strong Formulation (S1)
* **Equation:** $-\Delta u = f$ in $\Omega = (-1, 1)^2$, $u|_{\partial\Omega} = 0$.
* **Ansatz:** Strong boundary satisfaction via smooth cutoff $\xi(x,y) = (1-x^2)(1-y^2)$.
* **Scheme:** Minimizes the least-squares residual norm at each iteration:

  $$\delta^k = \arg\min_{\delta_\theta} \int_\Omega \left| -\Delta \delta_\theta - (-\Delta u^k - f) \right|^2 dx$$

---

### Passive vs. Persistent Gradient Variance

* **Strong Formulation (S1):** The stochastic gradient estimator satisfies:
  
  $$\operatorname{Var}[\hat{g}] \propto \frac{1}{N} \int_\Omega |-\Delta u_\theta - f|^2 \, dx$$
  
  As $u_\theta \to u^*$, the integrand vanishes **pointwise**, providing **passive variance reduction** that dampens stochastic integration noise.
* **Weak (W1) & Ultra-Weak (U1):** Global variational satisfaction does not enforce pointwise vanishing of the integrands, leading to persistent, non-zero gradient variance.

---

## Data-Driven Spectral Matching (NCPSD)

To eliminate spectral bias, RUNNs tunes the frequency bandwidth $[\omega_{\min}, \omega_{\max}]$ of Fourier feature mappings using the **Normalized Cumulative Power Spectral Density (NCPSD)** weighted by the dual Sobolev index $s$:

$$\text{NCPSD}_s(f)(\xi) = \frac{\int_{|\omega| \le \xi} |\hat{f}(\omega)|^2 (1 + |\omega|^2)^s \, d\omega}{\int_{\mathbb{R}^d} |\hat{f}(\omega)|^2 (1 + |\omega|^2)^s \, d\omega}$$

* **Phase 0 ($u^0$):** Computed from source functional $\ell$ with $s = -1$ (or $s = -2$ for $\delta'$).
* **Phase 1 ($r^0$):** Computed from the strong residual with $s = -1$ (or $s = -2$).
* **Phase $k \ge 2$ ($r^{k-1}$):** Computed from the energy representative with $s = 1$ (or $s = 0$).

---

## Hybrid LS/Adam Optimization

For any network ansatz $u_\theta(x) = \sum_{j=1}^M W_j \phi_j(x; \theta_H) \cdot \xi(x)$:

1. **Least-Squares (LS) Step:** Solves the linear system analytically:
   
   $$\mathbf{A} W = \mathbf{b}, \quad A_{ij} = \sum_{k=1}^{N_q} w_k \mathcal{D}\phi_i(x_k) \mathcal{D}\phi_j(x_k)$$
   
   instantly projecting the error onto the optimal subspace floor.
2. **Adam Step:** Executes gradient descent updates on non-linear parameters $\theta_H$ (frequencies, hidden weights, biases).

---

## Repository Structure

```plaintext
RUNNs/
├── paper_scripts/                     # Master scripts reproducing all paper experiments
│   ├── run_all_experiments.sh         # One-click bash runner for all paper benchmarks
│   ├── run_exp_1_0_adam.py            # Exp 5.1.1: 1D Weak Poisson, pure Adam baseline
│   ├── run_exp_1_1_lsadam.py          # Exp 5.1.2: 1D Weak Poisson, hybrid LS/Adam acceleration
│   ├── run_exp_1_2_highfreq.py        # Exp 5.1.3: 1D High-frequency sin(40*pi*x) resolution
│   ├── run_rho_study.py               # Exp 5.2: Step size rho sensitivity (LS/Adam)
│   ├── run_rho_study_no_ls.py         # Exp 5.2: Step size rho sensitivity (Pure Adam)
│   ├── run_exp_1_3_ultraweak.py       # Exp 5.3: 1D Ultra-weak Poisson with singular H^-2 source
│   └── run_exp_strong_2d.py           # Exp 5.4: 2D Strong Poisson & passive variance reduction
├── models.py                          # Neural network architectures (Fourier, Siren, HybridSirenNet)
├── losses.py                          # Variational energy functionals (Ritz, WeakUzawa, Adjoint)
├── linear_solvers.py                  # Preconditioned least-squares linear solvers
├── integration.py                     # Stratified stochastic quadratures (1D and 2D)
├── importance_sampling.py             # Importance sampling quadrature for singular H^-2 sources
├── equispaced_initializer.py          # Equispaced kernel/bias initializers for ReLU^3 networks
├── fourier_utils.py                   # FFT, Sobolev-weighted NCPSD, and spectral bandwidth selection
├── callbacks.py                       # Global H1/H2 error evaluation & variance tracking callbacks
├── requirements.txt                   # Python dependencies
└── README.md                          # Repository documentation
```

---

## Paper Experiments & Figure Mapping

All experiments correspond exactly to Section 5 of the manuscript:

| Section | Description | Problem & PDE | Architecture & Optimizer | Figures Generated | Script |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **5.1.1** | Adam Baseline | $-u'' = f$, $u^* = \sin(\pi x)$ | Shallow ($L=1$), Pure Adam (6k ep.) | Figs. 0, 1, 2, 3, 4 | [`run_exp_1_0_adam.py`](paper_scripts/run_exp_1_0_adam.py) |
| **5.1.2** | Hybrid LS/Adam | $-u'' = f$, $u^* = \sin(\pi x)$ | Shallow ($L=1$), Hybrid LS/Adam (3k ep.) | Figs. 5, 6, 7, 8, 9 | [`run_exp_1_1_lsadam.py`](paper_scripts/run_exp_1_1_lsadam.py) |
| **5.1.3** | High-Frequency | $-u'' = f$, $u^* = \sin(40\pi x)$ | Deep ($L=2$), Hybrid LS/Adam | Figs. 10, 11, 12, 13, 14 | [`run_exp_1_2_highfreq.py`](paper_scripts/run_exp_1_2_highfreq.py) |
| **5.2** | $\rho$-Sensitivity | $\rho \in \{0.2, 0.5, 1.0, 1.5, 2.0, 2.5\}$ | Shallow ($L=1$), LS/Adam vs. Adam | Figs. 23, 24 | [`run_rho_study.py`](paper_scripts/run_rho_study.py) / [`run_rho_study_no_ls.py`](paper_scripts/run_rho_study_no_ls.py) |
| **5.3** | Ultra-Weak $H^{-2}$ | $-u'' = \delta'$, $u^* = \frac{x+1}{2} - H(x)$ | $\text{ReLU}^3$ Adjoint, Hybrid LS/Adam | Figs. 15, 16, 17, 25 | [`run_exp_1_3_ultraweak.py`](paper_scripts/run_exp_1_3_ultraweak.py) |
| **5.4** | 2D Strong Poisson | $-\Delta u = f$ in $(-1, 1)^2$ | 256 FF + 2 tanh, Hybrid LS/Adam vs. PINN | Figs. 18, 19, 20, 21, 22 | [`run_exp_strong_2d.py`](paper_scripts/run_exp_strong_2d.py) |

---

## Installation & Quick Start

### 1. Prerequisites

Create and activate a Python 3.9+ virtual environment:

```bash
python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

### 2. Reproduce All Paper Results

To run the complete benchmark suite and export all figure CSVs:

```bash
cd paper_scripts
bash run_all_experiments.sh
```

### 3. Running an Individual Experiment

You can execute any individual experiment directly. For example, to run the 2D Strong Poisson problem with passive variance reduction:

```bash
cd paper_scripts
python run_exp_strong_2d.py
```

All generated CSVs and checkpoints are automatically exported to the local `results/` directory (gitignored).

---

## Citation

If you use this code or methodology in your research, please cite:

```bibtex
@article{herrera2026runns,
  title   = {RUNNs: Ritz--Uzawa Neural Networks for Solving Variational Problems},
  author  = {Herrera, Pablo and Taylor, Jamie M. and Uriarte, Carlos and Muga, Ignacio and Pardo, David and van der Zee, Kristoffer G.},
  journal = {arXiv preprint},
  year    = {2026}
}
```
