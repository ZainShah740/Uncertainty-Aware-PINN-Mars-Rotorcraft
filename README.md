# Uncertainty-Aware Physics-Informed Machine Learning for Predicting Martian Rotorcraft Aerodynamic Performance Under Variable Atmospheric Conditions

**Domain:** Aerospace & Scientific Machine Learning · **Framework:** PyTorch (PINN & Deep Ensemble) · **Status:** Active Research (Phase I Baseline)


## Overview & Research Motivation
Autonomous rotorcraft operating in the Martian atmosphere (such as NASA's *Ingenuity* and next-generation Mars Sample Recovery Helicopters) encounter severe diurnal and seasonal atmospheric density fluctuations ($\rho \approx 0.015\text{--}0.025\ \mathrm{kg/m^3}$) alongside ultra-low chord Reynolds numbers ($Re_c \approx 10^3\text{--}10^5$).

While existing surrogate models accelerate aerodynamic evaluation compared to 3D RANS CFD, a comprehensive synthesis of **19 foundational studies (5 NASA Mars rotorcraft benchmarks + 14 aerodynamic ML/PINN papers)** ([see full 19-paper comparative matrix](./01_literature_synthesis.md)) reveals three critical gaps:
1. **Unconstrained Black-Box Extrapolation:** Data-driven ANNs and regressors violate fundamental fluid conservation laws outside sparse training envelopes.
2. **Static Density Assumptions:** Most Martian surrogates freeze atmospheric density at $\rho = 0.017\ \mathrm{kg/m^3}$.
3. **Deterministic Point Predictions:** Existing PINNs lack real-time epistemic uncertainty bounds ($\mu \pm 2\sigma$) to warn flight controllers when extrapolating into extreme dust-storm or polar-winter regimes.

This repository presents **Phase I** of an ongoing research manuscript developing an **Uncertainty-Aware Physics-Informed Neural Network (UA-PINN)** that embeds rotorcraft momentum and power conservation laws directly into a 5-member PyTorch deep ensemble.

---

## Methodology & Mathematical Formulation
The surrogate maps variable atmospheric density $\rho$ and rotor speed $\Omega$ to thrust $T$, induced velocity $v_i$, and aerodynamic power $P$ using a composite physics-informed objective:

$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{data}} + \lambda_{\text{phys}} \left( \mathcal{L}_{\text{momentum}} + \mathcal{L}_{\text{power}} + \alpha \mathcal{L}_{\text{BEMT}} \right)$$

where momentum conservation enforces $T = 2 \rho A v_i^2$ across $600$ collocation points spanning the full Martian atmospheric envelope ($\rho \in [0.0145, 0.0255]\ \mathrm{kg/m^3}$), and a 5-member deep ensemble quantifies epistemic uncertainty ($\mu(\mathbf{x}) \pm 2\sigma(\mathbf{x})$).

---

## Preliminary Phase I Results

### 1. Physics-Constrained Training Convergence
All 5 ensemble members converge smoothly to a normalized composite loss of $\approx 0.050$ over $2,500$ epochs, simultaneously minimizing sparse sensor error and aerodynamic PDE residuals:

![Training Loss Decomposition](results/01_training_loss_decomposition.png)

### 2. Thrust Prediction & Epistemic Uncertainty Across Variable Densities
Trained on only $N=28$ noisy samples near nominal conditions, the UA-PINN generalizes accurately across low-density dust-storm ($\rho = 0.015\ \mathrm{kg/m^3}$) and high-density polar-winter ($\rho = 0.023\ \mathrm{kg/m^3}$) regimes while widening its $\pm 2\sigma$ uncertainty bands in high-RPM out-of-distribution zones:

![Thrust Prediction with Uncertainty](results/02_thrust_prediction_with_uncertainty.png)

---

## Key Literature Gap Summary (Top 6 Benchmarks)

| Study | Martian / Aero Regime | Architecture | Uncertainty Quantification | Open Gap Addressed Here |
| :--- | :--- | :--- | :--- | :--- |
| **Koning et al. (2023)** | Hover ($Re_c \approx 10^3\text{--}2\cdot 10^4$, $\rho=0.017$) | 3D OVERFLOW RANS vs. CAMRAD II | No | Prohibitive CPU cost; fixed single density |
| **Koning et al. (2022)** | Hover & Forward Flight ($\rho=0.017$) | RotCFD + Feedforward ANN | No | Purely data-driven ANN; no physics loss or UQ |
| **Cornelius & Schmitz (2024)** | Multirotor Flight Envelope ($\rho=1.225$) | Hybrid BEMT-URANS + GPR / DNN | Yes (GPR only) | GPR scales $\mathcal{O}(N^3)$; terrestrial density only |
| **Gu et al. (2024)** | Quadrotor 15D Control | PINN + Monotonicity Loss | Post-hoc CCE | Lacks fluid PDEs and live variance bounds |
| **Singh (2024)** | Subsonic 2D/3D Airfoils ($Re \approx 10^5$) | Neuro-Symbolic Aero-PINN | No | Terrestrial regime; deterministic point outputs |
| **Mathur et al. (2026)** | Martian Airfoil ($Re_c=6,000$, $\rho=0.017$) | Transition SST RANS + PGNN | No | Frozen at single density; no UQ confidence intervals |

---

## Repository Structure & Roadmap
* [`01_literature_synthesis.md`](./01_literature_synthesis.md) — Executive synthesis and 19-paper comparative analysis.
* [`02_martian_bemt_pinn_baseline.ipynb`](./02_martian_bemt_pinn_baseline.ipynb) — End-to-end PyTorch UA-PINN implementation and ensemble evaluation.
* [`Technical_Working_Note.pdf`](./Technical_Working_Note.pdf) — 2-page IEEE-style technical summary of methodology and baseline findings.
* `results/` — High-resolution (300 DPI) convergence and uncertainty quantification figures.

### Ongoing Manuscript Roadmap (Phase II)
- [x] **Phase I:** 19-paper gap synthesis & analytical BEMT/Momentum UA-PINN baseline.
- [ ] **Phase II (In Progress):** Coupling with 2D/3D compressible low-Reynolds RANS CFD datasets across variable Martian $\text{CO}_2$ atmospheric profiles and aleatoric gust perturbations.
