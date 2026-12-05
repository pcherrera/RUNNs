#!/bin/bash
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "========================================================="
echo "Running Experiment 5.1.1 (1D Weak Poisson: Adam Baseline)"
echo "========================================================="
python run_exp_1_0_adam.py

echo "========================================================="
echo "Running Experiment 5.1.2 (1D Weak Poisson: Hybrid LS/Adam)"
echo "========================================================="
python run_exp_1_1_lsadam.py

echo "========================================================="
echo "Running Experiment 5.1.3 (1D Weak Poisson: High-Frequency)"
echo "========================================================="
python run_exp_1_2_highfreq.py

echo "========================================================="
echo "Running Experiment 5.2 (Step Size Rho Sensitivity Study)"
echo "========================================================="
python run_rho_study.py
python run_rho_study_no_ls.py

echo "========================================================="
echo "Running Experiment 5.3 (1D Ultra-Weak with H^-2 Source)"
echo "========================================================="
python run_exp_1_3_ultraweak.py

echo "========================================================="
echo "Running Experiment 5.4 (2D Strong Poisson: S1 Formulation)"
echo "========================================================="
python run_exp_strong_2d.py

echo "========================================================="
echo "All paper experiments finished successfully!"
echo "CSVs have been exported to ./results/"
echo "========================================================="

