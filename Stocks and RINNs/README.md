# Stocks and RINNs

Rank-inspired neural networks for forward Black-Scholes and Heston-Hull-White option-pricing PDEs.

The latest outcome is in [RESULTS.md](RESULTS.md). User-facing error tables compare only with the pricing paper's Table 3, using ordinary price MSE. No comparison with prior local project scores is made there. The RINN source paper's heat-equation relative errors concern a different problem and cannot serve as option-price MSE baselines.

## Implementation

The basic implementation follows Algorithm 2.1: train the tanh hidden basis with the uncentered covariance objective, freeze it, then solve output weights by least squares. The covariance is Phi.T Phi/(K-1), its off-diagonal penalty is the unsquared Frobenius norm, and its diagonal penalty is epsilon times sum(abs(log10(C_ii^2))). The logarithm is internal regularization, not the reported error metric.

The improved implementation uses PDE-loss checkpoint restoration inspired by the authors' RINN-es branch. It also tests affine basis enrichment, column normalization, initialization scales and shallow structured/multiscale feature dictionaries. The pricing-specific dictionary is an explicitly identified application extension. Selection is based on training residuals and validation prices; test prices are evaluated after checkpoint hashes are frozen. Covariance training uses coordinates only, never exact or Monte Carlo interior prices.

See [DIAGNOSIS.md](DIAGNOSIS.md) for the controlled HHW saturation and readout experiments. Both the basic and improved models use full physical-coordinate gradients/Hessians, including all mixed HHW derivatives. Four-dimensional HHW is harder, but dimension alone does not explain the poor initial results.

## Run and test

From this directory:

```powershell
& '../ELM2/.venv/Scripts/python.exe' -m pytest -q
# Original basic RINN benchmark (three seeds; fixed 500 epochs)
& '../ELM2/.venv/Scripts/python.exe' -m stocks_rinns.benchmark --output results/new_basic
# Reproduce the improved candidate search in a NEW output directory
& '../ELM2/.venv/Scripts/python.exe' -m stocks_rinns.refine --data data --output results/new_search --plans deep_small shallow structured pricing_r8 pricing_r10
& '../ELM2/.venv/Scripts/python.exe' -m stocks_rinns.refine --data data --output results/new_search --evaluate
& '../ELM2/.venv/Scripts/python.exe' -m stocks_rinns.report --input results/new_search/comparison.json --output results/new_search/REPORT.md
```

For another environment, use Python 3.10+ and `pip install -e ".[test]"`.
The selected latest models are under `results/improved/`; complete search traces are under `results/refinement_search/`. The search uses seed 47 and a maximum of 200 epochs, checking epochs 1,25,50,100,200. Epoch 0 is diagnostic only. It restores the lowest summed condition-RMSE checkpoint within each plan, then selects plans by validation price MSE. This is an adaptation of RINN-es, not the exact heat-example early-stopping loop.

## Prediction

Pass physical coordinates as an N-by-2 `.npy` array (S,t) for BS or N-by-4 (S,v,r,t) for HHW:

```powershell
& '../ELM2/.venv/Scripts/python.exe' -m stocks_rinns.inference --model bs --checkpoint results/improved/bs.pt --points points.npy --output prices.npy
```

Financial parameters in `data/*_problem.json` must match the checkpoint. These are fixed-parameter forward-pricing surrogates, not inverse calibration models.

## Evaluation scope

BS uses 8,448 analytical-price test points; the final model also receives a new independent test. HHW reuses 24 Monte Carlo reference prices, whose sampling and discretization uncertainty is retained in data/. Raw price MSE is never noise-subtracted. The published author evaluation grids are not fully specified, so lower scores establish numerical comparisons, not identical-protocol superiority. Single-seed refinement does not establish initialization robustness.

Historical controls and model outputs remain in machine-readable files for reproducibility. Source financial equations and reference utilities originated in the user's existing project; this package is self-contained at runtime. Training point and reference hashes are in data/manifest.json. Changing normalization or regularization should use a new result directory.

## Sources

- Peng, Huang and Yi, *Rank-Inspired Neural Network for Solving Partial Differential Equations*, SIAM J. Sci. Comput. 48(3), C453-C478; DOI 10.1137/25M1769995. Supplied PDF: papers/rinn.pdf.
- Author code: https://github.com/Lambda-None/RINN ; inspected commit 99061ffec33dab6cdc5acbaede82e6e87a6a713b, especially Linear/RINN_Heat1D.py and Lib4RINN/Train.py.
- Pricing benchmark: *Towards Fast Option Pricing PDE Solvers Powered by PIELM*, arXiv:2510.04322v1, Table 3. BS PIELM 6.97e-8 / PINN 4.19e-5; HHW PIELM 7.66e-3 / PINN 4.98e-5.
