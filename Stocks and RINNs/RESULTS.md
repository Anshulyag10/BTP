# Improved RINN application: paper comparison

Ordinary raw option-price MSE; no logarithmic error metric. References: pricing paper arXiv:2510.04322v1, Table 3.

| Model | Run | RINN MSE | Paper PIELM MSE | Paper PINN MSE | Below paper PIELM? | Below paper PINN? |
|---|---|---:|---:|---:|---|---|
| bs | pricing_r8 / seed 47 | 7.27106513e-09 | 6.97e-08 | 4.19e-05 | True | True |
| hhw | pricing_r10 / seed 47 | 1.27753757e-04 | 7.66e-03 | 4.98e-05 | True | False |

These are numerical comparisons with published scores, not matched-author test-set reproductions. BS uses 8,448 analytical-price test points; HHW uses 24 saved Monte Carlo references with sampling and time-discretization uncertainty. No reference noise is subtracted. The RINN paper studies other PDEs; its heat-equation errors are not directly comparable with option-price MSE.

## What changed

The covariance loss follows the authors' implementation. The improved version adds PDE-loss-based checkpoint restoration inspired by RINN-es, better-scaled initialization, constant/linear basis enrichment and column-balanced least squares. Additional shallow pricing candidates use structured and multiscale initialization, with strike/expiry-focused features for Black-Scholes. These are explicitly application adaptations, not a literal copy of the heat example.

Each plan selects a positive-epoch checkpoint by the sum of training PDE/boundary/payoff RMSEs. Plans are selected using validation price MSE, then checkpoint hashes are frozen before testing. Epoch-zero diagnostics are not presented as trained RINN results. The checkpoint schedule is a computational adaptation of RINN-es; it is not an exact reproduction of its per-epoch stopping implementation.

See DIAGNOSIS.md for measured HHW failure causes, and results/refinement_search/ for full training traces, failed alternatives and selection evidence. The current score table intentionally compares only with the pricing paper, not prior local projects. Historical machine-readable results are preserved for audit.

Single-seed configuration search does not establish initialization robustness. Fresh BS evaluation is recorded separately; HHW's small Monte Carlo test set remains a limitation.

## Selected result details

- Black-Scholes: pricing_r8, epoch 50, MSE 7.27106513e-9; fresh 8,448-point test (seed 19041) MSE 7.71624286e-9. The original-test MSE is about 9.59 times below the published PIELM score.
- HHW: pricing_r10, epoch 1, MSE 1.27753757e-4; about 59.96 times below the published PIELM score, but about 2.57 times above the published PINN score.

The HHW checkpoint retains only one covariance update. Initialization and feature-space design account for much of the practical gain; these results do not establish that covariance optimization alone improves pricing. The untrained pricing initializer already has similar validation error. Longer training lowered covariance loss while worsening the PDE score, so retaining a useful checkpoint matters.
