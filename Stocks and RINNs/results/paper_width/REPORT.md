# Basic RINN versus published pricing results

Ordinary raw option-price MSE; no logarithmic error metric. References: pricing paper arXiv:2510.04322v1, Table 3.

| Model | Run | RINN MSE | Paper PIELM MSE | Paper PINN MSE | Below paper PIELM? | Below paper PINN? |
|---|---|---:|---:|---:|---|---|
| bs | basic / seed 47 | 7.63808619e-07 | 6.97e-08 | 4.19e-05 | False | True |
| hhw | basic / seed 47 | 1.05279452e-01 | 7.66e-03 | 4.98e-05 | False | False |

These are numerical comparisons with published scores, not matched-author test-set reproductions. BS uses 8,448 analytical-price test points; HHW uses 24 saved Monte Carlo references with sampling and time-discretization uncertainty. No reference noise is subtracted. The RINN paper studies other PDEs; its heat-equation errors are not directly comparable with option-price MSE.
