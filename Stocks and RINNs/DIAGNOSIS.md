# HHW diagnosis and author-code audit

The author heat example (`Linear/RINN_Heat1D.py`) uses tanh [2,512,1024,1], float64, uniform(-1,1) weights, 2,048 residual coordinates, Adam lr=1e-3 and 500 epochs for basic RINN. The repository defaults that example to PIELM; its RINN branch must be enabled explicitly. Its RINN-es branch restores the model selected by PDE/boundary/initial residual loss.

Our covariance formula matches the author's uncentered Gram matrix, unsquared off-diagonal Frobenius norm and logarithmic diagonal penalty. Physical first/second derivatives including mixed HHW derivatives passed independent autograd checks. The exact HHW bond also satisfies the implemented PDE. No evidence of a derivative sign or missing mixed-term bug was found.

## Controlled diagnosis (validation only)

- **Saturation:** Keeping architecture [4,128,512,1], seed, affine enrichment, coordinates and solve fixed, changing initialization range from 1.0 to 0.2 reduced the fraction of second-layer activations with |tanh|>0.99 from 44.50% to 0%. Validation price MSE fell from 0.1577034 to 0.00112109. This is a measured initialization effect, before covariance training.
- **Column scaling is not the root cause:** Rescaling columns before an otherwise unchanged full-rank solve left the large-network validation errors essentially unchanged. It is retained as a numerical safeguard.
- **Simple functions help but do not solve everything:** Appending constant/linear functions to the fixed trained large RINN lowered HHW validation MSE from 0.101705 to 0.0244135. The same enrichment did not improve the untrained large network's validation score, so its benefit is not universal.
- **Covariance and PDE quality differ:** In the shallow search, covariance loss decreased while the PDE residual and validation price error increased. Optimizing feature decorrelation alone is not sufficient for pricing.
- **Dimension is a contributor, not an explanation by itself:** HHW has four coordinates, heterogeneous derivative scales and correlated mixed derivatives. A generic saturated basis must also represent simple stock-price growth, a nonsmooth terminal payoff and multiple boundary conditions. The original global covariance objective does not directly control any of these PDE residuals.

## Improvements under test

PDE-loss-based checkpoint restoration inspired by RINN-es, controlled initialization scales, affine enrichment, column-balanced SVD, and structured/multiscale pricing features. The pricing-specific initialization is an extension, not an author prescription. The final configuration is chosen by validation prices after checkpoint choice by training PDE loss; test prices are unopened until selection is frozen. No analytic interior prices or Monte Carlo prices enter fitting. Epoch-zero models are diagnostics only.

The reported error metric remains ordinary raw price MSE. The logarithm in the internal covariance regularizer is not a log-error benchmark. Final comparisons target only the pricing paper's Table 3 (BS PIELM 6.97e-8, PINN 4.19e-5; HHW PIELM 7.66e-3, PINN 4.98e-5). The RINN paper's heat-equation relative errors cannot be compared directly with option-price MSE.

## Final selection

The validation-selected models use the structured pricing initialization, affine enrichment, and normalized-column SVD. BS retains epoch 50 with SVD cutoff 1e-8; HHW retains epoch 1 with cutoff 1e-10. Neither choice used test prices. The HHW checkpoint's proximity to initialization means the benefit should not be attributed primarily to covariance training. All final paper comparisons and fresh BS results are in RESULTS.md.
