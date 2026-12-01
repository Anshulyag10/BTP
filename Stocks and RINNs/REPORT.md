# Adaptive neuron selection for RINNs

## Implementation

This experiment adds the four PIELM-style selection algorithms to the Stocks and RINNs project:

- **Scalar (`aSLELM`)** considers one learned neuron at a time and admits it using the GCV rule.
- **Block (`aBSLELM`)** ranks and tests groups of up to 64 learned neurons together, using the block Schur update and GCV rule.
- **Adaptive block (`aBSLELM2`)** adjusts the GCV penalty from observed residual reductions.

For each pricing problem, the selected improved RINN feature network is loaded, frozen, and evaluated through the relevant PDE, terminal, and boundary operators. The constant and physical-coordinate affine features are kept in every model; only the learned RINN neurons are selected. The linear readout is refit by SVD least squares on the selected columns. Hidden weights are not changed during this stage.

Selection uses training constraints only. The validation and test prices are not used to admit neurons or choose settings. Fixed-penalty selectors use penalty 0.01; adaptive-block methods start from an infinite penalty and derive it from GCV residual reductions. All use ridge 1e-12, rank threshold 1e-7, and block size 64. Selected readouts are saved and hashed before evaluation on held-out price references.

## Selector correctness check

The scalar GCV degrees-of-freedom count was corrected to exclude the physical constant term, matching PIELM Algorithm 1. I compared the scalar, block, and adaptive-block update routines with the PIELM project's implementation on identical synthetic design matrices, including selected indices, coefficients, and adaptive penalty. They matched exactly in all three checks. The RINN application extends those updates to retain its constant and coordinate-affine columns as mandatory terms.

## Test MSE compared with the option-pricing paper

Scores are ordinary raw option-price MSE, in squared price units. Paper figures are from Table 3 of the option-pricing paper (arXiv:2510.04322v1). “Factor vs paper PIELM” below means paper PIELM MSE divided by the adaptive RINN MSE, so values above 1 indicate a lower adaptive RINN MSE.

| Model | Selector | Selected learned neurons | Adaptive RINN test MSE | Paper PIELM MSE | Factor vs paper PIELM | Paper PINN MSE |
|---|---|---:|---:|---:|---:|---:|
| Black–Scholes | Scalar `aSLELM` | 2,033 / 2,048 | 6.84366930e-9 | 6.97e-8 | 10.18× | 4.19e-5 |
| Black–Scholes | Block `aBSLELM` | 1,541 / 2,048 | 7.11960430e-9 | 6.97e-8 | 9.79× | 4.19e-5 |
| Black–Scholes | Adaptive block `aBSLELM2` | 736 / 2,048 | 1.38349976e-8 | 6.97e-8 | 5.04× | 4.19e-5 |
| Heston–Hull–White | Scalar `aSLELM` | 2,007 / 2,048 | 1.27199650e-4 | 7.66e-3 | 60.22× | 4.98e-5 |
| Heston–Hull–White | Block `aBSLELM` | 1,882 / 2,048 | 1.27288272e-4 | 7.66e-3 | 60.18× | 4.98e-5 |
| Heston–Hull–White | Adaptive block `aBSLELM2` | 68 / 2,048 | 4.83170268e-3 | 7.66e-3 | 1.59× | 4.98e-5 |

All six runs are below the paper's PIELM MSE. All Black–Scholes runs are below the paper's PINN MSE. None of the Hull–White runs beats the paper's PINN MSE: the scalar and block variants are about 2.55 times higher and adaptive block is about 97 times higher. The adaptive-block variant prunes aggressively on Hull–White but loses accuracy, showing that a smaller readout does not guarantee a better price fit.

## Validation and runtime

| Model | Selector | Validation MSE | Adaptive selection + refit time (s) |
|---|---|---:|---:|
| Black–Scholes | Scalar `aSLELM` | 1.08553091e-8 | 95.312 |
| Black–Scholes | Block `aBSLELM` | 1.12104965e-8 | 6.514 |
| Black–Scholes | Adaptive block `aBSLELM2` | 1.85963906e-8 | 4.706 |
| Heston–Hull–White | Scalar `aSLELM` | 2.38882360e-4 | 80.352 |
| Heston–Hull–White | Block `aBSLELM` | 2.39248180e-4 | 8.577 |
| Heston–Hull–White | Adaptive block `aBSLELM2` | 3.89251512e-3 | 0.407 |

Times cover adaptive readout selection and final least-squares refits. They exclude network loading, operator-matrix construction, and price evaluation. The Hull–White validation set has 12 Monte Carlo reference points and its test set has 24, so those errors are noisy and should be treated as initial checks rather than stable performance estimates. The Black–Scholes comparison uses 4,224 validation and 8,448 test points with analytic prices. The paper's evaluation grids are not fully specified; these are score comparisons, not identical-protocol replications.

## Reproduce

From the project directory, run:

```powershell
python -m stocks_rinns.adaptive_experiment `
  --data data `
  --base results/improved `
  --output results/adaptive_neurons
```

Implementation: `stocks_rinns/adaptive.py` and `stocks_rinns/adaptive_experiment.py`. The full selected-neuron traces, frozen checkpoints, prediction arrays, protocol, and machine-readable comparison are in `results/adaptive_neurons/`. Existing RINN checkpoints and prior score files were left intact. Comparisons in this report use only the option-pricing paper as the external benchmark.

## Two-stage RINN + aRBMELM readout

Implemented `stocks_rinns/two_stage_adaptive.py`. Stage 1 loads the validation-selected RINN checkpoint and freezes all hidden weights $\theta$. Stage 2 applies the aRBMELM residual-layer procedure to the weighted PDE, payoff and boundary system. Each layer selects unused neurons from the fixed RINN feature bank with aBSLELM2, carries the adaptive GCV penalty forward, and subtracts its contribution from the full residual. Validation MSE selects the layer count; an SVD refit of all admitted coefficients is retained only when its validation MSE is better.

The experiment uses a fixed RINN bank because $\theta$ must stay frozen. The original PIELM aRBMELM refreshes its candidate basis at each residual layer, so this is a RINN-coupled adaptation rather than a verbatim reproduction of that implementation. Stage 1 checkpoints are reused; the times below cover Stage 2, including operator-matrix assembly, but not the earlier RINN training.

| Pricing model | Selected residual layers | Selected RINN neurons | Validation MSE | Test MSE | Stage 2 time (s) |
|---|---:|---:|---:|---:|---:|
| Black--Scholes | 3 | 720 | 2.48289566e-8 | 1.97649960e-8 | 4.541 |
| Heston--Hull--White | 2 | 260 | 1.11526632e-3 | 1.39501615e-3 | 3.921 |

The layer count and readout refit choice were selected on validation data. For Black--Scholes the joint SVD refit improved validation MSE; for HHW it did not, so the stagewise readout was retained. Test MSE was evaluated on 8,448 analytic Black--Scholes prices and 24 Monte Carlo HHW prices.

This method did not improve on the best previous one-pass adaptive RINN readouts: the test MSE is 2.89 times higher for Black--Scholes and 10.97 times higher for HHW. It remains below the option-pricing paper's PIELM MSE in both cases (about 3.53x lower for Black--Scholes and 5.49x lower for HHW). It does not beat the paper's HHW PINN result. The HHW estimate is noisy because its test set has only 24 Monte Carlo prices. These results do not support a claim that the two-stage readout is more accurate than the existing RINN readouts.

Results, frozen output checkpoints, layer traces and prediction arrays are in `results/two_stage_adaptive_refit/`. Reproduce from the project directory with:

```powershell
python -m stocks_rinns.two_stage_adaptive `
  --project . `
  --output results/two_stage_adaptive_refit `
  --models bs hhw `
  --layers 4 `
  --block-size 64
```

