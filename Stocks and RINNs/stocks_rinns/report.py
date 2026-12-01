"""User-facing comparisons against pricing-paper Table 3 only."""
import json,csv,argparse
from pathlib import Path
PAPER={'bs':{'PIELM':6.97e-8,'PINN':4.19e-5},'hhw':{'PIELM':7.66e-3,'PINN':4.98e-5}}
def render(rows,title):
 lines=[title,'','Ordinary raw option-price MSE; no logarithmic error metric. References: pricing paper arXiv:2510.04322v1, Table 3.','','| Model | Run | RINN MSE | Paper PIELM MSE | Paper PINN MSE | Below paper PIELM? | Below paper PINN? |','|---|---|---:|---:|---:|---|---|']
 for r in rows:
  p=PAPER[r['model']];m=r['test_mse'];tag=r.get('plan','basic')+' / seed '+str(r.get('seed',47))
  lines.append(f"| {r['model']} | {tag} | {m:.8e} | {p['PIELM']:.2e} | {p['PINN']:.2e} | {m<p['PIELM']} | {m<p['PINN']} |")
 lines+=['','These are numerical comparisons with published scores, not matched-author test-set reproductions. BS uses 8,448 analytical-price test points; HHW uses 24 saved Monte Carlo references with sampling and time-discretization uncertainty. No reference noise is subtracted. The RINN paper studies other PDEs; its heat-equation errors are not directly comparable with option-price MSE.']
 return '\n'.join(lines)+'\n'
def report(out,data=None):
 rows=json.loads((out/'results.json').read_text());shown=[r for r in rows if r.get('method')=='RINN_basic']
 (out/'REPORT.md').write_text(render(shown,'# Basic RINN versus published pricing results'))
 with (out/'results.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--input',type=Path,default=Path('results/improved/comparison.json'));ap.add_argument('--output',type=Path,default=Path('RESULTS.md'));a=ap.parse_args()
 rows=json.loads(a.input.read_text());text=render(rows,'# Improved RINN application: paper comparison')
 text+='''\n## What changed\n\nThe covariance loss follows the authors' implementation. The improved version adds PDE-loss-based checkpoint restoration inspired by RINN-es, better-scaled initialization, constant/linear basis enrichment and column-balanced least squares. Additional shallow pricing candidates use structured and multiscale initialization, with strike/expiry-focused features for Black-Scholes. These are explicitly application adaptations, not a literal copy of the heat example.\n\nEach plan selects a positive-epoch checkpoint by the sum of training PDE/boundary/payoff RMSEs. Plans are selected using validation price MSE, then checkpoint hashes are frozen before testing. Epoch-zero diagnostics are not presented as trained RINN results. The checkpoint schedule is a computational adaptation of RINN-es; it is not an exact reproduction of its per-epoch stopping implementation.\n\nSee DIAGNOSIS.md for measured HHW failure causes, and results/refinement_search/ for full training traces, failed alternatives and selection evidence. The current score table intentionally compares only with the pricing paper, not prior local projects. Historical machine-readable results are preserved for audit.\n\nSingle-seed configuration search does not establish initialization robustness. Fresh BS evaluation is recorded separately; HHW's small Monte Carlo test set remains a limitation.\n'''
 a.output.write_text(text)
if __name__=='__main__':main()
