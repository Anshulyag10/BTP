"""Run a prespecified, paired basic-RINN / random-feature control benchmark."""
import argparse,copy,json,time,hashlib
from pathlib import Path
import numpy as np
import torch
from .model import Basis,PricingModel,pretrain,covariance_loss
from .problems import BlackScholes,HestonHullWhite,Constraints,PDE

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--data',type=Path,default=Path('data'))
    parser.add_argument('--output',type=Path,default=Path('results/basic'))
    parser.add_argument('--epochs',type=int,default=500)
    parser.add_argument('--widths',nargs='+',type=int,default=[128,256])
    parser.add_argument('--seeds',nargs='+',type=int,default=[47,48,49])
    parser.add_argument('--models',nargs='+',choices=['bs','hhw'],default=['bs','hhw'])
    a=parser.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4)
    protocol={'algorithm':'Basic RINN Algorithm 2.1, fixed final epoch; no early stopping','widths':a.widths,'epochs':a.epochs,'seeds':a.seeds,'lr':.001,'epsilon':.01,'covariance_points':2048,'dtype':'float64','initial_weights':'uniform(-1,1)','bias':'PyTorch default fan-in uniform','coordinates':'affine normalized to [-1,1]; PDE derivatives in physical coordinates','readout':'SVD least squares, rcond=1e-12, no output bias or ridge','metric':'ordinary raw price MSE','architecture_note':'CPU-sized basic implementation, not a reproduction of paper benchmark architectures','selection':'None: all seeds and both methods reported, fixed final epoch; exact/MC prices excluded from training','torch':torch.__version__,'numpy':np.__version__,'source_hashes':{f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in Path(__file__).parent.glob('*.py')}}
    dest=a.output/'protocol.json'
    if dest.exists() and json.loads(dest.read_text())!=protocol:raise ValueError('Use a new output directory for a different protocol')
    dest.write_text(json.dumps(protocol,indent=2))
    rows=json.loads((a.output/'results.json').read_text()) if (a.output/'results.json').exists() else []
    for name in a.models:
        p=(BlackScholes if name=='bs' else HestonHullWhite)(**json.loads((a.data/f'{name}_problem.json').read_text()))
        t=np.load(a.data/f'{name}_training.npz');c=Constraints(*(torch.from_numpy(t[k]) for k in ['x','kind','target','scale']))
        ref=np.load(a.data/f'{name}_references.npz')
        # Fixed broad-domain residual points; no target values used in pretraining.
        ox=c.x[c.kind==PDE][:2048]
        for seed in a.seeds:
            if sum(r['model']==name and r['seed']==seed for r in rows)==2:continue
            basis=Basis(p.bounds,a.widths,seed)
            for method in ['PIELM_matched','RINN_basic']:
                if any(r['model']==name and r['seed']==seed and r['method']==method for r in rows):continue
                print('RUN',name,seed,method,flush=True)
                net=copy.deepcopy(basis)
                initial_loss=float(covariance_loss(net(ox)).detach());history=[];pre_seconds=0.
                if method=='RINN_basic':history,pre_seconds=pretrain(net,ox,a.epochs)
                final_loss=float(covariance_loss(net(ox)).detach())
                for param in net.parameters():param.requires_grad_(False)
                model=PricingModel(net,p).fit(c)
                tag=f'{name}_{seed}_{method}'
                model.save(a.output/f'{tag}.pt')
                # Persist model before touching evaluation prices.
                pred=model.predict(ref['test_x']);val=model.predict(ref['validation_x'])
                if not np.isfinite(pred).all():raise ArithmeticError('Nonfinite prices')
                row=dict(model=name,seed=seed,method=method,test_mse=float(np.mean((pred-ref['test_y'])**2)),validation_mse=float(np.mean((val-ref['validation_y'])**2)),rank=model.rank,features=a.widths[-1],train_rows=len(c),pretrain_seconds=pre_seconds,solve_seconds=model.fit_seconds,total_seconds=pre_seconds+model.fit_seconds,initial_covariance_loss=initial_loss,final_covariance_loss=final_loss,weighted_train_sse=model.residual_sse)
                np.savez(a.output/f'{tag}_predictions.npz',test=pred,validation=val)
                (a.output/f'{tag}_history.json').write_text(json.dumps(history,indent=2))
                rows.append(row);(a.output/'results.json').write_text(json.dumps(rows,indent=2));print(row,flush=True)
    from .report import report
    report(a.output,a.data)
if __name__=='__main__':main()
