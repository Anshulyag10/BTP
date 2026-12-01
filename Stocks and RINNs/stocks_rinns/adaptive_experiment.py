"""Apply scalar and block PIELM-style selection to frozen improved RINN banks."""
import argparse, hashlib, json, time, math
from pathlib import Path
import numpy as np
import torch
from .adaptive import AdaptiveConfig, adaptive_fit
from .improved import EnrichedBasis
from .model import Basis, operator
from .problems import BlackScholes, HestonHullWhite, Constraints


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2))


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--data',type=Path,required=True)
    ap.add_argument('--base',type=Path,required=True,help='Frozen improved RINN checkpoints')
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--block-size',type=int,default=64)
    ap.add_argument('--models',nargs='+',choices=['bs','hhw'],default=['bs','hhw'])
    ap.add_argument('--algorithms',nargs='+',choices=['aSLELM','aBSLELM','aBSLELM2'],default=['aSLELM','aBSLELM','aBSLELM2'])
    args=ap.parse_args()
    torch.set_num_threads(4)
    args.output.mkdir(parents=True,exist_ok=True)
    specs={'bs':(BlackScholes,6.97e-8,4.19e-5),
           'hhw':(HestonHullWhite,7.66e-3,4.98e-5)}
    result_path=args.output/'adaptive_comparison.json'
    rows=json.loads(result_path.read_text()) if result_path.exists() else []
    protocol_path=args.output/'protocol.json'
    protocol=json.loads(protocol_path.read_text()) if protocol_path.exists() else {'models':{}}
    protocol.update({'feature_bank':'selected frozen improved RINN checkpoint for each problem; no hidden weights updated',
      'selection':'PIELM Schur/GCV forward selection on the weighted PDE/terminal/boundary operator matrix',
      'mandatory_columns':'constant plus all normalized physical-coordinate affine features; learned RINN neurons are optional',
      'scalar':'aSLELM, one learned neuron per admission',
      'block':f'aBSLELM, up to {args.block_size} learned neurons ranked and jointly admitted per step',
      'adaptive_block': 'aBSLELM2, data-adaptive GCV penalty with within-stage penalty updates',
      'penalty':0.01,'ridge':1e-12,'eta':1e-7,'xi':0.0,
      'readout':'final SVD least-squares refit on the selected columns after adaptive admission',
      'selection_data':'training constraints only; validation and test prices do not enter neuron admission',
      'test_protocol':'save and hash selected readouts before opening the existing test reference arrays',
      })
    protocol.setdefault('models',{})
    for name in args.models:
      problem_cls,pielm_mse,pinn_mse=specs[name]
      print(f'[{name}] loading frozen RINN',flush=True)
      problem=problem_cls(**json.loads((args.data/f'{name}_problem.json').read_text()))
      ckpath=args.base/f'{name}.pt'
      ck=torch.load(ckpath,map_location='cpu',weights_only=True)
      net=Basis(problem.bounds,ck['widths']);net.load_state_dict(ck['state']);net.eval()
      basis=EnrichedBasis(net,ck.get('affine',True))
      d=np.load(args.data/f'{name}_training.npz')
      c=Constraints(*(torch.from_numpy(d[k]) for k in ['x','kind','target','scale']))
      b=c.target*c.scale
      parts=[]
      with torch.no_grad():
        for lo in range(0,len(c),128):
          sl=slice(lo,lo+128)
          parts.append(operator(basis,c.x[sl],c.kind[sl],problem)*c.scale[sl])
      a=torch.cat(parts).contiguous()
      # Scale columns for stable admission. Undo this scaling for final readout.
      norms=torch.linalg.vector_norm(a,dim=0).clamp_min(1e-30)
      an=a/norms
      nmandatory=len(problem.bounds)+1
      if an.shape[1] <= nmandatory: raise RuntimeError('no optional RINN neuron columns')
      protocol['models'].setdefault(name,{})
      protocol['models'][name].update({'checkpoint_sha256':hashlib.sha256(ckpath.read_bytes()).hexdigest(),
        'constraints':len(c),'columns_total':int(a.shape[1]),
        'mandatory_affine_columns':nmandatory,'optional_rinn_neurons':int(a.shape[1]-nmandatory)})
      for algorithm in args.algorithms:
        print(f'[{name}] {algorithm}: building adaptive readout',flush=True)
        t0=time.perf_counter()
        penalty=math.inf if algorithm=='aBSLELM2' else 0.01
        cfg=AdaptiveConfig(algorithm=algorithm,block_size=args.block_size,
          penalty=penalty,ridge=1e-12,eta=1e-7,xi=0.,mandatory_count=nmandatory,
          penalty_blend=0.)
        yscale=torch.linalg.vector_norm(b).clamp_min(torch.finfo(b.dtype).tiny)
        selected=adaptive_fit(an,b/yscale,cfg)
        ix=torch.tensor(selected.indices,dtype=torch.long)
        coef_norm=torch.linalg.lstsq(an[:,ix],b/yscale,rcond=1e-12,driver='gelsd').solution*yscale
        coef=coef_norm/norms[ix,None]
        adaptive_neurons=len(selected.indices)-nmandatory
        elapsed=time.perf_counter()-t0
        name_out=f'{name}_{algorithm}.pt'
        torch.save({'base_checkpoint':str(ckpath.name),'indices':ix,'coef':coef,
                    'widths':ck['widths'],'affine':ck.get('affine',True),
                    'algorithm':algorithm},args.output/name_out)
        write(args.output/f'{name}_{algorithm}_trace.json',selected.trace)
        # Freeze all selected outputs before accessing the test prices.
        test_ck=args.output/name_out
        test_hash=hashlib.sha256(test_ck.read_bytes()).hexdigest()
        protocol['models'][name][algorithm]={'neurons_selected':int(adaptive_neurons),
          'mandatory_columns':nmandatory,'selected_columns':int(len(ix)),
          'training_weighted_sse':float(((a[:,ix]@coef-b)**2).sum()),
          'selection_objective':selected.objective,'penalty':selected.penalty,
          'ridge':selected.ridge,'elapsed_seconds':elapsed,'frozen_sha256':test_hash}
        write(args.output/'protocol.json',protocol)
        # Price validation/test with the frozen coefficient vector; only MSE is reported.
        ref=np.load(args.data/f'{name}_references.npz')
        val_pred=[]
        test_pred=[]
        with torch.no_grad():
          for key,store in [('validation_x',val_pred),('test_x',test_pred)]:
            xx=torch.from_numpy(ref[key]).to(torch.float64)
            for lo in range(0,len(xx),512):
              features=basis(xx[lo:lo+512])[:,ix]
              store.append((features@coef).cpu().numpy().ravel())
        vp=np.concatenate(val_pred);tp=np.concatenate(test_pred)
        v_mse=float(np.mean((vp-ref['validation_y'])**2))
        t_mse=float(np.mean((tp-ref['test_y'])**2))
        np.savez(args.output/f'{name}_{algorithm}_predictions.npz',
          validation_prediction=vp,test_prediction=tp,
          validation_target=ref['validation_y'],test_target=ref['test_y'])
        row={'model':name,'algorithm':algorithm,'neurons_selected':int(adaptive_neurons),
          'candidate_neurons':int(a.shape[1]-nmandatory),'validation_mse':v_mse,'test_mse':t_mse,
          'paper_pielm_mse':pielm_mse,'paper_pinn_mse':pinn_mse,'seconds':elapsed,
          'relative_to_paper_pielm':t_mse/pielm_mse,'relative_to_paper_pinn':t_mse/pinn_mse,
          'frozen_sha256':test_hash}
        rows=[r for r in rows if not (r['model']==name and r['algorithm']==algorithm)]
        rows.append(row)
        write(result_path,rows)
        print(row,flush=True)
      del a,an,norms,parts,net,basis,c,b
    protocol['test_evaluated_after_frozen_selection']=True
    write(args.output/'protocol.json',protocol)

if __name__=='__main__':main()
