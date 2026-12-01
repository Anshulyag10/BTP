"""Validation-selected RINN adaptations; test prices remain locked until selection."""
import argparse,copy,json,hashlib,time
from pathlib import Path
import numpy as np
from scipy.stats import qmc
import torch
from .model import Basis,covariance_loss
from .improved import EnrichedBasis,ImprovedModel
from .problems import BlackScholes,HestonHullWhite,Constraints,PDE
PLANS={'deep_small':dict(widths=[128,512],init=.2,broad_bias=False,structured=False),
       'shallow':dict(widths=[1024],init=3.,broad_bias=True,structured=False),
       'structured':dict(widths=[1536],init=10.,broad_bias=True,structured=True)}
PLANS.update({key:dict(widths=[2048],init=1.,broad_bias=False,structured=True,pricing=True,rcond=cut) for key,cut in [('pricing_r8',1e-8),('pricing_r10',1e-10)]})
def write(p,x):p.write_text(json.dumps(x,indent=2))
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--data',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--plans',nargs='+',default=list(PLANS));ap.add_argument('--models',nargs='+',default=['bs','hhw']);ap.add_argument('--seed',type=int,default=47);ap.add_argument('--evaluate',action='store_true');args=ap.parse_args();torch.set_num_threads(4);out=args.output;out.mkdir(parents=True,exist_ok=True)
 if args.evaluate:
  selected=json.loads((out/'selected.json').read_text())
  write(out/'frozen_selection.json',{'selected':selected,'hashes':{n:hashlib.sha256((out/f'{n}.pt').read_bytes()).hexdigest() for n in selected}})
  rows=[]
  for name,record in selected.items():
   p=(BlackScholes if name=='bs' else HestonHullWhite)(**json.loads((args.data/f'{name}_problem.json').read_text()));ck=torch.load(out/f'{name}.pt',weights_only=True);net=Basis(p.bounds,ck['widths']);net.load_state_dict(ck['state']);m=ImprovedModel(EnrichedBasis(net,ck['affine']),p);m.coef=ck['coef']
   ref=np.load(args.data/f'{name}_references.npz');pred=m.predict(ref['test_x']);mse=float(np.mean((pred-ref['test_y'])**2));row=dict(model=name,plan=record['plan'],seed=args.seed,epoch=record['epoch'],validation_mse=record['validation_mse'],test_mse=mse,paper_pielm_mse=6.97e-8 if name=='bs' else 7.66e-3,paper_pinn_mse=4.19e-5 if name=='bs' else 4.98e-5)
   np.savez(out/f'{name}_test_predictions.npz',prediction=pred);rows.append(row);print(row,flush=True)
  write(out/'comparison.json',rows);return
 protocol={'seed':args.seed,'plans':{k:PLANS[k] for k in args.plans},'epochs':200,'checks':[0,1,25,50,100,200],'lr':.001,'epsilon':.01,'affine':True,'normalize_columns':True,'rcond':1e-12,'selection':'Minimum summed per-condition training RMSE among positive-epoch checkpoints within each plan; minimum validation price MSE across plans. Epoch zero is a diagnostic only. Test set unopened during search.','extension':'RINN-es-inspired checkpoint restoration, affine enrichment, initialization and optional structured shallow features; not literal heat-example replication.'}
 write(out/'protocol.json',protocol)
 selected=json.loads((out/'selected.json').read_text()) if (out/'selected.json').exists() else {};trials=json.loads((out/'trials.json').read_text()) if (out/'trials.json').exists() else []
 for name in args.models:
  p=(BlackScholes if name=='bs' else HestonHullWhite)(**json.loads((args.data/f'{name}_problem.json').read_text()));d=np.load(args.data/f'{name}_training.npz');c=Constraints(*(torch.from_numpy(d[k]) for k in ['x','kind','target','scale']));ref=np.load(args.data/f'{name}_references.npz');vx,vy=ref['validation_x'],ref['validation_y'];ox=c.x[c.kind==PDE][:2048]
  for plan in args.plans:
   if any(t['model']==name and t['plan']==plan for t in trials):continue
   settings=PLANS[plan];net=Basis(p.bounds,settings['widths'],args.seed,settings['init'])
   mask=None
   if settings['broad_bias']:
    with torch.random.fork_rng():
     torch.manual_seed(args.seed+100)
     for l in net.layers:torch.nn.init.uniform_(l.bias,-settings['init'],settings['init'])
   if settings['structured']:
    n=settings['widths'][0];mask=torch.ones_like(net.layers[0].weight);mask[:n//4,1:]=0
    if name=='hhw':mask[n//4:n//2,1:3]=0
    with torch.no_grad():net.layers[0].weight.mul_(mask)
   if settings.get('pricing'):
    n=settings['widths'][0];dim=len(p.bounds);h=qmc.Halton(dim+2,scramble=True,seed=args.seed).random(n)
    w,_=np.linalg.qr(2*h[:,:dim]-1,mode='reduced');w[:n//4,1:]=0
    if dim==4:w[n//4:n//2,1:3]=0
    w/=np.maximum(np.linalg.norm(w,axis=1,keepdims=True),1e-15)
    lengths=np.exp(np.log(.3)+h[:,dim]*np.log(30/.3));w*=lengths[:,None];bias=(2*h[:,-1]-1)*lengths
    limiter=np.maximum(1.,(abs(w).sum(1)+abs(bias))/30);w/=limiter[:,None];bias/=limiter
    if dim==2:
     nf=n//2;z=h[:nf];steep=np.exp(np.log(2)+z[:,0]*np.log(128/2));cs=1+.35*(2*z[:,1]-1)**3;ct=1-z[:,2]**3
     ts=steep*(2*z[:,3]-1);ts[:nf//2]=0
     physical=np.column_stack([steep,ts]);pb=-steep*cs-ts*ct
     w[:nf]=physical*(p.bounds[:,1]-p.bounds[:,0])/2;bias[:nf]=pb+physical@p.bounds.mean(1)
    with torch.no_grad():net.layers[0].weight.copy_(torch.tensor(w));net.layers[0].bias.copy_(torch.tensor(bias))
   opt=torch.optim.Adam(net.parameters(),lr=.001);best=None;trace=[];start=time.perf_counter()
   for epoch in range(201):
    if epoch:
     opt.zero_grad();loss=covariance_loss(net(ox));loss.backward()
     if mask is not None:net.layers[0].weight.grad.mul_(mask)
     opt.step()
     if mask is not None:
      with torch.no_grad():net.layers[0].weight.mul_(mask)
    if epoch not in [0,1,25,50,100,200]:continue
    model=ImprovedModel(EnrichedBasis(net,True),p).fit(c,rcond=settings.get('rcond',1e-12))
    val=float(np.mean((model.predict(vx)-vy)**2));r=dict(epoch=epoch,pde_score=model.pde_score,validation_mse=val,groups=model.groups,rank=model.rank,covariance_loss=float(covariance_loss(net(ox)).detach()))
    trace.append(r);print(name,plan,r,flush=True)
    if epoch>0 and (best is None or r['pde_score']<best['pde_score']):
     best=r.copy();model.save(out/f'{name}_{plan}.pt')
   record=dict(model=name,plan=plan,**best,seconds=time.perf_counter()-start)
   trials.append(record);write(out/f'{name}_{plan}_trace.json',trace);write(out/'trials.json',trials)
   if name not in selected or record['validation_mse']<selected[name]['validation_mse']:
    selected[name]=record;(out/f'{name}.pt').write_bytes((out/f'{name}_{plan}.pt').read_bytes());write(out/'selected.json',selected)
if __name__=='__main__':main()
