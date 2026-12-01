import time
import numpy as np
import torch
from torch import nn
from .model import Basis,covariance_loss,operator
class EnrichedBasis(nn.Module):
    def __init__(self,net,affine=True):
        super().__init__();self.net=net;self.affine=affine
    def forward(self,x):
        v=self.net(x)
        if not self.affine:return v
        z=2*(x-self.net.bounds[:,0])/(self.net.bounds[:,1]-self.net.bounds[:,0])-1
        return torch.cat([torch.ones_like(x[:,:1]),z,v],1)
    @torch.no_grad()
    def jets(self,x):
        v,g,h=self.net.jets(x)
        if not self.affine:return v,g,h
        d=x.shape[1];scale=2/(self.net.bounds[:,1]-self.net.bounds[:,0]);z=(x-self.net.bounds[:,0])*scale-1
        fixed=torch.cat([torch.ones_like(x[:,:1]),z],1)
        fg=x.new_zeros((len(x),d+1,d));fg[:,1:]=torch.diag(scale)
        fh=x.new_zeros((len(x),d+1,d,d))
        return torch.cat([fixed,v],1),torch.cat([fg,g],1),torch.cat([fh,h],1)
class ImprovedModel:
    def __init__(self,basis,problem):self.basis,self.problem=basis,problem
    def fit(self,c,normalize=True,rcond=1e-12):
        start=time.perf_counter()
        a=torch.cat([operator(self.basis,c.x[i:i+256],c.kind[i:i+256],self.problem)*c.scale[i:i+256] for i in range(0,len(c),256)])
        b=c.target*c.scale
        norms=torch.linalg.vector_norm(a,dim=0).clamp_min(1e-30) if normalize else torch.ones(a.shape[1],dtype=a.dtype)
        sol=torch.linalg.lstsq(a/norms,b,rcond=rcond,driver='gelsd')
        self.coef=sol.solution/norms[:,None];self.rank=int(sol.rank)
        residual=(a@self.coef-b)/c.scale
        self.groups={str(int(k)):float((residual[c.kind==k]**2).mean()) for k in torch.unique(c.kind)}
        self.pde_score=0.
        for k in torch.unique(c.kind):
            m=c.kind==k
            if int(k)==0:
                for sub in [m&(c.x[:,-1]==self.problem.maturity),m&(c.x[:,-1]!=self.problem.maturity)]:
                    if sub.any():self.pde_score+=float((residual[sub]**2).mean().sqrt())
            else:self.pde_score+=float((residual[m]**2).mean().sqrt())
        self.seconds=time.perf_counter()-start
        return self
    @torch.no_grad()
    def predict(self,x):
        x=torch.as_tensor(x,dtype=torch.float64)
        return torch.cat([self.basis(x[i:i+1024])@self.coef for i in range(0,len(x),1024)]).numpy().ravel()
    def save(self,path):
        torch.save({'state':self.basis.net.state_dict(),'widths':self.basis.net.widths,'affine':self.basis.affine,'coef':self.coef,'rank':self.rank},path)
