"""Basic Algorithm 2.1: uncentered Gram decorrelation, then PDE least squares."""
import time
import numpy as np
import torch
from torch import nn
from .problems import PDE, VALUE, S_GAMMA, V_DELTA, R_GAMMA

class Basis(nn.Module):
    def __init__(self,bounds,widths=(128,256),seed=47,init_range=1.):
        super().__init__()
        self.register_buffer('bounds',torch.as_tensor(bounds,dtype=torch.float64))
        self.widths=tuple(widths)
        with torch.random.fork_rng():
            torch.manual_seed(seed)
            dims=[len(bounds),*widths]
            self.layers=nn.ModuleList([nn.Linear(a,b,dtype=torch.float64) for a,b in zip(dims[:-1],dims[1:])])
            for l in self.layers: nn.init.uniform_(l.weight,-init_range,init_range)
        # Biases retain PyTorch fan-in initialization, matching the author default.
    def forward(self,x):
        z=2*(x-self.bounds[:,0])/(self.bounds[:,1]-self.bounds[:,0])-1
        for l in self.layers:z=torch.tanh(l(z))
        return z
    @torch.no_grad()
    def jets(self,x):
        """Value, physical gradient and full Hessian by the exact chain rule."""
        d=x.shape[1];scale=2/(self.bounds[:,1]-self.bounds[:,0])
        z=(x-self.bounds[:,0])*scale-1
        g=torch.diag(scale).expand(len(x),d,d)
        h=x.new_zeros((len(x),d,d,d))
        for l in self.layers:
            a=l(z);ag=torch.einsum('oi,nid->nod',l.weight,g)
            ah=torch.einsum('oi,nide->node',l.weight,h)
            z=torch.tanh(a);first=1-z*z;second=-2*z*first
            h=first[:,:,None,None]*ah+second[:,:,None,None]*ag[:,:,:,None]*ag[:,:,None,:]
            g=first[:,:,None]*ag
        return z,g,h

def covariance_loss(phi,epsilon=.01):
    if len(phi)<2:raise ValueError('At least two covariance points required')
    c=phi.T@phi/(len(phi)-1) # intentionally uncentered, as Eq. 2.10 and author code
    diag=c.diagonal()
    diagonal=(2*torch.log10(diag.clamp_min(torch.finfo(phi.dtype).tiny))).abs().sum()
    off=c-torch.diag_embed(diag)
    ortho=torch.linalg.vector_norm(off)
    return epsilon*diagonal+ortho

def pretrain(basis,x,epochs=500,lr=.001,epsilon=.01):
    if len(x)<basis.widths[-1]:raise ValueError('Paper requires K >= final hidden width')
    opt=torch.optim.Adam(basis.parameters(),lr=lr);history=[];start=time.perf_counter()
    for epoch in range(epochs):
        opt.zero_grad();loss=covariance_loss(basis(x),epsilon)
        if not torch.isfinite(loss):raise ArithmeticError('Nonfinite covariance loss')
        loss.backward();opt.step()
        if epoch==0 or (epoch+1)%100==0:
            history.append({'epoch':epoch+1,'loss_before_update':float(loss.detach())})
            print('  epoch',epoch+1,'covariance loss',float(loss.detach()),flush=True)
    return history,time.perf_counter()-start

@torch.no_grad()
def operator(basis,x,kind,problem):
    z,g,h=basis.jets(x);out=torch.empty_like(z)
    for k in torch.unique(kind).tolist():
        m=kind==k
        if k==VALUE:out[m]=z[m]
        elif k==PDE:
            c,b,a=problem.coefficients(x[m])
            out[m]=c[:,None]*z[m]+torch.einsum('nd,nld->nl',b,g[m])+torch.einsum('nde,nlde->nl',a,h[m])
        elif k==S_GAMMA:out[m]=h[m,:,0,0]
        elif k==R_GAMMA:out[m]=h[m,:,2,2]
        elif k==V_DELTA:out[m]=g[m,:,1]
        else:raise ValueError(k)
    return out

class PricingModel:
    def __init__(self,basis,problem):self.basis,self.problem=basis,problem
    def fit(self,c,rcond=1e-12):
        start=time.perf_counter();chunks=[]
        for lo in range(0,len(c),256):
            sl=slice(lo,lo+256)
            chunks.append(operator(self.basis,c.x[sl],c.kind[sl],self.problem)*c.scale[sl])
        a=torch.cat(chunks);b=c.target*c.scale
        # Unregularized SVD pseudoinverse, no normal equations or extra output bias.
        sol=torch.linalg.lstsq(a,b,rcond=rcond,driver='gelsd')
        self.coef=sol.solution.detach();self.rank=int(sol.rank)
        self.fit_seconds=time.perf_counter()-start
        self.residual_sse=float(((a@self.coef-b)**2).sum())
        return self
    @torch.no_grad()
    def predict(self,x):
        x=torch.as_tensor(x,dtype=torch.float64)
        return torch.cat([self.basis(x[i:i+1024])@self.coef for i in range(0,len(x),1024)]).numpy().ravel()
    def save(self,path):
        torch.save(dict(state=self.basis.state_dict(),widths=self.basis.widths,coef=self.coef,rank=self.rank),path)
