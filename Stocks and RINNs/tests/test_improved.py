import torch
import numpy as np
from stocks_rinns.model import Basis,operator
from stocks_rinns.improved import EnrichedBasis,ImprovedModel
from stocks_rinns.problems import HestonHullWhite,BlackScholes,Constraints,PDE,VALUE

def test_enriched_derivatives():
 p=HestonHullWhite();b=EnrichedBasis(Basis(p.bounds,[5,4]))
 x=torch.tensor([1.1,.2,.04,.5],dtype=torch.float64)
 v,g,h=b.jets(x[None])
 ag=torch.autograd.functional.jacobian(lambda z:b(z[None])[0],x)
 ah=torch.stack([torch.autograd.functional.hessian(lambda z:b(z[None])[0,j],x) for j in range(v.shape[1])])
 torch.testing.assert_close(g[0],ag);torch.testing.assert_close(h[0],ah)

def test_scaled_solver_recovers_manufactured_price():
 p=BlackScholes();b=EnrichedBasis(Basis(p.bounds,[4]))
 x=torch.rand(64,2,dtype=torch.float64)*torch.tensor([4.,1.]);k=torch.tensor([PDE]*32+[VALUE]*32)
 beta=torch.arange(7,dtype=torch.float64)[:,None]/10
 y=operator(b,x,k,p)@beta;c=Constraints(x,k,y,torch.ones(64,1,dtype=torch.float64))
 m=ImprovedModel(b,p).fit(c)
 np.testing.assert_allclose(m.predict(x),(b(x)@beta).detach().numpy().ravel(),rtol=1e-8,atol=1e-8)
