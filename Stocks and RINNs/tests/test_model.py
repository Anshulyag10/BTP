import numpy as np
import torch
from stocks_rinns.model import Basis,covariance_loss,operator,PricingModel
from stocks_rinns.problems import BlackScholes,HestonHullWhite,Constraints,PDE,VALUE,S_GAMMA,V_DELTA,R_GAMMA

def test_covariance_matches_paper():
    p=torch.tensor([[1.,2.],[3.,4.],[2.,-1.]],dtype=torch.float64,requires_grad=True)
    c=p.T@p/2
    expected=.01*torch.abs(torch.log10(c.diagonal()**2)).sum()+torch.sqrt(c[0,1]**2+c[1,0]**2)
    torch.testing.assert_close(covariance_loss(p),expected)
    covariance_loss(p).backward();assert torch.isfinite(p.grad).all()

def test_deep_jets_and_hhw_mixed_terms():
    problem=HestonHullWhite();basis=Basis(problem.bounds,(5,4))
    x=torch.tensor([1.1,.2,.04,.5],dtype=torch.float64)
    z,g,h=basis.jets(x[None])
    ag=torch.autograd.functional.jacobian(lambda v:basis(v[None])[0],x)
    ah=torch.stack([torch.autograd.functional.hessian(lambda v:basis(v[None])[0,j],x) for j in range(4)])
    torch.testing.assert_close(g[0],ag,rtol=1e-10,atol=1e-10)
    torch.testing.assert_close(h[0],ah,rtol=1e-10,atol=1e-10)
    c,b,a=problem.coefficients(x[None])
    expected=c[0]*z[0]+ag@b[0]+torch.einsum('de,lde->l',a[0],ah)
    torch.testing.assert_close(operator(basis,x[None],torch.tensor([PDE]),problem)[0],expected)
    for k,v in [(VALUE,z[0]),(S_GAMMA,ah[:,0,0]),(V_DELTA,ag[:,1]),(R_GAMMA,ah[:,2,2])]:
        torch.testing.assert_close(operator(basis,x[None],torch.tensor([k]),problem)[0],v)

def test_manufactured_linear_system_recovery():
    p=BlackScholes();b=Basis(p.bounds,(5,4));x=torch.rand(32,2,dtype=torch.float64)*torch.tensor([4.,1.])
    kind=torch.tensor([PDE]*16+[VALUE]*16);beta=torch.tensor([.5,-.2,.3,.7],dtype=torch.float64)
    target=operator(b,x,kind,p)@beta
    c=Constraints(x,kind,target[:,None],torch.ones(32,1,dtype=torch.float64))
    model=PricingModel(b,p).fit(c)
    np.testing.assert_allclose(model.predict(x),(b(x)@beta).detach().numpy(),rtol=1e-8,atol=1e-8)

def test_hhw_bond_satisfies_pde():
    p=HestonHullWhite();x=torch.tensor([1.1,.2,.04,.5],dtype=torch.float64)
    f=lambda v:p.bond(v[None])[0]
    g=torch.autograd.functional.jacobian(f,x)
    h=torch.autograd.functional.hessian(f,x)
    c,b,a=p.coefficients(x[None])
    residual=c[0]*f(x)+b[0]@g+(a[0]*h).sum()
    assert abs(float(residual))<1e-12
