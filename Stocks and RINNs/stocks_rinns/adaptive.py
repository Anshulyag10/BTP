"""Scalar and block adaptive readout selection for frozen RINN feature banks.

The selection updates follow the Schur/GCV logic in the sibling PIELM project.
Unlike a standard PIELM fit, the RINN feature network is first trained and frozen;
the constant and coordinate-affine columns are mandatory, and only learned
neuron columns are admitted adaptively.
"""
from dataclasses import dataclass, field
import math
import torch


def gcv(rho, count, n, penalty):
    den = 1 - count * penalty / n
    return math.inf if den <= 0 else rho / (n * den * den)


def penalty_root(rho0, rho1, n0, n1, n):
    if not (0 <= rho1 < rho0 and n1 > n0):
        return 0.0
    ratio = rho1 / rho0
    delta = ((rho0-rho1)/rho0)/(1+math.sqrt(ratio))
    return n*delta/(n1-n0+n0*delta)


@dataclass
class AdaptiveConfig:
    algorithm: str = "aSLELM"
    block_size: int = 64
    penalty: float = 0.01
    ridge: float = 1e-12
    eta: float = 1e-7
    xi: float = 0.0
    mandatory_count: int = 1
    retries: int = 5
    penalty_blend: float = 1.0


@dataclass
class Selection:
    indices: list
    beta: torch.Tensor
    penalty: float
    ridge: float
    objective: float
    residual_sse: float
    trace: list = field(default_factory=list)


def adaptive_fit(a, y, cfg):
    """Select optional columns from weighted design ``a`` using GCV admission.

    ``a`` should be column-normalized. Its first ``mandatory_count`` columns
    are retained in every fit (constant and coordinate-affine basis terms).
    """
    if a.ndim != 2 or y.ndim != 2 or len(a) != len(y):
        raise ValueError("incompatible design and targets")
    if cfg.algorithm not in ("aSLELM", "aBSLELM", "aBSLELM2"):
        raise ValueError("unknown adaptive algorithm")
    if not 1 <= cfg.mandatory_count < a.shape[1]:
        raise ValueError("invalid mandatory column count")
    if cfg.algorithm == "aSLELM":
        block_size = 1
    else:
        block_size = cfg.block_size
    ridge = cfg.ridge
    last = None
    for _ in range(cfg.retries+1):
        try:
            return _fit(a, y, cfg, ridge, block_size)
        except (torch.linalg.LinAlgError, ArithmeticError) as exc:
            last = exc
            ridge = 2*max(ridge, math.sqrt(torch.finfo(a.dtype).eps))
    raise ArithmeticError(f"adaptive RINN solve failed: {last}")


def _fit(a, y, cfg, ridge, block_size):
    n, total = a.shape
    selected = list(range(cfg.mandatory_count))
    h = a[:, selected]
    gram = h.T@h + ridge*torch.eye(len(selected), dtype=a.dtype, device=a.device)
    chol = torch.linalg.cholesky(gram)
    eye = torch.eye(len(selected), dtype=a.dtype, device=a.device)
    inv_upper = torch.linalg.solve_triangular(chol.T, eye, upper=True)
    beta = torch.cholesky_solve(h.T@y, chol)
    rho = float(((y-h@beta)**2).sum()+ridge*(beta**2).sum())
    initial = float((y*y).sum())
    remaining = list(range(cfg.mandatory_count, total))
    traces, accepted = [], 0
    refreshed = False

    def rank(candidates):
        if not candidates:
            return []
        u = a[:, candidates]
        cross = h.T@u
        proj = inv_upper@(inv_upper.T@cross)
        orth = u-h@proj
        denom = (orth*orth).sum(0)+ridge*(proj*proj).sum(0)
        v = u.T@(y-h@beta)
        score = (v*v).sum(1)/denom.clamp_min(torch.finfo(a.dtype).eps)
        return [candidates[i] for i in torch.argsort(score, descending=True).tolist()]

    remaining = rank(remaining)
    penalty=cfg.penalty
    adjusted=False
    while remaining and len(selected) < n:
        trial = remaining[:min(block_size, n-len(selected))]
        d = a[:, trial]
        cross = h.T@d
        proj = inv_upper@(inv_upper.T@cross)
        orth = d-h@proj
        schur = orth.T@orth + ridge*(proj.T@proj)
        schur = (schur+schur.T)/2
        norms = (d*d).sum(0).clamp_min(torch.finfo(a.dtype).tiny)
        keep, cond = [], schur.clone()
        for j in range(len(trial)):
            fraction = float(cond[j,j]/norms[j])
            if fraction > cfg.eta**2 and (cfg.xi == 0 or fraction < (1-cfg.xi)**2):
                keep.append(j)
                col = cond[:,j].clone()
                cond -= torch.outer(col,col)/cond[j,j]
        rejected = {trial[j] for j in range(len(trial)) if j not in keep}
        remaining = [i for i in remaining if i not in rejected]
        if not keep:
            continue
        trial = [trial[j] for j in keep]
        d, cross, proj = d[:,keep], cross[:,keep], proj[:,keep]
        schur = schur[keep][:,keep] + ridge*torch.eye(len(keep),dtype=a.dtype,device=a.device)
        chol_s = torch.linalg.cholesky(schur)
        v = d.T@y-cross.T@beta
        gamma = torch.cholesky_solve(v,chol_s)
        improvement = float((v*gamma).sum())
        rho_new = max(0.,rho-improvement)
        prefix_improvement = 0.
        if len(trial)>1:
            prefix = torch.linalg.cholesky(schur[:-1,:-1])
            pg = torch.cholesky_solve(v[:-1],prefix)
            prefix_improvement=float((v[:-1]*pg).sum())
        before=max(rho_new,rho-prefix_improvement)
        count_after=len(selected)+len(trial)
        # PIELM Algorithm 1 excludes its physical constant from both GCV
        # degrees-of-freedom counts; block algorithms count every selected term.
        gcv_after=count_after-(1 if cfg.algorithm=="aSLELM" else 0)
        count_before=gcv_after-1
        if cfg.algorithm=="aBSLELM2" and accepted==1 and not adjusted:
            threshold=penalty_root(before,rho_new,count_before,count_after,n)
            penalty=min(penalty,threshold*(1-1e-6))
            adjusted=True
            traces.append({"event":"penalty","value":penalty})
        score0=gcv(before,count_before,n,penalty)
        score1=gcv(rho_new,gcv_after,n,penalty)
        accept=(accepted==0 or (math.isfinite(score1) and score1<=score0))
        if not accept:
            if not refreshed:
                remaining=rank(remaining)
                refreshed=True
                traces.append({"event":"rerank"})
                continue
            traces.append({"event":"stop_gcv","neurons":len(selected)-cfg.mandatory_count})
            break
        old=len(selected)
        inv_s=torch.linalg.solve_triangular(chol_s.T,torch.eye(len(trial),dtype=a.dtype,device=a.device),upper=True)
        new_inv=a.new_zeros((old+len(trial),old+len(trial)))
        new_inv[:old,:old]=inv_upper
        new_inv[:old,old:]=-proj@inv_s
        new_inv[old:,old:]=inv_s
        beta=torch.cat((beta-proj@gamma,gamma))
        selected.extend(trial)
        h=a[:,selected]
        inv_upper=new_inv
        actual=float(((y-h@beta)**2).sum()+ridge*(beta**2).sum())
        tol=2e-6*max(initial,1e-20)
        if not math.isfinite(actual) or actual>rho+tol:
            # Stabilize drift with an augmented QR solve on the same selected set.
            eye2=torch.eye(len(selected),dtype=a.dtype,device=a.device)
            aug=torch.cat((h,math.sqrt(ridge)*eye2))
            q,r=torch.linalg.qr(aug,mode="reduced")
            rhs=torch.cat((y,y.new_zeros((len(selected),y.shape[1]))))
            beta=torch.linalg.solve_triangular(r,q.T@rhs,upper=True)
            inv_upper=torch.linalg.solve_triangular(r,eye2,upper=True)
            actual=float(((y-h@beta)**2).sum()+ridge*(beta**2).sum())
            if not math.isfinite(actual) or actual>rho+tol:
                raise ArithmeticError("selected RINN objective increased after refresh")
        rho=actual
        remaining=[i for i in remaining if i not in set(trial)]
        accepted+=1
        refreshed=False
        traces.append({"event":"accept","neurons":len(selected)-cfg.mandatory_count,
                       "block":len(trial),"objective":rho,"gcv":score1})
        if cfg.algorithm=="aBSLELM2" and cfg.penalty_blend>0 and accepted>=2:
            root=penalty_root(before,rho_new,count_before,count_after,n)
            if root>0:
                blend=cfg.penalty_blend
                penalty=min(cfg.penalty,root*(1-1e-6) if blend==1 else
                            (1-blend)*penalty+blend*root*(1-1e-6))
                traces.append({"event":"within_layer_penalty","value":penalty})
    return Selection(selected,beta,penalty,ridge,rho,
                     float(((y-h@beta)**2).sum()),traces)
