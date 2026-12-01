"""Restore a saved network for pricing at new physical coordinates."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from .model import Basis,PricingModel
from .improved import EnrichedBasis,ImprovedModel
from .problems import BlackScholes,HestonHullWhite

def load_model(checkpoint,problem):
    saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
    basis=Basis(problem.bounds,saved['widths'])
    torch.testing.assert_close(basis.bounds,saved['state']['bounds'])
    basis.load_state_dict(saved['state'])
    for p in basis.parameters():p.requires_grad_(False)
    model=ImprovedModel(EnrichedBasis(basis,saved['affine']),problem) if 'affine' in saved else PricingModel(basis,problem);model.coef=saved['coef'];model.rank=saved['rank']
    return model

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--model',choices=['bs','hhw'],required=True)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--points',type=Path,required=True,help='Numpy .npy array, physical (S,t) or (S,v,r,t)')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--data',type=Path,default=Path('data'))
    a=p.parse_args()
    problem=(BlackScholes if a.model=='bs' else HestonHullWhite)(**json.loads((a.data/f'{a.model}_problem.json').read_text()))
    points=np.load(a.points)
    if points.ndim!=2 or points.shape[1]!=len(problem.bounds) or not np.isfinite(points).all():raise ValueError('Invalid point array')
    if np.any(points<problem.bounds[:,0]) or np.any(points>problem.bounds[:,1]):raise ValueError('Points outside training domain')
    np.save(a.output,load_model(a.checkpoint,problem).predict(points))
if __name__=='__main__':main()
