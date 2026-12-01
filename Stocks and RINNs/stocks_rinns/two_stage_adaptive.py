"""RINN-frozen, aRBMELM-style residual layers on a fixed feature bank.

Stage 1 is an already trained RINN checkpoint. Stage 2 freezes every hidden
weight, partitions its neuron bank into residual layers, and adapts only the
linear readouts with the existing aBSLELM2 selector.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from .adaptive import AdaptiveConfig, adaptive_fit
from .improved import EnrichedBasis
from .model import Basis, operator
from .problems import BlackScholes, HestonHullWhite, Constraints


def _write(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2))


def _matrix(basis, constraints, problem, chunk=128):
    pieces = []
    with torch.no_grad():
        for start in range(0, len(constraints), chunk):
            sl = slice(start, start + chunk)
            pieces.append(operator(basis, constraints.x[sl], constraints.kind[sl], problem)
                          * constraints.scale[sl])
    return torch.cat(pieces).contiguous()


def fit_residual_layers(design, target, val_features, val_target, *, dimensions,
                        candidate_neurons, layers=4, block_size=64, seed=2718,
                        ridge=1e-12, eta=1e-7):
    """Greedy residual layers over unused columns of one frozen RINN bank."""
    affine_count = dimensions + 1  # constant plus normalized coordinates
    if design.shape[1] != affine_count + candidate_neurons:
        raise ValueError("unexpected fixed RINN feature-bank shape")
    available = np.arange(candidate_neurons)
    rng = np.random.default_rng(seed)
    rng.shuffle(available)
    residual = target.clone()
    val_prediction = np.zeros(len(val_target), dtype=np.float64)
    records, selected_global, selected_coefficients = [], [], []
    penalty = math.inf
    best_layer, best_validation_mse = 0, math.inf
    best_snapshot = None

    for layer_number in range(1, layers + 1):
        if len(available) == 0:
            break
        local_neurons = available
        global_columns = np.concatenate((np.arange(affine_count), affine_count + local_neurons))
        layer_design = design[:, global_columns]
        norms = torch.linalg.vector_norm(layer_design, dim=0).clamp_min(1e-30)
        normalized = layer_design / norms
        target_scale = torch.linalg.vector_norm(residual).clamp_min(torch.finfo(target.dtype).tiny)
        cfg = AdaptiveConfig(
            algorithm="aBSLELM2", block_size=block_size, penalty=penalty,
            ridge=ridge, eta=eta, xi=0.0, mandatory_count=affine_count,
            penalty_blend=1.0,
        )
        selector = adaptive_fit(normalized, residual / target_scale, cfg)
        chosen = torch.as_tensor(selector.indices, dtype=torch.long)
        coefficient = selector.beta * target_scale / norms[chosen, None]
        residual = residual - layer_design[:, chosen] @ coefficient

        chosen_global = global_columns[chosen.cpu().numpy()]
        selected_global.append(chosen_global)
        selected_coefficients.append(coefficient.detach().cpu())
        used = set((chosen_global[chosen_global >= affine_count] - affine_count).tolist())
        available = np.asarray([j for j in available if j not in used], dtype=np.int64)
        val_prediction += (val_features[:, chosen_global] @ coefficient).detach().cpu().numpy().ravel()
        validation_mse = float(np.mean((val_prediction - val_target) ** 2))
        record = {
            "layer": layer_number,
            "candidate_neurons": int(len(local_neurons)),
            "selected_neurons": int(sum(g >= affine_count for g in chosen_global)),
            "selected_columns_including_layer_affine": int(len(chosen_global)),
            "adaptive_penalty": selector.penalty if math.isfinite(selector.penalty) else None,
            "weighted_training_residual_sse": float((residual ** 2).sum()),
            "validation_mse": validation_mse,
            "trace": selector.trace,
        }
        records.append(record)
        if validation_mse < best_validation_mse:
            best_layer = layer_number
            best_validation_mse = validation_mse
            best_snapshot = (list(selected_global), list(selected_coefficients))
        if math.isfinite(selector.penalty):
            penalty = selector.penalty
        elif not math.isfinite(penalty):
            penalty = 0.01

    if best_snapshot is None:
        raise RuntimeError("aRBMELM readout did not admit any residual layer")
    cols, coefs = best_snapshot
    stagewise_validation_prediction = np.zeros(len(val_target), dtype=np.float64)
    for columns, coefficients in zip(cols[:best_layer], coefs[:best_layer]):
        ix = torch.as_tensor(columns, dtype=torch.long)
        stagewise_validation_prediction += (val_features[:, ix] @ coefficients).detach().cpu().numpy().ravel()
    # aRBMELM's optional stable readout refit: jointly update beta on the union
    # of neurons admitted by the residual layers, with the affine basis included once.
    admitted = sorted({int(j) for c in cols[:best_layer] for j in c if j >= affine_count})
    output_columns = np.asarray(list(range(affine_count)) + admitted, dtype=np.int64)
    refit_design = design[:, output_columns]
    refit_norms = torch.linalg.vector_norm(refit_design, dim=0).clamp_min(1e-30)
    refit = torch.linalg.lstsq(refit_design / refit_norms, target,
                               rcond=1e-12, driver="gelsd").solution / refit_norms[:, None]
    refit_validation_prediction = (val_features[:, output_columns] @ refit).detach().cpu().numpy().ravel()
    refit_validation_mse = float(np.mean((refit_validation_prediction - val_target) ** 2))
    use_refit = refit_validation_mse <= best_validation_mse
    if use_refit:
        output_coefficients = refit.detach().cpu().numpy()
        output_validation_prediction = refit_validation_prediction
        output_validation_mse = refit_validation_mse
        readout_mode = "joint_svd_refit_of_admitted_neurons"
    else:
        output_columns = np.asarray([int(j) for c in cols[:best_layer] for j in c], dtype=np.int64)
        output_coefficients = [c.numpy() for c in coefs[:best_layer]]
        output_validation_prediction = stagewise_validation_prediction
        output_validation_mse = best_validation_mse
        readout_mode = "stagewise_residual_layers"
    return {
        "selected_layers": best_layer,
        "validation_mse": output_validation_mse,
        "stagewise_validation_mse": best_validation_mse,
        "joint_refit_validation_mse": refit_validation_mse,
        "readout_mode": readout_mode,
        "layer_trace": records,
        "selected_columns_by_layer": [c.tolist() for c in cols[:best_layer]],
        "coefficients_by_layer": [c.numpy() for c in coefs[:best_layer]],
        "output_columns": output_columns.tolist(),
        "output_coefficients": output_coefficients,
        "selected_neurons": int(sum(np.sum(c >= affine_count) for c in cols[:best_layer])),
        "affine_count_per_layer": affine_count,
        "validation_prediction": output_validation_prediction,
    }


def run_case(project: Path, output: Path, name: str, *, layers=4,
             block_size=64, seed=2718):
    problem_cls = BlackScholes if name == "bs" else HestonHullWhite
    problem = problem_cls(**json.loads((project / "data" / f"{name}_problem.json").read_text()))
    checkpoint_path = project / "results" / "improved" / f"{name}.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    net = Basis(problem.bounds, checkpoint["widths"])
    net.load_state_dict(checkpoint["state"])
    net.eval()
    basis = EnrichedBasis(net, checkpoint.get("affine", True))
    if not basis.affine:
        raise ValueError("the residual experiment expects the frozen affine-enriched RINN bank")
    frozen_hash = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()

    data = np.load(project / "data" / f"{name}_training.npz")
    constraints = Constraints(*(torch.from_numpy(data[k]) for k in ("x", "kind", "target", "scale")))
    refs = np.load(project / "data" / f"{name}_references.npz")
    start = time.perf_counter()
    design = _matrix(basis, constraints, problem)
    target = constraints.target * constraints.scale
    val_x = torch.from_numpy(refs["validation_x"])
    with torch.no_grad():
        val_features = torch.cat([basis(val_x[i:i+512]) for i in range(0, len(val_x), 512)])
    d = len(problem.bounds)
    neuron_count = design.shape[1] - (d + 1)
    max_layers = min(layers, neuron_count)
    result = fit_residual_layers(
        design, target, val_features, refs["validation_y"], dimensions=d,
        candidate_neurons=neuron_count, layers=max_layers, block_size=block_size, seed=seed,
    )
    stage2_seconds = time.perf_counter() - start

    model_path = output / f"{name}_two_stage_aRBMELM.pt"
    model_coefficients = result["output_coefficients"]
    if isinstance(model_coefficients, list):
        model_coefficients = [torch.from_numpy(c) for c in model_coefficients]
    else:
        model_coefficients = torch.from_numpy(model_coefficients)
    frozen_model = {
        "format": "frozen_rinn_plus_adaptive_residual_readout_v1",
        "base_checkpoint": checkpoint_path.name,
        "base_sha256": frozen_hash,
        "model": name,
        "widths": checkpoint["widths"],
        "affine": True,
        "selected_layers": result["selected_layers"],
        "readout_mode": result["readout_mode"],
        "output_columns": result["output_columns"],
        "output_coefficients": model_coefficients,
    }
    torch.save(frozen_model, model_path)
    fitted_hash = hashlib.sha256(model_path.read_bytes()).hexdigest()

    # Test references are read only after the stage-2 architecture and beta are frozen.
    test_x = torch.from_numpy(refs["test_x"])
    with torch.no_grad():
        test_prediction = np.zeros(len(test_x), dtype=np.float64)
        output_columns = result["output_columns"]
        output_coefficients = result["output_coefficients"]
        for i in range(0, len(test_x), 512):
            xx = test_x[i:i+512]
            values = basis(xx)
            ix = torch.as_tensor(output_columns, dtype=torch.long)
            if result["readout_mode"] == "joint_svd_refit_of_admitted_neurons":
                coef = torch.from_numpy(output_coefficients)
                test_prediction[i:i+len(xx)] = (values[:, ix] @ coef).numpy().ravel()
            else:
                offset = 0
                for columns, coefficients in zip(result["selected_columns_by_layer"], result["coefficients_by_layer"]):
                    l_ix = torch.as_tensor(columns, dtype=torch.long)
                    coef = torch.from_numpy(coefficients)
                    test_prediction[i:i+len(xx)] += (values[:, l_ix] @ coef).numpy().ravel()
    test_mse = float(np.mean((test_prediction - refs["test_y"]) ** 2))
    np.savez(output / f"{name}_two_stage_aRBMELM_predictions.npz",
             validation_prediction=result["validation_prediction"], test_prediction=test_prediction,
             test_target=refs["test_y"])
    report = {
        "model": name,
        "method": "RINN stage 1 frozen theta; aRBMELM-style residual layers adapt beta in stage 2",
        "base_checkpoint": checkpoint_path.name,
        "base_checkpoint_sha256": frozen_hash,
        "frozen_stage2_model_sha256": fitted_hash,
        "architecture": checkpoint["widths"],
        "training_constraints": len(constraints),
        "test_points": len(refs["test_y"]),
        "candidate_policy": "all unused features from the frozen RINN bank are eligible at each residual layer",
        "max_residual_layers": max_layers,
        "selected_layers_by_validation": result["selected_layers"],
        "selected_neurons": result["selected_neurons"],
        "readout_mode": result["readout_mode"],
        "stagewise_validation_mse": result["stagewise_validation_mse"],
        "joint_refit_validation_mse": result["joint_refit_validation_mse"],
        "validation_mse": result["validation_mse"],
        "test_mse": test_mse,
        "stage2_fit_seconds_including_design_assembly": stage2_seconds,
        "layer_trace": result["layer_trace"],
    }
    _write(output / f"{name}_two_stage_aRBMELM.json", report)
    return report


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--models", nargs="+", choices=("bs", "hhw"), default=("bs", "hhw"))
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--block-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=2718)
    args = parser.parse_args()
    torch.set_num_threads(4)
    args.output.mkdir(parents=True, exist_ok=True)
    results = [run_case(args.project, args.output, model, layers=args.layers,
                        block_size=args.block_size, seed=args.seed)
               for model in args.models]
    _write(args.output / "two_stage_comparison.json", results)
    for row in results:
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
