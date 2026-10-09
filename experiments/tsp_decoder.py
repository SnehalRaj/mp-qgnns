"""Cache predictions, evaluate the TSP decoder, or check the published result records."""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from mp_qgnns.configs import TSP_CONFIGS
from mp_qgnns.data_io.tsp import load_split
from mp_qgnns.models.tsp import build_tsp_model
from mp_qgnns.training.tsp import tour_ratios
from mp_qgnns.tsp_decoder import (BATCH_SIZE, BEAM_WIDTH, batch_bounds, collect_predictions,
                                  evaluate_predictions, five_starts, legacy_ratios, sha256_file)

ROOT = Path(__file__).resolve().parents[1]
RECORDS = ROOT / "paper_results" / "tsp_decoder"


def write_json(path, data):
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n")


def load_config():
    config = json.loads((RECORDS / "config.json").read_text())
    expected = {"beam_width": BEAM_WIDTH, "model_batch_size": BATCH_SIZE,
                "score": "closed-cycle", "selection": "model-score",
                "starts": "round(i*n/5), i=0,...,4"}
    if any(config[key] != value for key, value in expected.items()):
        raise ValueError("The decoder settings disagree with the recorded protocol")
    return config


def cache(args):
    load_config()
    if args.split == "test" and not args.final_evaluation:
        raise PermissionError("Pass --final-evaluation to cache the test split")
    out = args.output
    if out.suffix != ".npz":
        raise ValueError("The cache output must end in .npz")
    if out.exists() or out.with_suffix(".json").exists():
        raise FileExistsError(f"Refusing to overwrite {out}")
    if args.limit < 1:
        raise ValueError("limit must be positive")
    if args.reference_manifest:
        expected = json.loads(args.reference_manifest.read_text())
        for path, digest in ((args.checkpoint, expected["checkpoint"]["sha256"]),
                             (args.data, expected["split_file_sha256"])):
            if sha256_file(path) != digest:
                raise ValueError(f"{path} differs from the recorded asset")
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
    started = time.time()
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    cfg = dict(TSP_CONFIGS[args.n_cities])
    source = ckpt.get("config", {})
    for key in ("num_layers", "num_pyramids", "init_std", "readout_hidden"):
        if key in source:
            cfg[key] = source[key]
    if "hidden_dim" in source:
        cfg["readout_hidden"] = source["hidden_dim"]
    if source.get("pyramid_type", source.get("ansatz", "pyramid")) != "pyramid":
        raise ValueError("This cache command expects the reported compound-pyramid model")
    cfg["ansatz"] = "pyramid"
    model = build_tsp_model(args.n_cities, cfg).to(device)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    coords, _, lengths = load_split(args.data, args.limit)
    if len(coords) < args.limit or coords.shape[1] != args.n_cities:
        raise ValueError("The split has insufficient graphs or the wrong city count")
    lengths = np.asarray(lengths, dtype=np.float64)
    predictions = collect_predictions(model, coords, device)
    coords_np = coords.numpy()
    cached_ratios = legacy_ratios(predictions["legacy_log_probs"], coords_np, lengths,
                                  beam_width=500, device=device)
    reference = tour_ratios(model, coords, lengths, 500, BATCH_SIZE, device)
    parity = {"beam_width": 500, "evaluator_mean": float(reference.mean()),
              "cache_mean": float(cached_ratios.mean()),
              "max_per_instance_difference": float(np.abs(cached_ratios - reference).max()),
              "ok": bool(np.allclose(cached_ratios, reference, rtol=0, atol=1e-9))}
    if not parity["ok"]:
        raise ValueError(f"Cache parity failed: {parity}")
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, instance_ids=np.arange(len(coords)), coords=coords_np,
             ref_lengths=lengths, **predictions)
    manifest = {
        "split": args.split, "n_cities": args.n_cities, "limit": len(coords),
        "checkpoint": {"path": args.checkpoint.name, "sha256": sha256_file(args.checkpoint),
                       "seed": ckpt.get("seed"), "epoch": ckpt.get("epoch"),
                       "n_params": sum(p.numel() for p in model.parameters())},
        "split_file_sha256": sha256_file(args.data),
        "config_sha256": sha256_file(RECORDS / "config.json"),
        "code_commit": subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                      capture_output=True, text=True).stdout.strip(),
        "batch_size": BATCH_SIZE, "batch_bounds": batch_bounds(len(coords)),
        "dtype": "float32", "score": "log(sigmoid(logits).clamp(min=1e-10)) computed on device",
        "device": str(device), "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "software": {"python": platform.python_version(), "torch": torch.__version__,
                     "numpy": np.__version__},
        "parity": parity, "npz_sha256": sha256_file(out),
        "wall_seconds": time.time() - started,
    }
    write_json(out.with_suffix(".json"), manifest)
    print(f"Saved {out}; cache parity passed for {len(coords)} graphs")


def evaluate(args):
    load_config()
    manifest = json.loads(args.cache.with_suffix(".json").read_text())
    if manifest["split"] == "test" and not args.final_evaluation:
        raise PermissionError("Pass --final-evaluation to evaluate a test cache")
    if sha256_file(args.cache) != manifest["npz_sha256"]:
        raise ValueError("The cache hash differs from its manifest")
    if not manifest["parity"]["ok"] or manifest["batch_size"] != BATCH_SIZE:
        raise ValueError("The cache failed parity or used a different model batch size")
    with np.load(args.cache, allow_pickle=False) as data:
        if not np.array_equal(data["instance_ids"], np.arange(len(data["coords"]))):
            raise ValueError("Cache instances must retain the stored split order")
        n = data["coords"].shape[1]
        result = evaluate_predictions(data["legacy_log_probs"], data["coords"], data["ref_lengths"],
                                      device=args.device, chunk=args.chunk)
    seed = str(manifest["checkpoint"]["seed"])
    row = {"n_cities": n, "seed": seed, "split": manifest["split"],
           "n_graphs": len(result["ratios"]), "beam_width": BEAM_WIDTH, "starts": five_starts(n),
           "mean_ratio": result["mean_ratio"], "ratios": result["ratios"].tolist(),
           "tours": result["tours"].tolist(), "model_scores": result["scores"].tolist(),
           "cache_sha256": manifest["npz_sha256"], "config_sha256": sha256_file(RECORDS / "config.json")}
    if args.verify_paper:
        record = json.loads((RECORDS / f"tsp{n}-{manifest['split']}.json").read_text())
        expected = record["per_seed"][seed]
        if record["n_graphs"] != len(result["ratios"]):
            raise ValueError("The cache has a different graph count from the paper record")
        if "ratios" in expected:
            delta = float(np.abs(np.asarray(expected["ratios"]) - result["ratios"]).max())
            row["paper_max_per_instance_difference"] = delta
        else:
            delta = abs(expected["mean_ratio"] - result["mean_ratio"])
            row["paper_mean_difference"] = delta
        if delta > args.tolerance:
            raise ValueError(f"Paper replay differs by {delta:.8g}, tolerance {args.tolerance}")
    write_json(args.output, row)
    print(f"TSP-{n}, seed {seed}: {result['mean_ratio']:.8f} ({len(result['ratios'])} graphs)")


def verify_records(_args):
    load_config()
    index = json.loads((RECORDS / "SHA256SUMS.json").read_text())
    for relative, expected in index.items():
        if sha256_file(RECORDS / relative) != expected:
            raise ValueError(f"Result file changed: {relative}")
    for path in sorted(RECORDS.glob("tsp*-*.json")):
        record = json.loads(path.read_text())
        means = []
        for seed, row in record["per_seed"].items():
            if "ratios" in row:
                ratios = np.asarray(row["ratios"])
                if len(ratios) != record["n_graphs"] or not np.isfinite(ratios).all():
                    raise ValueError(f"Invalid ratios in {path.name}, seed {seed}")
                if abs(float(ratios.mean()) - row["mean_ratio"]) > 1e-12:
                    raise ValueError(f"Seed mean mismatch in {path.name}, seed {seed}")
            means.append(row["mean_ratio"])
        if abs(float(np.mean(means)) - record["mean"]) > 1e-12:
            raise ValueError(f"Mean mismatch in {path.name}")
        if abs(float(np.std(means, ddof=1)) - record["sd_over_seeds"]) > 1e-12:
            raise ValueError(f"Seed SD mismatch in {path.name}")
        print(f"{path.name}: {record['mean']:.8f} +/- {record['sd_over_seeds']:.8f}, "
              f"{len(means)} seeds; hashes and summaries agree")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("cache", help="Run a checkpoint in ordered batches of 128")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--n-cities", type=int, choices=sorted(TSP_CONFIGS), required=True)
    p.add_argument("--split", choices=["val", "test"], required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--limit", type=int, default=2000)
    p.add_argument("--reference-manifest", type=Path,
                   help="Check the checkpoint and full split file against the paper's hashes")
    p.add_argument("--final-evaluation", action="store_true")
    p.set_defaults(run=cache)
    p = commands.add_parser("evaluate", help="Decode a prediction cache with the fixed settings")
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--chunk", type=int, default=64)
    p.add_argument("--final-evaluation", action="store_true")
    p.add_argument("--verify-paper", action="store_true")
    p.add_argument("--tolerance", type=float, default=1e-6)
    p.set_defaults(run=evaluate)
    p = commands.add_parser("verify-records", help="Check published arrays, summaries and hashes")
    p.set_defaults(run=verify_records)
    for p in commands.choices.values():
        p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)
    args.run(args)


if __name__ == "__main__":
    main()
