"""Leave-one-site-out evaluation with a fixed training budget.

Each site is held out once; all other sites form the training set. There is
no validation split, and the final epoch is evaluated (120 epochs by default).

Examples:
    python train_loso.py --data /path/to/abide.npy --dataset abide --method reco --merge-sites
    python train_loso.py --data /path/to/mdd.npy --dataset mdd --method bsce_gra

The optional --merge-sites flag combines ABIDE sites with a shared base name,
including LEUVEN_1/LEUVEN_2, UCLA_1/UCLA_2 and UM_1/UM_2.
"""
from __future__ import annotations

import json
import re
import sys
import time

import numpy as np
import torch

import train
from train import (METRIC_KEYS, ROOT, atlas_name_from_node_count, evaluate,
                   format_duration, seed_everything, train_epoch)
from reco.data import load_connectome, make_loader, validate_model_atlas
from reco.models import build_model
from reco.scheduler import IterationLRScheduler


DEFAULT_LOSO_EPOCHS = 120


def loso_split(site, test_site):
    """Use every subject outside the held-out site for training."""
    site = np.asarray(site)
    return np.where(site != test_site)[0], np.where(site == test_site)[0]


def merged_site_array(site_names):
    """Merge numbered site suffixes while preserving per-subject membership."""
    names = np.asarray(site_names)
    base = np.array([re.sub(r"_(\d+)$", "", str(name)) for name in names])
    order = sorted(set(base.tolist()))
    index = {name: position for position, name in enumerate(order)}
    return np.array([index[value] for value in base], dtype=np.int64), order


def loso_experiment_tag(args):
    return f"LOSO_{train.experiment_tag(args)}"


def run_site(args, ts, fc, label, site, test_site, exp_dir, device):
    """Train a single held-out-site fold and retain only its final result."""
    seed_everything(args.seed)
    train_idx, test_idx = loso_split(site, test_site)
    run_dir = exp_dir / f"site_{int(test_site):02d}"
    run_dir.mkdir(parents=True)
    loaders = {
        "fit": make_loader(ts, fc, label, train_idx, args.batch_size,
                           True, args.seed, drop_last=args.drop_last),
        "train": make_loader(ts, fc, label, train_idx, args.eval_batch_size,
                             False, args.seed),
        "test": make_loader(ts, fc, label, test_idx, args.eval_batch_size,
                            False, args.seed),
    }
    if not len(loaders["fit"]):
        raise ValueError("The training fold has no batches; reduce --batch-size or use --no-drop-last.")
    model = build_model(args.model, fc.shape[1], ROOT).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr,
                                 weight_decay=args.weight_decay)
    steps_per_epoch = len(loaders["fit"])
    scheduler = IterationLRScheduler(
        optimizer, total_steps=args.epochs * steps_per_epoch,
        mode=args.lr_scheduler, base_lr=args.lr, target_lr=args.min_lr,
        warmup_steps=args.warmup_steps, warmup_from=args.warmup_from,
        decay_factor=args.decay_factor, milestones=args.milestones,
        poly_power=args.poly_power, lr_decay=args.lr_decay,
        steps_per_epoch=steps_per_epoch)
    final_metrics = None
    for _ in range(args.epochs):
        train_epoch(model, loaders["fit"], optimizer, scheduler, args, device)
        # Retain the original evaluation cadence without saving epoch histories.
        final_metrics = {
            split: evaluate(model, loaders[split], device, args.ece_bins)
            for split in ("train", "test")
        }
    result = {
        "site": int(test_site), "final_epoch": args.epochs,
        "n_train": len(train_idx), "n_test": len(test_idx),
        "selection_rule": "fixed epoch budget; final epoch; no validation set",
        "metrics": final_metrics,
    }
    torch.save({
        "model_state": model.state_dict(), "final_epoch": args.epochs,
        "model": args.model, "method": args.method,
        "node_count": int(fc.shape[1]), "site": int(test_site),
        "seed": args.seed, "args": vars(args),
    }, run_dir / "final_model.pt")
    (run_dir / "final_metrics.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def summarize_loso(site_results, exp_dir):
    """Report unweighted mean and sample standard deviation across sites."""
    summary = {"sites": site_results}
    for split in ("train", "test"):
        summary[split] = {}
        for key in METRIC_KEYS:
            values = np.asarray([row["metrics"][split][key]
                                 for row in site_results], dtype=float)
            summary[split][key] = {
                "mean": float(np.nanmean(values)),
                "std": float(np.nanstd(values, ddof=1)) if len(values) > 1 else 0.,
            }
    (exp_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main():
    argv = sys.argv[1:]
    merge_sites = "--merge-sites" in argv
    argv = [arg for arg in argv if arg != "--merge-sites"]
    args = train.parse_args(argv, default_epochs=DEFAULT_LOSO_EPOCHS)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("No CUDA; use --device cpu.")
    ts, fc, label, site = load_connectome(args.data)
    validate_model_atlas(args.model, fc.shape[-1], args.atlas)
    args.resolved_atlas = atlas_name_from_node_count(fc.shape[-1])
    if merge_sites:
        raw = np.load(args.data, allow_pickle=True).item()
        if "site_name" not in raw:
            raise SystemExit("--merge-sites requires a per-subject site_name array in the input data.")
        names = np.asarray(raw["site_name"])
        if names.ndim != 1 or len(names) != len(label):
            raise SystemExit("site_name must contain one site name per subject.")
        site, merged_names = merged_site_array(names)
        print(f"Merged into {len(merged_names)} site groups: {merged_names}", flush=True)
    sites = np.unique(site)
    if len(sites) < 2:
        raise SystemExit("At least two sites are required for LOSO evaluation.")
    if args.smoke:
        sites = sites[:1]
    exp_dir = args.result_dir / loso_experiment_tag(args)
    exp_dir.mkdir(parents=True, exist_ok=False)
    config = vars(args).copy()
    config.update({
        "data": str(args.data.resolve()), "result_dir": str(exp_dir.resolve()),
        "protocol": "leave-one-site-out", "merge_sites": merge_sites,
        "selection_rule": "fixed epoch budget; final epoch; no validation set",
        "n_sites": int(len(sites)), "sites": [int(site_id) for site_id in sites],
    })
    (exp_dir / "config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    site_results = []
    start = time.monotonic()
    for test_site in sites:
        result = run_site(args, ts, fc, label, site, test_site, exp_dir, device)
        site_results.append(result)
        elapsed = time.monotonic() - start
        done = len(site_results)
        remaining = elapsed / done * (len(sites) - done)
        print(f"Site {done}/{len(sites)} (test_site={int(test_site)}) | elapsed "
              f"{format_duration(elapsed)} | ETA {format_duration(remaining)}", flush=True)
    summary = summarize_loso(site_results, exp_dir)
    print(json.dumps({split: {key: summary[split][key]
                             for key in ("acc", "auc", "ece", "f1")}
                      for split in ("train", "test")}, ensure_ascii=False, indent=2))
    print(f"Done: {exp_dir.resolve()}")


if __name__ == "__main__":
    main()
