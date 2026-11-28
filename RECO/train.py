from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import random
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from reco.data import load_connectome, make_loader, stratified_split, validate_model_atlas
from reco.metrics import binary_metrics
from reco.models import MODEL_NAMES, build_model
from reco.objectives import acls_loss, bsce_gra_loss, mbls_loss, reco_loss, scvrm_loss
from reco.scheduler import IterationLRScheduler
from reco.scvrm import scvrm_vicinal_connectome


ROOT = Path(__file__).resolve().parent
DATASET_NAMES = ("abide", "mdd")
ATLAS_NAMES = ("auto", "aal116", "cc200")
CC200_DEFAULT_MODELS = ("comtf", "rplgn")
METHOD_NAMES = ("ce", "reco", "mbls", "acls", "bsce_gra", "scvrm")
METRIC_KEYS = ("acc", "auc", "ece", "rce", "bacc", "sen", "spe", "f1",
               "precision", "mcc", "auprc", "nll", "brier",
               "high_conf_error", "high_conf_coverage", "prob_std",
               "positive_rate", "single_class")
SELECTION_RULE = (
    "1-based epoch > epochs//3, maximum validation ACC; AUC tie-break"
)


def default_atlas_for_model(model_name):
    """Return the native default atlas used by a backbone."""
    return "cc200" if model_name in CC200_DEFAULT_MODELS else "aal116"


def resolve_atlas_for_model(model_name, atlas="auto"):
    """Resolve an explicit atlas or fall back to the backbone default."""
    if atlas not in ATLAS_NAMES:
        raise ValueError(f"未知脑模板: {atlas}; 可选值: {ATLAS_NAMES}")
    resolved = default_atlas_for_model(model_name) if atlas == "auto" else atlas
    if model_name == "rplgn" and resolved != "cc200":
        raise ValueError("RP-LGN当前只支持CC200模板；请使用--atlas cc200或auto。")
    return resolved


def atlas_name_from_node_count(node_count):
    """Return the atlas label actually implied by a loaded FC matrix."""
    return {116: "aal116", 200: "cc200"}.get(
        int(node_count), f"roi{int(node_count)}")


def format_duration(seconds):
    seconds = max(0, int(round(seconds)))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if torch.cuda.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def model_logits(model, ts, fc):
    output = model(ts, fc)
    return output[0] if isinstance(output, tuple) else output


def scvrm_objective(model, ts, fc, y, args, generator=None):
    all_ts, all_fc, soft_targets, smoothings = [ts], [fc], [], []
    for _ in range(args.scvrm_samples):
        vicinal_fc, soft_target, smoothing = scvrm_vicinal_connectome(
            fc, y, eta=args.scvrm_eta, zeta=args.scvrm_zeta,
            generator=generator)
        all_ts.append(ts)
        all_fc.append(vicinal_fc)
        soft_targets.append(soft_target)
        smoothings.append(smoothing)
    logits = model_logits(model, torch.cat(all_ts), torch.cat(all_fc))
    clean_logits = logits[:len(y)]
    vicinal_logits = logits[len(y):]
    return scvrm_loss(clean_logits, y, vicinal_logits,
                      torch.cat(soft_targets), torch.cat(smoothings))


def mix_tensor(a, b, lam):
    shape = [len(a)] + [1] * (a.ndim - 1)
    k = lam.reshape(shape)
    return k * a + (1 - k) * b


def choose_partner(ts, fc, y, previous):
    """Choose one shared B anchor from the previous batch (current for the first)."""
    source = previous if previous is not None else (ts, fc, y)
    j = int(torch.randint(len(source[2]), (1,), device=y.device))
    return source[0][j:j + 1], source[1][j:j + 1], source[2][j:j + 1]


def train_epoch(model, loader, optimizer, scheduler, args, device):
    model.train()
    totals = []
    previous = None
    for ts, fc, y in loader:
        ts, fc, y = (ts.to(device, non_blocking=True),
                     fc.to(device, non_blocking=True),
                     y.to(device, non_blocking=True))
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        n = len(y)
        if args.method == "ce":
            loss = F.cross_entropy(model_logits(model, ts, fc), y)
            zero = loss.detach() * 0.
            parts = {"loss_c": loss, "loss_rev_a": zero,
                     "loss_rev_b": zero}
        elif args.method == "acls":
            loss, parts = acls_loss(
                model_logits(model, ts, fc), y,
                pos_lambda=args.acls_pos_lambda, neg_lambda=args.acls_neg_lambda,
                alpha=args.acls_alpha, margin=args.acls_margin)
        elif args.method == "mbls":
            loss, parts = mbls_loss(model_logits(model, ts, fc), y,
                                    margin=args.mbls_margin,
                                    alpha=args.mbls_alpha)
        elif args.method == "bsce_gra":
            loss, parts = bsce_gra_loss(model_logits(model, ts, fc), y,
                                        gamma=args.bsce_gamma,
                                        norm=args.bsce_norm)
        elif args.method == "scvrm":
            loss, parts = scvrm_objective(model, ts, fc, y, args)
        elif args.method == "reco":
            tsb, fcb, yb = choose_partner(ts, fc, y, previous)
            lam = torch.empty(n, device=device).uniform_(args.lam_min,
                                                         args.lam_max)
            logits_a = model_logits(model, ts, fc)
            logits_b = model_logits(model, tsb, fcb)
            logits_c = model_logits(model, mix_tensor(ts, tsb, lam),
                                    mix_tensor(fc, fcb, lam))
            loss, parts = reco_loss(
                logits_a, logits_b, logits_c, y, yb, lam,
                entropy_a=args.entropy_a, entropy_b=args.entropy_b)
        else:
            raise ValueError(f"Unsupported method: {args.method}")
        posterior_loss = (model.regularization_loss()
                          if hasattr(model, "regularization_loss") else
                          loss.detach() * 0.)
        loss = loss + posterior_loss
        parts["loss_posterior"] = posterior_loss
        if not torch.isfinite(loss):
            raise RuntimeError("训练损失出现NaN/Inf；请降低学习率并检查输入。")
        loss.backward()
        optimizer.step()
        row = {"loss_total": float(loss.detach())}
        row.update({key: float(value.detach()) for key, value in parts.items()})
        totals.append(row)
        previous = (ts.detach(), fc.detach(), y.detach())
    return {key: float(np.mean([row[key] for row in totals]))
            for key in totals[0]}


@torch.no_grad()
def evaluate(model, loader, device, ece_bins):
    model.eval()
    labels, probabilities = [], []
    for ts, fc, y in loader:
        ts, fc = ts.to(device, non_blocking=True), fc.to(device, non_blocking=True)
        logits = model_logits(model, ts, fc)
        probability = torch.softmax(logits, dim=1)[:, 1]
        labels.extend(y.numpy().tolist())
        probabilities.extend(probability.cpu().numpy().tolist())
    return binary_metrics(labels, probabilities, ece_bins)


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def run_once(args, ts, fc, label, site, repeat, exp_dir, device):
    split_seed = args.seed + repeat
    run_seed = args.seed + repeat * 1000
    seed_everything(run_seed)
    train_idx, val_idx, test_idx = stratified_split(
        label, site, split_seed, args.stratify, args.train_ratio, args.val_ratio)
    run_dir = exp_dir / f"run_{repeat + 1:02d}"
    run_dir.mkdir(parents=True)
    loaders = {
        "fit": make_loader(ts, fc, label, train_idx, args.batch_size,
                           True, run_seed, drop_last=args.drop_last),
        "train": make_loader(ts, fc, label, train_idx, args.eval_batch_size,
                             False, run_seed),
        "val": make_loader(ts, fc, label, val_idx, args.eval_batch_size,
                           False, run_seed),
        "test": make_loader(ts, fc, label, test_idx, args.eval_batch_size,
                            False, run_seed),
    }
    steps_per_epoch = len(loaders["fit"])
    if steps_per_epoch == 0:
        raise ValueError("训练批次为空；请减小 --batch-size 或使用 --no-drop-last。")
    model = build_model(args.model, fc.shape[1], ROOT).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr,
                                 weight_decay=args.weight_decay)
    scheduler = IterationLRScheduler(
        optimizer, total_steps=args.epochs * steps_per_epoch,
        mode=args.lr_scheduler, base_lr=args.lr, target_lr=args.min_lr,
        warmup_steps=args.warmup_steps, warmup_from=args.warmup_from,
        decay_factor=args.decay_factor, milestones=args.milestones,
        poly_power=args.poly_power, lr_decay=args.lr_decay,
        steps_per_epoch=steps_per_epoch)
    eligible = args.epochs // 3 + 1
    best = {"score": (-math.inf, -math.inf), "epoch": -1,
            "state": None, "metrics": None}
    for epoch in range(1, args.epochs + 1):
        losses = train_epoch(model, loaders["fit"], optimizer, scheduler,
                             args, device)
        val_metrics = evaluate(model, loaders["val"], device, args.ece_bins)
        score = (val_metrics["acc"], val_metrics["auc"])
        if epoch >= eligible and score > best["score"]:
            best = {"score": score, "epoch": epoch,
                    "state": copy.deepcopy(model.state_dict()),
                    "metrics": {"val": copy.deepcopy(val_metrics)}}
        print(f"Repeat {repeat + 1}/{args.repeats} | epoch {epoch}/{args.epochs} "
              f"| loss {losses['loss_total']:.4f} "
              f"| val ACC {val_metrics['acc']:.4f} "
              f"AUC {val_metrics['auc']:.4f}", flush=True)
    if best["state"] is None:
        raise RuntimeError("没有产生可用的最佳模型。")
    model.load_state_dict(best["state"])
    for split in ("train", "test"):
        best["metrics"][split] = evaluate(
            model, loaders[split], device, args.ece_bins)
    checkpoint = {
        "model_state": best["state"], "best_epoch": best["epoch"],
        "model": args.model, "method": args.method,
        "repeat": repeat + 1, "split_seed": split_seed,
        "train_seed": run_seed, "args": vars(args),
    }
    torch.save(checkpoint, run_dir / "best_model.pt")
    (run_dir / "best_metrics.json").write_text(json.dumps(
        {"selection_rule": SELECTION_RULE, "best_epoch": best["epoch"],
         "repeat": repeat + 1, "split_seed": split_seed,
         "train_seed": run_seed,
         "split_sizes": {"train": len(train_idx), "val": len(val_idx),
                         "test": len(test_idx)},
         "metrics": best["metrics"]},
        ensure_ascii=False, indent=2), encoding="utf-8")
    # The saved checkpoint owns the weights; summaries need only the metrics.
    best.pop("state")
    return best


def experiment_tag(args):
    if args.method == "reco":
        hp = f"HA{args.entropy_a:g}_HB{args.entropy_b:g}"
    elif args.method == "acls":
        hp = (f"Margin{args.acls_margin:g}_Alpha{args.acls_alpha:g}_"
              f"Pos{args.acls_pos_lambda:g}_Neg{args.acls_neg_lambda:g}")
    elif args.method == "mbls":
        hp = f"Margin{args.mbls_margin:g}_Alpha{args.mbls_alpha:g}"
    elif args.method == "bsce_gra":
        hp = f"Gamma{args.bsce_gamma:g}_Norm{args.bsce_norm:g}"
    elif args.method == "scvrm":
        hp = (f"Eta{args.scvrm_eta:g}_Zeta{args.scvrm_zeta:g}_"
              f"M{args.scvrm_samples}")
    elif args.method == "ce":
        hp = "Base"
    else:
        raise ValueError(f"Unsupported method: {args.method}")
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return (f"{args.model}_{args.method.upper()}_{args.dataset}_"
            f"{args.resolved_atlas}_{hp}_{stamp}")


def summarize(best_runs, exp_dir):
    rows = []
    for repeat, best in enumerate(best_runs, 1):
        row = {"repeat": repeat, "best_epoch": best["epoch"]}
        for split in ("train", "val", "test"):
            row.update({f"{split}_{key}": best["metrics"][split][key]
                        for key in METRIC_KEYS})
        rows.append(row)
    write_csv(exp_dir / "repeat_results.csv", rows)
    summary = {}
    for split in ("train", "val", "test"):
        summary[split] = {}
        for key in METRIC_KEYS:
            values = np.asarray([row[f"{split}_{key}"] for row in rows], float)
            summary[split][key] = {
                "mean": float(np.nanmean(values)),
                "std": float(np.nanstd(values, ddof=1)) if len(values) > 1 else 0.,
            }
    (exp_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def parse_args(argv=None, *, default_epochs=200):
    parser = argparse.ArgumentParser(
        description="RECO and baseline training for connectome classification")
    parser.add_argument(
        "--data", type=Path, required=True,
        help="外部数据文件路径；项目不附带数据，不查找默认数据目录")
    parser.add_argument(
        "--dataset", type=str.lower, choices=DATASET_NAMES, default="abide",
        help="实验数据集标签，不决定数据文件路径")
    parser.add_argument(
        "--atlas", type=str.lower, choices=ATLAS_NAMES, default="auto",
        help="脑模板标签；auto使用模型约定，最终模板按数据节点数记录")
    parser.add_argument("--model", choices=MODEL_NAMES, default="graphtf")
    parser.add_argument("--method", choices=METHOD_NAMES, default="reco")
    parser.add_argument("--entropy-a", type=float, default=1.)
    parser.add_argument("--entropy-b", type=float, default=1.)
    parser.add_argument("--lam-min", type=float, default=.5)
    parser.add_argument("--lam-max", type=float, default=.9)
    parser.add_argument("--acls-pos-lambda", type=float, default=1.)
    parser.add_argument("--acls-neg-lambda", type=float, default=.1)
    parser.add_argument("--acls-alpha", type=float, default=.1)
    parser.add_argument("--acls-margin", type=float, default=10.)
    parser.add_argument("--mbls-margin", type=float, default=10.)
    parser.add_argument("--mbls-alpha", type=float, default=.1)
    parser.add_argument("--bsce-gamma", type=float, default=1.)
    parser.add_argument("--bsce-norm", type=float, default=1.)
    parser.add_argument("--scvrm-eta", type=float, default=1.)
    parser.add_argument("--scvrm-zeta", type=float, default=1.)
    parser.add_argument("--scvrm-samples", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=default_epochs)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--stratify", choices=("joint", "label"), default="joint")
    parser.add_argument("--train-ratio", type=float, default=.7)
    parser.add_argument("--val-ratio", type=float, default=.1)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--eval-batch-size", type=int, default=256)
    parser.add_argument("--drop-last", action=argparse.BooleanOptionalAction,
                        default=True)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--min-lr", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--lr-scheduler",
                        choices=("cos", "step", "poly", "linear", "decay", "constant"),
                        default="cos")
    parser.add_argument("--warmup-steps", type=int, default=0)
    parser.add_argument("--warmup-from", type=float, default=0.)
    parser.add_argument("--decay-factor", type=float, default=.1)
    parser.add_argument("--milestones", type=float, nargs="+", default=[.3, .6, .9])
    parser.add_argument("--poly-power", type=float, default=2.)
    parser.add_argument("--lr-decay", type=float, default=.98)
    parser.add_argument("--ece-bins", type=int, default=15)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--result-dir", type=Path, default=ROOT / "result")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)
    try:
        resolve_atlas_for_model(args.model, args.atlas)
    except ValueError as error:
        parser.error(str(error))
    if args.smoke:
        args.epochs, args.repeats = 2, 1
    if not (0 <= args.entropy_a <= 1 and 0 <= args.entropy_b <= 1):
        parser.error("--entropy-a和--entropy-b必须在[0,1]内。")
    if not (0 < args.lam_min <= args.lam_max < 1):
        parser.error("要求0 < lam-min <= lam-max < 1。")
    if not all(0 <= value < float("inf") for value in (
            args.acls_pos_lambda, args.acls_neg_lambda,
            args.acls_alpha, args.acls_margin)):
        parser.error("ACLS parameters must be finite and non-negative.")
    if args.mbls_margin < 0 or args.mbls_alpha < 0:
        parser.error("--mbls-margin和--mbls-alpha必须非负。")
    if args.bsce_gamma < 0 or args.bsce_norm <= 0:
        parser.error("--bsce-gamma必须非负，--bsce-norm必须大于0。")
    if args.scvrm_eta <= 0 or args.scvrm_zeta < 0:
        parser.error("--scvrm-eta必须大于0，--scvrm-zeta必须非负。")
    if args.scvrm_samples < 1:
        parser.error("--scvrm-samples至少为1。")
    if args.repeats < 1 or args.epochs < 2:
        parser.error("repeats至少为1，epochs至少为2。")
    if args.batch_size < 1 or args.eval_batch_size < 1:
        parser.error("batch-size和eval-batch-size必须大于0。")
    if not (0 < args.train_ratio < 1 and 0 < args.val_ratio < 1
            and args.train_ratio + args.val_ratio < 1):
        parser.error("训练集与验证集比例必须大于0，且总和小于1。")
    return args

def main():
    args = parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("未检测到CUDA；可显式使用 --device cpu。")
    ts, fc, label, site = load_connectome(args.data)
    validate_model_atlas(args.model, fc.shape[-1], args.atlas)
    args.resolved_atlas = atlas_name_from_node_count(fc.shape[-1])
    exp_dir = args.result_dir / experiment_tag(args)
    exp_dir.mkdir(parents=True, exist_ok=False)
    config = vars(args).copy()
    config.update({
        "data": str(args.data.resolve()), "result_dir": str(exp_dir.resolve()),
        "kl_a_coefficient": 1.0, "kl_b_coefficient": 1.0,
        "selection_rule": SELECTION_RULE,
    })
    (exp_dir / "config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8")
    best_runs = []
    experiment_start = time.monotonic()
    for repeat in range(args.repeats):
        best_runs.append(run_once(args, ts, fc, label, site, repeat,
                                  exp_dir, device))
        elapsed = time.monotonic() - experiment_start
        remaining = elapsed / (repeat + 1) * (args.repeats - repeat - 1)
        print(f"Repeat {repeat + 1}/{args.repeats} | elapsed "
              f"{format_duration(elapsed)} | experiment ETA "
              f"{format_duration(remaining)}", flush=True)
    summary = summarize(best_runs, exp_dir)
    print(json.dumps(summary["test"], ensure_ascii=False, indent=2))
    print(f"完成: {exp_dir.resolve()}")


if __name__ == "__main__":
    main()
