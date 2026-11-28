"""Check a prepared dataset and its training splits before starting an experiment."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from reco.data import load_connectome, stratified_split, validate_model_atlas
from reco.models import MODEL_NAMES, build_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--model', choices=MODEL_NAMES, default='graphtf')
    parser.add_argument('--atlas', choices=('auto', 'aal116', 'cc200'), default='auto')
    parser.add_argument('--protocol', choices=('holdout', 'loso'), default='holdout')
    parser.add_argument('--stratify', choices=('joint', 'label'), default='joint')
    parser.add_argument('--repeats', type=int, default=5)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--train-ratio', type=float, default=.7)
    parser.add_argument('--val-ratio', type=float, default=.1)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--drop-last', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--merge-sites', action='store_true')
    parser.add_argument('--check-model', action='store_true', help='Also run a CPU forward pass.')
    args = parser.parse_args()
    if args.repeats < 1 or args.batch_size < 1:
        parser.error('repeats and batch-size must be positive.')
    try:
        ts, fc, label, site = load_connectome(args.data)
        validate_model_atlas(args.model, fc.shape[-1], args.atlas)
        if args.merge_sites:
            if args.protocol != 'loso':
                raise ValueError('--merge-sites is only used for LOSO.')
            from train_loso import merged_site_array
            raw = np.load(args.data, allow_pickle=True).item()
            names = np.asarray(raw.get('site_name', []))
            if names.shape != label.shape:
                raise ValueError('--merge-sites requires one site_name per subject.')
            site, _ = merged_site_array(names)
        if args.protocol == 'holdout':
            for repeat in range(args.repeats):
                try:
                    train, val, test = stratified_split(
                        label, site, args.seed + repeat, args.stratify,
                        args.train_ratio, args.val_ratio)
                except ValueError as error:
                    raise ValueError(
                        f'Split {repeat + 1} is infeasible: {error} '
                        'Use a larger dataset; for a small download check, use '
                        '--stratify label in both validation and training.') from error
                if any(len(np.unique(label[indices])) != 2 for indices in (train, val, test)):
                    raise ValueError('A split lacks one class. Increase the dataset size.')
                if args.drop_last and len(train) < args.batch_size:
                    raise ValueError('No training batches: reduce --batch-size or use --no-drop-last.')
            print(f'PASS: {args.repeats} holdout splits; train/val/test = '
                  f'{len(train)}/{len(val)}/{len(test)}.')
        else:
            if len(np.unique(site)) < 2:
                raise ValueError('LOSO requires at least two sites.')
            for held_out in np.unique(site):
                train_labels = label[site != held_out]
                if len(np.unique(train_labels)) != 2:
                    raise ValueError('A LOSO training fold lacks one class.')
                if args.drop_last and len(train_labels) < args.batch_size:
                    raise ValueError('A LOSO fold has no batches; reduce --batch-size or use --no-drop-last.')
            print(f'PASS: {len(np.unique(site))} LOSO folds. Single-class test sites have undefined AUC.')
        if args.check_model:
            torch.set_num_threads(min(4, torch.get_num_threads()))
            model = build_model(args.model, fc.shape[1], Path(__file__).resolve().parent).eval()
            with torch.no_grad():
                output = model(ts[:2], fc[:2])
                logits = output[0] if isinstance(output, tuple) else output
            if logits.shape != (2, 2) or not torch.isfinite(logits).all():
                raise ValueError('Model output is not finite [2, 2] logits.')
            print(f'PASS: {args.model} CPU forward pass with PyTorch {torch.__version__}.')
        print(f'PASS: {len(label)} subjects, {fc.shape[1]} ROIs, '
              f'{int((label == 1).sum())} cases, {int((label == 0).sum())} controls, '
              f'{len(np.unique(site))} sites.')
    except (ValueError, KeyError, OSError, RuntimeError) as error:
        parser.exit(2, f'Data validation failed: {error}\n')


if __name__ == '__main__':
    main()
