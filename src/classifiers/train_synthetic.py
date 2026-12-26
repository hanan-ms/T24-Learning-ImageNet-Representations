'''Generated images as training data at 100 % of the labels (Milestone 2, Person 2, Team T24).

Trains the best classifier from the optimiser study (ResNet18-64 with AdamW,
lr = 3.1623e-4, weight decay = 1e-3, dropout = 0.1, label smoothing = 0.1) on the
full real TRAIN set plus class-conditional VAE-GAN samples from Person 5, at one
synthetic ratio (generated images per real labelled image).

Everything else is fixed and identical to every other classifier in the project:
the same augmentation (applied to real and generated images alike), batch size 64,
a budget of 5,430 steps, VAL evaluation every 181 steps, and early stopping after
5 checks without a gain in VAL macro-F1. VAL and TEST are never mixed with
generated images. TEST is scored once, at the end, on the best-on-VAL weights.

The run resumes automatically from its latest checkpoint after a Colab disconnect.
'''

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix
from torch.utils.data import ConcatDataset, DataLoader

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.classifiers.dataset import (
    ImageArrayDataset,
    get_eval_transform,
    get_train_transform,
    load_t24_splits,
)
from src.classifiers.resnet_64 import build_resnet64, count_parameters
from src.classifiers.train_residual import (
    build_optimizer,
    evaluate_loader,
    git_commit_hash,
    seed_everything,
    sha256_file,
)


def select_synthetic(synth_labels, n_real, ratio, num_classes=10, seed=0):
    '''Pick the same number of generated images from every class.

    per_class = round(ratio * n_real / num_classes). A fixed seed gives each class
    one fixed random order, so the subset used for a smaller ratio is always
    contained in the subset used for a larger ratio (nested subsets).
    '''
    per_class = int(round(ratio * n_real / num_classes))
    rng = np.random.default_rng(seed)
    chosen = []
    for c in range(num_classes):
        idx = np.flatnonzero(synth_labels == c)
        order = rng.permutation(idx)
        if per_class > len(order):
            raise ValueError(f'class {c}: need {per_class} generated images, the pool has {len(order)}')
        chosen.append(order[:per_class])
    return np.sort(np.concatenate(chosen)), per_class


def main():
    p = argparse.ArgumentParser(description='ResNet18-64 + VAE-GAN generated images at 100 % labels')
    p.add_argument('--data-dir', required=True)
    p.add_argument('--synth-file', required=True, help='vaegan_synth_100pct_12k.npz from Person 5')
    p.add_argument('--ratio', type=float, required=True, help='generated images per real labelled image')
    p.add_argument('--variant', default='resnet18_64')
    p.add_argument('--optimizer', default='adamw')
    p.add_argument('--lr', type=float, default=3.1622776601683794e-4)
    p.add_argument('--weight-decay', type=float, default=1e-3)
    p.add_argument('--dropout', type=float, default=0.1)
    p.add_argument('--head-dropout', type=float, default=0.0)
    p.add_argument('--label-smoothing', type=float, default=0.1)
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--max-steps', type=int, default=5430)
    p.add_argument('--eval-every', type=int, default=181)
    p.add_argument('--patience', type=int, default=5)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--subset-seed', type=int, default=0, help='seed that picks which generated images are used')
    p.add_argument('--run-name', required=True)
    p.add_argument('--member', default='Person 2')
    p.add_argument('--runs-dir', required=True)
    p.add_argument('--ckpt-dir', required=True)
    args = p.parse_args()

    runs_dir = Path(args.runs_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)
    run_json_path = runs_dir / f'{args.run_name}.json'
    if run_json_path.exists():
        print(f'{run_json_path} exists: this run is finished and TEST was already scored once. Skipping.')
        return

    seed_everything(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # ---- data: real TRAIN (all labels) + generated images; VAL and TEST stay real only
    x_train, y_train, x_val, y_val, x_test, y_test = load_t24_splits(args.data_dir)
    synth = np.load(args.synth_file)
    synth_images = synth['images']
    synth_labels = synth['labels'].astype(np.int64)
    assert synth_images.shape[1:] == (64, 64, 3) and synth_images.dtype == np.uint8
    keep, per_class = select_synthetic(synth_labels, len(x_train), args.ratio, seed=args.subset_seed)

    parts = [ImageArrayDataset(x_train, y_train, transform=get_train_transform())]
    if len(keep) > 0:
        parts.append(ImageArrayDataset(synth_images[keep], synth_labels[keep], transform=get_train_transform()))
    train_ds = ConcatDataset(parts)
    val_ds = ImageArrayDataset(x_val, y_val, transform=get_eval_transform())
    test_ds = ImageArrayDataset(x_test, y_test, transform=get_eval_transform())
    print(f'ratio {args.ratio}: {len(x_train)} real + {len(keep)} generated '
          f'({per_class} per class) = {len(train_ds)} training images')

    pin = device.type == 'cuda'
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=pin)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=pin)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=pin)

    # ---- model and optimiser: the chosen setting from the optimiser study, unchanged
    model = build_resnet64(variant=args.variant, num_classes=10,
                           dropout=args.dropout, head_dropout=args.head_dropout).to(device)
    n_params = count_parameters(model)
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    optimizer = build_optimizer(model, args.optimizer, args.lr, args.weight_decay)

    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    latest_path = ckpt_dir / f'{args.run_name}_latest.pth'
    best_path = ckpt_dir / f'{args.run_name}_best.pth'

    start_step, best_val_f1, best_val_acc, best_step = 0, -1.0, 0.0, 0
    checks_without_gain, accumulated_time, stopped_early = 0, 0.0, False
    history = {'step': [], 'train_loss': [], 'val_loss': [], 'val_accuracy': [], 'val_macro_f1': []}

    if latest_path.exists():
        ckpt = torch.load(latest_path, map_location='cpu', weights_only=False)
        model.load_state_dict(ckpt['model_state'])
        optimizer.load_state_dict(ckpt['optimizer_state'])
        start_step = int(ckpt['step'])
        best_val_f1 = float(ckpt['best_val_f1'])
        best_val_acc = float(ckpt['best_val_acc'])
        best_step = int(ckpt['best_step'])
        checks_without_gain = int(ckpt['checks_without_gain'])
        accumulated_time = float(ckpt['accumulated_time'])
        stopped_early = bool(ckpt.get('stopped_early', False))
        history = ckpt['history']
        print(f'Resumed {args.run_name} from step {start_step} (best VAL macro-F1 {best_val_f1:.4f})')

    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats()

    # ---- training: fixed step budget + early stopping on VAL macro-F1
    session_t0 = time.perf_counter()
    train_iter = iter(train_loader)
    running_loss, running_count = 0.0, 0

    step = start_step
    while step < args.max_steps and not stopped_early:
        step += 1
        model.train()
        try:
            xb, yb = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            xb, yb = next(train_iter)
        xb = xb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)

        optimizer.zero_grad()
        loss = criterion(model(xb), yb)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * xb.size(0)
        running_count += xb.size(0)

        if step % args.eval_every == 0 or step == args.max_steps:
            train_loss = running_loss / max(1, running_count)
            running_loss, running_count = 0.0, 0
            val_loss, val_acc, val_f1, _, _, _ = evaluate_loader(model, val_loader, criterion, device)
            for key, value in zip(history.keys(), [step, train_loss, val_loss, val_acc, val_f1]):
                history[key].append(value)
            print(f'[{args.run_name}] step {step}/{args.max_steps} | train loss {train_loss:.4f} | '
                  f'VAL loss {val_loss:.4f} | VAL acc {val_acc:.4f} | VAL macro-F1 {val_f1:.4f}')

            if val_f1 > best_val_f1:
                best_val_f1, best_val_acc, best_step = val_f1, val_acc, step
                checks_without_gain = 0
                torch.save({'step': step, 'model_state': copy.deepcopy(model.state_dict()),
                            'best_val_f1': best_val_f1, 'best_val_acc': best_val_acc,
                            'config': vars(args)}, best_path)
            else:
                checks_without_gain += 1
            if checks_without_gain >= args.patience:
                stopped_early = True
                print(f'[{args.run_name}] early stopping at step {step}')

            torch.save({'step': step, 'model_state': model.state_dict(),
                        'optimizer_state': optimizer.state_dict(),
                        'best_val_f1': best_val_f1, 'best_val_acc': best_val_acc,
                        'best_step': best_step, 'checks_without_gain': checks_without_gain,
                        'stopped_early': stopped_early,
                        'accumulated_time': accumulated_time + (time.perf_counter() - session_t0),
                        'history': history}, latest_path)

    total_time = accumulated_time + (time.perf_counter() - session_t0)
    peak_mib = torch.cuda.max_memory_allocated() / 2 ** 20 if device.type == 'cuda' else 0.0

    # ---- final scores with the best-on-VAL weights; TEST is scored exactly once here
    best = torch.load(best_path, map_location='cpu', weights_only=False)
    model.load_state_dict(best['model_state'])
    _, val_acc, val_f1, val_ms, _, _ = evaluate_loader(model, val_loader, criterion, device, measure_inference=True)
    test_loss, test_acc, test_f1, test_ms, y_true, y_pred = evaluate_loader(
        model, test_loader, criterion, device, measure_inference=True)
    print(f'[{args.run_name}] VAL acc {val_acc:.4f} | VAL macro-F1 {val_f1:.4f} | '
          f'TEST acc {test_acc:.4f} | TEST macro-F1 {test_f1:.4f}')

    record = {
        'run_id': args.run_name,
        'study': 'generated images as training data, 100 % labels',
        'member': args.member,
        'commit_hash': git_commit_hash(),
        'gpu': torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu',
        'config': vars(args),
        'synthetic': {
            'file': Path(args.synth_file).name,
            'sha256': sha256_file(Path(args.synth_file)),
            'generator': 'VAE-GAN v2_stable_ep50, Ledoit-Wolf class-conditional sampling fitted on 100 % TRAIN (Person 5)',
            'ratio': args.ratio,
            'per_class': per_class,
            'n_synthetic': int(len(keep)),
            'n_real': int(len(x_train)),
            'subset_seed': args.subset_seed,
        },
        'parameters': n_params,
        'best_step': best_step,
        'stopped_early': stopped_early,
        'training_time_seconds': total_time,
        'peak_gpu_memory_mib': peak_mib,
        'inference_ms_per_image': val_ms,
        'val_metrics': {'accuracy': val_acc, 'macro_f1': val_f1},
        'test_metrics': {'loss': test_loss, 'accuracy': test_acc, 'macro_f1': test_f1,
                         'inference_ms_per_image': test_ms,
                         'confusion_matrix': confusion_matrix(y_true, y_pred).tolist()},
        'best_checkpoint': best_path.name,
        'best_checkpoint_sha256': sha256_file(best_path),
        'history': history,
    }
    run_json_path.write_text(json.dumps(record, indent=2))
    print(f'Run record saved to {run_json_path}')


if __name__ == '__main__':
    main()
