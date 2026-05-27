#!/usr/bin/env python
"""Training script for PCT ModelNet40 classification.

Usage:
    python scripts/train.py
    python scripts/train.py --config configs/default.yaml --epochs 100
    python scripts/train.py --data_dir ./data --batch_size 64 --lr 0.001
"""

import os
import sys
import time
import json
import yaml
import argparse
import numpy as np
import jittor as jt
from jittor import nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.model import PCT
from src.dataset import ModelNet40Dataset
from src.scheduler import CosineAnnealingLR


def load_config(cfg_path):
    """Load YAML config file."""
    with open(cfg_path, 'r') as f:
        cfg = yaml.safe_load(f)
    return cfg


def merge_config(cfg, args):
    """Override config dict with non-None command-line arguments."""
    if args.data_dir is not None:
        cfg['data']['data_dir'] = args.data_dir
    if args.n_points is not None:
        cfg['data']['n_points'] = args.n_points
    if args.batch_size is not None:
        cfg['train']['batch_size'] = args.batch_size
    if args.epochs is not None:
        cfg['train']['epochs'] = args.epochs
    if args.lr is not None:
        cfg['train']['lr'] = args.lr
    if args.seed is not None:
        cfg['train']['seed'] = args.seed
    if args.num_workers is not None:
        cfg['train']['num_workers'] = args.num_workers
    return cfg


def setup_output_dir(output_dir, cfg, args):
    """Create output directory and save run metadata."""
    os.makedirs(output_dir, exist_ok=True)

    # Save the actual config used
    with open(os.path.join(output_dir, 'config.yaml'), 'w') as f:
        yaml.dump(cfg, f, default_flow_style=False)

    # Save the run command
    cmd = ' '.join(sys.argv)
    with open(os.path.join(output_dir, 'command.txt'), 'w') as f:
        f.write(cmd + '\n')


def train_one_epoch(model, train_loader, optimizer, epoch, log_interval=20):
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_count = 0
    t0 = time.time()

    for batch_idx, (points, labels) in enumerate(train_loader):
        points = jt.array(points).permute(0, 2, 1)  # (B, 3, N)
        labels = jt.array(labels).reshape(-1)

        logits = model(points)
        loss = nn.cross_entropy_loss(logits, labels)

        optimizer.step(loss)

        preds = logits.argmax(dim=1)[0]
        total_correct += (preds == labels).sum().item()
        total_count += labels.shape[0]
        total_loss += loss.item() * labels.shape[0]

        if (batch_idx + 1) % log_interval == 0:
            print(f"  Epoch [{epoch}] Batch [{batch_idx + 1}] "
                  f"Loss: {total_loss / total_count:.4f}  "
                  f"Acc: {total_correct / total_count * 100:.2f}%  "
                  f"Time: {time.time() - t0:.1f}s")

    return total_loss / total_count, total_correct / total_count * 100


def main():
    parser = argparse.ArgumentParser(description='Train PCT on ModelNet40')
    parser.add_argument('--config', type=str, default='configs/default.yaml',
                        help='Path to YAML config file')
    parser.add_argument('--data_dir', type=str, default=None)
    parser.add_argument('--n_points', type=int, default=None)
    parser.add_argument('--batch_size', type=int, default=None)
    parser.add_argument('--epochs', type=int, default=None)
    parser.add_argument('--lr', type=float, default=None)
    parser.add_argument('--seed', type=int, default=None)
    parser.add_argument('--num_workers', type=int, default=None)
    parser.add_argument('--output_dir', type=str, default='outputs',
                        help='Directory to save outputs')
    args = parser.parse_args()

    # Load and merge config
    cfg = load_config(args.config)
    cfg = merge_config(cfg, args)

    data_cfg = cfg['data']
    train_cfg = cfg['train']
    model_cfg = cfg['model']

    # Set random seeds
    np.random.seed(train_cfg['seed'])
    jt.set_global_seed(train_cfg['seed'])
    jt.flags.use_cuda = 1

    # Setup output directory
    setup_output_dir(args.output_dir, cfg, args)

    # Setup logging
    log_file = os.path.join(args.output_dir, 'train.log')
    sys.stdout = Logger(log_file)

    print("=" * 60)
    print("ModelNet40 Classification - PCT Training")
    print(f"Config: {args.config}")
    print(f"Points: {data_cfg['n_points']}  Batch: {train_cfg['batch_size']}  "
          f"Epochs: {train_cfg['epochs']}  LR: {train_cfg['lr']}  "
          f"Seed: {train_cfg['seed']}")
    print("=" * 60)

    # Load data
    train_loader = ModelNet40Dataset(
        data_dir=data_cfg['data_dir'], split='train',
        n_points=data_cfg['n_points'], augment=True,
        batch_size=train_cfg['batch_size'], shuffle=True,
        num_workers=train_cfg['num_workers'])

    print(f"Train samples: {train_loader.total_len}")

    # Build model
    model = PCT(num_classes=model_cfg['num_classes'])
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {n_params / 1e6:.2f}M")

    # Optimizer and scheduler
    optimizer = nn.SGD(model.parameters(), lr=train_cfg['lr'],
                       momentum=0.9, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=train_cfg['epochs'])

    # Train
    for epoch in range(1, train_cfg['epochs'] + 1):
        t0 = time.time()
        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer, epoch)
        lr = scheduler.step()
        print(f"Epoch [{epoch}/{train_cfg['epochs']}]  "
              f"Loss: {train_loss:.4f}  Train Acc: {train_acc:.2f}%  "
              f"LR: {optimizer.lr:.6f}  Time: {time.time() - t0:.1f}s")

    # Save model
    ckpt_path = os.path.join(args.output_dir, 'pct_model.pkl')
    model.save(ckpt_path)
    print(f"Model saved to {ckpt_path}")
    print("Done!")


class Logger:
    """Tee stdout to both console and a log file."""
    def __init__(self, log_path):
        self.terminal = sys.__stdout__
        self.log = open(log_path, 'w', encoding='utf-8')

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
        self.log.flush()

    def flush(self):
        self.terminal.flush()
        self.log.flush()


if __name__ == '__main__':
    main()
