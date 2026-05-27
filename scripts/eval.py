#!/usr/bin/env python
"""Evaluation / inference script for PCT ModelNet40 classification.

Usage:
    python scripts/eval.py --ckpt outputs/pct_model.pkl
    python scripts/eval.py --ckpt outputs/pct_model.pkl --data_dir ./data --output result.json
"""

import os
import sys
import json
import argparse
import jittor as jt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.model import PCT
from src.dataset import ModelNet40Dataset


def predict(model, test_loader):
    """Run inference on test set, return {sample_id: predicted_class} dict."""
    model.eval()
    results = {}

    with jt.no_grad():
        for points, indices in test_loader:
            points = jt.array(points).permute(0, 2, 1)
            indices = jt.array(indices).reshape(-1)

            logits = model(points)
            preds = logits.argmax(dim=1)[0]

            for i in range(preds.shape[0]):
                sample_id = int(indices[i].item())
                results[str(sample_id)] = int(preds[i].item())

    return results


def main():
    parser = argparse.ArgumentParser(description='Evaluate PCT on ModelNet40 test set')
    parser.add_argument('--ckpt', type=str, required=True,
                        help='Path to model checkpoint (.pkl)')
    parser.add_argument('--data_dir', type=str, default='./data',
                        help='Path to data directory')
    parser.add_argument('--n_points', type=int, default=1024,
                        help='Number of points per cloud')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size for inference')
    parser.add_argument('--num_classes', type=int, default=40,
                        help='Number of classes')
    parser.add_argument('--output', type=str, default='result.json',
                        help='Output JSON file path')
    args = parser.parse_args()

    # Check checkpoint exists
    if not os.path.exists(args.ckpt):
        raise FileNotFoundError(
            f"Checkpoint not found: {args.ckpt}. "
            "Please train the model first or specify a valid --ckpt path."
        )

    jt.flags.use_cuda = 1

    # Load data
    test_loader = ModelNet40Dataset(
        data_dir=args.data_dir, split='test',
        n_points=args.n_points, augment=False,
        batch_size=args.batch_size, shuffle=False)

    print(f"Test samples: {test_loader.total_len}")

    # Load model
    model = PCT(num_classes=args.num_classes)
    model.load(args.ckpt)
    print(f"Loaded checkpoint from {args.ckpt}")

    # Predict
    print("Generating predictions...")
    results = predict(model, test_loader)

    with open(args.output, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"Saved {len(results)} predictions to {args.output}")
    print("Done!")


if __name__ == '__main__':
    main()
