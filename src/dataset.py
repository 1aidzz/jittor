import os
import numpy as np
from jittor.dataset import Dataset


class ModelNet40Dataset(Dataset):
    """ModelNet40 point cloud dataset.

    Loads preprocessed .npy files.
    - train: data/train_points.npy + data/train_labels.npy
    - test:  data/test_points.npy (no labels)

    Args:
        data_dir: path to data directory.
        split: 'train' or 'test'.
        n_points: number of points to sample per cloud.
        augment: whether to apply data augmentation (train only).
        batch_size: batch size.
        shuffle: whether to shuffle data.
        num_workers: number of data loading workers.
    """

    def __init__(self, data_dir='./data', split='train', n_points=1024,
                 augment=False, batch_size=32, shuffle=False, num_workers=4):
        super().__init__(batch_size=batch_size, shuffle=shuffle, num_workers=num_workers)
        self.n_points = n_points
        self.augment = augment
        self.split = split

        pts_path = os.path.join(data_dir, f'{split}_points.npy')
        if not os.path.exists(pts_path):
            raise FileNotFoundError(
                f"{pts_path} not found. Please download the dataset first. "
                "See README.md for data preparation instructions."
            )

        self.point_clouds = np.load(pts_path)  # (N, 2048, 3)
        self.n_cached = self.point_clouds.shape[1]

        if split == 'train':
            lbl_path = os.path.join(data_dir, f'{split}_labels.npy')
            if not os.path.exists(lbl_path):
                raise FileNotFoundError(
                    f"{lbl_path} not found. Please download the dataset first."
                )
            self.labels = np.load(lbl_path)  # (N,)
        else:
            self.labels = None

        self.total_len = len(self.point_clouds)
        self.set_attrs(total_len=self.total_len)

    def __getitem__(self, idx):
        pts = self.point_clouds[idx]
        replace = self.n_cached < self.n_points
        choice = np.random.choice(self.n_cached, self.n_points, replace=replace)
        points = pts[choice].copy()

        if self.augment:
            # Random rotation around Y-axis
            theta = np.random.uniform(0, 2 * np.pi)
            cos_t, sin_t = np.cos(theta), np.sin(theta)
            R = np.array([[cos_t, 0, sin_t],
                          [0, 1, 0],
                          [-sin_t, 0, cos_t]], dtype=np.float32)
            points = points @ R.T

            # Random scaling
            scale = np.random.uniform(0.8, 1.25)
            points = points * scale

            # Random jitter
            jitter = np.random.normal(0, 0.02, size=points.shape).astype(np.float32)
            points = points + jitter

        if self.labels is not None:
            return points.astype(np.float32), self.labels[idx]
        else:
            return points.astype(np.float32), idx
