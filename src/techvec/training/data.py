"""Training / validation data loaders and reproducible seeding."""

import random

import numpy as np
import torch

from techvec.training.dataset import SketchyDataset


def load_data(root, batch_size, num_workers=0, patch_size=256, is_train=True, dist_pt=3, dist_clip=8.5,
              up_scale=False, augment=None, use_all=False, repeat=1, max_images=0, seed=None):
    """DataLoader over SketchyDataset.

    Training: seed=None -> random order and fresh augmentation draws; seed=N -> order from (N, epoch) and
    draws from (N, epoch, index) (call loader.sampler.set_epoch). Validation: seed fixes the crops,
    repeat = crops per image, use_all = all images of a separate validation folder, max_images = fixed subset.
    """
    data_set = SketchyDataset(root, patch_size=patch_size, is_train=is_train, dist_pt=dist_pt, dist_clip=dist_clip,
                              up_scale=up_scale, augment=augment, seed=seed, repeat=repeat)
    if use_all:
        with open(data_set.path_index) as f:
            data_set.img_list = [l.strip() for l in f if l.strip()]
    if max_images and len(data_set.img_list) > max_images:
        data_set.img_list = sorted(data_set.img_list)[:max_images]
    sampler = EpochSeededSampler(len(data_set), seed) if is_train and seed is not None else None
    print("log:\t%s set: %d samples from %s" % ("train" if is_train else "val", len(data_set), root))
    return torch.utils.data.DataLoader(
        data_set,
        batch_size=batch_size,
        shuffle=is_train and sampler is None,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
        prefetch_factor=4 if num_workers > 0 else None)


def sample_seed(*key):
    """Deterministic 31-bit seed from integers, e.g. (seed, epoch, index)."""
    return int(np.random.SeedSequence(list(key)).generate_state(1)[0]) % (2 ** 31)


class EpochSeededSampler(torch.utils.data.Sampler):
    """Shuffled order from (seed, epoch); call set_epoch() before each epoch. Runs in the main process and yields
    epoch * n + i, so the dataset (inside persistent workers) knows the epoch for its augmentation draw."""

    def __init__(self, n, seed):
        self.n, self.seed, self.epoch = n, seed, 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return self.n

    def __iter__(self):
        g = torch.Generator().manual_seed(sample_seed(self.seed, self.epoch))
        return iter((self.epoch * self.n + torch.randperm(self.n, generator=g)).tolist())


def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def to_device(x, device):
    """patch: the dataset now returns CPU tensors (workers no longer open their own CUDA contexts)."""
    if torch.is_tensor(x):
        return x.to(device, non_blocking=True)
    if isinstance(x, dict):
        return {k: to_device(v, device) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(to_device(v, device) for v in x)
    return x
