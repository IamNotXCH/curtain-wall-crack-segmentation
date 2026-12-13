"""Read paired crack images and masks and create the public-data split."""

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
import random
import re

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
import torch
from torch.utils.data import Dataset


IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff"}
DATA_DIR = Path(__file__).resolve().parents[1] / "cracksegmentation" / "train&validation"


@dataclass(frozen=True)
class Pair:
    image: Path
    mask: Path


def indexed_files(directory):
    if not directory.is_dir():
        raise ValueError(f"Expected a directory at {directory}")
    files = {}
    for path in sorted(directory.iterdir()):
        if not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        if path.stem in files:
            raise ValueError(f"Multiple files have the stem {path.stem!r} in {directory}")
        files[path.stem] = path
    return files


def read_pairs(root):
    images = indexed_files(root / "images")
    masks = indexed_files(root / "masks")
    if not images:
        raise ValueError(f"No images found in {root / 'images'}")
    missing = sorted(images.keys() - masks.keys())
    if missing:
        raise ValueError(f"{len(missing)} images have no mask, starting with {missing[0]}")
    unused = sorted(masks.keys() - images.keys())
    return [Pair(image, masks[stem]) for stem, image in images.items()], unused


def split_pairs(pairs, seed):
    """Group crops of the same source photo, separately within each dataset."""
    by_dataset = defaultdict(lambda: defaultdict(list))
    for pair in pairs:
        stem = pair.image.stem
        prefix, _, _ = stem.partition("_")
        source = prefix if prefix in {"CFD", "CRACK500", "DeepCrack"} else "Other"
        photo = stem
        if source == "CRACK500":
            photo = re.sub(r"_\d+_\d+$", "", stem)
        elif source == "DeepCrack":
            photo = re.sub(r"-\d+$", "", stem)
        by_dataset[source][photo].append(pair)

    rng = random.Random(seed)
    train, validation, counts = [], [], {}
    for source, by_photo in sorted(by_dataset.items()):
        groups = list(by_photo.values())
        if len(groups) < 2:
            raise ValueError(f"{source} needs at least two distinct images for a train/validation split")
        rng.shuffle(groups)
        total = sum(map(len, groups))
        target = round(0.3 * total)
        val_indices = set()
        val_count = 0
        for index, group in enumerate(groups):
            if val_count + len(group) <= target:
                val_indices.add(index)
                val_count += len(group)
        if not val_indices:
            smallest = min(range(len(groups)), key=lambda index: len(groups[index]))
            val_indices.add(smallest)
            val_count = len(groups[smallest])
        for index, group in enumerate(groups):
            destination = validation if index in val_indices else train
            destination.extend(group)
        counts[source] = {"train": total - val_count, "validation": val_count}
    return train, validation, counts


def load_mask(path, size):
    with Image.open(path) as source:
        if source.size != size:
            raise ValueError(f"Mask {path} has size {source.size}, expected {size}")
        pixels = np.asarray(source.convert("L"))
        threshold = 0 if source.format != "JPEG" and pixels.max() <= 1 else 127
    return Image.fromarray((pixels > threshold).astype(np.uint8))


def image_tensor(image):
    return torch.from_numpy(np.array(image, dtype=np.float32) / 255.0).unsqueeze(0)


def augment(image, mask):
    if random.random() < 0.5:
        angle = random.uniform(-15, 15)
        image = image.rotate(angle, Image.Resampling.BILINEAR, fillcolor=int(np.asarray(image).mean()))
        mask = mask.rotate(angle, Image.Resampling.NEAREST)
    if random.random() < 0.5:
        image, mask = ImageOps.mirror(image), ImageOps.mirror(mask)
    if random.random() < 0.5:
        image = ImageEnhance.Brightness(image).enhance(random.uniform(0.8, 1.2))
    if random.random() < 0.25:
        image = Image.blend(image, Image.new("L", image.size, 255), random.uniform(0.08, 0.25))
    if random.random() < 0.25:
        pixels = np.array(image)
        noise = np.random.random(pixels.shape)
        pixels[noise < 0.0025] = 0
        pixels[noise > 0.9975] = 255
        image = Image.fromarray(pixels)
    if random.random() < 0.25:
        image = image.filter(ImageFilter.GaussianBlur(random.uniform(0.3, 1.2)))
    return image, mask


class CrackDataset(Dataset):
    def __init__(self, pairs, image_size, augment_training=False):
        self.pairs = pairs
        self.size = (image_size, image_size)
        self.augment_training = augment_training

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        pair = self.pairs[index]
        with Image.open(pair.image) as source:
            image = source.convert("L")
        mask = load_mask(pair.mask, image.size)
        if image.size != self.size:
            image = image.resize(self.size, Image.Resampling.BILINEAR)
            mask = mask.resize(self.size, Image.Resampling.NEAREST)
        if self.augment_training:
            image, mask = augment(image, mask)
        return image_tensor(image), torch.from_numpy(np.array(mask, dtype=np.int64))
