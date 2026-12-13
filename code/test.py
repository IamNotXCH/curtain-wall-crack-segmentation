"""Generate crack masks and score them when ground-truth masks are available."""

import argparse
from itertools import islice, product
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

if __package__:
    from .crack_data import IMAGE_SUFFIXES, image_tensor, load_mask, read_pairs
    from .crack_metrics import CrackMetrics
else:
    from crack_data import IMAGE_SUFFIXES, image_tensor, load_mask, read_pairs
    from crack_metrics import CrackMetrics


def tile_starts(length, size, overlap):
    last = length - size
    return list(range(0, last, size - overlap)) + [last]


@torch.inference_mode()
def predict_mask(model, image, size, device, batch_size):
    """Average predictions on overlapping tiles at the panel's original scale."""
    width, height = image.size
    padded = np.pad(
        np.asarray(image),
        ((0, max(0, size - height)), (0, max(0, size - width))),
        mode="edge",
    )
    overlap = size // 4
    positions = product(
        tile_starts(padded.shape[0], size, overlap),
        tile_starts(padded.shape[1], size, overlap),
    )
    total = np.zeros(padded.shape, dtype=np.float32)
    visits = np.zeros_like(total)
    while batch := list(islice(positions, batch_size)):
        tiles = torch.stack([image_tensor(padded[y:y+size, x:x+size]) for y, x in batch])
        probabilities = model(tiles.to(device)).softmax(dim=1)[:, 1].cpu().numpy()
        for (y, x), probability in zip(batch, probabilities):
            total[y:y+size, x:x+size] += probability
            visits[y:y+size, x:x+size] += 1
    return total[:height, :width] > 0.5 * visits[:height, :width]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--data-dir", type=Path, help="Independent labeled test set containing images/ and masks/")
    source.add_argument("--images", type=Path, help="One unlabeled image or a directory of images")
    parser.add_argument("--pattern", default="**/*", help="Glob relative to the --images directory")
    parser.add_argument("--checkpoint", type=Path, required=True, help="best.pt from train.py")
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory for predictions and metrics")
    parser.add_argument("--batch-size", type=int, default=4, help="Number of tiles per inference batch")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", help="PyTorch device, for example cuda, mps or cpu")
    args = parser.parse_args()

    if args.batch_size < 1:
        parser.error("batch size must be positive")
    if args.output_dir.exists():
        parser.error(f"output directory already exists: {args.output_dir}")
    if not args.checkpoint.is_file():
        parser.error(f"checkpoint not found: {args.checkpoint}")

    if args.data_dir:
        try:
            pairs, unused_masks = read_pairs(args.data_dir)
        except ValueError as error:
            parser.error(str(error))
        files = [(pair.image, pair.mask, Path(pair.image.name)) for pair in pairs]
        if unused_masks:
            print(f"Skipped {len(unused_masks)} masks without matching images.")
    else:
        root = args.images
        if root.is_file():
            candidates, root = [root], root.parent
        elif root.is_dir():
            candidates = sorted(root.glob(args.pattern))
        else:
            parser.error(f"image path does not exist: {root}")
        files = [(path, None, path.relative_to(root)) for path in candidates
                 if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES]
        if not files:
            parser.error(f"no images found under {root}")
    names = [relative.with_suffix(".png") for _, _, relative in files]
    if len(set(names)) != len(names):
        parser.error("some inputs map to the same PNG output name")

    if __package__:
        from .modelMain import Unet
    else:
        from modelMain import Unet

    device = torch.device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = Unet(**checkpoint["model_config"], encoder_weights=None)
    model.load_state_dict(checkpoint["model_state"])
    model.to(device).eval()

    args.output_dir.mkdir(parents=True)
    metrics = CrackMetrics()
    for (image_path, mask_path, _), name in zip(files, names):
        with Image.open(image_path) as source_image:
            image = source_image.convert("L")
        prediction = predict_mask(model, image, checkpoint["image_size"], device, args.batch_size)
        if mask_path is not None:
            metrics.update(prediction, load_mask(mask_path, image.size))
        output = args.output_dir / "masks" / name
        output.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(prediction.astype(np.uint8) * 255).save(output)
    print(f"Saved {len(files)} predicted masks under {args.output_dir / 'masks'}.")
    if args.data_dir:
        results = {"images": len(files), **metrics.scores()}
        serialized = json.dumps(results, indent=2)
        (args.output_dir / "metrics.json").write_text(serialized + "\n")
        print(serialized)


if __name__ == "__main__":
    main()
