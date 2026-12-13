"""Train the crack segmentation model on paired images and masks."""

import argparse
import json
from pathlib import Path
import random

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

if __package__:
    from .crack_data import DATA_DIR, CrackDataset, read_pairs, split_pairs
    from .crack_metrics import CrackMetrics
else:
    from crack_data import DATA_DIR, CrackDataset, read_pairs, split_pairs
    from crack_metrics import CrackMetrics


def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    pixel_metrics = None if training else CrackMetrics()
    loss_sum = 0.0
    with torch.set_grad_enabled(training):
        for images, masks in loader:
            images = images.to(device)
            targets = masks.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, targets)
            if training:
                loss.backward()
                optimizer.step()
            else:
                pixel_metrics.update(logits.argmax(dim=1).cpu().numpy(), masks.numpy())
            loss_sum += loss.item() * len(images)
    scores = pixel_metrics.scores() if pixel_metrics is not None else {}
    return loss_sum / len(loader.dataset), scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR, help="Directory containing images/ and masks/")
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory for the split, history and best checkpoint")
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--image-size", type=int, default=448, help="Square training input, a multiple of 32 and at least 64")
    parser.add_argument("--encoder", choices=("resnet18", "resnet34", "efficientnet-b2"), default="resnet34")
    parser.add_argument("--encoder-weights", choices=("none", "imagenet"), default="none")
    parser.add_argument("--lr", type=float, default=0.0005)
    parser.add_argument("--lr-step", type=int, default=40, help="Epochs between learning-rate reductions")
    parser.add_argument("--lr-gamma", type=float, default=0.5, help="Learning-rate multiplier at each step")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", help="PyTorch device, for example cuda, mps or cpu")
    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1 or args.workers < 0:
        parser.error("epochs and batch size must be positive, and workers cannot be negative")
    if args.image_size < 64 or args.image_size % 32:
        parser.error("image size must be at least 64 and divisible by 32")
    if args.lr <= 0 or args.lr_step < 1 or not 0 < args.lr_gamma <= 1:
        parser.error("use a positive learning rate and step, and 0 < lr-gamma <= 1")
    if not 0 <= args.seed < 2**32:
        parser.error("seed must be in the range [0, 2**32)")
    try:
        pairs, unused_masks = read_pairs(args.data_dir)
        train_pairs, val_pairs, counts = split_pairs(pairs, args.seed)
    except ValueError as error:
        parser.error(str(error))
    if args.output_dir.exists():
        parser.error(f"output directory already exists: {args.output_dir}")

    if __package__:
        from .modelMain import Unet
    else:
        from modelMain import Unet

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    train_loader = DataLoader(
        CrackDataset(train_pairs, args.image_size, augment_training=True),
        batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
        generator=torch.Generator().manual_seed(args.seed),
    )
    val_loader = DataLoader(
        CrackDataset(val_pairs, args.image_size),
        batch_size=args.batch_size, num_workers=args.workers,
    )
    model_config = {"encoder_name": args.encoder, "in_channels": 1, "classes": 2}
    weights = None if args.encoder_weights == "none" else args.encoder_weights
    model = Unet(**model_config, encoder_weights=weights).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.99))
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=args.lr_step, gamma=args.lr_gamma)

    args.output_dir.mkdir(parents=True)
    split = {
        "seed": args.seed,
        "counts": counts,
        "train": [pair.image.name for pair in train_pairs],
        "validation": [pair.image.name for pair in val_pairs],
        "unpaired_mask_stems": unused_masks,
    }
    (args.output_dir / "split.json").write_text(json.dumps(split, indent=2) + "\n")
    print(f"Training on {len(train_pairs)} images and validating on {len(val_pairs)} images.")
    if unused_masks:
        print(f"Skipped {len(unused_masks)} masks without matching images. See split.json.")

    best_score = (-1.0, float("-inf"))
    history = []
    for epoch in range(1, args.epochs + 1):
        learning_rate = optimizer.param_groups[0]["lr"]
        train_loss, _ = run_epoch(model, train_loader, criterion, device, optimizer)
        val_loss, scores = run_epoch(model, val_loader, criterion, device)
        history.append({
            "epoch": epoch, "learning_rate": learning_rate,
            "train_loss": train_loss, "validation_loss": val_loss, **scores,
        })
        (args.output_dir / "history.json").write_text(json.dumps(history, indent=2) + "\n")
        iou = scores["crack_iou"]
        print(f"Epoch {epoch}/{args.epochs} | train loss {train_loss:.4f} | "
              f"validation loss {val_loss:.4f} | crack IoU {iou if iou is not None else 'undefined'}",
              flush=True)
        score = (0.0 if iou is None else iou, -val_loss)
        if score > best_score:
            best_score = score
            checkpoint = {
                "model_state": model.state_dict(), "model_config": model_config,
                "image_size": args.image_size, "epoch": epoch, "validation": scores,
            }
            staging_path = args.output_dir / "best.pt.tmp"
            torch.save(checkpoint, staging_path)
            staging_path.replace(args.output_dir / "best.pt")
        scheduler.step()


if __name__ == "__main__":
    main()
