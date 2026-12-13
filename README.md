# Curtain Wall Crack Segmentation

This project segments cracks in stone curtain wall panels. Use the commands below from the repository root with Python 3.12.

```bash
python -m pip install -r code/requirements.txt
```

## Project layout

The repository contains the source code. Place the separately supplied training data and course-review samples in the local data directories shown below.

```text
project/
├── code/
│   ├── train.py
│   ├── test.py
│   ├── crack_data.py
│   ├── crack_metrics.py
│   ├── modelMain.py
│   ├── decoderBlock.py
│   ├── attentionModules.py
│   ├── convolutionBase.py
│   └── requirements.txt
└── cracksegmentation/
    ├── train&validation/
    │   ├── images/
    │   └── masks/
    └── test_sample/
        ├── Facade A Drone Data Card.docx
        ├── sample1/detail/
        ├── sample2/detail/
        └── sample3/detail/
```

`train.py` trains Crack-SegNet and `test.py` runs inference and evaluation. `crack_data.py` handles image and mask loading, splits, and training augmentation. `crack_metrics.py` computes pixel-level metrics. The model definition starts in `modelMain.py` and uses the decoder, attention, and convolution modules listed above.

The `code/` directory also contains the earlier curtain wall processing modules, including `wall_block_detect.py` for panel detection and `wall_block_segment.py` for panel extraction. The drone samples are already cropped to individual panels and can be passed directly to `test.py`.

Place each image and its binary mask in the corresponding directories with the same filename stem, for example `images/CFD_001.jpg` and `masks/CFD_001.jpg`. The mask must match the image dimensions. Crack pixels are the foreground class, and all other pixels are background.

### Training and validation split

The training script splits each public dataset into approximately 70% training and 30% validation with seed 42 by default. Crops and variants identified by a shared source photo in the filename stay in the same split. Augmentation is applied to training samples after the split.

| Public dataset | Training | Validation | Paired images |
| --- | ---: | ---: | ---: |
| CrackForest (CFD) | 83 | 35 | 118 |
| CRACK500 | 2,251 | 964 | 3,215 |
| DeepCrack | 365 | 156 | 521 |
| Total | 2,699 | 1,155 | 3,854 |

The training data prepared for this project also contains 148 CRACK500 masks without matching images. The training script records these in `split.json` and uses the complete pairs shown above.

## Train the crack model

```bash
python code/train.py \
  --data-dir 'cracksegmentation/train&validation' \
  --output-dir runs/crack
```

The training run saves `best.pt` based on validation crack IoU, `history.json` with per-epoch losses and metrics, and `split.json` with each split's filenames. Use a new output directory for each run. Run `python code/train.py --help` to see options such as `--epochs`, `--batch-size`, and `--device`.

## Evaluate an independent labeled test set

Prepare an independent test directory with `images/` and matching `masks/` in the same format. Replace `/path/to/labeled_test` with that directory.

```bash
python code/test.py \
  --checkpoint runs/crack/best.pt \
  --data-dir /path/to/labeled_test \
  --output-dir runs/labeled_test
```

The script saves predicted masks under `runs/labeled_test/masks/` and writes crack-class CPA, IoU, and Dice, along with MPA and MIoU, to `runs/labeled_test/metrics.json`. Metric values are fractions between 0 and 1.

## Run inference on the provided drone samples

The full drone collection is private. The separate course-review bundle contains 14 extracted panel images from Facade A. Place the bundle in `cracksegmentation/test_sample/` as shown above. Its `Facade A Drone Data Card.docx` describes the collection, annotation, and access details.

Run the training command above to generate the `best.pt` checkpoint used below.

```bash
python code/test.py \
  --checkpoint runs/crack/best.pt \
  --images cracksegmentation/test_sample \
  --pattern '*/detail/*.png' \
  --output-dir runs/sample_predictions
```

The pattern selects the extracted panels under each `detail/` directory. For one panel, pass a file such as `cracksegmentation/test_sample/sample1/detail/1.png` to `--images` and omit `--pattern`. The output masks preserve the original image size and use white for cracks and black for background. For example, the prediction for `sample1/detail/1.png` is saved to `runs/sample_predictions/masks/sample1/detail/1.png`. Ground-truth masks are required for metric calculation.
