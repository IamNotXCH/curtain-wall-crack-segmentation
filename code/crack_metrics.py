"""Pixel metrics for binary crack masks (class 1 is a crack)."""

import numpy as np


class CrackMetrics:
    def __init__(self):
        self.counts = np.zeros((2, 2), dtype=np.int64)

    def update(self, prediction, target):
        # With true labels as rows and predictions as columns.
        labels = 2 * np.asarray(target, dtype=np.uint8) + np.asarray(prediction, dtype=np.uint8)
        self.counts += np.bincount(labels.ravel(), minlength=4).reshape(2, 2)

    def scores(self):
        correct = self.counts.diagonal()
        actual = self.counts.sum(axis=1)
        predicted = self.counts.sum(axis=0)
        union = actual + predicted - correct
        cpa = [int(tp) / int(n) if n else None for tp, n in zip(correct, actual)]
        iou = [int(tp) / int(n) if n else None for tp, n in zip(correct, union)]
        cpa_classes = [value for value in cpa if value is not None]
        iou_classes = [value for value in iou if value is not None]
        dice_denominator = int(actual[1] + predicted[1])
        return {
            "crack_cpa": cpa[1],
            "mpa": sum(cpa_classes) / len(cpa_classes) if cpa_classes else None,
            "crack_iou": iou[1],
            "miou": sum(iou_classes) / len(iou_classes) if iou_classes else None,
            "crack_dice": 2 * int(correct[1]) / dice_denominator if dice_denominator else None,
            "confusion_matrix": self.counts.tolist(),
        }
