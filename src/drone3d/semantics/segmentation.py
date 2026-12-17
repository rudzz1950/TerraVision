# Copyright (c) 2026 Anirudh Bharadwaj. All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Load a local 2D semantic segmentation checkpoint and group class predictions."""

import torch

# 0 unclassified, 1 hard surface, 2 soil, 3 low vegetation, 4 structure, 5 woody vegetation, 6 water
groups = [
    [3, 6, 11, 52, 54, 61],
    [13, 46, 91, 94],
    [9, 29],
    [0, 1, 20, 25, 32, 34, 38, 42, 48, 53, 59, 80, 83, 87, 93, 102, 121],
    [4, 17, 72],
    [21, 26, 60, 109, 128],
]


class Segmenter:
    def __init__(self, checkpoint, device=None):
        from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = SegformerImageProcessor.from_pretrained(checkpoint, local_files_only=True)
        self.model = (
            SegformerForSemanticSegmentation.from_pretrained(
                checkpoint, local_files_only=True, use_safetensors=True
            )
            .eval()
            .to(self.device)
        )

    @torch.inference_mode()
    def segment(self, img):
        inputs = self.processor(images=img, return_tensors="pt").to(self.device)
        logits = self.model(**inputs).logits
        prob = logits.softmax(1)
        grouped = torch.cat([prob[:, g].sum(1, keepdim=True) for g in groups], 1)
        grouped = torch.cat([(1 - grouped.sum(1, keepdim=True)).clamp_min(0), grouped], 1)
        return (
            torch.nn.functional.interpolate(
                grouped, img.shape[:2], mode="bilinear", align_corners=False
            )[0]
            .permute(1, 2, 0)
            .cpu()
            .numpy()
        )
