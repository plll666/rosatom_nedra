"""Frozen DINO patch tokens from visible ink, using the existing local model."""
from __future__ import annotations

from collections import defaultdict

import cv2
import numpy as np
from PIL import Image

from .lithology_cascade import SCALES, positions

PARAMETERS = dict(min_token_valid_fraction=.75, min_token_ink_pixels=3,
                  ink_threshold=223, query_weight=.7, template_weight=.3)


def tiles_with_mask(gray, valid, side):
    for y in positions(gray.shape[0], side, 2):
        for x in positions(gray.shape[1], side, 4):
            crop, mask = gray[y:y+side, x:x+side], valid[y:y+side, x:x+side]
            if np.count_nonzero((crop < 223) & mask) < 7:
                continue
            canvas = np.full((side, side), 255, np.uint8)
            mask_canvas = np.zeros((side, side), np.uint8)
            oy, ox = (side-crop.shape[0])//2, (side-crop.shape[1])//2
            canvas[oy:oy+crop.shape[0], ox:ox+crop.shape[1]] = crop
            mask_canvas[oy:oy+crop.shape[0], ox:ox+crop.shape[1]] = mask
            image = np.asarray(Image.fromarray(canvas).resize((224, 224), Image.Resampling.BICUBIC))
            scaled_mask = cv2.resize(mask_canvas.astype(np.float32), (224, 224), interpolation=cv2.INTER_AREA)
            coverage = scaled_mask.reshape(16, 14, 16, 14).mean(axis=(1, 3))
            ink = ((image < 223) & (scaled_mask > .9)).reshape(16, 14, 16, 14).sum(axis=(1, 3))
            keep = ((coverage >= PARAMETERS['min_token_valid_fraction'])
                    & (ink >= PARAMETERS['min_token_ink_pixels']))
            if keep.any():
                yield image, keep.ravel()


class DenseMatcher:
    def __init__(self, catalog, cascade):
        self.catalog, self.cascade = catalog, cascade
        templates = {(item['class_id'], i): (255-template, np.ones(template.shape, bool))
                     for item in catalog['classes'] for i, template in enumerate(item['loaded_templates'])}
        embedded = self.extract(templates)
        self.prototypes = {}
        for item in catalog['classes']:
            for side in SCALES:
                values = [embedded[(item['class_id'], i), side] for i in range(len(item['loaded_templates']))
                          if ((item['class_id'], i), side) in embedded]
                if values:
                    self.prototypes[item['class_id'], side] = np.concatenate(values)

    def extract(self, images):
        # At most one layer's windows are supplied at a time. No page-sized
        # tensor or persistent cache of user images is created.
        tasks = [(key, side, image, keep) for key, (gray, valid) in images.items()
                 for side in SCALES for image, keep in tiles_with_mask(gray, valid, side)]
        vectors = defaultdict(list)
        torch = self.cascade.torch
        with torch.inference_mode():
            for first in range(0, len(tasks), self.cascade.batch_size):
                batch = tasks[first:first+self.cascade.batch_size]
                gray = torch.from_numpy(np.stack([row[2] for row in batch])).unsqueeze(1).float()/255
                rgb = (gray-self.cascade.mean)/self.cascade.std
                hidden = self.cascade.model(pixel_values=rgb).last_hidden_state[:, 1:]
                features = torch.nn.functional.normalize(hidden, dim=-1).numpy()
                for (key, side, _, keep), feature in zip(batch, features, strict=True):
                    vectors[key, side].append(feature[keep])
        self.cascade.stats['dense_model_tiles'] += len(tasks)
        return {key: np.concatenate(values) for key, values in vectors.items()}

    def rank(self, key, embedded):
        ranked = []
        for item in self.catalog['classes']:
            scores = []
            for side in SCALES:
                query, template = embedded.get((key, side)), self.prototypes.get((item['class_id'], side))
                if query is None or template is None:
                    continue
                similarity = query @ template.T
                scores.append(.7*float(similarity.max(axis=1).mean()) + .3*float(similarity.max(axis=0).mean()))
            if scores:
                ranked.append(dict(class_id=item['class_id'], description=item['description'], score=float(np.mean(scores))))
        return sorted(ranked, key=lambda row: (-row['score'], row['class_id']))
