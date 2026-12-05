"""Local OpenCV → DINOv2 CLS → motif refinements on freshly sampled windows.

No interval labels, saved predictions or manually associated bodies are inputs.
Cosine similarity is a ranking score, never a calibrated probability.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from hashlib import file_digest
from itertools import product
import json
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image

from .lithology_candidate import classify_patch, prepare_catalog
from .lithology_motifs import refine

WEIGHTS_SHA256 = "ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1"
REVISION = "ed25f3a31f01632728cabb09d1542f84ab7b0056"
SCALES = (112, 224)
# Only explicit equivalents in appendix 23. A proposed subtype absent from the
# selected legend is discarded; it is never replaced with a similar rock name.
APPENDIX23_NAMES = {
    "app23-basalt-1": "dense_basalt", "app23-basalt-2": "fine_porous_basalt",
    "app23-basalt-3": "coarse_porous_basalt", "app23-sand": "mixed_grain_sand",
    "app23-clayey_sand": "clayey_sand", "app23-granite_biotite": "biotite_granite",
    "app23-granite_leucocratic": "leucocratic_granite",
}


def unit(vector):
    return vector / np.maximum(np.linalg.norm(vector, axis=-1, keepdims=True), 1e-10)


def positions(length, side, count):
    extent = max(0, length-side)
    steps = min(count, max(1, 1+(extent+side-1)//side))
    return np.linspace(0, extent, steps).round().astype(int)


def tiles(image, side):
    for y, x in product(positions(image.shape[0], side, 2), positions(image.shape[1], side, 4)):
        crop = image[y:y+side, x:x+side]
        if np.count_nonzero(crop < 223) < 7:
            continue
        canvas = Image.new("L", (side, side), 255)
        canvas.paste(Image.fromarray(crop), ((side-crop.shape[1])//2, (side-crop.shape[0])//2))
        yield np.asarray(canvas.resize((224, 224), Image.Resampling.BICUBIC))


class LithologyCascade:
    def __init__(self, model_dir, *, threads=2, batch_size=12):
        import torch
        from transformers import Dinov2Model

        started = time.perf_counter()
        self.torch, self.batch_size = torch, batch_size
        torch.set_num_threads(threads)
        model_dir = Path(model_dir)
        with (model_dir / "model.safetensors").open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != WEIGHTS_SHA256:
                raise ValueError("Unexpected DINOv2-Small weights")
        settings = json.loads((model_dir / "preprocessor_config.json").read_text())
        self.mean, self.std = (torch.tensor(settings[key]).view(1, 3, 1, 1)
                               for key in ("image_mean", "image_std"))
        self.model = Dinov2Model.from_pretrained(model_dir, local_files_only=True,
                                               use_safetensors=True).eval()
        self.catalogs, self.layer_summaries = {}, {}
        self.stats = Counter()
        self.info = {"method": "opencv_then_dinov2_cls_all_three", "model": "facebook/dinov2-small",
                     "revision": REVISION, "weights_sha256": WEIGHTS_SHA256,
                     "torch": torch.__version__, "threads": threads, "batch_size": batch_size,
                     "scales_px": list(SCALES), "aggregation": "strict_majority_of_all_windows",
                     "model_loading_seconds": time.perf_counter()-started}

    def embed(self, images):
        tasks = [(key, side, tile) for key, image in images.items() for side in SCALES
                 for tile in tiles(image, side)]
        vectors = defaultdict(list)
        with self.torch.inference_mode():
            for first in range(0, len(tasks), self.batch_size):
                batch = tasks[first:first+self.batch_size]
                gray = self.torch.from_numpy(np.stack([row[2] for row in batch])).unsqueeze(1).float()/255
                rgb = (gray-self.mean)/self.std
                hidden = self.model(pixel_values=rgb).last_hidden_state[:, 0]
                features = self.torch.nn.functional.normalize(hidden, dim=-1).numpy()
                for (key, side, _), vector in zip(batch, features, strict=True):
                    vectors[key, side].append(vector)
        self.stats["model_tiles"] += len(tasks)
        return {key: unit(np.mean(values, axis=0)) for key, values in vectors.items()}

    def prepare(self, catalog):
        legend_id = catalog["legend_id"]
        if legend_id not in self.catalogs:
            started = time.perf_counter()
            templates = {(item["class_id"], index): 255-template
                         for item in catalog["classes"]
                         for index, template in enumerate(item["loaded_templates"])}
            embedded = self.embed(templates)
            prototypes = {}
            for item in catalog["classes"]:
                for side in SCALES:
                    vectors = [embedded[(item["class_id"], index), side]
                               for index in range(len(item["loaded_templates"]))
                               if ((item["class_id"], index), side) in embedded]
                    if vectors:
                        prototypes[item["class_id"], side] = unit(np.mean(vectors, axis=0))
            self.catalogs[legend_id] = prepare_catalog(catalog), prototypes
            self.stats["catalog_seconds"] += time.perf_counter()-started
        return self.catalogs[legend_id]

    def rank(self, key, vectors, catalog, prototypes):
        ranked = []
        for item in catalog["classes"]:
            scores = [float(vectors[key, side] @ prototypes[item["class_id"], side])
                      for side in SCALES if (key, side) in vectors and (item["class_id"], side) in prototypes]
            if scores:
                ranked.append({"class_id": item["class_id"], "description": item["description"],
                               "score": float(np.mean(scores))})
        return sorted(ranked, key=lambda row: (-row["score"], row["class_id"]))

    def classify_layer(self, rgb, well, layer, patches, catalog):
        started = time.perf_counter()
        catalog, prototypes = self.prepare(catalog)
        images, reports = {}, []
        for index, patch in enumerate(patches):
            gray = cv2.cvtColor(patch["image_rgb"], cv2.COLOR_RGB2GRAY)
            gray[patch["valid_mask"] == 0] = 255
            images[index] = gray
            candidate = classify_patch(cv2.cvtColor(patch["image_rgb"], cv2.COLOR_RGB2BGR),
                                       catalog, patch["valid_mask"])
            reports.append({"bbox": patch["bbox"], "side": patch.get("key", patch["side"]),
                            "valid_fraction": patch["valid_fraction"], "candidate": candidate})
        vectors = self.embed(images)
        by_id = {item["class_id"]: item for item in catalog["classes"]}
        names = APPENDIX23_NAMES if catalog["legend_id"] == "appendix-23" else {}
        inverse = {names.get(key, key): key for key in by_id}
        for index, (patch, report) in enumerate(zip(patches, reports, strict=True)):
            ranked = self.rank(index, vectors, catalog, prototypes)
            candidate = report["candidate"]
            prior = candidate["class_id"] if candidate["status"] == "ok" else ranked[0]["class_id"] if ranked else None
            method = "opencv_candidate" if candidate["status"] == "ok" else "dinov2_cls"
            shortlist = [names.get(item["class_id"], item["class_id"]) for item in ranked[:3]]
            chosen, details = refine(images[index], patch["valid_mask"] > 0, names.get(prior, prior),
                                     shortlist, set(inverse))
            chosen = inverse.get(chosen)
            self.stats[method] += 1
            self.stats["refinement_overrides"] += details.get("override", False)
            report.update(status="needs_review" if chosen else "unknown", class_id=chosen,
                          description=by_id[chosen]["description"] if chosen else None,
                          score=candidate["score"] if method == "opencv_candidate" else ranked[0]["score"] if ranked else 0.,
                          alternatives=ranked[:5], prior_class_id=prior, method=method,
                          refinement=details, evidence=candidate["evidence"] if method == "opencv_candidate" else [],
                          warnings=[] if chosen else ["no_visible_hatch_tiles"])
        counts = Counter(report["class_id"] for report in reports if report["class_id"] is not None)
        winner, count = counts.most_common(1)[0] if counts else (None, 0)
        accepted = winner is not None and count*2 > len(reports)
        self.layer_summaries[layer["id"]] = {"windows": len(reports), "votes": dict(counts),
            "accepted": accepted, "class_id": winner if accepted else None,
            "reason": "strict_majority" if accepted else "no_windows" if not reports else "no_strict_majority"}
        evidence = [{"image_id": well["image_id"], "bbox": report["bbox"], "point": None,
                     "method": "opencv_dinov2_motifs_strict_majority", "raw_text": report["description"],
                     "inferred": True} for report in reports if accepted and report["class_id"] == winner]
        for name, value in (("lithology_code", winner),
                            ("lithology_description", by_id[winner]["description"] if winner else None)):
            layer[name].update(value=value if accepted else None, status="needs_review" if accepted else "missing",
                               confidence=None, evidence=evidence)
        self.stats["classification_seconds"] += time.perf_counter()-started
        return reports
