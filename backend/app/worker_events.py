"""Publish completed wells atomically, independently of the final stdout JSON."""
import json
import os
from pathlib import Path


class WellPublisher:
    def __init__(self):
        folder = os.environ.get('SECTION_OCR_WELLS')
        self.folder = Path(folder) if folder else None
        self.sequence = 0

    def __call__(self, evidence: dict) -> None:
        if self.folder is None:
            return
        self.folder.mkdir(parents=True, exist_ok=True)
        target = self.folder / f'well-{self.sequence + 1:06d}.json'
        temporary = target.with_suffix('.tmp')
        temporary.write_text(json.dumps(evidence, ensure_ascii=False), encoding='utf-8')
        temporary.replace(target)
        self.sequence += 1
