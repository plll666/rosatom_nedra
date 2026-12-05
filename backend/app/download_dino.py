"""Fetch the pinned, unmodified DINOv2 model during image build, never at runtime."""
from hashlib import file_digest
from pathlib import Path
import sys
from urllib.request import urlopen
import shutil
from section_engine.lithology_cascade import REVISION, WEIGHTS_SHA256


def download(destination: Path):
    destination.mkdir(parents=True, exist_ok=True)
    for name in ('config.json', 'preprocessor_config.json', 'model.safetensors'):
        url = f'https://huggingface.co/facebook/dinov2-small/resolve/{REVISION}/{name}'
        target = destination / name
        with urlopen(url, timeout=300) as source, target.open('wb') as output:
            shutil.copyfileobj(source, output)
    with (destination / 'model.safetensors').open('rb') as stream:
        if file_digest(stream, 'sha256').hexdigest() != WEIGHTS_SHA256:
            raise ValueError('DINOv2 checksum mismatch')


if __name__ == '__main__':
    download(Path(sys.argv[1]))
