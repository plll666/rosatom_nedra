"""Хранилище проектов: файлы изображений и JSON-состояния в локальной папке."""
from __future__ import annotations

import re
import uuid
from pathlib import Path

from .config import PROJECTS_DIR, UPLOAD_DIR
from .models import Borehole, ProjectInfo, TableData
from .evaluation.annotation import Annotation
from .geometry import HorizontalScale


def _ensure_dirs() -> None:
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    PROJECTS_DIR.mkdir(parents=True, exist_ok=True)


def new_id() -> str:
    return uuid.uuid4().hex[:12]


def upload_path(name: str) -> Path:
    _ensure_dirs()
    return UPLOAD_DIR / name


def save_project(project: ProjectInfo) -> None:
    _ensure_dirs()
    path = PROJECTS_DIR / f"{project.id}.json"
    write_json(path, project.model_dump_json(indent=2))


def project_revision(project: ProjectInfo) -> int:
    return (PROJECTS_DIR / f'{project.id}.json').stat().st_mtime_ns


def write_json(path: Path, contents: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f".{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_text(contents, encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def annotations_path(project: ProjectInfo, page: int) -> Path:
    return PROJECTS_DIR / project.id / f"annotation-{page}.json"


def load_annotation(project: ProjectInfo, page: int) -> Annotation | None:
    path = annotations_path(project, page)
    return Annotation.model_validate_json(path.read_text(encoding='utf-8')) if path.exists() else None


def horizontal_scale_path(project: ProjectInfo, page: int) -> Path:
    return PROJECTS_DIR / project.id / f'horizontal-scale-{page}.json'


def load_horizontal_scale(project: ProjectInfo, page: int) -> HorizontalScale | None:
    try:
        return HorizontalScale.model_validate_json(horizontal_scale_path(project, page).read_text(encoding='utf-8'))
    except FileNotFoundError:
        return None


def save_project_with_layer_remap(project: ProjectInfo, previous: Borehole, well: Borehole,
                                  sources: list[int | None]) -> None:
    """Move table-linked points only; independent geological annotations stay intact."""
    updates = []
    for path in annotations_path(project, 1).parent.glob('annotation-*.json'):
        original = path.read_text(encoding='utf-8')
        annotation = Annotation.model_validate_json(original)
        annotated = next((item for item in annotation.wells if item.number == previous.number), None)
        if not annotated or not annotated.table_layers:
            continue
        points = annotated.table_layers
        annotated.table_layers = {
            index: points[source] for index, source in enumerate(sources)
            if source is not None and source in points and points[source].elevation == previous.layers[source].bottom_elevation
            and points[source].elevation == well.layers[index].bottom_elevation
        }
        if annotated.table_layers != points:
            updates.append((path, original, annotation.model_dump_json(indent=2)))
    applied = []
    try:
        for path, original, updated in updates:
            write_json(path, updated)
            applied.append((path, original))
        save_project(project)
    except OSError:
        for path, original in reversed(applied):
            write_json(path, original)
        raise


def load_project(project_id: str) -> ProjectInfo | None:
    if not re.fullmatch(r"[a-f0-9]{12}", project_id):
        return None
    path = PROJECTS_DIR / f"{project_id}.json"
    if not path.exists():
        return None
    project = ProjectInfo.model_validate_json(path.read_text(encoding="utf-8"))
    if 'extracted_pages' not in project.model_fields_set and not project.demo:
        directory = annotations_path(project, 1).parent
        project.extracted_pages = sorted(int(match[1]) for item in directory.glob('ocr-*.json')
                                         if (match := re.fullmatch(r'ocr-(\d+)\.json', item.name)))
    return project


def update_table(project_id: str, table: TableData) -> ProjectInfo | None:
    project = load_project(project_id)
    if project is None:
        return None
    project.table = table
    save_project(project)
    return project
