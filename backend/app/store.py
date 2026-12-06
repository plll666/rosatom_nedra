"""Хранилище проектов: файлы изображений и JSON-состояния в локальной папке."""
from __future__ import annotations

import json
import re
import uuid
from pathlib import Path

from .config import PROJECTS_DIR, UPLOAD_DIR
from .models import Borehole, Drawing, ProjectInfo, ProjectState, TableData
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
                                  sources: list[int | None], *, drawing: int,
                                  annotation: Annotation | None = None) -> None:
    """Remap indexed observations; independent geological annotations stay intact."""
    path = annotations_path(project, drawing)
    original = path.read_text(encoding='utf-8') if path.is_file() else None
    annotation = annotation or (Annotation.model_validate_json(original) if original is not None else None)
    if annotation is None:
        save_project(project)
        return
    annotated = next((item for item in annotation.wells if item.number == previous.number), None)
    if not annotated:
        save_project(project)
        return
    points = annotated.table_layers
    annotated.table_layers = {
        index: points[source] for index, source in enumerate(sources)
        if source is not None and source in points and points[source].elevation == previous.layers[source].bottom_elevation
        and points[source].elevation == well.layers[index].bottom_elevation
    }
    observed = annotated.layer_points
    annotated.layer_points = {index: observed[source] for index, source in enumerate(sources)
                             if source is not None and source in observed
                             and observed[source].elevation == well.layers[index].bottom_elevation}
    changed = annotated.table_layers != points or annotated.layer_points != observed
    if changed:
        write_json(path, annotation.model_dump_json(indent=2))
    try:
        save_project(project)
    except OSError:
        if changed:
            if original is None:
                path.unlink(missing_ok=True)
            else:
                write_json(path, original)
        raise


def load_project(project_id: str) -> ProjectState | None:
    if not re.fullmatch(r"[a-f0-9]{12}", project_id):
        return None
    path = PROJECTS_DIR / f"{project_id}.json"
    if not path.exists():
        return None
    project = ProjectState.model_validate_json(path.read_text(encoding="utf-8"))
    if not project.drawings:
        project.pdf = project.file_name.lower().endswith('.pdf')
        project.drawings = [Drawing(source_page=page) for page in range(1, project.page_count + 1)]
    if 'extracted_pages' not in project.model_fields_set and not project.demo:
        directory = annotations_path(project, 1).parent
        project.extracted_pages = sorted(int(match[1]) for item in directory.glob('ocr-*.json')
                                         if (match := re.fullmatch(r'ocr-(\d+)\.json', item.name)))
    if project.drawing_tables is None:
        # Older PDFs stored one merged table. Give saved rows back to their source
        # using OCR and annotation; unassigned manual rows stay on the first page.
        project.drawing_tables = {}
        if project.page_count > 1 and project.table.boreholes:
            owners = {}
            for page in range(1, project.page_count + 1):
                evidence = annotations_path(project, page).with_name(f'ocr-{page}.json')
                if evidence.is_file():
                    for well in json.loads(evidence.read_text(encoding='utf-8')).get('table', {}).get('boreholes', []):
                        owners.setdefault(well['number'], page)
                annotation = load_annotation(project, page)
                if annotation:
                    for well in annotation.wells:
                        owners.setdefault(well.number, page)
            rows = project.table.boreholes
            project.table = TableData()
            for row in rows:
                page = owners.get(row.number, 1)
                table = project.table_for(page)
                table.boreholes.append(row)
                project.set_table(page, table)
    return project
