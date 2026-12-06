"""Извлечение подписей скважин и слоёв в отдельном процессе."""

import subprocess
import sys
import json
import os
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Lock
from time import monotonic

from .models import LogEntry, TableData

OCR_LOCK = Lock()


class ExtractionCancelled(Exception):
    pass


def run_pipeline(image: Path) -> tuple[TableData, list[LogEntry]]:
    table, logs, _ = run_with_evidence(image)
    return table, logs


def run_with_evidence(image: Path, *, extract_layers: bool = True,
                      auto_lithology: bool = True, cancelled: Event | None = None,
                      progress: Callable[[str], None] | None = None,
                      lithology_legend: str | None = None,
                      well_ready: Callable[[dict], None] | None = None) -> tuple[TableData, list[LogEntry], dict]:
    options = ['--evidence', '--layers'] if extract_layers else ['--evidence']
    if extract_layers and not auto_lithology:
        options.append('--no-auto-lithology')
    worker_module = 'ocr_worker'
    timeout = 180
    if lithology_legend:
        options.append(f'--lithology-legend={lithology_legend}')
        worker_module = 'cv_worker'
        timeout = int(os.environ.get('CV_TIMEOUT_SECONDS', '1800'))
    while not OCR_LOCK.acquire(timeout=.2):
        if cancelled is not None and cancelled.is_set():
            raise ExtractionCancelled
    try:
        if cancelled is not None and cancelled.is_set():
            raise ExtractionCancelled
        with TemporaryDirectory() as temporary:
            stage_file = Path(temporary) / 'stage.txt'
            events = Path(temporary) / 'wells'
            sequence = 1

            def receive_wells():
                nonlocal sequence
                while True:
                    event = events / f'well-{sequence:06d}.json'
                    if not event.is_file():
                        return
                    evidence = json.loads(event.read_text(encoding='utf-8'))
                    if well_ready is not None:
                        well_ready(evidence)
                    sequence += 1

            command = [sys.executable, '-m', f'{__package__}.{worker_module}', str(image), *options]
            environment = {**os.environ, 'SECTION_OCR_PROGRESS': str(stage_file)}
            if well_ready is not None:
                environment['SECTION_OCR_WELLS'] = str(events)
            if progress:
                progress('labels')
            with subprocess.Popen(command, env=environment, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                  encoding='utf-8', errors='replace') as worker:
                deadline = monotonic() + timeout
                last_stage = 'labels'
                try:
                    while True:
                        if cancelled is not None and cancelled.is_set():
                            raise ExtractionCancelled
                        if monotonic() >= deadline:
                            raise subprocess.TimeoutExpired(command, timeout)
                        try:
                            output, stderr = worker.communicate(timeout=.25)
                            receive_wells()
                            break
                        except subprocess.TimeoutExpired:
                            receive_wells()
                            if progress and stage_file.exists():
                                try:
                                    stage = stage_file.read_text(encoding='ascii').strip()
                                except PermissionError:
                                    continue
                                if stage and stage != last_stage:
                                    progress(stage)
                                    last_stage = stage
                finally:
                    if worker.poll() is None:
                        worker.kill()
                        worker.communicate()
                if worker.returncode:
                    raise subprocess.CalledProcessError(worker.returncode, command, output, stderr)
    finally:
        OCR_LOCK.release()
    evidence = json.loads(output)
    table = TableData.model_validate(evidence['table'])
    count = sum(len(well.layers) for well in table.boreholes)
    named = sum(bool(layer.description) for well in table.boreholes for layer in well.layers)
    if table.boreholes:
        text = f'Найдено скважин: {len(table.boreholes)}.'
        water_count = sum(well.water_elevation is not None for well in table.boreholes)
        text += f' Отметок воды: {water_count}.'
        if extract_layers:
            text += f' Предложено слоёв: {count}.'
            if auto_lithology:
                text += f' Литология заполнена для {named} слоёв.'
        text += ' Сверьте значения с разрезом.'
    else:
        text = 'Не удалось связать подписи скважин с чертежом. Добавьте данные вручную.'
    now = datetime.now().strftime('%H:%M:%S')
    logs = [LogEntry(time=now, text=text)]
    if evidence.get('layer_error'):
        logs.append(LogEntry(time=now, level='warning', text='Часть слоёв не удалось обработать. Их можно добавить вручную.'))
    intervals = [item for proposals in evidence.get('ore_proposals', {}).values() for item in proposals]
    if intervals:
        filled = sum(item['filled'] for item in intervals)
        logs.append(LogEntry(time=now, text=f'Интервалов оруднения: заполнено {filled}, к сверке {len(intervals) - filled}.'))
    return table, logs, evidence
