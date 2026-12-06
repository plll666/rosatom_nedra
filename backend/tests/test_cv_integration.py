"""Integration contracts between the section engine, current UI API and XLSX."""
import io
import time
from copy import deepcopy

import pytest
from PIL import Image

from backend.app.cv_worker import project_result
from backend.app.export_xlsx import read_workbook
from backend.app.geometry import annotation_from_ocr, calibrate
from backend.app.models import MAX_LAYERS_PER_WELL, TableData


def field(value, *, point=None):
    return dict(value=value, evidence=[dict(bbox=[30, 5, 45, 15], point=point)])


def result():
    return {'wells': [dict(id='w1', number=field('48'), axis=[[40, 30], [40, 230]],
        collar_elevation_m=field(100, point=[40, 30]), total_depth_m=field(20, point=[40, 230]),
        water_elevation_m=field(98), layers=[dict(top_elevation_m=field(100),
        bottom_elevation_m=field(90), bottom_point_px=[40, 130],
        lithology_description=field('Базальты')), dict(top_elevation_m=field(90),
        bottom_elevation_m=field(80), bottom_point_px=[40, 230], lithology_description=field(None))]) ]}


def test_projection_preserves_geometry_and_missing_lithology():
    source = result()
    original = deepcopy(source)
    evidence = project_result(source, 300, 300)
    table = TableData.model_validate(evidence['table'])
    annotation = annotation_from_ocr(evidence, 1)
    geometry = calibrate(annotation, table)
    assert table.boreholes[0].layers[1].description == ''
    assert geometry.wells[0].bottom_depth_m == 20
    assert geometry.wells[0].layers[0].y == 130
    assert geometry.wells[0].layers[0].source == 'ocr_boundary'
    assert geometry.wells[0].water is None  # no invented observed water marker
    assert source == original
    assert evidence['engine_result'] == source


def test_projection_keeps_uncalibrated_rows_without_inventing_elevations():
    source = result()
    source['wells'][0]['layers'][0]['bottom_elevation_m'] = field(None)
    source['wells'][0]['layers'][1]['top_elevation_m'] = field(None)
    evidence = project_result(source, 300, 300)
    table = TableData.model_validate(evidence['table'])
    annotation = annotation_from_ocr(evidence, 1)
    assert len(table.boreholes[0].layers) == 2
    assert table.boreholes[0].layers[0].bottom_elevation is None
    assert table.boreholes[0].layers[1].bottom_elevation == 80
    assert set(annotation.wells[0].layer_points) == {0, 1}
    assert annotation.wells[0].table_layers == {}
    geometry = calibrate(annotation, table)
    assert geometry.wells[0].layers[0].estimated_elevation == 90
    assert table.boreholes[0].layers[0].bottom_elevation is None
    assert evidence['engine_result']['wells'][0]['layers'][0]['bottom_point_px'] == [40, 130]


def test_projection_refuses_truncation_and_duplicate_numbers():
    source = result()
    source['wells'][0]['layers'] *= MAX_LAYERS_PER_WELL
    with pytest.raises(ValueError, match=str(MAX_LAYERS_PER_WELL)):
        project_result(source, 300, 300)
    source = result()
    source['wells'] *= 2
    with pytest.raises(ValueError, match='повторяется'):
        project_result(source, 300, 300)


def test_projection_keeps_all_layers_above_template_capacity():
    source = result()
    source['wells'][0]['layers'] *= 13
    evidence = project_result(source, 300, 300)
    table = TableData.model_validate(evidence['table'])
    annotation = annotation_from_ocr(evidence, 1)
    assert len(table.boreholes[0].layers) == 26
    assert len(evidence['layer_proposals']['48']) == 26
    assert len(annotation.wells[0].layers) == 26
    assert len(annotation.wells[0].layer_points) == 26


@pytest.mark.parametrize('layer_count', [2, 26])
def test_upload_job_review_geometry_and_excel(tmp_path, monkeypatch, layer_count):
    from fastapi.testclient import TestClient
    from backend.app import main, store
    from backend.app.models import LogEntry
    monkeypatch.setattr(store, 'PROJECTS_DIR', tmp_path / 'projects')
    monkeypatch.setattr(store, 'UPLOAD_DIR', tmp_path / 'uploads')
    monkeypatch.setattr(main, 'UPLOAD_DIR', tmp_path / 'uploads')
    store.PROJECTS_DIR.mkdir()
    store.UPLOAD_DIR.mkdir()
    options = {}

    def extract(image, **kwargs):
        options.update(kwargs)
        source = result()
        source['wells'][0]['layers'] *= layer_count // 2
        evidence = project_result(source, 300, 300)
        return TableData.model_validate(evidence['table']), [LogEntry(time='12:00', text='CV')], evidence

    monkeypatch.setattr(main, 'run_with_evidence', extract)
    with TestClient(main.app) as client:
        image = io.BytesIO()
        Image.new('RGB', (300, 300), 'white').save(image, 'PNG')
        response = client.post('/api/projects', files={'file': ('section.png', image.getvalue(), 'image/png')})
        assert response.status_code == 200, response.text
        project_id = response.json()['id']
        endpoint = f'/api/projects/{project_id}'
        response = client.post(endpoint + '/extract?lithology_legend=appendix-23')
        assert response.status_code == 202, response.text
        job_id = response.json()['id']
        deadline = time.monotonic() + 5
        while True:
            status = client.get(endpoint + '/extract/' + job_id).json()
            if status['state'] not in ('queued', 'running'):
                break
            assert time.monotonic() < deadline
            time.sleep(.01)
        assert status['state'] == 'done', status
        assert status['lithology_legend'] == 'appendix-23'
        assert options['lithology_legend'] == 'appendix-23'
        assert client.get(endpoint + '/geometry').status_code == 200
        assert client.get(endpoint + '/review').status_code == 200
        response = client.post(endpoint + '/export')
        assert response.status_code == 200, response.text
        table = read_workbook(io.BytesIO(response.content))
        assert table.boreholes[0].number == '48'
        assert table.boreholes[0].layers[0].description == 'Базальты'
        assert table.boreholes[0].layers[1].bottom_elevation == 80
        assert len(table.boreholes[0].layers) == layer_count
        if layer_count > 18:
            response = client.put(endpoint + '/layer-point', json={
                'number': '48', 'index': 25, 'x': 40, 'y': 230, 'elevation': 80})
            assert response.status_code == 200, response.text
            well = table.boreholes[0].model_dump()
            edited = deepcopy(well)
            for layer in edited['layers']:
                if not layer['description']:
                    layer['description'] = 'Глины'
            response = client.put(endpoint + '/wells/0', json={
                'previous': well, 'well': edited, 'layer_sources': list(range(layer_count))})
            assert response.status_code == 200, response.text
            assert len(response.json()['table']['boreholes'][0]['layers']) == layer_count
        assert client.post(endpoint + '/extract?lithology_legend=invalid').status_code == 422


def test_worker_passes_selected_legend_and_classifier(tmp_path, monkeypatch):
    from backend.app import cv_worker
    calls = {}
    marker = object()
    monkeypatch.setattr(cv_worker, 'RapidOCR', lambda **kwargs: marker)
    monkeypatch.setattr(cv_worker, 'read_labels', lambda image, engine: [])
    monkeypatch.setattr(cv_worker, 'load_catalog', lambda path: {'legend_id': path.parent.name})

    def document(image, engine, **kwargs):
        calls.update(kwargs)
        assert engine is marker
        assert callable(kwargs['layer_classifier'])
        return result(), []

    monkeypatch.setattr(cv_worker, 'extract_document', document)
    image = tmp_path / 'section.png'
    Image.new('RGB', (300, 300), 'white').save(image)
    evidence = cv_worker.run(image, legend_id='appendix-23')
    assert calls['legend_id'] == 'appendix-23'
    assert calls['contact_method'] == 'profile_dotted'
    assert calls['merge_strokes'] is True
    assert evidence['lithology_legend'] == 'appendix-23'
    cv_worker.run(image, legend_id='appendix-23', auto_lithology=False)
    assert calls['catalog'] is None and calls['legend_id'] is None


@pytest.mark.parametrize('extract_layers', [True, False])
def test_worker_publishes_completed_well_before_global_ore(tmp_path, monkeypatch, extract_layers):
    from backend.app import cv_worker
    published, phases = [], []
    monkeypatch.setattr(cv_worker, 'RapidOCR', lambda **kwargs: object())
    monkeypatch.setattr(cv_worker, 'read_labels', lambda image, engine: [])
    monkeypatch.setattr(cv_worker, 'load_catalog', lambda path: {'legend_id': path.parent.name})

    def document(image, engine, **options):
        options['on_well'](result())
        assert len(published) == 1 and not phases
        return result(), []

    def ore(image, labels, table, anchors, units, legend):
        assert len(published) == 1
        phases.append('ore')
        table.boreholes[0].uranium_001.top = 2
        table.boreholes[0].uranium_001.bottom = 4
        return {}, legend

    monkeypatch.setattr(cv_worker, 'extract_document', document)
    monkeypatch.setattr(cv_worker, 'extract_ore', ore)
    image = tmp_path / 'section.png'
    Image.new('RGB', (300, 300), 'white').save(image)
    final = cv_worker.run(image, legend_id='appendix-23', extract_layers=extract_layers, on_well=published.append)
    partial = published[0]
    assert partial['table']['boreholes'][0]['uranium_001'] == dict(top=None, bottom=None)
    assert partial['table']['boreholes'][0]['layers'] == final['table']['boreholes'][0]['layers']
    assert partial['anchors'] == final['anchors']
    assert phases == (['ore'] if extract_layers else [])
    if extract_layers:
        assert final['table']['boreholes'][0]['uranium_001'] == dict(top=2, bottom=4)
    else:
        assert partial['layer_proposals'] == {}


def test_pdf_tables_remain_separate_with_the_new_cv(tmp_path, monkeypatch):
    import pymupdf
    from fastapi.testclient import TestClient
    from backend.app import main, store
    from backend.app.models import LogEntry

    monkeypatch.setattr(store, 'PROJECTS_DIR', tmp_path / 'projects')
    monkeypatch.setattr(store, 'UPLOAD_DIR', tmp_path / 'uploads')
    monkeypatch.setattr(main, 'UPLOAD_DIR', tmp_path / 'uploads')
    store.PROJECTS_DIR.mkdir()
    store.UPLOAD_DIR.mkdir()
    descriptions = iter(['Первый разрез', 'Второй разрез'])

    def extract(image, **kwargs):
        assert kwargs['lithology_legend'] == 'appendix-23'
        source = result()
        source['wells'][0]['layers'][0]['lithology_description']['value'] = next(descriptions)
        evidence = project_result(source, 300, 300)
        return TableData.model_validate(evidence['table']), [LogEntry(time='12:00', text='CV')], evidence

    monkeypatch.setattr(main, 'run_with_evidence', extract)
    with pymupdf.open() as pdf:
        pdf.new_page(width=300, height=300)
        pdf.new_page(width=300, height=300)
        document = pdf.tobytes()
    with TestClient(main.app) as client:
        uploaded = client.post('/api/projects', files={'file': ('sections.pdf', document, 'application/pdf')})
        assert uploaded.status_code == 200, uploaded.text
        endpoint = '/api/projects/' + uploaded.json()['id']
        for page in (1, 2):
            response = client.post(endpoint + f'/extract?page={page}&lithology_legend=appendix-23')
            assert response.status_code == 202, response.text
            job = response.json()['id']
            deadline = time.monotonic()+5
            while True:
                status = client.get(endpoint + '/extract/' + job).json()
                if status['state'] not in ('queued', 'running'):
                    break
                assert time.monotonic() < deadline
                time.sleep(.01)
            assert status['state'] == 'done', status
        for page, description in ((1, 'Первый разрез'), (2, 'Второй разрез')):
            project = client.get(endpoint + f'?page={page}').json()
            assert project['table']['boreholes'][0]['layers'][0]['description'] == description
            exported = client.post(endpoint + f'/export?page={page}')
            assert exported.status_code == 200, exported.text
            assert read_workbook(io.BytesIO(exported.content)).boreholes[0].layers[0].description == description
