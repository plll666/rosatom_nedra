"""Completed wells are visible before the job ends, without publishing a final table."""
import io
import json
import subprocess
import sys
import time
from copy import deepcopy
from pathlib import Path
from threading import Event

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend.app import main, pipeline, store
from backend.app.models import Borehole, Layer, LogEntry, TableData


def evidence(number='48', x=40):
    table = TableData(boreholes=[Borehole(number=number, mouth_elevation=100,
                      layers=[Layer(bottom_elevation=90, description='Базальты'),
                              Layer(bottom_elevation=80)])])
    return dict(table=table.model_dump(), width=300, height=300,
                anchors=[dict(number=number, mouth=dict(x=x, y=30, text='100'),
                              bottom=dict(x=x, y=230, text='20'), water=None, layers=[],
                              table_layers={0: dict(x=x, y=130, elevation=90)})],
                layer_proposals={}, ore_proposals={})


class ControlledWorker:
    def __init__(self, wells, failure=False, hold_start=False):
        self.wells = wells
        self.failure = failure
        self.ready = [Event() for _ in wells]
        self.release = [Event() for _ in wells]
        self.finished = Event()
        self.started = Event()
        self.start_gate = Event()
        if not hold_start:
            self.start_gate.set()

    def __call__(self, image, **options):
        try:
            self.started.set()
            if not self.start_gate.wait(5):
                raise TimeoutError('Test did not release the worker start')
            if options['cancelled'].is_set():
                raise pipeline.ExtractionCancelled
            for item, ready, release in zip(self.wells, self.ready, self.release):
                options['well_ready'](deepcopy(item))
                ready.set()
                if not release.wait(5):
                    raise TimeoutError('Test did not release the controlled worker')
                if options['cancelled'].is_set():
                    raise pipeline.ExtractionCancelled
            if self.failure:
                raise RuntimeError('controlled recognition failure')
            final = deepcopy(self.wells[0])
            final['table']['boreholes'] = [deepcopy(row) for item in self.wells for row in item['table']['boreholes']]
            final['anchors'] = [anchor for item in self.wells for anchor in item['anchors']]
            # Ore is intentionally filled only after all wells are ready.
            final['table']['boreholes'][0]['uranium_001'] = dict(top=2, bottom=4)
            return TableData.model_validate(final['table']), [LogEntry(time='12:00', text='CV')], final
        finally:
            self.finished.set()


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(store, 'PROJECTS_DIR', tmp_path / 'projects')
    monkeypatch.setattr(store, 'UPLOAD_DIR', tmp_path / 'uploads')
    monkeypatch.setattr(main, 'UPLOAD_DIR', tmp_path / 'uploads')
    monkeypatch.setattr(main, 'ACTIVE_EXTRACTIONS', {})
    monkeypatch.setattr(main, 'EXTRACTION_RESULTS', {})
    store.PROJECTS_DIR.mkdir()
    store.UPLOAD_DIR.mkdir()
    with TestClient(main.app) as result:
        yield result


@pytest.fixture
def worker(monkeypatch):
    created = []

    def create(wells=None, **options):
        result = ControlledWorker(wells or [evidence()], **options)
        created.append(result)
        monkeypatch.setattr(main, 'run_with_evidence', result)
        return result

    yield create
    for item in created:
        item.start_gate.set()
        for gate in item.release:
            gate.set()
        assert item.finished.wait(5)


def upload(client):
    image = io.BytesIO()
    Image.new('RGB', (300, 300), 'white').save(image, 'PNG')
    response = client.post('/api/projects', files={'file': ('section.png', image.getvalue(), 'image/png')})
    assert response.status_code == 200, response.text
    return '/api/projects/' + response.json()['id']


def start(client, endpoint, page=1):
    response = client.post(endpoint + f'/extract?page={page}&lithology_legend=appendix-23')
    assert response.status_code == 202, response.text
    return response.json()['id']


def terminal(client, endpoint, job):
    deadline = time.monotonic() + 5
    while True:
        status = client.get(endpoint + '/extract/' + job).json()
        if status['state'] not in ('queued', 'running'):
            return status
        assert time.monotonic() < deadline, status
        time.sleep(.01)


def test_wells_arrive_individually_before_final_ore_and_table(client, worker):
    controlled = worker([evidence(), evidence('49', 150)])
    endpoint = upload(client)
    job = start(client, endpoint)
    for index in range(2):
        assert controlled.ready[index].wait(3)
        status = client.get(endpoint + '/extract/' + job).json()
        assert status['state'] == 'running'
        assert status['completed_wells'] == index + 1
        preview = client.get(endpoint + '/extraction-preview').json()
        assert preview['id'] == job
        assert preview['pending_fields'] == ['ore']
        assert [row['number'] for row in preview['table']['boreholes']] == ['48', '49'][:index + 1]
        assert [well['number'] for well in preview['geometry']['wells']] == ['48', '49'][:index + 1]
        assert preview['geometry']['manual_layers']['48'][0]['y'] == 130
        assert preview['geometry']['source'] == 'ocr'
        assert preview['geometry']['lithology_suggestions']['48'] == [dict(index=0, names=[], automatically_filled=True)]
        assert preview['table']['boreholes'][0]['uranium_001'] == dict(top=None, bottom=None)
        assert client.get(endpoint).json()['table']['boreholes'] == []
        # A re-opened client can recover the job without knowing its ID.
        assert client.get(endpoint + '/active-extraction').json()['id'] == job
        controlled.release[index].set()
    assert terminal(client, endpoint, job)['state'] == 'done'
    final = client.get(endpoint).json()['table']['boreholes']
    assert [row['number'] for row in final] == ['48', '49']
    assert final[0]['layers'] == evidence()['table']['boreholes'][0]['layers']
    assert final[0]['uranium_001'] == dict(top=2, bottom=4)
    assert client.get(endpoint + '/extraction-preview').json() is None
    assert client.get(endpoint + '/active-extraction').json() is None


def test_preview_and_final_geometry_keep_automatic_lithology_and_manual_scale(client, worker):
    first = evidence()
    first['layer_proposals'] = {'48': [dict(top_elevation=100, elevation=90, description='Базальты',
                                          lithology_candidates=[])]}
    controlled = worker([first, evidence('49', 150)])
    endpoint = upload(client)
    response = client.put(endpoint + '/horizontal-scale', json=dict(start_x_px=40, end_x_px=150, length_m=55))
    assert response.status_code == 200
    job = start(client, endpoint)
    for index in range(2):
        assert controlled.ready[index].wait(3)
        reference = client.get(endpoint + '/extraction-preview').json()['geometry']['profile_reference']
        assert reference['horizontal_scale']['source'] == 'manual'
        assert reference['origin_well'] == '48'
        assert [well['distance_m'] for well in reference['wells']] == [0, 55][:index + 1]
        controlled.release[index].set()
    assert terminal(client, endpoint, job)['state'] == 'done'
    geometry = client.get(endpoint + '/geometry').json()
    assert geometry['profile_reference']['horizontal_scale']['m_per_px'] == 0.5
    assert geometry['lithology_suggestions']['48'] == [dict(index=0, names=[], automatically_filled=True)]


@pytest.mark.parametrize('failure', [False, True], ids=['cancelled', 'failed'])
def test_terminal_job_keeps_ready_wells_and_saved_table(client, worker, failure):
    controlled = worker(failure=failure)
    endpoint = upload(client)
    saved = TableData(boreholes=[Borehole(number='manual', mouth_elevation=500)]).model_dump()
    assert client.put(endpoint + '/table', json={'table': saved}).status_code == 200
    job = start(client, endpoint)
    assert controlled.ready[0].wait(3)
    if not failure:
        assert client.delete(endpoint + '/extract/' + job).status_code == 200
    controlled.release[0].set()
    status = terminal(client, endpoint, job)
    assert status['state'] == ('failed' if failure else 'cancelled')
    assert status['completed_wells'] == 1
    preview = client.get(endpoint + '/extraction-preview').json()
    assert preview['state'] == status['state']
    assert preview['table']['boreholes'][0]['number'] == '48'
    assert client.get(endpoint).json()['table'] == saved
    # The preview outlives the in-memory 120-second job-status cache.
    main.EXTRACTION_RESULTS.clear()
    assert client.get(endpoint + '/extract/' + job).status_code == 404
    assert client.get(endpoint + '/extraction-preview').json() == preview
    project = store.load_project(endpoint.rsplit('/', 1)[-1])
    assert not store.annotations_path(project, 1).with_name('ocr-1.json').exists()


def test_manual_edits_during_recognition_are_not_overwritten(client, worker):
    controlled = worker()
    endpoint = upload(client)
    job = start(client, endpoint)
    assert controlled.ready[0].wait(3)
    edited = TableData(boreholes=[Borehole(number='manual', layers=[Layer(description='Ручная правка')])]).model_dump()
    assert client.put(endpoint + '/table', json={'table': edited}).status_code == 200
    controlled.release[0].set()
    status = terminal(client, endpoint, job)
    assert status['state'] == 'failed' and status['error_status'] == 409
    assert client.get(endpoint).json()['table'] == edited
    assert client.get(endpoint + '/extraction-preview').json()['state'] == 'failed'


def test_preview_is_separate_for_pdf_drawings_and_projects(client, worker):
    import pymupdf
    controlled = worker()
    with pymupdf.open() as pdf:
        pdf.new_page(width=300, height=300)
        pdf.new_page(width=300, height=300)
        document = pdf.tobytes()
    response = client.post('/api/projects', files={'file': ('sections.pdf', document, 'application/pdf')})
    endpoint = '/api/projects/' + response.json()['id']
    other = upload(client)
    job = start(client, endpoint, page=2)
    assert controlled.ready[0].wait(3)
    assert client.get(endpoint + '/extraction-preview?page=1').json() is None
    assert client.get(endpoint + '/active-extraction?page=1').json() is None
    assert client.get(other + '/extraction-preview').json() is None
    assert client.get(endpoint + '/extraction-preview?page=2').json()['page'] == 2
    assert client.get(endpoint + '/extraction-preview?page=3').status_code == 404
    client.delete(endpoint + '/extract/' + job)
    controlled.release[0].set()
    assert terminal(client, endpoint, job)['state'] == 'cancelled'


def test_retry_replaces_preview_instead_of_accumulating_old_wells(client, worker):
    first = worker(failure=True)
    endpoint = upload(client)
    old_job = start(client, endpoint)
    assert first.ready[0].wait(3)
    first.release[0].set()
    assert terminal(client, endpoint, old_job)['state'] == 'failed'
    second = worker([evidence('49', 150)], hold_start=True)
    new_job = start(client, endpoint)
    assert second.started.wait(3)
    assert client.get(endpoint + '/extraction-preview').json() is None
    second.start_gate.set()
    assert second.ready[0].wait(3)
    preview = client.get(endpoint + '/extraction-preview').json()
    assert preview['id'] == new_job != old_job
    assert [row['number'] for row in preview['table']['boreholes']] == ['49']
    second.release[0].set()
    assert terminal(client, endpoint, new_job)['state'] == 'done'


def test_retry_cancelled_before_first_well_does_not_restore_stale_preview(client, worker):
    from backend.app.extraction_preview import append_preview
    endpoint = upload(client)
    project = store.load_project(endpoint.rsplit('/', 1)[-1])
    append_preview(project, 1, 'a' * 12, evidence())
    controlled = worker(hold_start=True)
    job = start(client, endpoint)
    assert controlled.started.wait(3)
    assert client.get(endpoint + '/extraction-preview').json() is None
    client.delete(endpoint + '/extract/' + job)
    controlled.start_gate.set()
    assert terminal(client, endpoint, job)['state'] == 'cancelled'
    assert client.get(endpoint + '/extraction-preview').json() is None


@pytest.mark.parametrize('bad_event', ['duplicate', 'dimensions'])
def test_invalid_event_keeps_last_valid_preview(client, worker, bad_event):
    invalid = evidence() if bad_event == 'duplicate' else {**evidence('49', 150), 'width': 301}
    controlled = worker([evidence(), invalid])
    endpoint = upload(client)
    job = start(client, endpoint)
    assert controlled.ready[0].wait(3)
    controlled.release[0].set()
    assert terminal(client, endpoint, job)['state'] == 'failed'
    preview = client.get(endpoint + '/extraction-preview').json()
    assert len(preview['table']['boreholes']) == 1 and preview['width'] == 300
    assert client.get(endpoint).json()['table']['boreholes'] == []


def test_orphaned_running_preview_is_reported_as_interrupted(client):
    from backend.app.extraction_preview import append_preview
    endpoint = upload(client)
    project = store.load_project(endpoint.rsplit('/', 1)[-1])
    append_preview(project, 1, 'a' * 12, evidence())
    assert client.get(endpoint + '/extraction-preview').json()['state'] == 'interrupted'


@pytest.mark.parametrize('mode', ['success', 'failure', 'cancel', 'callback_error', 'timeout'])
def test_worker_transport_delivers_before_exit_and_keeps_final_stdout(tmp_path, monkeypatch, mode):
    """Use a real child process and the production file transport, without OCR/models."""
    event = json.loads(json.dumps(evidence()))
    acknowledgement = tmp_path / 'ack'
    child = f'''
import json, time
from pathlib import Path
from backend.app.worker_events import WellPublisher
WellPublisher()({event!r})
deadline = time.monotonic() + 5
while not Path({str(acknowledgement)!r}).exists():
    if time.monotonic() > deadline:
        raise TimeoutError('parent never received the ready well')
    time.sleep(.01)
if {mode!r} == 'failure':
    raise RuntimeError('controlled child failure')
print(json.dumps({event!r}))
'''
    real_popen = subprocess.Popen
    processes, received = [], []

    def popen(command, **kwargs):
        process = real_popen([sys.executable, '-c', child], **kwargs)
        processes.append(process)
        return process

    monkeypatch.setattr(pipeline.subprocess, 'Popen', popen)
    if mode == 'timeout':
        monkeypatch.setenv('CV_TIMEOUT_SECONDS', '1')
    cancelled = Event()

    def ready(value):
        assert processes[0].poll() is None  # The worker is still waiting for this callback.
        received.append(value)
        if mode == 'callback_error':
            raise ValueError('controlled callback failure')
        if mode == 'cancel':
            cancelled.set()
        elif mode != 'timeout':
            acknowledgement.write_text('received')

    error = {'failure': subprocess.CalledProcessError, 'cancel': pipeline.ExtractionCancelled,
             'callback_error': ValueError, 'timeout': subprocess.TimeoutExpired}.get(mode)
    if error:
        with pytest.raises(error):
            pipeline.run_with_evidence(Path('unused.png'), lithology_legend='appendix-23',
                                       cancelled=cancelled, well_ready=ready)
    else:
        table, _, final = pipeline.run_with_evidence(Path('unused.png'), lithology_legend='appendix-23',
                                                    well_ready=ready)
        assert table == TableData.model_validate(event['table']) and final == event
    assert received == [json.loads(json.dumps(event))]
    assert processes[0].poll() is not None
