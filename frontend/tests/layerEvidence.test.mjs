import assert from 'node:assert/strict';
import { test } from 'node:test';
import { findLayerHatch, getLayerEvidence } from '../src/three/layerEvidenceData.ts';

test('uses the selected well and layer, preferring the manual point over calibration', () => {
  const manual = { index: 0, x: 45, y: 70 };
  const calibrated = { index: 0, x: 46, y: 71 };
  const geometry = {
    source: 'manual',
    manual_layers: { A: [manual] },
    wells: [{ number: 'A', layers: [calibrated] }, { number: 'B', layers: [calibrated] }],
  };

  assert.deepEqual(getLayerEvidence(geometry, 'A', 0, '').bottom, { kind: 'manual', point: manual });
  assert.deepEqual(getLayerEvidence({ ...geometry, source: 'ocr' }, 'A', 0, '').bottom, { kind: 'ocr', point: manual });
  assert.deepEqual(getLayerEvidence(geometry, 'B', 0, '').bottom, { kind: 'calibrated', point: calibrated });
  assert.deepEqual(getLayerEvidence(geometry, 'B', 1, '').bottom, { kind: 'missing', point: null });
});

test('labels only filled descriptions flagged by the API as OCR and keeps alternatives in rank order', () => {
  const geometry = {
    wells: [],
    lithology_suggestions: {
      A: [
        { index: 0, automatically_filled: true, names: ['Глины', 'Алевриты', ' Гнейсы ', 'Алевриты'] },
        { index: 1, names: ['Алевриты', 'Глины'] },
      ],
    },
  };
  const automatic = getLayerEvidence(geometry, 'A', 0, 'Глины');
  assert.equal(automatic.lithology, 'ocr');
  assert.deepEqual(automatic.alternatives, ['Алевриты', 'Гнейсы']);

  const review = getLayerEvidence(geometry, 'A', 1, ' ');
  assert.equal(review.lithology, 'review');
  assert.deepEqual(review.alternatives, ['Алевриты', 'Глины']);
  assert.equal(getLayerEvidence(geometry, 'A', 1, 'Глины').lithology, 'table');
  assert.equal(getLayerEvidence(null, 'A', 0, 'Глины').lithology, 'table');
  assert.equal(getLayerEvidence(null, 'A', 0, '').lithology, 'missing');
});

test('only returns a catalogue crop for a unique exact title or registered alias and a unique source', () => {
  const bbox = [10, 12, 20, 24];
  const sample = { bbox };
  const sources = {
    'annex-10': { title: 'Приложение 10', crop: [0, 0, 100, 100], image_url: '/api/legend/annex-10.png' },
    'annex-66': { title: 'Приложение 66', crop: [0, 0, 100, 100], image_url: '/api/legend/annex-66.png' },
  };
  const clay = { group: 'lithology', title: 'Глины', aliases: ['Глины (эталон)'], samples: { 'annex-66': sample } };
  const withTwoSources = { ...clay, samples: { 'annex-10': sample, 'annex-66': sample } };
  const catalog = { sources, symbols: [clay] };
  const expected = { title: 'Глины', bbox, source: sources['annex-66'] };

  assert.deepEqual(findLayerHatch(catalog, 'Глины'), expected);
  assert.deepEqual(findLayerHatch(catalog, ' Глины (эталон) '), expected);
  assert.equal(findLayerHatch(catalog, 'Глины с включениями'), undefined);
  assert.equal(findLayerHatch(catalog, 'Глины', 'annex-10'), undefined);
  assert.equal(findLayerHatch({ sources, symbols: [withTwoSources] }, 'Глины'), undefined);
  assert.deepEqual(findLayerHatch({ sources, symbols: [withTwoSources] }, 'Глины', 'annex-66'), expected);
  assert.equal(findLayerHatch({ sources, symbols: [clay, withTwoSources] }, 'Глины'), undefined);

  const numbered = { ...clay, samples: { 'annex-66': { bbox, variant: '1' } } };
  assert.equal(findLayerHatch({ sources, symbols: [numbered] }, 'Глины', 'annex-66'), undefined);
});
