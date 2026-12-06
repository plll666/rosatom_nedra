import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { test } from 'node:test';
import { Children, isValidElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import ts from 'typescript';

const require = createRequire(import.meta.url);
const source = readFileSync(new URL('../src/three/ReviewGaps.tsx', import.meta.url), 'utf8');
const { outputText } = ts.transpileModule(source, {
  fileName: 'ReviewGaps.tsx',
  compilerOptions: { target: ts.ScriptTarget.ES2022, jsx: ts.JsxEmit.ReactJSX, module: ts.ModuleKind.CommonJS },
});
const component = {};
new Function('require', 'exports', outputText)(
  specifier => specifier === './reviewGaps.css' ? undefined : require(specifier), component,
);
const { ReviewGaps } = component;

const emptyInterval = { top: null, bottom: null };
const row = (number, overrides = {}) => ({
  number, mouth_elevation: 100, water_elevation: 0,
  layers: [{ bottom_elevation: 0, description: 'Песок' }],
  uranium_001: emptyInterval, uranium_below_001: emptyInterval,
  ...overrides,
});
const props = { rows: [], geometry: null, review: [], oreLegend: null, onEdit() {} };
const render = overrides => renderToStaticMarkup(ReviewGaps({ ...props, ...overrides }));
const geometry = (wells = [], observations = [], manual_layers = {}) => ({
  width: 100, height: 100, source: 'ocr', wells, manual_layers,
  profile_reference: { wells: observations },
});
const wellText = (markup, number) => markup.match(
  new RegExp(`<strong>Скважина № ${number}</strong>.*?</ul>`),
)?.[0];

function findButtons(element) {
  if (!isValidElement(element)) return [];
  if (element.type === 'button') return [element.props];
  return Children.toArray(element.props.children).flatMap(findButtons);
}

test('lists gaps in current table entries and preserves valid zero values', () => {
  const markup = render({ rows: [
    row('1', { mouth_elevation: null, water_elevation: null, layers: [] }),
    row('2', { layers: [
      { bottom_elevation: null, description: ' ' },
      { bottom_elevation: 0, description: 'Песок' },
      { bottom_elevation: -5, description: '' },
    ] }),
    row('3', { mouth_elevation: 0 }),
  ] });
  assert.match(markup, /<summary>Требует сверки <span>Скважин — 2/);
  const first = wellText(markup, '1');
  assert.match(first, /Нет отметки устья/);
  assert.match(first, /Отметка воды не определена. Сверьте, есть ли она на листе/);
  assert.match(first, /В таблице нет данных о слоях/);
  const second = wellText(markup, '2');
  assert.match(second, /Слой 1 — нет данных \(отметка подошвы, литология\)/);
  assert.doesNotMatch(second, /Слой 2/);
  assert.match(second, /Слой 3 — нет данных \(литология\)/);
  assert.doesNotMatch(markup, /Скважина № 3|забоя|Оруденение/);
  assert.equal(render({ rows: [row('3', { mouth_elevation: 0 })] }), '');
});

test('flags unmeasured bottom depth only for wells with current binding evidence', () => {
  const anchor = { number: '3', mouth: { y: 1 }, bottom: { y: 21 }, m_per_px: .5 };
  const observations = [
    { number: '2', bottom_depth_m: null },
    { number: '3', bottom_depth_m: null },
    { number: '4', bottom_depth_m: 30 },
  ];
  const rows = ['1', '2', '3', '4', '5'].map(number => row(number));
  assert.equal(render({ rows }), '');
  assert.equal(render({ rows, geometry: geometry() }), '');
  const markup = render({ rows, geometry: geometry([anchor], observations, { '5': [{ index: 0, x: 1, y: 12 }] }) });
  assert.match(wellText(markup, '2'), /Глубина забоя не определена по привязке/);
  assert.match(wellText(markup, '5'), /Глубина забоя не определена по привязке/);
  assert.doesNotMatch(markup, /Скважина № [134]/);
});

test('includes incomplete ore pairs and server remarks without inventing a threshold', () => {
  const remark = { index: 1, number: '2', field: 'ore_proposal', message: 'Оруднение требует проверки.' };
  const review = [
    remark, remark,
    { index: 0, number: '1', field: 'uranium_001', message: 'Интервал ≥ 0,01%: граница ниже забоя.' },
    { index: 0, number: '5', field: 'number', message: 'Устаревшее замечание.' },
    { index: 4, field: 'number', message: 'Строка отсутствует.' },
  ];
  const rows = [
    row('1', { uranium_001: { top: 0, bottom: null }, uranium_below_001: { top: null, bottom: 3 } }),
    row('2'), row('3'),
  ];
  const unknown = render({ rows, review });
  assert.match(wellText(unknown, '1'), /категория 1\) — не указана нижняя граница/);
  assert.match(wellText(unknown, '1'), /категория 2\) — не указана верхняя граница/);
  assert.match(wellText(unknown, '1'), /категория 1\) — граница ниже забоя/);
  assert.equal(wellText(unknown, '2').match(/Оруднение требует проверки/g).length, 1);
  assert.doesNotMatch(unknown, /0,01%|Скважина № 3|Устаревшее|Строка отсутствует/);
  assert.match(render({ rows, oreLegend: 'annex-66' }), /метропроцент ≥ 0,075/);
  assert.match(render({ rows, oreLegend: 'annex-10' }), /≥ 0,01%/);
});

test('reuses table row indices and editor fields and disables only review actions', () => {
  const rows = [
    row('1'),
    row('2', { mouth_elevation: null }),
    row('3'),
    row('4'),
    row('5', { uranium_001: { top: 0, bottom: null } }),
  ];
  const currentGeometry = geometry([
    { number: '1', bottom_depth_m: 10, rms_m: .5 },
    { number: '3', bottom_depth_m: 10, rms_m: .51 },
  ]);
  const review = [{ index: 3, field: 'layer-1', message: 'Подошва ниже забоя.' }];
  const calls = [];
  const input = { ...props, rows, geometry: currentGeometry, review, onEdit: (...args) => calls.push(args) };
  const markup = render(input);
  assert.match(wellText(markup, '3'), /расходится с наблюдением на листе более чем на 0,5 м/);
  assert.doesNotMatch(markup, /Скважина № 1/);
  for (const button of findButtons(ReviewGaps(input))) {
    assert.equal(button.type, 'button');
    button.onClick();
  }
  assert.deepEqual(calls, [[1, 'mouth'], [2, 'water'], [3, 'layerCount'], [4, 'number']]);
  assert.ok(findButtons(ReviewGaps({ ...input, disabled: true })).every(button => button.disabled));
});
