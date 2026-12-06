import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { test } from 'node:test';
import { Children, isValidElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import ts from 'typescript';

const require = createRequire(import.meta.url);
const source = readFileSync(new URL('../src/three/HydroOreDetails.tsx', import.meta.url), 'utf8');
const { outputText } = ts.transpileModule(source, {
  fileName: 'HydroOreDetails.tsx',
  compilerOptions: { target: ts.ScriptTarget.ES2022, jsx: ts.JsxEmit.ReactJSX, module: ts.ModuleKind.CommonJS },
});
const component = {};
new Function('require', 'exports', outputText)(
  specifier => specifier === './hydroOreDetails.css' ? undefined : require(specifier), component,
);
const { HydroOreDetails, isHydroOreReview } = component;

const well = {
  mouth_elevation: 482,
  water_elevation: 469.75,
  uranium_001: { top: 17.12345, bottom: 20 },
  uranium_below_001: { top: null, bottom: 27 },
};
const geometry = {
  mouth: { x: 25, y: 10 },
  bottom: { x: 48, y: 300 },
  water: { x: 23, y: 55 },
  water_table_point: { x: 31, y: 59 },
  m_per_px: .25,
  rms_m: 1,
};
const props = { well, geometry, geometrySource: 'ocr', oreLegend: 'annex-66', canLocate: true, onLocate() {} };
const render = (overrides = {}) => renderToStaticMarkup(HydroOreDetails({ ...props, ...overrides }));

function findButtons(element) {
  if (!isValidElement(element)) return [];
  if (element.type === 'button') return [element.props];
  return Children.toArray(element.props.children).flatMap(findButtons);
}

test('displays table water, calibrated sheet observation and discrepancy independently', () => {
  const markup = render();
  assert.match(markup, /Абсолютная отметка по таблице<\/dt><dd>469,75 м/);
  assert.match(markup, /Глубина от устья по таблице<\/dt><dd>12,25 м/);
  assert.match(markup, /Наблюдение по листу \(точка OCR\)<\/dt><dd>11,25 м от устья<br\/>абс\. отметка 470,75 м/);
  assert.match(markup, /Расхождение по воде<\/dt><dd>1,00 м · допуск 0,5 м превышен/);
  assert.match(render({ geometry: { ...geometry, rms_m: 0 } }), /Расхождение по воде<\/dt><dd>0,00 м/);

  const observedOnly = render({
    well: { ...well, water_elevation: null },
    geometry: { ...geometry, rms_m: null, water_table_point: null },
  });
  assert.match(observedOnly, /11,25 м от устья/);
  assert.doesNotMatch(observedOnly, /Глубина от устья по таблице|Расхождение по воде|Расчётная точка/);
});

test('each source button uses its own coordinates and obeys source availability', () => {
  const focused = [];
  const buttons = findButtons(HydroOreDetails({ ...props, onLocate: target => focused.push(target) }));
  assert.deepEqual(buttons.map(button => button.children), ['Точка наблюдения на листе', 'Расчётная точка по таблице']);
  for (const button of buttons) button.onClick();
  assert.deepEqual(focused, [{ point: geometry.water }, { point: geometry.water_table_point }]);
  assert.ok(findButtons(HydroOreDetails({ ...props, canLocate: false })).every(button => button.disabled));

  const outOfAxis = render({ geometry: { ...geometry, water: { x: 40, y: 301 }, rms_m: null } });
  assert.match(outOfAxis, /Глубина по точке недоступна/);
  assert.match(outOfAxis, /Точка наблюдения на листе/);
  assert.match(render({ geometry: null }), /Нет точки наблюдения/);
});

test('retains the original ore bounds, including missing ends, with each current legend', () => {
  const markup = render();
  assert.match(markup, /Приложение 66/);
  assert.match(markup, /метропроцент ≥ 0,075/);
  assert.match(markup, /метропроцент &lt; 0,075/);
  assert.match(markup, /Верх 17,12345, низ 20<\/td><td>Верх 464,87655, низ 462/);
  assert.match(markup, /Верх не указан, низ 27<\/td><td>Верх не указан, низ 455/);

  const noMouth = render({
    oreLegend: 'annex-10', geometry: null,
    well: { ...well, mouth_elevation: null, uranium_001: { top: null, bottom: null }, uranium_below_001: { top: 0, bottom: null } },
  });
  assert.match(noMouth, /Приложение 10/);
  assert.match(noMouth, /≥ 0,01%/);
  assert.match(noMouth, /&lt; 0,01%/);
  assert.match(noMouth, /Нет данных об интервале/);
  assert.match(noMouth, /Верх 0, низ не указан/);
  assert.match(noMouth, /Для расчёта абсолютных отметок нужна отметка устья/);
  assert.doesNotMatch(noMouth, /Абс\. отметка, м/);
});

test('shows relevant /review remarks without assigning default thresholds to an unknown legend', () => {
  const review = [
    { field: 'water', message: 'Отметка воды ниже забоя.' },
    { field: 'uranium_001', message: 'Интервал ≥ 0,01%: проверьте порядок и глубины границ.' },
    { field: 'uranium_below_001', message: 'Интервал < 0,01%: граница ниже забоя.' },
    { field: 'ore_proposal', message: 'Оруднение 2–3 м от устья: легенда не выбрана.' },
    { field: 'layer-1', message: 'Слой 1: подошва ниже забоя.' },
  ];
  for (const oreLegend of [null, 'unrecognized']) {
    const markup = render({ oreLegend, review });
    assert.match(markup, /Легенда не определена/);
    assert.match(markup, /Первая категория таблицы: проверьте порядок и глубины границ/);
    assert.match(markup, /Вторая категория таблицы: граница ниже забоя/);
    assert.match(markup, /Отметка воды ниже забоя/);
    assert.match(markup, /Оруднение 2–3 м от устья/);
    assert.doesNotMatch(markup, /0,01%|0,075|Слой 1/);
  }
  assert.deepEqual(review.filter(isHydroOreReview), review.slice(0, 4));
});
