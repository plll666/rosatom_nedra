import { linkKey, type LayerRef, type LinkDecision } from './sceneData';
import { isLens, ribbonBounds, validLens, type SectionTrace, type TracePoint, type WellObservation } from './sectionTraces';

const format = 'nedra-section-interpretation';
const version = 1;
export const maxInterpretationBytes = 2 * 1024 * 1024;
const maxRecords = 2000;
const maxLinePoints = 1024;
const maxTextLength = 4096;

export type Interpretation = { traces: SectionTrace[]; links: LinkDecision[] };
type LocalInterpretation = Interpretation & { hiddenProposals?: string[] };
type Sheet = { page: number; sha256: string; width: number; height: number };

/**
 * Формат v1. Пример пустого листа (хэш приведён для примера):
 * {"format":"nedra-section-interpretation","version":1,"sheet":{"page":2,"width":5200,"height":3600,
 * "sha256":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"},"traces":[],"links":[]}
 * SHA-256 вычисляется по байтам растра. Нумерация листов с 1. Точки в пикселях от левого верхнего угла.
 * Записи строятся по SectionTrace и LinkDecision. Дополнительные поля отбрасываются.
 * ID решения — неупорядоченная пара ссылок LayerRef, как в linkKey. ID контура — SectionTrace.id.
 * Размер файла UTF-8 до 2 МиБ. До 2000 контуров, решений и наблюдений на контур,
 * до 1024 точек на линию и до 4096 кодовых единиц на строку.
 */
export type TransferFile = Interpretation & { format: typeof format; version: typeof version; sheet: Sheet };

function invalid(field: string): never {
  throw new Error(`Некорректный JSON интерпретации. Проверьте поле «${field}».`);
}

function record(value: unknown, field: string): Record<string, unknown> {
  if (!value || typeof value !== 'object' || Array.isArray(value)) invalid(field);
  return value as Record<string, unknown>;
}

function list(value: unknown, field: string, max = maxRecords): unknown[] {
  if (!Array.isArray(value) || value.length > max) invalid(field);
  return value;
}

function text(value: unknown, field: string, allowEmpty = false): string {
  if (typeof value !== 'string' || value.length > maxTextLength || (!allowEmpty && !value.trim())) invalid(field);
  return value;
}

function finite(value: unknown, field: string): number {
  if (typeof value !== 'number' || !Number.isFinite(value)) invalid(field);
  return value;
}

function integer(value: unknown, field: string, min: number): number {
  const num = finite(value, field);
  if (!Number.isSafeInteger(num) || num < min) invalid(field);
  return num;
}

function line(value: unknown, field: string, sheet: Sheet): TracePoint[] {
  const points = list(value, field, maxLinePoints).map((value, i) => {
    const path = `${field}[${i + 1}]`;
    const item = record(value, path);
    const x = finite(item.x, `${path}.x`);
    const y = finite(item.y, `${path}.y`);
    if (x < 0 || x >= sheet.width || y < 0 || y >= sheet.height) invalid(path);
    if (item.anchor === undefined) return { x, y };
    const anchor = record(item.anchor, `${path}.anchor`);
    return { x, y, anchor: { number: text(anchor.number, `${path}.anchor.number`),
      index: integer(anchor.index, `${path}.anchor.index`, -1) } };
  });
  if (points.length < 2 || points.some((point, i) => i > 0 && point.x <= points[i - 1].x)) invalid(field);
  return points;
}

function trace(value: unknown, field: string, sheet: Sheet): SectionTrace {
  const item = record(value, field);
  const result: SectionTrace = { id: text(item.id, `${field}.id`), name: text(item.name, `${field}.name`),
    roof: line(item.roof, `${field}.roof`, sheet) };
  if (item.base !== undefined) {
    const base = line(item.base, `${field}.base`, sheet);
    result.base = base;
    const valid = isLens(result) ? validLens(result.roof, base) :
      base[0].x === result.roof[0].x && base.at(-1)?.x === result.roof.at(-1)?.x && ribbonBounds(result.roof, base);
    if (!valid) invalid(`${field}.base`);
  }
  if (item.observations !== undefined) {
    const seen = new Set<string>();
    result.observations = list(item.observations, `${field}.observations`).map((value, i): WellObservation => {
      const path = `${field}.observations[${i + 1}]`;
      const entry = record(value, path);
      const number = text(entry.number, `${path}.number`);
      if (seen.has(number) || (entry.status !== 'absent' && entry.status !== 'unknown')) invalid(path);
      seen.add(number);
      return { number, status: entry.status };
    });
  }
  return result;
}

function layer(value: unknown, field: string): LayerRef {
  const item = record(value, field);
  const top = finite(item.top, `${field}.top`);
  const bottom = finite(item.bottom, `${field}.bottom`);
  if (bottom >= top) invalid(field);
  return { number: text(item.number, `${field}.number`), index: integer(item.index, `${field}.index`, 0),
    top, bottom, lithology: text(item.lithology, `${field}.lithology`, true) };
}

function decision(value: unknown, field: string): LinkDecision {
  const item = record(value, field);
  const a = layer(item.a, `${field}.a`);
  const b = layer(item.b, `${field}.b`);
  if (a.number === b.number || (item.status !== 'confirmed' && item.status !== 'rejected')) invalid(field);
  return { a, b, status: item.status };
}

function validate(value: unknown): TransferFile {
  const file = record(value, 'файл');
  if (file.format !== format) invalid('format');
  if (file.version !== version) throw new Error('Эта версия JSON интерпретации не поддерживается.');
  const source = record(file.sheet, 'sheet');
  const sha256 = text(source.sha256, 'sheet.sha256');
  if (!/^[0-9a-f]{64}$/.test(sha256)) invalid('sheet.sha256');
  const sheet = { page: integer(source.page, 'sheet.page', 1), sha256,
    width: integer(source.width, 'sheet.width', 1), height: integer(source.height, 'sheet.height', 1) };
  return { format, version, sheet,
    traces: list(file.traces, 'traces').map((item, i) => trace(item, `traces[${i + 1}]`, sheet)),
    links: list(file.links, 'links').map((item, i) => decision(item, `links[${i + 1}]`)) };
}

export function parseInterpretation(bytes: ArrayBuffer): TransferFile {
  if (bytes.byteLength > maxInterpretationBytes) throw new Error('Файл интерпретации превышает 2 МиБ.');
  let value: unknown;
  try { value = JSON.parse(new TextDecoder('utf-8', { fatal: true }).decode(bytes)); }
  catch { throw new Error('Не удалось прочитать файл как JSON в кодировке UTF-8.'); }
  return validate(value);
}

export function makeInterpretation(data: Interpretation, sheet: Sheet): Blob {
  const file = validate({ format, version, sheet, ...data });
  const blob = new Blob([JSON.stringify(file)], { type: 'application/json' });
  if (blob.size > maxInterpretationBytes) throw new Error('Файл интерпретации превышает 2 МиБ.');
  return blob;
}

export async function identifySheet(imageUrl: string, page: number, signal: AbortSignal): Promise<Sheet> {
  if (!globalThis.crypto?.subtle) {
    throw new Error('Проверка источника требует HTTPS или открытия приложения через localhost.');
  }
  try {
    const url = new URL(imageUrl, window.location.href);
    if (url.origin !== window.location.origin) throw new Error();
    const response = await fetch(url, { signal, mode: 'same-origin', cache: 'no-store', redirect: 'error' });
    if (!response.ok || response.status !== 200 || !/^image\/(png|jpeg|webp)$/.test(response.headers.get('content-type') ?? '')) {
      throw new Error();
    }
    const blob = await response.blob();
    const digest = await crypto.subtle.digest('SHA-256', await blob.arrayBuffer());
    signal.throwIfAborted();
    const bitmap = await createImageBitmap(blob);
    try {
      signal.throwIfAborted();
      const sha256 = Array.from(new Uint8Array(digest), byte => byte.toString(16).padStart(2, '0')).join('');
      return { page, sha256, width: bitmap.width, height: bitmap.height };
    } finally { bitmap.close(); }
  } catch {
    throw new Error('Не удалось проверить источник по растру открытого листа.');
  }
}

export function verifyInterpretation(file: TransferFile, sheet: Sheet) {
  const source = file.sheet;
  if (source.page !== sheet.page || source.sha256 !== sheet.sha256 ||
    source.width !== sheet.width || source.height !== sheet.height) {
    throw new Error('Файл интерпретации относится к другому источнику или листу. Откройте исходный лист.');
  }
}

function appendUnique<T>(local: T[], imported: T[], key: (item: T) => string, reserved: string[] = []) {
  const ids = new Set([...local.map(key), ...reserved]);
  const items = local.slice();
  let added = 0;
  for (const item of imported) {
    const id = key(item);
    if (ids.has(id)) continue;
    ids.add(id);
    items.push(item);
    added++;
  }
  return { items, added, skipped: imported.length - added };
}

export function mergeInterpretation(local: Interpretation, file: TransferFile, implicitTraceId?: string) {
  const traces = appendUnique(local.traces, file.traces, item => item.id, implicitTraceId ? [implicitTraceId] : []);
  const links = appendUnique(local.links, file.links, item => linkKey(item.a, item.b));
  return { data: { traces: traces.items, links: links.items }, traces: traces.added, links: links.added,
    skippedTraces: traces.skipped, skippedLinks: links.skipped };
}

// Keep reading the two original keys until the first successful write of the combined record.
export function readInterpretation(storage: Storage, key: string): LocalInterpretation {
  const current = storage.getItem(`${key}:interpretation`);
  if (current !== null) {
    const data: LocalInterpretation = JSON.parse(current);
    if (!Array.isArray(data?.traces) || !Array.isArray(data?.links)) throw new Error('Некорректная локальная разметка.');
    return data;
  }
  const traces = JSON.parse(storage.getItem(key) ?? '[]');
  const links = JSON.parse(storage.getItem(`${key}:links`) ?? '[]');
  if (!Array.isArray(traces) || !Array.isArray(links)) throw new Error('Некорректная локальная разметка.');
  return { traces, links };
}

export function writeInterpretation(storage: Storage, key: string, data: LocalInterpretation) {
  storage.setItem(`${key}:interpretation`, JSON.stringify(data));
}
