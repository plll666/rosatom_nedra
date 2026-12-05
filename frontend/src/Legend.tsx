import { useEffect, useRef, useState } from 'react';

const groups = {
  well: 'Скважины и вода', contact: 'Контакты пород', lithology: 'Литология',
  variant: 'Варианты легенды', ore: 'Урановое оруднение', alteration: 'Изменение пород',
  inclusion: 'Примеси и включения', tectonic: 'Тектонические нарушения', sampling: 'Отбор образцов',
};

type Group = keyof typeof groups;
type Box = [number, number, number, number];
type Source = { title: string; file: string; page: number; crop: Box; image_url: string };
type Sample = { bbox: Box; variant?: string; note?: string };
type Catalog = { sources: Record<string, Source>;
  symbols: { id: string; title: string; group: Group; aliases?: string[]; samples: Record<string, Sample> }[] };

export function Legend({ close }: { close: () => void }) {
  const dialog = useRef<HTMLDialogElement>(null);
  const [catalog, setCatalog] = useState<Catalog>();
  const [failed, setFailed] = useState(false);
  const [sourceId, setSourceId] = useState('annex-10');
  const [group, setGroup] = useState<Group>('well');
  const source = catalog?.sources[sourceId];

  useEffect(() => {
    dialog.current?.showModal();
    const controller = new AbortController();
    fetch('/api/legend', { signal: controller.signal }).then(response => {
      if (!response.ok) throw new Error('Справочник недоступен');
      return response.json();
    }).then(setCatalog).catch(() => { if (!controller.signal.aborted) setFailed(true); });
    return () => controller.abort();
  }, []);

  return <dialog ref={dialog} className="legend-dialog" aria-labelledby="legend-title" onCancel={event => { event.preventDefault(); close(); }}>
    <div className="panel-head"><h2 id="legend-title">Условные обозначения</h2><button type="button" onClick={close}>Закрыть</button></div>
    <div className="form-body">
      {catalog && source ? <>
        <div className="legend-filters">
          <label>Легенда <select value={sourceId} onChange={event => setSourceId(event.target.value)}>
            {Object.entries(catalog.sources).map(([id, item]) => <option key={id} value={id}>{item.title}</option>)}
          </select></label>
          <label>Раздел <select value={group} onChange={event => setGroup(event.target.value as Group)}>
            {Object.entries(groups).map(([id, title]) => <option key={id} value={id}>{title}</option>)}
          </select></label>
        </div>
        <p className="legend-source"><a href={source.image_url} target="_blank" rel="noreferrer">Фрагмент легенды</a> · {source.file}, стр. {source.page}</p>
        <ul className="legend-list">{catalog.symbols.filter(item => item.group === group).map(item => {
          const sample = item.samples[sourceId];
          if (!sample) return null;
          const [left, top, right, bottom] = sample.bbox;
          const [x, y, xEnd, yEnd] = source.crop;
          return <li key={item.id}>
            <svg className="legend-sample" viewBox={`${left} ${top} ${right - left} ${bottom - top}`} aria-hidden="true">
              <image href={source.image_url} x={x} y={y} width={xEnd - x} height={yEnd - y} />
            </svg>
            <div>{item.title}{sample.variant && <> · вариант {sample.variant}</>}
              {sample.note && <small>{sample.note}</small>}
              {!!item.aliases?.length && <small>В эталоне: {item.aliases.join('; ')}</small>}
            </div>
          </li>;
        })}</ul>
        {!catalog.symbols.some(item => item.group === group && item.samples[sourceId]) && <p>В этой легенде таких обозначений нет.</p>}
        {group === 'ore' && <p>Категорию определяют по легенде выбранного листа. Цвет контура сам по себе её не задаёт.</p>}
      </> : <p role="status">{failed ? 'Не удалось открыть справочник.' : 'Загружаем справочник…'}</p>}
    </div>
  </dialog>;
}
