import { useEffect, useState, type FormEvent } from 'react';
import type { HorizontalScale } from './three/ProfileReference';
import './manualHorizontalScale.css';

type ScaleInput = Pick<HorizontalScale, 'start_x_px' | 'end_x_px' | 'length_m'>;
const fields = [
  ['start_x_px', 'Первая X, px'],
  ['end_x_px', 'Вторая X, px'],
  ['length_m', 'Длина, м'],
] as const;

function inputValues(scale: HorizontalScale | null) {
  return {
    start_x_px: scale ? String(scale.start_x_px) : '',
    end_x_px: scale ? String(scale.end_x_px) : '',
    length_m: scale ? String(scale.length_m) : '',
  };
}

async function requestScale(url: string, options: RequestInit): Promise<HorizontalScale | null> {
  const response = await fetch(url, options);
  if (!response.ok) {
    const error = await response.json().catch(() => null);
    throw new Error(typeof error?.detail === 'string' ? error.detail : 'Проверьте данные и повторите попытку.');
  }
  return response.json();
}

export function ManualHorizontalScale({ projectId, page, disabled, onChange }: {
  projectId: string;
  page: number;
  disabled?: boolean;
  onChange: () => void;
}) {
  const url = `/api/projects/${projectId}/horizontal-scale?page=${page}`;
  const [scale, setScale] = useState<HorizontalScale | null>(null);
  const [values, setValues] = useState(() => inputValues(null));
  const [pending, setPending] = useState(true);
  const [error, setError] = useState('');
  const [status, setStatus] = useState('');

  useEffect(() => {
    const controller = new AbortController();
    requestScale(url, { signal: controller.signal }).then(saved => {
      if (controller.signal.aborted) return;
      setScale(saved);
      setValues(inputValues(saved));
    }).catch(() => {
      if (!controller.signal.aborted) setError('Не удалось загрузить горизонтальный масштаб.');
    }).finally(() => {
      if (!controller.signal.aborted) setPending(false);
    });
    return () => controller.abort();
  }, [url]);

  async function updateScale(options: RequestInit, success: string) {
    if (pending || disabled) return;
    setPending(true);
    setError('');
    setStatus('');
    try {
      const saved = await requestScale(url, options);
      setScale(saved);
      setValues(inputValues(saved));
      setStatus(success);
      onChange();
    } catch (failure) {
      setError(failure instanceof Error ? failure.message : 'Не удалось изменить масштаб.');
    } finally {
      setPending(false);
    }
  }

  function save(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const payload: ScaleInput = {
      start_x_px: Number(values.start_x_px),
      end_x_px: Number(values.end_x_px),
      length_m: Number(values.length_m),
    };
    if (payload.start_x_px === payload.end_x_px || payload.length_m <= 0 || !Object.values(payload).every(Number.isFinite)) {
      setStatus('');
      setError('Укажите две разные координаты X и положительную длину в метрах.');
      return;
    }
    void updateScale({ method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) },
      'Масштаб сохранён для этого листа.');
  }

  return <details className="manual-scale">
    <summary>Горизонтальный масштаб{scale ? ' · задан вручную' : ''}</summary>
    <p>Возьмите отрезок известной длины на листе. Наведите указатель на каждый конец и перенесите X с панели исходника.</p>
    <form onSubmit={save}>
      {fields.map(([name, label]) => <label key={name}>{label}
        <input type="number" step="any" min="0" required disabled={pending || disabled} value={values[name]}
          onChange={event => setValues({ ...values, [name]: event.currentTarget.value })} />
      </label>)}
      <button type="submit" disabled={pending || disabled}>Сохранить масштаб</button>
      {(scale || error) && <button type="button" disabled={pending || disabled}
        onClick={() => void updateScale({ method: 'DELETE' }, 'Масштаб сброшен для этого листа.')}>Сбросить</button>}
    </form>
    {error && <p className="missing-text" role="alert">{error}</p>}
    {status && <p role="status">{status}</p>}
  </details>;
}
