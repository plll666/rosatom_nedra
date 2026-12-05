import { useLayoutEffect, useRef, useState, type ChangeEvent } from 'react';
import { identifySheet, makeInterpretation, maxInterpretationBytes, parseInterpretation, verifyInterpretation,
  type Interpretation, type TransferFile } from './interpretationTransfer';

type Props = {
  imageUrl: string;
  page: number;
  fileName: string;
  disabled: boolean;
  read: () => Interpretation;
  apply: (file: TransferFile) => string;
};

export function InterpretationTransferControls({ imageUrl, page, fileName, disabled, read, apply }: Props) {
  const input = useRef<HTMLInputElement>(null);
  const pending = useRef<AbortController | null>(null);
  const [working, setWorking] = useState(false);
  const [feedback, setFeedback] = useState<{ text: string; error: boolean }>();

  useLayoutEffect(() => {
    if (disabled && pending.current) {
      pending.current.abort();
      pending.current = null;
      setWorking(false);
    }
    return () => { pending.current?.abort(); };
  }, [disabled]);

  async function transfer(file?: File) {
    if (disabled || pending.current) return;
    const controller = new AbortController();
    const { signal } = controller;
    pending.current = controller;
    setWorking(true);
    setFeedback(undefined);
    try {
      if (file && file.size > maxInterpretationBytes) throw new Error('Файл интерпретации превышает 2 МиБ.');
      const imported = file && parseInterpretation(await file.arrayBuffer());
      signal.throwIfAborted();
      const sheet = await identifySheet(imageUrl, page, signal);
      signal.throwIfAborted();
      if (imported) {
        verifyInterpretation(imported, sheet);
        setFeedback({ text: apply(imported), error: false });
      } else {
        const url = URL.createObjectURL(makeInterpretation(read(), sheet));
        const link = document.createElement('a');
        link.href = url;
        link.download = `${fileName.replace(/\.[^.]+$/, '')}.лист-${page}.интерпретация.json`;
        document.body.append(link);
        link.click();
        link.remove();
        setTimeout(() => URL.revokeObjectURL(url), 15000);
        setFeedback({ text: 'Интерпретация листа выгружена.', error: false });
      }
    } catch (error) {
      if (!signal.aborted) {
        setFeedback({ text: error instanceof Error ? error.message : 'Не удалось передать интерпретацию.', error: true });
      }
    } finally {
      if (pending.current === controller) {
        pending.current = null;
        if (!signal.aborted) setWorking(false);
      }
    }
  }

  function chooseFile(event: ChangeEvent<HTMLInputElement>) {
    const file = event.currentTarget.files?.[0];
    event.currentTarget.value = '';
    if (file) void transfer(file);
  }

  return <div className="table-tools" role="group" aria-label="Перенос интерпретации листа">
    <button className="quiet" type="button" disabled={disabled || working} onClick={() => void transfer()}>
      Скачать интерпретацию JSON
    </button>
    <button className="quiet" type="button" disabled={disabled || working} onClick={() => input.current?.click()}>
      Загрузить интерпретацию JSON
    </button>
    <input ref={input} hidden type="file" accept=".json,application/json" onChange={chooseFile} />
    <div role="status" className={feedback?.error ? 'status error' : 'status'} style={{ width: '100%' }}>
      {working ? 'Проверяем источник листа…' : feedback?.text}
    </div>
  </div>;
}
