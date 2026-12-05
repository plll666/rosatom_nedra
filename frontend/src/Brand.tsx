import { useEffect, useRef } from 'react';

const official = 'https://nedra.rosatom.ru';
const rosatom = 'https://www.rosatom.ru';

export function Brand() {
  return <div className="brand">
    <img src="/brand/rosatom-nedra.svg" width="164" height="43" alt="РОСАТОМ НЕДРА" />
    <span>Инженерная рабочая среда</span>
  </div>;
}

export function RosatomMenu() {
  const menu = useRef<HTMLDetailsElement>(null);
  const trigger = useRef<HTMLElement>(null);

  useEffect(() => {
    function dismissOutside(event: PointerEvent) {
      const details = menu.current;
      if (details?.open && event.target instanceof Node && !details.contains(event.target)) details.open = false;
    }
    document.addEventListener('pointerdown', dismissOutside);
    return () => document.removeEventListener('pointerdown', dismissOutside);
  }, []);

  function close() {
    if (!menu.current?.open) return;
    menu.current.open = false;
    trigger.current?.focus();
  }

  return <details className="rosatom-menu" ref={menu} onKeyDown={event => {
    if (event.key === 'Escape') close();
  }}>
    <summary ref={trigger} aria-label="Меню Росатома" title="Меню Росатома">
      <svg viewBox="0 0 24 24" width="22" height="22" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" aria-hidden="true">
        <path d="M4 6h16M4 12h16M4 18h16" />
      </svg>
    </summary>
    <nav className="rosatom-menu-panel" aria-label="Официальные ресурсы Росатома">
      <h2>Ресурсы Росатома</h2>
      <p>Госкорпорация «Росатом» основана в 2007 году.</p>
      <a href={`${rosatom}/about/`} target="_blank" rel="noreferrer" onClick={close}>О Росатоме <span aria-hidden="true">↗</span></a>
      <a href={`${rosatom}/divisions/`} target="_blank" rel="noreferrer" onClick={close}>Дивизионы <span aria-hidden="true">↗</span></a>
      <a href={`${rosatom}/press_center/news/`} target="_blank" rel="noreferrer" onClick={close}>Новости <span aria-hidden="true">↗</span></a>
      <a href={official} target="_blank" rel="noreferrer" onClick={close}>Росатом Недра <span aria-hidden="true">↗</span></a>
      <small>Ссылки откроются в новой вкладке</small>
    </nav>
  </details>;
}

export function Footer() {
  return <footer className="site-footer"><div className="wrap footer-row">
    <div className="footer-caption"><strong>Росатом Недра</strong><small>Все права защищены.</small></div>
    <nav aria-label="Ссылки Росатом Недра">
      <a href={official} target="_blank" rel="noreferrer">Сайт дивизиона</a>
      <a href={`${official}/about/contact-info/`} target="_blank" rel="noreferrer">Контакты</a>
      <a href="https://www.report.rosatom.ru/" target="_blank" rel="noreferrer">Годовые отчёты</a>
    </nav>
    <div className="socials">
      <a href="https://vk.com/armz.uranium" aria-label="Росатом Недра во ВКонтакте" target="_blank" rel="noreferrer"><svg viewBox="0 0 24 24" aria-hidden="true"><path fill="currentColor" d="M2 6.5h3.4c.2 4.8 2.3 6.8 3.9 7.2V6.5h3.2v4.2c1.6-.2 3.3-2 3.9-4.2h3.2c-.5 2.6-2.4 4.5-3.7 5.3 1.3.7 3.5 2.3 4.4 5.7h-3.5c-.6-2-2.1-3.5-4.3-3.7v3.7H12C5.9 17.5 2.3 13.3 2 6.5Z"/></svg></a>
      <a href="https://t.me/armz_uranium" aria-label="Росатом Недра в Telegram" target="_blank" rel="noreferrer"><svg viewBox="0 0 24 24" aria-hidden="true"><path fill="currentColor" d="M20.8 4.7a1 1 0 0 0-1-.1L3.6 10.8c-.8.3-.8.9-.1 1.2l4.1 1.3 9.5-5.9c.4-.3.8-.1.5.2l-7.7 7-.3 4.1c.5 0 .7-.2.9-.4l2-1.9 4.2 3.1c.8.4 1.3.2 1.5-.8L21 5.9c.1-.5.1-1-.2-1.2Z"/></svg></a>
    </div>
  </div></footer>;
}
