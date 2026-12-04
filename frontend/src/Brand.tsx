const official = 'https://nedra.rosatom.ru';

export function Brand() {
  return <div className="brand">
    <img src="/brand/rosatom-nedra.svg" width="164" height="43" alt="РОСАТОМ НЕДРА" />
    <span>Инженерная рабочая среда</span>
  </div>;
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
