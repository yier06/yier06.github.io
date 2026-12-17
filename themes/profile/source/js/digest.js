(() => {
  const filters = document.querySelector('.filters');
  const input = filters.querySelector('input');
  const buttons = filters.querySelectorAll('button');
  const more = document.querySelector('.more');
  const rows = Array.from(document.querySelectorAll('.paper'), el => ({
    el, text: el.textContent.toLowerCase()
  }));
  let topic = '';
  let limit = 12;

  function render() {
    const query = input.value.trim().toLowerCase().split(/\s+/);
    let count = 0;
    for (const { el, text } of rows) {
      const match = (!topic || el.dataset.topic === topic) && query.every(q => text.includes(q));
      el.hidden = !match || ++count > limit;
    }
    document.querySelector('.result-count').textContent = count
      ? count + (count === 1 ? ' paper' : ' papers') : 'No matches. Try another keyword or topic.';
    more.hidden = count <= limit;
  }

  buttons.forEach(button => button.addEventListener('click', () => {
    topic = button.dataset.topic;
    buttons.forEach(b => b.setAttribute('aria-pressed', String(b === button)));
    limit = 12;
    render();
  }));
  input.addEventListener('input', () => { limit = 12; render(); });
  more.addEventListener('click', () => { limit += 12; render(); });
  for (const {el} of rows) {
    const dialog = el.querySelector('dialog');
    el.querySelector('.paper-links button').addEventListener('click', () => {
      dialog.showModal();
      dialog.scrollTop = 0;
    });
    dialog.addEventListener('click', event => {
      if (event.target === dialog && !dialog.matches(':hover')) dialog.close();
    });
  }
  filters.hidden = false;
  render();
})();
