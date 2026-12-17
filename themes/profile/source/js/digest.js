(() => {
  const filters = document.querySelector('.filters');
  const input = filters.querySelector('input');
  const buttons = filters.querySelectorAll('button');
  const more = document.querySelector('.more');
  const rows = Array.from(document.querySelectorAll('.paper'), el => ({
    el, text: el.textContent.toLowerCase()
  }));
  let topic = '';
  let limit = 16;

  function render() {
    const query = input.value.trim().toLowerCase().split(/\s+/);
    let count = 0;
    for (const { el, text } of rows) {
      const match = (!topic || el.dataset.topic === topic) && query.every(q => text.includes(q));
      el.hidden = !match || ++count > limit;
    }
    document.querySelector('.result-count').textContent = count
      ? '共 ' + count + ' 篇' : '没有匹配的论文，请更换关键词或研究方向。';
    more.hidden = count <= limit;
  }

  buttons.forEach(button => button.addEventListener('click', () => {
    topic = button.dataset.topic;
    buttons.forEach(b => b.setAttribute('aria-pressed', String(b === button)));
    limit = 16;
    render();
  }));
  input.addEventListener('input', () => { limit = 16; render(); });
  more.addEventListener('click', () => { limit += 16; render(); });
  filters.hidden = false;
  render();
})();
