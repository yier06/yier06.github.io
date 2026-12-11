document.querySelectorAll('[data-image-open]').forEach((link) => {
  link.addEventListener('click', (event) => {
    const dialog = document.querySelector('[data-image-viewer]');
    const fullImage = dialog?.querySelector('[data-image-viewer-image]');
    const caption = dialog?.querySelector('[data-image-viewer-caption]');
    if (!dialog || !fullImage || typeof dialog.showModal !== 'function') return;
    event.preventDefault();
    const thumbnail = link.querySelector('img');
    fullImage.src = link.href;
    fullImage.alt = thumbnail?.alt || '';
    caption.textContent = link.closest('figure')?.querySelector('figcaption')?.textContent || fullImage.alt;
    dialog.showModal();
  });
});

const viewer = document.querySelector('[data-image-viewer]');
viewer?.querySelector('[data-image-viewer-close]')?.addEventListener('click', () => viewer.close());
viewer?.addEventListener('click', (event) => {
  if (event.target === viewer) viewer.close();
});
viewer?.addEventListener('close', () => {
  const image = viewer.querySelector('[data-image-viewer-image]');
  image.removeAttribute('src');
});
