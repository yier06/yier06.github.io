document.querySelectorAll('[data-media-carousel]').forEach((carousel) => {
  const slides = Array.from(carousel.querySelectorAll('[data-media-slide]'));
  const dots = Array.from(carousel.querySelectorAll('[data-media-to]'));
  const count = carousel.querySelector('[data-media-count]');
  const previous = carousel.querySelector('[data-media-prev]');
  const next = carousel.querySelector('[data-media-next]');
  if (slides.length < 2) return;

  let activeIndex = 0;
  const show = (index) => {
    activeIndex = (index + slides.length) % slides.length;
    slides.forEach((slide, slideIndex) => {
      const active = slideIndex === activeIndex;
      slide.hidden = !active;
      slide.setAttribute('aria-hidden', String(!active));
      slide.querySelectorAll('video').forEach((video) => {
        if (!active) video.pause();
      });
    });
    dots.forEach((dot, dotIndex) => {
      const active = dotIndex === activeIndex;
      dot.classList.toggle('is-active', active);
      dot.setAttribute('aria-current', String(active));
    });
    if (count) count.textContent = `${String(activeIndex + 1).padStart(2, '0')} / ${String(slides.length).padStart(2, '0')}`;
  };

  previous?.addEventListener('click', () => show(activeIndex - 1));
  next?.addEventListener('click', () => show(activeIndex + 1));
  dots.forEach((dot, index) => dot.addEventListener('click', () => show(index)));
  show(0);
});

document.querySelectorAll('video').forEach(video => {
  if ('IntersectionObserver' in window) {
    const observer = new IntersectionObserver(entries => {
      if (!entries[0].isIntersecting) video.pause();
    });
    observer.observe(video);
  }
  document.addEventListener('visibilitychange', () => {
    if (document.hidden) video.pause();
  });
});
