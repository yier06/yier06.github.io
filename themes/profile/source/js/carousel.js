document.querySelectorAll('[data-carousel]').forEach((carousel) => {
  const slides = Array.from(carousel.querySelectorAll('[data-carousel-slide]'));
  const dots = Array.from(carousel.querySelectorAll('[data-carousel-to]'));
  const count = carousel.querySelector('[data-carousel-count]');
  const previous = carousel.querySelector('[data-carousel-prev]');
  const next = carousel.querySelector('[data-carousel-next]');

  if (slides.length < 2) return;

  let activeIndex = 0;
  let timer;
  const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  const show = (index) => {
    activeIndex = (index + slides.length) % slides.length;
    slides.forEach((slide, slideIndex) => {
      const active = slideIndex === activeIndex;
      slide.hidden = !active;
      slide.classList.toggle('is-active', active);
      slide.setAttribute('aria-hidden', String(!active));
    });
    dots.forEach((dot, dotIndex) => {
      const active = dotIndex === activeIndex;
      dot.classList.toggle('is-active', active);
      dot.setAttribute('aria-current', String(active));
    });
    if (count) count.textContent = `${String(activeIndex + 1).padStart(2, '0')} / ${String(slides.length).padStart(2, '0')}`;
  };

  const stop = () => {
    window.clearInterval(timer);
    timer = undefined;
  };
  const play = () => {
    stop();
    if (!reducedMotion && !document.hidden) timer = window.setInterval(() => show(activeIndex + 1), 6000);
  };

  previous?.addEventListener('click', () => { show(activeIndex - 1); play(); });
  next?.addEventListener('click', () => { show(activeIndex + 1); play(); });
  dots.forEach((dot, index) => dot.addEventListener('click', () => { show(index); play(); }));
  carousel.addEventListener('mouseenter', stop);
  carousel.addEventListener('mouseleave', play);
  carousel.addEventListener('focusin', stop);
  carousel.addEventListener('focusout', (event) => {
    if (!carousel.contains(event.relatedTarget)) play();
  });
  document.addEventListener('visibilitychange', () => document.hidden ? stop() : play());

  show(0);
  play();
});
