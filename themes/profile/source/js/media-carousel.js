document.querySelectorAll('[data-media-carousel]').forEach((carousel) => {
  const slides = Array.from(carousel.querySelectorAll('[data-media-slide]'));
  const dots = Array.from(carousel.querySelectorAll('[data-media-to]'));
  const count = carousel.querySelector('[data-media-count]');
  const previous = carousel.querySelector('[data-media-prev]');
  const next = carousel.querySelector('[data-media-next]');
  if (slides.length < 2) return;

  const activeSlide = () => slides.find((slide) => !slide.hidden);
  const tryPlay = (video) => {
    const slide = video.closest('[data-media-slide]');
    if (!video.autoplay || !slide || slide.hidden || document.visibilityState === 'hidden') return;
    video.muted = true;
    video.defaultMuted = true;
    video.playsInline = true;
    const attempt = video.play();
    if (attempt && typeof attempt.catch === 'function') attempt.catch(() => {});
  };

  carousel.querySelectorAll('video[autoplay]').forEach((video) => {
    const slide = video.closest('[data-media-slide]');
    // Use native looping and keep a progress-based fallback for static servers
    // where seeking back to the start is unreliable.
    video.loop = true;
    let restartPending = false;
    const restartVideo = () => {
      if (!slide || slide.hidden || restartPending) return;
      restartPending = true;
      video.currentTime = 0;
      tryPlay(video);
      // Some static preview servers do not support byte-range seeking. If the
      // seek did not take, reload from the start as a fallback.
      window.setTimeout(() => {
        if (!slide.hidden && (video.ended || video.currentTime >= video.duration - 0.5)) {
          video.load();
          tryPlay(video);
        }
        restartPending = false;
      }, 1000);
    };
    const resumeIfActive = () => {
      if (slide && !slide.hidden) {
        if (video.ended) restartVideo();
        tryPlay(video);
      }
    };
    video.addEventListener('loadedmetadata', resumeIfActive);
    video.addEventListener('canplay', resumeIfActive);
    video.addEventListener('ended', restartVideo);
    video.addEventListener('timeupdate', () => {
      if (video.duration > 0 && video.currentTime >= video.duration - 0.25) restartVideo();
    });
    video.addEventListener('playing', () => {
      restartPending = false;
      video.removeAttribute('data-autoplay-pending');
    });
    video.setAttribute('data-autoplay-pending', 'true');

    if ('IntersectionObserver' in window) {
      const observer = new IntersectionObserver((entries) => {
        const entry = entries[0];
        if (entry.isIntersecting && slide && !slide.hidden) tryPlay(video);
        else video.pause();
      }, { threshold: 0.15 });
      observer.observe(video);
    } else {
      resumeIfActive();
    }
  });

  let activeIndex = 0;
  const show = (index) => {
    activeIndex = (index + slides.length) % slides.length;
    slides.forEach((slide, slideIndex) => {
      const active = slideIndex === activeIndex;
      slide.hidden = !active;
      slide.setAttribute('aria-hidden', String(!active));
      slide.querySelectorAll('video').forEach((video) => {
        if (active) tryPlay(video);
        else video.pause();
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

  const resumeVisibleVideo = () => {
    const video = activeSlide()?.querySelector('video[autoplay]');
    if (video) tryPlay(video);
  };
  ['pointerdown', 'keydown', 'wheel', 'touchstart'].forEach((eventName) => {
    document.addEventListener(eventName, resumeVisibleVideo, { once: true, passive: true });
  });
  document.addEventListener('visibilitychange', resumeVisibleVideo);
  window.addEventListener('pageshow', resumeVisibleVideo);
});
