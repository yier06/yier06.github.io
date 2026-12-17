// Explicit URLs always win. Only the Blog navigation follows the last selection.
(() => {
  const link = document.querySelector('[data-blog-link]');
  if (!link) return;
  function sync() {
    try {
      if (document.querySelector('.reading-switch')) {
        localStorage.setItem('blog-language', document.documentElement.lang);
      }
      link.href = localStorage.getItem('blog-language') === 'zh-CN' ? '/zh/blog/' : '/blog/';
    } catch {
      // Static links still work when browser storage is blocked.
    }
  }
  window.addEventListener('pageshow', sync);
})();
