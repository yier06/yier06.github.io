hexo.extend.generator.register('old-blog-link', () => ({
  path: 'notes/index.html',
  data: '<!doctype html><html lang="en"><meta charset="utf-8"><title>Blog</title><link rel="canonical" href="/blog/"><meta http-equiv="refresh" content="0;url=/blog/"><a href="/blog/">Go to blog</a></html>'
}));
