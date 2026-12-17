const fs = require('node:fs');
const path = require('node:path');

// Missing thumbnails fall back to the original, including future project images.
hexo.extend.helper.register('preview_url', url => {
  if (!url.startsWith('/images/')) return url;
  const preview = url + '.webp';
  return fs.existsSync(path.join(hexo.source_dir, preview)) ? preview : url;
});
