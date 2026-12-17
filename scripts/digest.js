hexo.extend.generator.register('digest-archive', function (locals) {
  return { path: 'digest.json', data: JSON.stringify(locals.data.papers) };
});
