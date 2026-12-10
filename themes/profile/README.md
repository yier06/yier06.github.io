# Hexo 个人主页主题

这是一个适用于 Hexo 8 的轻量主题，包含个人介绍、精选项目、近期动态、最新文章和文章详情页。设计参考了小峰博客的内容层级与清爽的学术个人主页风格，使用独立布局与样式，没有复制参考站的页面或内容。

## 安装

把本目录复制到博客项目的 `themes/profile`，例如：

```powershell
Copy-Item -Recurse .\hexo-profile-theme C:\Users\013766\my-blog\themes\profile
```

在 `C:\Users\013766\my-blog\_config.yml` 中，将：

```yaml
theme: landscape
```

改成：

```yaml
theme: profile
```

然后编辑主题配置 `C:\Users\013766\my-blog\themes\profile\_config.yml`，把姓名、介绍、项目、链接替换成自己的内容。配置中的示例项目是占位文字。

## 本地预览

在 PowerShell 中运行：

```powershell
cd C:\Users\013766\my-blog
pnpm.cmd exec hexo clean
pnpm.cmd exec hexo server
```

打开 `http://localhost:4000`。首页的「最新文章」会自动读取 `source/_posts` 中的文章。新文章仍可用：

```powershell
pnpm.cmd exec hexo new post "文章标题"
```

## 可选头像

把头像放到博客项目的 `source/images/avatar.jpg`，然后在主题配置中设置：

```yaml
profile:
  avatar: /images/avatar.jpg
```

