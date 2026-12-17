# Hexo 个人主页

首页展示个人介绍和三个精选项目，完整列表在 /projects/。修改 `themes/profile/_config.yml` 的 `projects` 更新项目，修改 `profile` 和 `resume` 更新个人信息与简历。独立页面入口位于 `source/{notes,digest,about,projects}/index.md`。笔记页按日期倒序列出 `source/_posts` 下的全部文章。

## 本地预览

在仓库根目录运行 `pnpm install --frozen-lockfile`，然后运行 `pnpm exec hexo server`。打开 http://localhost:4000/ 。使用 `pnpm exec hexo new post "文章标题"` 新建笔记，建议填写 description 和 tags。

## 论文速读

GitHub Actions 在工作日 UTC 06:37 定时构建，也可以在 Actions 手动触发。普通推送会同步论文，但跳过模型推理。

- `tools/digest.py` 从 arXiv 的 cs.CV、cs.CL 和 cs.RO 联合订阅中选取新投稿。修改 TOPICS 可以调整标题匹配规则。每个方向每次最多选两篇，按 arXiv ID 去重，保留最近 160 篇。日期为 arXiv 公告日。
- `source/_data/papers.json` 提供初始数据。部署时从上一版网站的 `/digest.json` 合并历史，更新只写入 Pages 构建产物，不会每天提交到 main。可用 `python tools/digest.py feed.xml` 离线测试本地 RSS。
- 定时和手动构建通过 Docker 在运行器内启动 Ollama，用 Qwen2.5 1.5B 根据公开摘要生成中文速读。无需 API 密钥。模型不可用时展示英文摘句，后续运行会重试。RSS 不可用时保留已有论文。
- `scripts/digest.js` 导出历史数据。Hexo 在构建阶段渲染论文，浏览器只做筛选、搜索和分批显示。
- `tools/previews.py` 会读取 arXiv 网页版的论文插图，用 Pillow 生成预览图。无图时自动展示分类与编号。可将自选配图保存为 `source/images/digest/论文编号.webp`。
