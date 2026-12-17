# Portfolio and blog

Edit `themes/profile/_config.yml` to update the profile, CV, or projects. The home page links three featured projects to the full list at `/projects/`. Page metadata lives in `source/{blog,digest,about,projects}/index.md`. The blog lists all posts in reverse chronological order. The former `/notes/` URL redirects to `/blog/`.

## Local preview

Run `pnpm install --frozen-lockfile` and `pnpm exec hexo server` from the repository root. Visit http://localhost:4000/. Create a post with `pnpm exec hexo new post "Post title"` and add a description and tags.

## arXiv Digest

GitHub Actions runs at 06:37 UTC on weekdays and supports manual runs. Push builds sync the feed and skip model inference.

- `tools/digest.py` selects up to two new papers per topic from the combined cs.CV, cs.CL, and cs.RO feed. Edit TOPICS to change the title filters. The archive keeps the latest 160 papers by announcement date and deduplicates by arXiv ID.
- Builds merge `source/_data/papers.json` with the previous deployment’s `/digest.json`. Daily updates only affect the Pages artifact. Run `python tools/digest.py feed.xml` with a local feed for offline testing.
- Scheduled and manual builds run Qwen2.5 1.5B via Ollama in Docker on the runner. English summaries fall back to abstract excerpts when inference fails. The archive survives feed outages.
- `scripts/digest.js` exports the archive. Hexo renders the papers at build time. The browser handles search, topic filtering, and pagination.
- `tools/previews.py` uses Pillow to prepare thumbnails from arXiv figures. Missing images fall back to the topic and paper ID. For a custom thumbnail, add `source/images/digest/<arXiv-ID>.webp`.

## Bilingual posts

Keep English posts in `source/_posts`. Add the Chinese version at `source/zh/blog/<slug>/index.md` with `layout: post`, `reading_lang: zh-CN`, `translation_of: <slug>`, and `translated_tags` in the front matter. Use the original publication date. Link related Chinese articles to `/zh/blog/<slug>/`. Posts without a translation keep their English entry and omit the switch.
