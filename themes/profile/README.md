# Portfolio and blog

Edit `themes/profile/_config.yml` to update the profile, CV, or projects. The home page links three featured projects to the full list at `/projects/`. Page metadata lives in `source/{blog,digest,about,projects}/index.md`. The blog lists all posts in reverse chronological order. The former `/notes/` URL redirects to `/blog/`.

## Local preview

Run `pnpm install --frozen-lockfile` and `pnpm exec hexo server` from the repository root. Visit http://localhost:4000/. Create a post with `pnpm exec hexo new post "Post title"` and add a description and tags.

## arXiv Digest

GitHub Actions selects up to eight papers at 06:37 UTC on Fridays (14:37 in Shanghai). The issue uses the previous Thursday through Wednesday inclusive, by first submission date in UTC. Thursday is a buffer for arXiv announcements. Delayed public releases can still be missed.

- `python3 tools/digest.py --weekly` queries the arXiv Atom API for cs.CV, cs.CL, cs.RO, cs.LG, cs.AI, cs.DC, cs.PF and cs.AR in pages of 500. Manual runs target the latest Friday. A published issue date prevents a second selection for that week. Ordinary pushes only restore the live archive and its thumbnails. A failed archive or feed request after retries stops the deployment.
- Edit TOPICS, PRIORITY and BONUSES in `tools/digest.py`. A focused title match scores 10, a broader match 5. Add 3 for a priority title and 3 for a focused abstract match. Explicit world-model titles receive one additional point to resolve overlap. Add 2 for a cross-topic title and up to 3 more for cross-topic signals and GitHub links. Exclude industrial anomaly and defect inspection in titles and abstracts. Break score ties by ID. These are relevance heuristics, not assessments of paper quality.
- Each arXiv ID gets one topic. QUOTAS reserves two slots each for Reinforcement Learning, MLLM and Perception, then one each for World Models and LLM Inference. Rank by relevance within each tier and keep 160 entries. Inference papers must mention both language models and efficiency. Favor evidence of speed, memory use and output quality. The public `/digest.json` stores history for the current EDITION. Changing EDITION and the seed data starts a new collection. `source/_data/papers.json` supplies the initial offline preview.
- Scheduled and manual builds run Qwen2.5 1.5B via Ollama in Docker on the runner. English summaries fall back to abstract excerpts when inference fails. The archive survives feed outages.
- `scripts/digest.js` exports the archive. Hexo renders the papers at build time. The browser handles search, topic filtering, and pagination.
- `tools/previews.py` uses Pillow to prepare thumbnails from arXiv figures. Missing images fall back to the topic and paper ID. For a custom thumbnail, add `source/images/digest/<arXiv-ID>.webp`.

## Bilingual posts

Keep English posts in `source/_posts`. Add the Chinese version at `source/zh/blog/<slug>/index.md` with `layout: post`, `reading_lang: zh-CN`, `translation_of: <slug>`, and `translated_tags` in the front matter. Use the original publication date. Link related Chinese articles to `/zh/blog/<slug>/`. Posts without a translation keep their English entry and omit the switch.
