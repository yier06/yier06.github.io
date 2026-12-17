"""Weekly arXiv selection. Push builds only restore the previously published archive."""
import argparse
import json
import re
import time
import xml.etree.ElementTree as ET
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

OUTPUT = Path('source/_data/papers.json')
ARCHIVE = 'https://yier06.github.io/digest.json'
API = 'https://export.arxiv.org/api/query'
ATOM = '{http://www.w3.org/2005/Atom}'
ARXIV = '{http://arxiv.org/schemas/atom}'
SEARCH = '{http://a9.com/-/spec/opensearch/1.1/}'
PAGE = 500
# Primary topics get two slots each and appear ahead of the other two.
QUOTAS = {'Reinforcement Learning': 2, 'MLLM': 2, 'Perception': 2,
          'World Models': 1, 'LLM Inference': 1}
# This archive version keeps the old topic mix out of subsequent deployments.
EDITION = 'rl-mllm-perception-world-inference-v2'
EXCLUDE = (r'industrial (?:visual |surface |image |product )?(?:anomal\w*|inspect\w*|defect\w*|quality control)|'
           r'(?:surface |visual |manufacturing )?defect (?:detection|segmentation|localization|inspection)|'
           r'(?:visual|surface) anomaly (?:detection|localization)|patchcore|mvtec(?:.ad)?')
TOPICS = {
    'Reinforcement Learning': (
        r'reinforcement learning|policy optimi[sz]ation|actor.critic|offline rl|online rl|rlvr|rlhf|grpo|ppo',
        r'policy gradient|reward model\w*|reward shaping|preference optimi[sz]ation|q.learning|rl'),
    'MLLM': (
        r'multimodal large language models?|vision.language models?|multimodal reasoning|mllms?|vlms?|vision.language.action',
        r'vision.language|multi.modal|multimodal|visual question answering|visual reasoning|visual grounding|vlas?'),
    'Perception': (
        r'3d perception|spatial perception|scene understanding|embodied perception|visual perception|spatial understanding|depth estimation|3d scene|3d occupancy|scene flow|active perception|multimodal perception',
        r'sensor fusion|perception|3d reconstruction|object tracking|visual odometry|point clouds?|multi.view stereo|spatial reasoning'),
    'World Models': (
        r'world models?|world modeling|world modelling|world simulators?|latent dynamics models?|action.conditioned video',
        r'predictive world|learning dynamics|dynamics prediction|interactive video generation|environment simulators?'),
    'LLM Inference': (
        r'speculative decoding|kv[ -]caches?|prefill|decode scheduling|continuous batching|llm quantization|llm serving|llm inference',
        r'inference acceleration|inference optimi[sz]ation|token pruning|weight.only quantization|mixed.precision inference|pagedattention|flashattention|prefix caching'),
}
LANGUAGE_MODEL = r'llms?|large language models?|language models?|llama|qwen|vllm|sglang'
EFFICIENCY = (r'latenc\w*|speedup\w*|speed.up|throughput|goodput|accelerat\w*|efficien\w*|'
              r'compress\w*|memory|quantiz\w*|offload\w*|scheduling|tokens per second|ttft|tpot')
PRIORITY = {
    'LLM Inference': r'speculative decoding|kv[ -]caches?|prefill|decode scheduling|continuous batching|llm quantization',
    'Reinforcement Learning': r'reinforcement learning|policy optimi[sz]ation|rlvr|grpo|ppo|offline rl|online rl',
    'MLLM': r'multimodal reasoning|vision.language models?|multimodal large language models?|mllms?|vlms?',
    'Perception': r'3d perception|spatial perception|embodied perception|visual perception|scene understanding|3d scene|spatial understanding',
    'World Models': r'world models?|world modeling|world modelling|world simulators?',
}
BONUSES = {
    'multimodal': r'vision.language|multimodal|visual reasoning',
    'policy-learning': r'policy learning|policy optimi[sz]ation|reinforcement learning|rl|rlvr',
    'embodied': r'embodied|robotic manipulation|robot learning',
    'spatial': r'spatial reasoning|3d perception|spatial understanding|spatial intelligence',
    'dynamics': r'action.conditioned|latent dynamics|future prediction|world models?',
}
ID = re.compile(r'\d{4}\.\d{5}')


def download(url):
    with urlopen(Request(url, headers={'User-Agent': 'yier06.github.io/digest/2.0'}), timeout=60) as response:
        return response.read()


def issue_day(today):
    # Use a fixed Friday cutoff even if the workflow runs late or is retried.
    return today - timedelta(days=(today.weekday() - 4) % 7)


def weekly_feed(issue):
    start_day, end_day = issue - timedelta(days=8), issue - timedelta(days=2)
    query = ('(cat:cs.CV OR cat:cs.RO OR cat:cs.CL OR cat:cs.LG OR cat:cs.AI OR cat:cs.DC OR cat:cs.PF OR cat:cs.AR) AND submittedDate:'
             f'[{start_day:%Y%m%d}0000 TO {end_day:%Y%m%d}2359]')
    start = 0
    while True:
        url = API + '?' + urlencode(dict(search_query=query, sortBy='submittedDate',
                                         sortOrder='descending', start=start, max_results=PAGE))
        for attempt in range(4):
            time.sleep(4 * 2**attempt)
            try:
                root = ET.fromstring(download(url))
                total = int(root.findtext(SEARCH + 'totalResults', '0'))
                entries = root.findall(ATOM + 'entry')
                if not entries or not total or int(root.findtext(SEARCH+'startIndex','-1')) != start:
                    raise ValueError('Invalid or empty arXiv page')
                break
            except (OSError, ET.ParseError, ValueError):
                if attempt == 3:
                    raise
        yield from entries
        start += len(entries)
        if start >= total:
            return


def match(expr, text):
    return re.search(r'\b(?:' + expr + r')\b', text, re.I)


def rank(title, abstract, comment=''):
    # Only a title match qualifies. Repeated keyword mentions never stack.
    if match(EXCLUDE, title + ' ' + abstract):
        return None
    best = None
    for priority, (topic, (focus, broad)) in enumerate(TOPICS.items()):
        if topic == 'LLM Inference':
            text = title + ' ' + abstract
            if not (match(LANGUAGE_MODEL, text) and match(EFFICIENCY, text)):
                continue
        if topic == 'MLLM' and not match(TOPICS['MLLM'][0], title+' '+abstract):
            continue
        hit = match(focus, title)
        term = hit or match(broad, title)
        if not term:
            continue
        score = (10 if hit else 5) + 3 * bool(match(focus, abstract))
        score += 3 * bool(match(PRIORITY[topic], title))
        if topic == 'World Models' and match(PRIORITY[topic], title):
            score += 1
        key = (score, -priority)
        if best is None or key > best[0]:
            best = (key, topic, term.group().lower().replace(' ', '-'))
    if not best:
        return None
    (score, _), topic, term = best
    if topic == 'LLM Inference':
        # Prefer papers that report performance and evaluate output quality.
        extras = [tag for tag, pattern in {
            'speed': r'latency|throughput|speedup|speed.up|tokens per second|ttft|tpot',
            'memory': r'memory|bandwidth|cache capacity',
            'quality': r'accuracy|quality|lossless|exact|distribution.preserv\w*',
        }.items() if match(pattern, abstract)]
        if match(r'speculative decoding|kv[ -]cache\w*|prefill', title) and match(r'llm (?:inference|serving)', title):
            score += 2
        return topic, score + len(extras), [term, *extras][:3]
    extras = [tag for tag, expr in BONUSES.items() if match(expr, title+' '+abstract)
              and tag != {'Reinforcement Learning': 'policy-learning', 'World Models': 'dynamics',
                          'MLLM': 'multimodal', 'Perception': 'spatial'}[topic]]
    if re.search(r'https?://(?:www\.)?github\.com/', abstract+' '+comment, re.I):
        extras.append('github')
    # Reward a direct link between two interests more than an incidental mention.
    if any(tag in extras and match(expr, title) for tag, expr in BONUSES.items()):
        score += 2
    return topic, score + min(3, len(extras)), list(dict.fromkeys([term]+extras+[topic]))[:3]


def select(entries, archive, issue):
    known = {p['id'] for p in archive}
    grouped = {k: [] for k in TOPICS}
    for entry in entries:
        def field(name):
            return ' '.join(entry.findtext(ATOM + name, '').split())
        pid = re.sub(r'v\d+$', '', field('id').split('/')[-1])
        title, abstract = field('title'), field('summary')
        if not ID.fullmatch(pid) or pid in known or not abstract or not field('published'):
            continue
        published = date.fromisoformat(field('published')[:10])
        if not 2 <= (issue - published).days <= 8:
            continue
        result = rank(title, abstract, entry.findtext(ARXIV+'comment',''))
        if not result:
            continue
        known.add(pid)
        topic, score, tags = result
        category = entry.find(ARXIV+'primary_category')
        sentences = re.split(r'(?<=[.!?]) +(?=[A-Z])', abstract)
        highlight = next((s for s in sentences if re.search(
            r'\bwe (?:propose|present|introduce|develop|show|investigate|explore)', s, re.I)), sentences[0])
        grouped[topic].append(dict(id=pid, edition=EDITION, title=title, topic=topic, score=score, tags=tags,
            category=category.get('term') if category is not None else topic,
            date=published.isoformat(), issue=issue.isoformat(),
            window_end=(issue-timedelta(days=2)).isoformat(), abstract=abstract, highlight=highlight,
            authors=', '.join(a.text for a in entry.findall(ATOM+'author/'+ATOM+'name') if a.text)))
    def order(p):
        return (-p['score'], p['id'])
    selected = [p for topic, group in grouped.items()
                for p in sorted(group, key=order)[:QUOTAS[topic]]]
    return sorted(selected, key=lambda p: (-QUOTAS[p['topic']], *order(p)))


def restore():
    # Never silently overwrite the live archive with just the seed data on network errors.
    for attempt in range(3):
        try:
            live = json.loads(download(ARCHIVE))
            if not live or not all(ID.fullmatch(p['id']) for p in live):
                raise ValueError('Invalid published archive')
            break
        except (OSError, ValueError):
            if attempt == 2:
                raise
            time.sleep(5)
    current = [p for p in live if p.get('edition') == EDITION and p.get('topic') in TOPICS]
    return current or json.loads(OUTPUT.read_bytes())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--weekly', action='store_true', help='Select the latest Friday issue once')
    args = parser.parse_args()
    papers = restore()
    issue = issue_day(datetime.now(timezone.utc).date())
    if args.weekly and issue.isoformat() > max(p.get('issue','') for p in papers):
        new = select(weekly_feed(issue), papers, issue)
        if not new:
            raise RuntimeError('No new matches. Keeping the deployed site unchanged.')
        print('Issue',issue,'selected',len(new),'papers')
        papers = new + papers
    OUTPUT.write_text(json.dumps(papers[:160], ensure_ascii=False, indent=2)+'\n',encoding='utf8')


if __name__ == '__main__':
    main()
