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
PER_TOPIC = 2
# Each topic has a focused expression and a broader fallback expression.
TOPICS = {
    'Detection': (r'industrial (?:anomaly|defect|inspection)|visual anomaly|defect (?:detection|segmentation)|surface defect|patchcore|mvtec|visa dataset',
                  r'anomaly detection|object detection|instance segmentation|semantic segmentation|few.shot segmentation|small object'),
    'Vision': (r'image matching|feature matching|dense matching|local feature|visual correspondence|optical flow|camera calibration|relative pose',
               r'3d reconstruction|depth estimation|self.supervised visual|visual tracking|visual representation'),
    'Multimodal': (r'multimodal large language|vision.language model|visual reasoning|mllms?|vlms?|visual grounding',
                   r'vision.language|multi.modal|multimodal|visual question answering'),
    'Robotics': (r'vision.language.action|vlas?|robotic manipulation|robot manipulation|embodied reasoning|robot learning',
                 r'robots?|robotics|robotic|embodied|locomotion|grasping'),
}
PRIORITY = {
    'Detection': r'industrial anomaly|industrial inspection|visual anomaly|defect detection|defect segmentation',
    'Vision': r'image matching|feature matching|dense matching|visual correspondence|camera calibration|relative pose',
    'Multimodal': r'visual grounding|visual reasoning|multimodal large language',
    'Robotics': r'robotic manipulation|robot manipulation|grasping|robot learning',
}
BONUSES = {
    'few-shot': r'few.shot|zero.shot|open.vocabulary',
    'deployment': r'real.time|on.device|edge deployment|low.latency|lightweight',
    'benchmark': r'benchmark|dataset',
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
    query = ('(cat:cs.CV OR cat:cs.RO OR cat:cs.CL) AND submittedDate:'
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
    best = None
    for priority, (topic, (focus, broad)) in enumerate(TOPICS.items()):
        hit = match(focus, title)
        term = hit or match(broad, title)
        if not term:
            continue
        score = (10 if hit else 5) + 3 * bool(match(focus, abstract))
        score += 3 * bool(match(PRIORITY[topic], title))
        key = (score, -priority)
        if best is None or key > best[0]:
            best = (key, topic, term.group().lower().replace(' ', '-'))
    if not best:
        return None
    (score, _), topic, term = best
    extras = [tag for tag, expr in BONUSES.items() if match(expr, title+' '+abstract)]
    if re.search(r'https?://(?:www\.)?github\.com/', abstract+' '+comment, re.I):
        extras.append('github')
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
        grouped[topic].append(dict(id=pid, title=title, topic=topic, score=score, tags=tags,
            category=category.get('term') if category is not None else topic,
            date=published.isoformat(), issue=issue.isoformat(), abstract=abstract, highlight=highlight,
            authors=', '.join(a.text for a in entry.findall(ATOM+'author/'+ATOM+'name') if a.text)))
    def order(p):
        return (-p['score'], p['id'])
    return sorted([p for group in grouped.values() for p in sorted(group,key=order)[:PER_TOPIC]],key=order)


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
    return live


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--weekly', action='store_true', help='Select this Friday’s issue once')
    args = parser.parse_args()
    papers = restore()
    issue = issue_day(datetime.now(timezone.utc).date())
    if args.weekly and not any(p.get('issue') == issue.isoformat() for p in papers):
        new = select(weekly_feed(issue), papers, issue)
        if not new:
            raise RuntimeError('No new matches. Keeping the deployed site unchanged.')
        print('Issue',issue,'selected',len(new),'papers')
        papers = new + papers
    OUTPUT.write_text(json.dumps(papers[:160], ensure_ascii=False, indent=2)+'\n',encoding='utf8')


if __name__ == '__main__':
    main()
