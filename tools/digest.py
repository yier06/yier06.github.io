"""Build a rolling arXiv digest with only the Python standard library."""
import json
import re
import sys
import xml.etree.ElementTree as ET
from datetime import date
from email.utils import parsedate_to_datetime
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

RSS = 'https://rss.arxiv.org/rss/cs.CV+cs.RO+cs.CL'
OUTPUT = Path('source/_data/papers.json')
TOPICS = {
    'Multimodal': r'vision.language|multimodal|multi-modal|\b(?:mllms?|vlms?)\b',
    'Detection': r'anomaly detection|defect|industrial inspection|object detection|segmentation|image matching|feature matching',
    'Robotics': r'robot|embodied|manipulation|vision.language.action|\bvla\b|locomotion',
    'Vision': r'visual representation|3d reconstruction|depth estimation|image generation|video generation|self.supervised|visual tracking',
}


def download(url):
    with urlopen(Request(url, headers={'User-Agent': 'yier06.github.io/digest/1.0'}), timeout=40) as response:
        return response.read()


def select(xml):
    buckets = {topic: [] for topic in TOPICS}
    for item in ET.fromstring(xml).findall('channel/item'):
        if item.findtext('{http://arxiv.org/schemas/atom}announce_type') != 'new':
            continue
        pid = item.findtext('link', '').split('/')[-1]
        title = ' '.join(item.findtext('title', '').split())
        abstract = ' '.join(item.findtext('description', '').partition('Abstract:')[2].split())
        if not re.fullmatch(r'\d{4}\.\d{5}', pid) or not title or not abstract:
            continue
        topic = next((k for k in ['Robotics', 'Multimodal', 'Detection', 'Vision']
                      if re.search(TOPICS[k], title, re.I)), None)
        if not topic:
            continue
        sentences = re.split(r'(?<=[.!?]) +(?=[A-Z])', abstract)
        highlight = next((s for s in sentences if re.search(
            r'\bwe (?:propose|present|introduce|develop|show|investigate|explore)|this (?:paper|work) (?:presents|introduces|proposes)', s, re.I)), sentences[0])
        buckets[topic].append(dict(id=pid, title=title, topic=topic, category=item.findtext('category', ''),
            date=parsedate_to_datetime(item.findtext('pubDate')).date().isoformat(),
            authors=item.findtext('{http://purl.org/dc/elements/1.1/}creator', ''),
            abstract=abstract, highlight=highlight))
    return [p for papers in buckets.values() for p in papers[-2:]]


def merge(old, new):
    papers = {p['id']: p for p in new}
    # Allow the last pre-migration archive to supply its existing papers.
    legacy_topics = {"\u591a\u6a21\u6001": "Multimodal", "\u89c6\u89c9\u68c0\u6d4b": "Detection", "\u673a\u5668\u4eba": "Robotics", "\u89c6\u89c9\u5b66\u4e60": "Vision"}
    for p in old:
        p['topic'] = legacy_topics.get(p['topic'], p['topic'])
        if 'tags' in p:
            p['tags'] = [legacy_topics.get(tag, tag) for tag in p['tags']]
        p.pop('zh', None)
        if re.fullmatch(r'\d{4}\.\d{5}', p['id']) and p['topic'] in TOPICS:
            date.fromisoformat(p['date'])
            papers[p['id']] = {**papers.get(p['id'], {}), **p}
    return sorted(papers.values(), key=lambda p: p['date'], reverse=True)[:160]


if __name__ == '__main__':
    old = json.loads(OUTPUT.read_text(encoding='utf8')) if OUTPUT.exists() else []
    if len(sys.argv) > 1:
        xml = Path(sys.argv[1]).read_bytes()
    else:
        try:
            old = merge(json.loads(download('https://yier06.github.io/digest.json')), old)
        except HTTPError as error:
            if error.code != 404:
                raise
        try:
            xml = download(RSS)
        except OSError as error:
            print('::warning::RSS unavailable:', error)
            xml = b'<rss/>'
    try:
        new = select(xml)
    except (ET.ParseError, ValueError, TypeError) as error:
        print('::warning::Invalid RSS:', error)
        new = []
    papers = merge(old, new)
    for paper in papers:
        terms = ['vision-language', 'navigation', 'safety', 'alignment', 'attention',
                 'segmentation', 'tracking', 'manipulation', 'embodied', 'benchmark',
                 '3d reconstruction', 'video generation', 'robotics', 'multimodal',
                 'anomaly detection', 'object detection', 'depth estimation', 'image matching',
                 'self-supervised', 'reinforcement learning', 'simulation', 'control']
        tags = [term.replace(' ', '-') for term in terms if term in paper['title'].lower()]
        paper['tags'] = (tags + [paper['topic']])[:3]
    if not papers:
        raise RuntimeError('Empty digest')
    OUTPUT.write_text(json.dumps(papers, ensure_ascii=False, indent=2)+'\n', encoding='utf8')
    print(len(papers), 'papers through', papers[0]['date'])
