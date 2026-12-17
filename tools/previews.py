"""Build small static paper previews. Use the first substantial arXiv HTML figure."""
import io
import os
import json
import re
import sys
import time
from html.parser import HTMLParser
from pathlib import Path
from PIL import Image
from digest import OUTPUT, download

DEST = Path('source/images/digest')


class Figures(HTMLParser):
    def __init__(self, pid):
        super().__init__()
        self.prefix = pid + 'v1/'
        self.images = []

    def handle_starttag(self, tag, attrs):
        if tag != 'img':
            return
        props = dict(attrs)
        src = props.get('src', '')
        if not src.startswith(self.prefix) or not re.fullmatch(r'[\w./-]+\.(png|jpg|jpeg)', src, re.I) or '..' in src:
            return
        if not props.get('width', '').isdigit() or not props.get('height', '').isdigit():
            return
        w, h = int(props['width']), int(props['height'])
        if w >= 150 and h >= 80:
            self.images.append((w >= 280, 'https://arxiv.org/html/' + src))


def preview(pid, local):
    page = (Path(local) / (pid+'.html')).read_bytes() if local else download('https://arxiv.org/html/'+pid+'v1')
    parser = Figures(pid)
    parser.feed(page.decode('utf8'))
    if not parser.images:
        return
    url = max(parser.images, key=lambda item: item[0])[1]
    time.sleep(3)
    with Image.open(io.BytesIO(download(url))) as im:
        im.thumbnail((880, 550))
        im.save(DEST / (pid+'.webp'), quality=87)


if __name__ == '__main__':
    DEST.mkdir(parents=True, exist_ok=True)
    papers = json.loads(OUTPUT.read_bytes())
    active = {p['id'] for p in papers}
    for cached in DEST.glob('*.webp') if os.getenv('GITHUB_ACTIONS') == 'true' else ():
        if cached.stem not in active and re.fullmatch(r'\d{4}\.\d{5}', cached.stem):
            cached.unlink()
    for i, p in enumerate(papers):
        pid = p['id']
        if not re.fullmatch(r'\d{4}\.\d{5}', pid):
            continue
        file = DEST / (pid+'.webp')
        try:
            if not file.exists() and p.get('cover'):
                file.write_bytes(download('https://yier06.github.io/images/digest/'+file.name))
            if not file.exists() and i < 8 and '--restore-only' not in sys.argv:
                time.sleep(3)
                preview(pid, sys.argv[1] if len(sys.argv)>1 else None)
        except Exception as err:
            print(pid, err)
        p['cover'] = file.exists()
    OUTPUT.write_text(json.dumps(papers, ensure_ascii=False, indent=2)+'\n', encoding='utf8')
