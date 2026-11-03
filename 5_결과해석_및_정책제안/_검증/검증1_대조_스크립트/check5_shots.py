import sys, json; sys.dont_write_bytecode = True
from cdp import Chrome
from common import HTML, OUT, PROTO
from PIL import Image, ImageChops
lst = json.loads((PROTO / '화면_캡처/캡처_목록.json').read_text(encoding='utf-8'))
c = Chrome(OUT / 'tmp_shots')
rows = []
try:
    c.open_page(1600, 1000)
    for it in lst:
        w, h = map(int, it['뷰포트'].split('×'))
        c.set_viewport(w, h)
        c.navigate('about:blank'); c.navigate(HTML.as_uri() + it['주소 조각'])
        c.drain(0.5)
        mine = OUT / 'shots' / it['파일']
        c.screenshot(mine)
        a = Image.open(PROTO / '화면_캡처' / it['파일']).convert('RGB'); b = Image.open(mine).convert('RGB')
        if a.size != b.size:
            rows.append((it['파일'], a.size, b.size, 'size differs')); continue
        d = ImageChops.difference(a, b)
        bbox = d.getbbox()
        npx = sum(1 for px in d.getdata() if px != (0, 0, 0))
        rows.append((it['파일'], a.size, b.size, npx, bbox))
    print('problems', c.problems())
finally:
    c.close()
for r in rows: print(r)
