# 맑은 고딕이 없어 대신 글자 폭이 다른 한글 글꼴로 바꿔 넘침 여유를 시험한다(대리 시험).
import sys, json; sys.dont_write_bytecode = True
from cdp import Chrome
from common import HTML, OUT
HARN = (OUT / 'harness.js').read_text(encoding='utf-8')
FONTS = ['NanumGothic', 'NanumBarunGothic', 'Hancom Gothic', 'NanumSquare', 'Baekmuk Gulim']
c = Chrome(OUT / 'tmp_font')
out = {}
try:
    c.open_page(1366, 768)
    for (w, h) in [(1366, 768), (1366, 643), (1920, 1080), (1280, 720)]:
        c.set_viewport(w, h)
        for f in FONTS:
            c.navigate('about:blank'); c.navigate(HTML.as_uri())
            c.eval("(function(){var s=document.createElement('style');s.textContent='body,button,table,svg text{font-family:\"%s\" !important}';document.head.appendChild(s);})()" % f)
            ok = c.eval("document.fonts.check('16px \"%s\"')" % f)
            c.eval(HARN)
            lk = json.loads(c.eval('JSON.stringify(__V.allLookup(true))', timeout=600))
            sc = json.loads(c.eval('JSON.stringify(__V.allScenario(true))', timeout=900))
            ys = [c.eval(f'__V.readYuseong("{m}")')['layout'] for m in ('cell', 'risk', 'burden')]
            ev = c.eval('__V.readEvidence()')['layout']
            def bad(l): return l['mainSH'] > l['mainCH'] or l['mainSW'] > l['mainCW'] or l['docSH'] > l['docCH'] or l['docSW'] > l['docCW'] or l['nOut'] > 0 or l['nOver'] > 0
            r = {'font_ok': ok, 'lookup_bad': sum(bad(o['layout']) for o in lk['rows']), 'scenario_bad': sum(bad(o['layout']) for o in sc['rows']),
                 'yuseong_bad': sum(bad(l) for l in ys), 'evidence_bad': int(bad(ev))}
            ex = [o['layout'] for o in lk['rows'] if bad(o['layout'])][:1] + [l for l in ys if bad(l)][:1] + ([ev] if bad(ev) else []) + [o['layout'] for o in sc['rows'] if bad(o['layout'])][:1]
            r['ex'] = [(e['mainSH'] - e['mainCH'], e['mainSW'] - e['mainCW'], e['outOfView'][:2], e['overflow'][:2]) for e in ex[:2]]
            out[f'{w}x{h} {f}'] = r
            print(w, h, f, {k: v for k, v in r.items() if k != 'ex'}, r['ex'][:1], flush=True)
finally:
    c.close()
json.dump(out, open(OUT / 'font_stress.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
