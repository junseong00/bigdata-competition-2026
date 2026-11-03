import sys, json; sys.dont_write_bytecode = True
from cdp import Chrome
from common import HTML, OUT
HARN = (OUT / 'harness.js').read_text(encoding='utf-8')
SLACK = """(function(t){var m=document.querySelector('#main').getBoundingClientRect();var mx=0,mr=0;
document.querySelectorAll('#tab-'+t+' *').forEach(function(e){var r=e.getBoundingClientRect(); if(r.width||r.height){mx=Math.max(mx,r.bottom); mr=Math.max(mr,r.right);}});
return [Math.round(m.bottom-mx), Math.round(innerWidth-mr)];})"""
c = Chrome(OUT / 'tmp_sanity')
try:
    c.open_page(1920, 1080)
    for (w, h) in [(900, 500), (1024, 600), (1366, 768), (1920, 1080), (1366, 643), (1280, 720), (1280, 800), (1440, 900), (1536, 864)]:
        c.set_viewport(w, h)
        out = {}
        for hsh, tab in [('#lookup=4,2,4,2', 'lookup'), ('#lookup=5,0,5,1', 'lookup'), ('#yuseong=cell', 'yuseong'), ('#scenario=8,2,1,3', 'scenario'), ('#evidence', 'evidence')]:
            c.navigate('about:blank'); c.navigate(HTML.as_uri() + hsh); c.eval(HARN)
            l = c.eval(f'__V.layout("{tab}")')
            out[hsh] = (l['mainSH'] - l['mainCH'], l['mainSW'] - l['mainCW'], l['nOut'], l['nOver'], c.eval(SLACK + f'("{tab}")'))
        print(w, h, out)
finally:
    c.close()
