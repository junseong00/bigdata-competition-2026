import sys, json; sys.dont_write_bytecode = True
from cdp import Chrome
from common import HTML, OUT
HARN = (OUT / 'harness.js').read_text(encoding='utf-8')
c = Chrome(OUT / 'tmp_sanity2')
try:
    c.open_page(1920, 300)
    c.navigate(HTML.as_uri() + '#evidence'); c.eval(HARN)
    l = c.eval('__V.layout("evidence")')
    print({k: l[k] for k in ('W','H','rem','mainSH','mainCH','nOut','nOver')}, l['outOfView'][:2])
finally:
    c.close()
