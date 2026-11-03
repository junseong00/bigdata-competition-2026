import sys, json, time; sys.dont_write_bytecode = True
from cdp import Chrome
from common import HTML, OUT
c = Chrome(OUT / 'tmp_smoke')
try:
    c.open_page(1920, 1080)
    url = HTML.as_uri()
    print(url[:120])
    c.navigate(url)
    print(c.eval('document.title'), c.eval('[innerWidth, innerHeight, getComputedStyle(document.documentElement).fontSize]'))
    print(c.eval("location.hash"), c.eval("document.querySelector('#sel-title').textContent"))
    print('problems', c.problems()); print('requests', c.requests())
finally:
    c.close()
import subprocess; print(subprocess.run(['bash','-c',"ps -eo pid,user,args | grep '[g]oogle-chrome\\|[c]hrome/chrome' | head"],capture_output=True,text=True).stdout)
