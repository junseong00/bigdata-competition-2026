import sys; sys.dont_write_bytecode = True
from cdp import Chrome
from common import HTML, OUT
c = Chrome(OUT / 'tmp_route2')
try:
    c.open_page(1920, 1080)
    c.navigate(HTML.as_uri() + '#lookup=9,9,9,9')
    print('9,9,9,9 →', c.eval('location.hash'), c.eval("document.querySelector('#sel-title').textContent"))
    c.eval("document.querySelector('nav.tabs button[data-tab=\"scenario\"]').click()")
    print('scenario 클릭 →', c.eval('location.hash'))
    c.eval("document.querySelector('nav.tabs button[data-tab=\"evidence\"]').click()")
    h = c.eval('location.hash'); print('evidence 클릭 →', h)
    c.call('Page.reload'); c.wait_event('Page.loadEventFired'); c.drain(0.3)
    print('새로 고침 뒤 탭 →', c.eval("document.querySelector('nav.tabs button[aria-selected=true]').dataset.tab"))
    c.navigate('about:blank'); c.navigate(HTML.as_uri() + '#yuseong')
    print('#yuseong 눌린 정렬 버튼', c.eval("Array.from(document.querySelectorAll('.sortbar .btn')).map(b=>b.dataset.sort+':'+b.getAttribute('aria-pressed'))"))
    print('problems', c.problems())
finally:
    c.close()
