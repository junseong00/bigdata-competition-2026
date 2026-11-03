# 2·5. headless Chrome으로 화면을 열고 입력을 바꿔 가며 DOM 글자·좌표·배치를 모은다(독립 수집기 harness.js).
import sys, json, time, subprocess
sys.dont_write_bytecode = True
from cdp import Chrome
from common import HTML, OUT

HARN = (OUT / 'harness.js').read_text(encoding='utf-8')
URL = HTML.as_uri()
res = {'url': URL}


def fresh(c, hash_=''):
    c.navigate('about:blank')
    c.navigate(URL + hash_)
    assert c.eval(HARN) == 'ok'


c = Chrome(OUT / 'tmp_collect')
try:
    # ---------------------------------------------------------------- 1920x1080 전체 수집
    c.open_page(1920, 1080)
    fresh(c)
    res['initial'] = {'hash': c.eval('location.hash'), 'title': c.eval("document.querySelector('#sel-title').textContent"),
                      'activeTab': c.eval("document.querySelector('nav.tabs button[aria-selected=true]').getAttribute('data-tab')")}
    vp = {}
    for (w, h) in [(1920, 1080), (1366, 768), (1600, 1000), (1366, 643), (1280, 720)]:
        c.set_viewport(w, h)
        fresh(c)
        t0 = time.time()
        d = {'size': [w, h]}
        d['texts_initial'] = c.eval('__V.allText()')
        d['lookup'] = c.eval('JSON.stringify(__V.allLookup(true))', timeout=600)
        d['yuseong'] = {}
        fresh(c)
        d['yuseong']['default'] = c.eval('__V.readYuseong(null)')
        for m in ('cell', 'risk', 'burden'):
            d['yuseong'][m] = c.eval(f'__V.readYuseong("{m}")')
        d['texts_yuseong'] = c.eval('__V.allText()')
        fresh(c)
        d['scenario'] = c.eval('JSON.stringify(__V.allScenario(true))', timeout=900)
        d['texts_scenario'] = c.eval('__V.allText()')
        d['evidence'] = c.eval('__V.readEvidence()')
        d['texts_evidence'] = c.eval('__V.allText()')
        d['secs'] = time.time() - t0
        vp[f'{w}x{h}'] = d
        print(w, h, 'done', round(d['secs'], 1), 's', flush=True)
    res['viewports'] = vp

    # ---------------------------------------------------------------- 주소(#) 경로
    c.set_viewport(1920, 1080)
    routes = {}
    for hsh in ['#lookup=3,0,1,2', '#lookup=0,0,3,1', '#lookup=9,9,9,9', '#lookup=5,0,5,0', '#yuseong', '#yuseong=risk', '#yuseong=burden', '#yuseong=cell',
                '#scenario', '#scenario=1,4,1,3', '#scenario=8,9,3,3', '#evidence', '#garbage']:
        fresh(c, hsh)
        routes[hsh] = {'tab': c.eval("document.querySelector('nav.tabs button[aria-selected=true]').getAttribute('data-tab')"),
                       'hash': c.eval('location.hash'),
                       'sel': c.eval("document.querySelector('#sel-title').textContent"),
                       'scor': c.eval("document.querySelector('#sc-or').textContent"),
                       'ysPressed': c.eval("Array.from(document.querySelectorAll('.sortbar .btn')).filter(b=>b.getAttribute('aria-pressed')==='true').map(b=>b.dataset.sort)"),
                       'ysFirst': c.eval("(document.querySelector('#ys-table tbody tr td')||{}).textContent||null"),
                       'scPressed': c.eval("['cause','item','time','season'].map(f=>Array.from(document.querySelectorAll('#seg-'+f+' button')).findIndex(b=>b.getAttribute('aria-pressed')==='true'))")}
        # 새로 고침 뒤에도 같은 화면인지
        h2 = routes[hsh]['hash']
        fresh(c, h2)
        routes[hsh]['reload_same'] = (c.eval("document.querySelector('nav.tabs button[aria-selected=true]').getAttribute('data-tab')") == routes[hsh]['tab']
                                      and c.eval("document.querySelector('#sel-title').textContent") == routes[hsh]['sel']
                                      and c.eval("document.querySelector('#sc-or').textContent") == routes[hsh]['scor'])
    res['routes'] = routes

    # ---------------------------------------------------------------- 실제 마우스 클릭(좌표) 시험
    fresh(c)
    clicks = []
    def mclick(sel):
        x, y, w_, h_ = c.eval(f"__V.rect({json.dumps(sel)})")
        top = c.eval(f"(function(){{var e=document.elementFromPoint({x},{y}); var t=document.querySelector({json.dumps(sel)}); return !!(e && (e===t || t.contains(e)));}})()")
        c.click_at(x, y)
        return top
    seq = [('nav.tabs button[data-tab="lookup"]', "document.querySelector('nav.tabs button[aria-selected=true]').dataset.tab"),
           ('#seg-type button[data-idx="3"]', "document.querySelector('#sel-title').textContent"),
           ('#seg-floor button[data-idx="0"]', "document.querySelector('#sel-title').textContent"),
           ('#seg-struct button[data-idx="1"]', "document.querySelector('#sel-title').textContent"),
           ('#seg-base button[data-idx="2"]', "document.querySelector('#res-p').textContent + ' ' + document.querySelector('#res-ratio').textContent"),
           ('nav.tabs button[data-tab="yuseong"]', "document.querySelector('nav.tabs button[aria-selected=true]').dataset.tab"),
           ('.sortbar .btn[data-sort="risk"]', "document.querySelector('#ys-table tbody tr td').textContent"),
           ('.sortbar .btn[data-sort="burden"]', "document.querySelector('#ys-table tbody tr td').textContent"),
           ('nav.tabs button[data-tab="scenario"]', "document.querySelector('#sc-or').textContent"),
           ('#seg-cause button[data-idx="1"]', "document.querySelector('#sc-or').textContent"),
           ('#seg-item button[data-idx="4"]', "document.querySelector('#sc-or').textContent"),
           ('#seg-time button[data-idx="1"]', "document.querySelector('#sc-or').textContent"),
           ('#seg-season button[data-idx="3"]', "document.querySelector('#sc-or').textContent"),
           ('#sc-reset', "document.querySelector('#sc-or').textContent"),
           ('nav.tabs button[data-tab="evidence"]', "document.querySelector('nav.tabs button[aria-selected=true]').dataset.tab")]
    for sel, probe in seq:
        top = mclick(sel)
        clicks.append([sel, top, c.eval(probe), c.eval('location.hash')])
    res['clicks'] = clicks

    res['problems_online'] = c.problems()
    res['requests_online'] = c.requests()
finally:
    c.close()

# ---------------------------------------------------------------- 네트워크 끊고 열기
c2 = Chrome(OUT / 'tmp_offline')
try:
    c2.open_page(1920, 1080, offline=True)
    off = {}
    for hsh in ['', '#yuseong=cell', '#scenario=1,4,1,3', '#evidence', '#lookup=3,0,1,2']:
        c2.navigate('about:blank'); c2.navigate(URL + hsh)
        off[hsh] = c2.eval('document.body.innerText')
    res['offline_text'] = off
    res['problems_offline'] = c2.problems()
    res['requests_offline'] = c2.requests()
finally:
    c2.close()

# 온라인 같은 화면 글자(대조용)
c3 = Chrome(OUT / 'tmp_online2')
try:
    c3.open_page(1920, 1080)
    on = {}
    for hsh in ['', '#yuseong=cell', '#scenario=1,4,1,3', '#evidence', '#lookup=3,0,1,2']:
        c3.navigate('about:blank'); c3.navigate(URL + hsh)
        on[hsh] = c3.eval('document.body.innerText')
    res['online_text'] = on
    res['problems_online2'] = c3.problems()
finally:
    c3.close()

json.dump(res, open(OUT / 'browser_raw.json', 'w', encoding='utf-8'), ensure_ascii=False)
left = subprocess.run(['bash', '-c', "ps -u $(id -u) -o pid,args | grep -c '[c]hrome' || true"], capture_output=True, text=True).stdout.strip()
print('남은 chrome 프로세스(내 사용자):', left)
print('problems online', res['problems_online'], 'offline', res['problems_offline'], 'online2', res['problems_online2'])
print('requests online', len(res['requests_online']), 'offline', len(res['requests_offline']))
