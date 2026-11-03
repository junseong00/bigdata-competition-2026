# 2. 화면 계산 대조: 브라우저가 그린 글자·좌표 = 근거 파일에서 독립 계산한 기대값
import sys, json, math, re
from collections import defaultdict
sys.dont_write_bytecode = True
from common import *

R = json.load(open(OUT / 'browser_raw.json', encoding='utf-8'))
G = defaultdict(lambda: {'n': 0, 'bad': 0, 'maxdiff': 0.0, 'ex': []})


def cmp(group, item, exp, got, tol=None):
    g = G[group]
    g['n'] += 1
    if tol is not None:
        d = abs(float(exp) - float(got))
        g['maxdiff'] = max(g['maxdiff'], d)
        ok = d <= tol
    else:
        ok = exp == got
    if not ok:
        g['bad'] += 1
        if len(g['ex']) < 12:
            g['ex'].append((item, exp, got))
    return ok


# ------------------------------------------------ 근거 파일(독립 기대값)
V1 = json.loads((ML / '설정/V1_M1점수표.json').read_text(encoding='utf-8'))
M1 = json.loads((ML / '설정/V3_M1_로지스틱계수.json').read_text(encoding='utf-8'))
M2 = json.loads((ML / '설정/V3_M2_로지스틱계수.json').read_text(encoding='utf-8'))
_, v2b = read_csv_dicts(ML / '결과_표/V2b_M1_층수3구간_예측확률.csv')
_, v4 = read_csv_dicts(ML / '결과_표/V4_유성구_유형별_우선순위.csv')
_, t33 = read_csv_dicts(ST3 / '결과_표/T33_최종요인목록.csv')
_, t33c = read_csv_dicts(ST3 / '결과_표/T33c_A보충요인.csv')
_, t01 = read_csv_dicts(ML / '결과_표/T01a_분할_표본.csv')
_, t04 = read_csv_dicts(ML / '결과_표/T04a_시험지표_2024.csv')
_, s2 = read_csv_dicts(ML / '결과_표/V1_M1점수표_점수별확률.csv')
T01 = {(r['분할'], r['부분']): r for r in t01}
BN = sum(int(T01[('a_D1', p)]['화재']) for p in ('학습', '검증', '시험'))
BK = sum(int(T01[('a_D1', p)]['번진 화재']) for p in ('학습', '검증', '시험'))
BASE_R = BK / BN
CAT = {'주거유형': M1['범주']['주거유형'], '층수3': list(V1['점수']['층수3']), '구조군': M1['범주']['구조군'], '지하층': ['없음', '있음', '모름']}
IDX = {(r['주거유형'], r['층수3'], r['구조군'], r['지하층']): r for r in v2b}
AB = V1['총점→확률']['주(2023 검증 연도 보정)']
S2 = {int(r['총점']): r for r in s2}
GR = [('낮음', 0.10), ('보통', 0.25), ('높음', 0.50), ('매우 높음', None)]


def grade(p):
    for i, (g, hi) in enumerate(GR):
        if hi is None or p < hi:
            return i, g


GMAX = math.ceil(max(max(float(r['예측확률_최종M1(2023 보정)']) for r in v2b), max(float(r['예측 확대 확률(2023 보정, 주)']) for r in s2)) * 10 - 1e-9) / 10


def gx(v):
    return 34 + (966 - 34) * max(0, min(v, GMAX)) / GMAX


def rate(n, k):
    return pct1(k / n) if n >= 10 else '–'


def expect_lookup(i, j, k, l):
    t, f, s, b = CAT['주거유형'][i], CAT['층수3'][j], CAT['구조군'][k], CAT['지하층'][l]
    r = IDX[(t, f, s, b)]
    p = float(r['예측확률_최종M1(2023 보정)'])
    pt = V1['점수']
    ps_, pf_, pt_ = pt['구조군'][s], pt['층수3'][f], pt['주거유형'][t]
    tot = ps_ + pf_ + pt_
    psc = sigmoid(AB['a'] + AB['b'] * tot)
    gi, gname = grade(psc)
    n = lambda c: int(r[c])
    trN, trK = n('학습(2021–22 전국, 대전 제외) 건수'), n('학습(2021–22 전국, 대전 제외) 번진 건수')
    natN, natK = n('전국 2021–24(대전 제외) 건수'), n('전국 2021–24(대전 제외) 번진 건수')
    djN, djK = n('대전 2021–24 건수'), n('대전 2021–24 번진 건수')
    ysN, ysK = n('유성구 2021–24 건수'), n('유성구 2021–24 번진 건수')
    fl = r['외삽 표시']
    if fl == '학습 자료 없음(외삽)':
        ftxt = '주의 · 학습 자료 없음(외삽) 학습 자료(2021–22)에 이 조합이 한 건도 없다. 확률은 변수별 효과를 더해 만든 외삽 값이라 근거가 약하다.'; fcls = 'warn'
    elif fl:
        ftxt = f'주의 · {fl} 학습 자료(2021–22)에 이 조합이 {int_txt(trN)}건뿐이다. 확률은 주로 변수별 효과를 더해 만든 값이다.'; fcls = 'warn'
    else:
        ftxt = f'학습 자료(2021–22)에 이 조합이 {int_txt(trN)}건 있다(외삽·드묾 표시 없음).'; fcls = 'okbox'
    note = '관측 확대율은 10건 이상일 때만 적는다.'
    if b == '모름':
        note += " 지하층 '모름'의 건수는 지하층 기록과 관계없이 이 유형 전체(없음·있음·미상)의 수다."
    note += ' 모형 값은 변수별 효과를 더한 값(상호작용 없음)이라 드문 조합에서는 관측과 다를 수 있다.'
    return {
        'title': f'{t} · {f} · {s} · 지하층 {b}', 'p': pct1(p), 'ratio': ratio_txt(p / BASE_R),
        'scoreRows': [['항목', '선택', '점수'], ['구조', s, f'{ps_}점'], ['층수', f, f'{pf_}점'], ['주거유형(보정 항)', t, f'{pt_}점']],
        'total': f'{tot}점', 'pscore': pct1(psc), 'grade': gname, 'gradeCls': f'grade g{gi}',
        'tr': ['학습 2021–22(전국, 대전 제외)', int_txt(trN), int_txt(trK), rate(trN, trK)],
        'nat': ['전국 2021–24(대전 제외)', int_txt(natN), int_txt(natK), rate(natN, natK)],
        'dj': ['대전 2021–24', int_txt(djN), int_txt(djK), rate(djN, djK)],
        'ys': ['유성구 2021–24', int_txt(ysN), int_txt(ysK), rate(ysN, ysK)],
        'flag': ftxt, 'flagCls': fcls, 'note': note,
        'gtext': ['낮음', '보통', '높음', '매우 높음', '0%', '10%', '25%', '50%', f'{round(GMAX * 100)}%', '점수표 ' + pct1(psc), 'M1 ' + pct1(p)],
        '_x': (gx(psc), gx(p), gx(BASE_R)), '_p': p, '_psc': psc,
        # 근거 파일끼리: 점수표 확률·등급 = V1 점수별확률 CSV = V2b 열
        '_s2': (float(S2[tot]['예측 확대 확률(2023 보정, 주)']), S2[tot]['위험 등급'], float(r['점수표 예측확률(2023 보정)']), r['점수표 등급'], int(r['점수표 총점']))
    }


num_re = re.compile(r'-?\d+(?:\.\d+)?(?:e-?\d+)?')
vp_names = list(R['viewports'])
LK = {}
for vpn in vp_names:
    LK[vpn] = json.loads(R['viewports'][vpn]['lookup'])

# ---- B1/B2: 1920x1080에서 378조합 전부의 화면 글자
main = '1920x1080'
L = LK[main]
cmp('B 버튼 목록', '주거유형 버튼', [f'{c}{V1["점수"]["주거유형"][c]}점' for c in CAT['주거유형']], L['buttons']['type'])
cmp('B 버튼 목록', '층수 버튼', [f'{c}{V1["점수"]["층수3"][c]}점' for c in CAT['층수3']], L['buttons']['floor'])
cmp('B 버튼 목록', '구조 버튼', [f'{c}{V1["점수"]["구조군"][c]}점' for c in CAT['구조군']], L['buttons']['struct'])
cmp('B 버튼 목록', '지하층 버튼', CAT['지하층'], L['buttons']['base'])
cmp('B 조회 화면(378조합)', '조합 수', 378, len(L['rows']))
for o in L['rows']:
    i, j, k, l = o['idx']
    E = expect_lookup(i, j, k, l)
    key = E['title']
    cmp('B 조회 화면(378조합)', key + ' 눌린 버튼', [[i], [j], [k], [l]], o['pressed'])
    for f in ('title', 'p', 'ratio', 'scoreRows', 'total', 'pscore', 'grade', 'gradeCls', 'tr', 'nat', 'dj', 'ys', 'flag', 'flagCls', 'note', 'gtext'):
        cmp('B 조회 화면(378조합)', f'{key} {f}', E[f], o[f])
    cmp('B 조회 화면(378조합)', key + ' 단위', '배', o['unit'])
    # 게이지 좌표
    xs_e, xp_e, xb_e = E['_x']
    ps = [list(map(float, num_re.findall(d))) for d in o['paths']]
    cmp('B 게이지 좌표', key + ' 점수표 표식 x', xs_e, ps[0][4], tol=1e-9)
    cmp('B 게이지 좌표', key + ' M1 표식 x', xp_e, ps[1][4], tol=1e-9)
    cmp('B 게이지 좌표', key + ' 기준선 x', xb_e, o['dash'][0], tol=1e-9)
    # 등급 띠 4개(x, 폭)
    bands = [(0.0, 0.10), (0.10, 0.25), (0.25, 0.50), (0.50, GMAX)]
    for bi, (lo, hi) in enumerate(bands):
        cmp('B 게이지 좌표', f'{key} 띠{bi} x', gx(lo), o['rects'][bi][0], tol=1e-9)
        cmp('B 게이지 좌표', f'{key} 띠{bi} 폭', gx(hi) - gx(lo), o['rects'][bi][1], tol=1e-9)
    # 근거 파일끼리 교차(점수표 확률·등급: V1 식 = V1 점수별 CSV = V2b 열)
    s2p, s2g, v2bp, v2bg, v2btot = E['_s2']
    cmp('B0 점수표 교차', key + ' V1 식 = 점수별 CSV', E['_psc'], s2p, tol=1e-15)
    cmp('B0 점수표 교차', key + ' 등급 = 점수별 CSV', E['grade'], s2g)
    cmp('B0 점수표 교차', key + ' 확률 = V2b 열', E['_psc'], v2bp, tol=1e-15)
    cmp('B0 점수표 교차', key + ' 등급 = V2b 열', E['grade'], v2bg)
    cmp('B0 점수표 교차', key + ' 총점 = V2b 열', int(E['total'][:-1]), v2btot)
# 정적 글자
cmp('B 조회 정적 글자', '기준선 정의', f'기준선 = 전국(대전 제외) 2021–24 주거화재의 관측 확대율 {pct1(BASE_R)}(번진 {int_txt(BK)} / 화재 {int_txt(BN)}건, 측정값)', L['baseDef'])
cmp('B 조회 정적 글자', '모형 설명', f"최종 M1({M1['모형']}, 로지스틱 탄력망) · {M1['학습자료']} 학습 · 2023 검증 연도 Platt 보정 · 유형 단위 값", L['model'])
cmp('B 조회 정적 글자', '범례', '▼ M1 확률(이 유형)▲ 점수표 확률┆ 기준선 25.2%바탕 = 점수표 위험 등급 구간: 낮음 <10% · 보통 10~25% · 높음 25~50% · 매우 높음 ≥50%', L['legend'])

# ---- 다른 뷰포트: 같은 글자인지
for vpn in vp_names:
    if vpn == main:
        continue
    for a, b in zip(L['rows'], LK[vpn]['rows']):
        for f in ('title', 'p', 'ratio', 'total', 'pscore', 'grade', 'tr', 'nat', 'dj', 'ys', 'flag', 'note', 'gtext'):
            cmp('B 뷰포트 간 글자 일치', f'{vpn} {a["title"]} {f}', a[f], b[f])

# ---- B3: 유성구
YS = R['viewports'][main]['yuseong']
v4k = lambda r: (r['구조군'], r['층수3'], r['주거유형'])
mp = {v4k(r): float(r['평균 예측 확대 확률(전국 M1, 2023 보정)']) for r in v4}
Ev = {v4k(r): float(r['기대 확대 건수(전국 기준)']) for r in v4}
maxP, maxE = max(mp.values()), max(Ev.values())


def ys_row(r):
    n, k = int(r['유성구 화재(2021–2024)']), int(r['관측 번진 화재'])
    sm = int(r['작은 반복 화재 행(순서보정·동일내용)'])
    E_, Ex = float(r['기대 확대 건수(전국 기준)']), float(r['기대 확대 건수(작은 반복 제외, 참고)'])
    name = f"{r['구조군']} · {r['층수3']} · {'기타 주거' if r['주거유형'] == '기타' else r['주거유형']}"
    return [name, int_txt(n), int_txt(k) + (f' ({pct1(k / n)})' if n >= 10 else ''), pct1(float(r['평균 예측 확대 확률(전국 M1, 2023 보정)'])),
            f"{r['건당 위험 순위(평균 예측 확률)']}위", js_fixed(E_, 1), f"{r['부담 순위(기대 확대 건수)']}위 ({r['순위 5%']}~{r['순위 95%']})",
            (f'{int_txt(sm)} ({js_fixed(E_ - Ex, 1)})' if sm > 0 else '0'), r['비고']]


order = {
    'cell': sorted(v4, key=lambda r: (CAT['구조군'].index(r['구조군']), CAT['층수3'].index(r['층수3']), CAT['주거유형'].index(r['주거유형']))),
    'risk': sorted(v4, key=lambda r: (int(r['건당 위험 순위(평균 예측 확률)']), int(r['부담 순위(기대 확대 건수)']))),
    'burden': sorted(v4, key=lambda r: int(r['부담 순위(기대 확대 건수)'])),
}
order['default'] = order['cell']
Etot = sum(Ev.values()); Extot = sum(float(r['기대 확대 건수(작은 반복 제외, 참고)']) for r in v4); smtot = sum(int(r['작은 반복 화재 행(순서보정·동일내용)']) for r in v4)
Ndj = sum(float(r['기대 확대 건수(대전 보정, 참고·표본 안 값)']) for r in v4)
Nn = sum(int(r['유성구 화재(2021–2024)']) for r in v4); Nk = sum(int(r['관측 번진 화재']) for r in v4)
for m in ('default', 'cell', 'risk', 'burden'):
    o = YS[m]
    cmp('B 유성구 표', f'{m} 칸 수', 17, len(o['rows']))
    cmp('B 유성구 표', f'{m} 눌린 정렬 버튼', [] if m == 'default' else [m], o['pressed'])
    for pos, (r, got) in enumerate(zip(order[m], o['rows'])):
        exp = ys_row(r)
        for ci, (e_, g_) in enumerate(zip(exp, got)):
            cmp('B 유성구 표', f'{m} {pos + 1}번째 열{ci}', e_, g_)
        wexp = [js_fixed(100 * mp[v4k(r)] / maxP, 1) + '%', js_fixed(100 * Ev[v4k(r)] / maxE, 1) + '%']
        cmp('B 유성구 표', f'{m} {pos + 1}번째 막대 폭', [float(x[:-1]) for x in wexp], [float(x[:-1]) for x in o['widths'][pos]])   # 브라우저가 '1.0%'를 '1%'로 직렬화
    cmp('B 유성구 표', f'{m} 합계 줄', ['합계 (17칸)', int_txt(Nn), int_txt(Nk), '', '', js_fixed(Etot, 1), '', f'{int_txt(smtot)} ({js_fixed(Etot - Extot, 1)})', ''], o['foot'])
    cmp('B 유성구 표', f'{m} 요약 줄',
        f'유성구 화재 2021–2024: {int_txt(Nn)}건(번진 {int_txt(Nk)}건) · 건물 유형 칸 17개'
        f'기대 확대 건수 E 합 {js_fixed(Etot, 1)}건(전국 모형 기준, 모형 계산값) · 관측 번진 {int_txt(Nk)}건(측정값) · 대전 보정 E {js_fixed(Ndj, 1)}건(참고, 표본 안 값)'
        '→ 유성구는 확대로 기록된 비율이 전국 기대보다 낮다. 실제 위험 차이인지 기록 차이인지 이 자료로 가를 수 없다.', o['facts'])
for vpn in vp_names:
    if vpn != main:
        for m in ('cell', 'risk', 'burden'):
            cmp('B 뷰포트 간 글자 일치', f'{vpn} 유성구 {m}', YS[m]['rows'], R['viewports'][vpn]['yuseong'][m]['rows'])

# ---- B4: M2 상황 1,600개 = V3 M2 계수로 독립 계산
SC = json.loads(R['viewports'][main]['scenario'])
B = M2['확률보정(2023 검증 연도 Platt)']['b']
VARS = ['발화요인', '착화물', '시간대', '계절']
lo = hi = 0.0
for v in VARS:
    vals = [B * (M2['계수'][v][c] - M2['계수'][v][M2['기준범주'][v]]) for c in M2['범주'][v]]
    lo += min(vals + [0]); hi += max(vals + [0])
LO, HI = math.floor(lo / math.log(2)), math.ceil(hi / math.log(2))
def bx(orv):
    return 330 + (905 - 330) * (math.log(orv) / math.log(2) - LO) / (HI - LO)
ticks = [('×' + (str(2 ** e) if e >= 0 else '1/' + str(2 ** -e))) for e in range(LO, HI + 1)]
T33G = {(r['변수'], r['범주']): r['등급'] for r in t33}
def gkey(g):
    for k in ('강건', '대체로', '작음', '불분명'):
        if g.startswith(k):
            return k
    return '기준'
cmp('B M2 상황(1,600개)', '버튼 목록', [M2['범주'][v] for v in VARS], SC['buttons'])
cmp('B M2 상황(1,600개)', '상황 수', 1600, len(SC['rows']))
maxrel = 0.0
for o in SC['rows']:
    a, b_, c, d = o['idx']
    sel = [M2['범주'][VARS[0]][a], M2['범주'][VARS[1]][b_], M2['범주'][VARS[2]][c], M2['범주'][VARS[3]][d]]
    dz = [M2['계수'][v][s] - M2['계수'][v][M2['기준범주'][v]] for v, s in zip(VARS, sel)]
    ors = [math.exp(B * x) for x in dz]
    tot = math.exp(B * sum(dz))
    key = '·'.join(sel)
    cmp('B M2 상황(1,600개)', key + ' 눌린 버튼', [[a], [b_], [c], [d]], o['pressed'])
    cmp('B M2 상황(1,600개)', key + ' 오즈 배수 글자', js_fixed(tot, 2), o['or'])
    # 표시된 두 자리 값과 참값의 차이(반올림 범위 안)
    maxrel = max(maxrel, abs(float(o['or']) - tot))
    exp_texts = ticks[:]
    for v, s, orv in zip(VARS, sel, ors):
        exp_texts += [v, s, '×' + js_fixed(orv, 2)]
    exp_texts += ['합계', '선택한 상황 전체', '×' + js_fixed(tot, 2)]
    cmp('B M2 상황(1,600개)', key + ' 막대 글자', exp_texts, o['texts'])
    for ri, orv in enumerate(ors + [tot]):
        xa, xb_ = bx(1), bx(orv)
        cmp('B M2 막대 좌표', f'{key} 막대{ri} x', min(xa, xb_), o['rects'][ri][0], tol=1e-9)
        cmp('B M2 막대 좌표', f'{key} 막대{ri} 폭', max(2, abs(xb_ - xa)), o['rects'][ri][1], tol=1e-9)
        cmp('B M2 막대 좌표', f'{key} 막대{ri} 색', ('#0b1220' if ri == 4 else ('#b45309' if orv >= 1 else '#0f766e')), o['rects'][ri][2])
    chips = []
    for v, s in zip(VARS, sel):
        g = T33G.get((v, s))
        chips.append([f'{v} {s}: 기준 범주', 'chip k-기준'] if g is None else [f'{v} {s}: 3단계 {g}', f'chip k-{gkey(g)}'])
    cmp('B M2 상황(1,600개)', key + ' 3단계 칩', chips, o['chips'])
G['B M2 상황(1,600개)']['maxdiff'] = max(G['B M2 상황(1,600개)']['maxdiff'], maxrel)
cmp('B M2 정적 글자', '기준 상황', '기준 상황 = 발화요인 부주의 · 착화물 전기,전자 · 시간대 12~17시 · 계절 여름 (M2 기준 범주)', SC['ref'])
cmp('B M2 정적 글자', '되돌리기 뒤 1.00', '1.00', SC['afterReset']['or'])
cmp('B M2 정적 글자', 'b 표시', js_fixed(B, 3), re.search(r'b = ([\d.]+)', SC['how']).group(1))
for vpn in vp_names:
    if vpn != main:
        SCv = json.loads(R['viewports'][vpn]['scenario'])
        cmp('B 뷰포트 간 글자 일치', f'{vpn} M2 오즈 배수 1,600', [o['or'] for o in SC['rows']], [o['or'] for o in SCv['rows']])

# ---- B5: 근거 탭
EV = R['viewports'][main]['evidence']
VORDER = [('구조군', '구조'), ('층수군', '층수'), ('지하층', '지하층'), ('주거유형', '주거유형'), ('발화요인', '발화요인'), ('착화물', '착화물'), ('시간대', '시간대'), ('계절', '계절')]
cmp('B 근거 탭', '변수 행 순서', [v for v, _ in VORDER], [r['v'] for r in EV['rows']])
shown = 0
for (v, name), row in zip(VORDER, EV['rows']):
    rs = [r for r in t33 if r['변수'] == v]
    cmp('B 근거 탭', f'{v} 첫 칸', f"{name}기준: {rs[0]['기준']}", row['cells'][0]['text'])
    if v == '주거유형':
        cmp('B 근거 탭', '주거유형 합친 칸', 4, row['cells'][1]['colspan'])
        cmp('B 근거 탭', '주거유형 문구', '층수와 분리 불가: 전체 오즈비로 판정하지 않고 같은 층수 구간 안 비교(3단계 T33b)로만 결론을 낸다. 그래서 이 화면은 주거유형을 층수·구조와 함께만 보인다.', row['cells'][1]['text'])
        cmp('B 근거 탭', '주거유형 T33 등급 전부 층수와 분리 불가', True, all(r['등급'].startswith('층수와 분리 불가') for r in rs))
        shown += len(rs)
        continue
    for ci, k in enumerate(['강건', '대체로', '작음', '불분명'], start=1):
        cs = [r for r in rs if gkey(r['등급']) == k]
        cs.sort(key=lambda r: -abs(math.log(float(r['OR']))))
        exp = [[f"{r['범주']} {js_fixed(float(r['OR']), 2)}", ('plain' if k == '불분명' else f'chip k-{k}')] for r in cs]
        cmp('B 근거 탭', f'{v} {k} 칩', exp, row['cells'][ci]['chips'])
        shown += len(row['cells'][ci]['chips'])
cmp('B 근거 탭', 'T33 40행이 모두 화면에(칩 수 + 주거유형 5)', len(t33), shown)
aux = ', '.join(f"{r['범주']} {js_fixed(float(r['OR']), 2)}" for r in t33c if r['실질 크기 충족'] == 'True')
cmp('B 근거 탭', 'T33c 문구 포함', True, aux in EV['notes'])
m1p = [r for r in t04 if r['시험자료'] == '전체' and r['표본'] == 'D1' and r['확률'] == '보정' and r['모형'] == 'D1/M1/logit' and r['지표'] == '포착20'][0]
m0p = [r for r in t04 if r['시험자료'] == '전체' and r['표본'] == 'D1' and r['확률'] == '보정' and r['모형'] == 'D1/M0/m0' and r['지표'] == '포착20'][0]
allowed = '2024년 화재를 건물 정보만으로 위험순으로 줄 세웠을 때 위험 상위 20% 화재에서 번진 화재의 47.7%가 나왔다(주거유형 평균만 쓰면 39.3%)'
cmp('B 근거 탭', '성능 문구 = 허용 문구', allowed + '.', EV['perf'])
cmp('B 근거 탭', '성능 문구 수치 = T04a', allowed.replace('47.7', js_fixed(float(m1p['값']) * 100, 1)).replace('39.3', js_fixed(float(m0p['값']) * 100, 1)) + '.', EV['perf'])
cmp('B 근거 탭', '성능 표본', f"표본: 2024 시험 {int_txt(int(T01[('a_D1', '시험')]['화재']))}건(대전 제외, D1). 유형 우선순위의 근거로만 쓴다. 출처: 4단계 결과_요약.md 1절 · T04a_시험지표_2024.csv(전체·D1·보정·포착20) · 시험 건수 T01a_분할_표본.csv.", EV['perfSrc'])
cmp('B 근거 탭', '기준선 글자', True, f'관측 확대율 {int_txt(BK)} / {int_txt(BN)} = {pct1(BASE_R)}(측정값' in EV['srcDate'])
# SHA 표
src_items = [EV['src'][i:i + 2] for i in range(0, len(EV['src']), 2)]
D = embedded_data()
for (nm, sha), s in zip(src_items, D['meta']['sources']):
    cmp('B 근거 탭', f'SHA 표 {s["이름"]}', (s['이름'], sha256(BASE / s['경로'])[:12]), (nm[0], sha[0]))
cmp('B 근거 탭', 'SHA 표 개수', 12, len(src_items))
# 바닥 고정 문구
FIX = ["분모는 화재 건수다. 결과는 '화재가 났을 때 번질 가능성'과의 연관이며 원인이 아니다.", '개별 건물이 아니라 유형 단위다.', '지역 기록 관행 차이가 섞일 수 있다.']
for vpn in vp_names:
    for tk in ('texts_initial', 'texts_yuseong', 'texts_scenario', 'texts_evidence'):
        body = R['viewports'][vpn][tk]['body']
        for f in FIX:
            cmp('B 고정 문구(모든 탭·뷰포트)', f'{vpn} {tk} {f[:10]}', True, f in body)

# ---------------------------------------------------------------- 결과
summary = {g: {'n': v['n'], 'bad': v['bad'], 'maxdiff': v['maxdiff'], 'ex': v['ex']} for g, v in G.items()}
json.dump(summary, open(OUT / 'check2_summary.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1, default=str)
for g, v in G.items():
    print(f'{g:26s} 대조 {v["n"]:6d}  불일치 {v["bad"]:4d}  최대 차이 {v["maxdiff"]:.3g}')
    for ex in v['ex'][:6]:
        print('    예:', str(ex)[:300])
print('합계', sum(v['n'] for v in G.values()), '불일치', sum(v['bad'] for v in G.values()))
print('GMAX', GMAX, 'LO/HI', LO, HI)
