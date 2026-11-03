# 1. 자료 대조: HTML에 넣은 JSON = 근거 파일 (독립 코드)
#    + 근거 파일끼리의 독립 재계산(V2b <- V3 M1 계수 + V2 학습 분포, V4 평균 확률 <- V2 유성구 건수 등)
import json, math, sys, itertools
from collections import defaultdict
sys.dont_write_bytecode = True
from common import *

D = embedded_data()
G = defaultdict(lambda: {'n': 0, 'bad': 0, 'maxdiff': 0.0, 'ex': []})


def cmp(group, item, exp, got, tol=0.0):
    g = G[group]
    g['n'] += 1
    ok = True
    diff = 0.0
    if isinstance(exp, (int, float)) and not isinstance(exp, bool) and isinstance(got, (int, float)) and not isinstance(got, bool):
        diff = abs(float(exp) - float(got))
        ok = diff <= tol
        g['maxdiff'] = max(g['maxdiff'], diff)
    else:
        ok = (exp == got)
    if not ok:
        g['bad'] += 1
        if len(g['ex']) < 10:
            g['ex'].append((item, exp, got, diff))
    return ok


# ---------------------------------------------------------------- SHA·메타
V0 = json.loads((ML / '설정/V0_화면용_자료_목록.json').read_text(encoding='utf-8'))
cmp('M SHA·메타', 'V0_SHA256', sha256(ML / '설정/V0_화면용_자료_목록.json'), D['meta']['V0_SHA256'])
cmp('M SHA·메타', 'V0_작성', V0['작성'], D['meta']['V0_작성'])
for k in ('예측대상', '확률보정', '최종M1'):
    cmp('M SHA·메타', k, V0[k], D['meta'][k])
for s in D['meta']['sources']:
    p = BASE / s['경로']
    cmp('M SHA·메타', s['이름'] + ' SHA', sha256(p), s['SHA256'])
    if p.suffix == '.csv':
        _, rows = read_csv_dicts(p)
        cmp('M SHA·메타', s['이름'] + ' 행수', len(rows), s['행수'])
    if s['이름'] in V0['파일']:
        cmp('M SHA·메타', s['이름'] + ' V0 SHA', V0['파일'][s['이름']]['SHA256'], s['SHA256'])
cmp('M SHA·메타', 'V0 파일 수 = sources 중 V0', len(V0['파일']), sum(1 for s in D['meta']['sources'] if s['대조'].startswith('V0')))

# ---------------------------------------------------------------- V2b (378 x 18)
v2b_hdr, v2b_src = read_csv_dicts(ML / '결과_표/V2b_M1_층수3구간_예측확률.csv')
cols = D['v2b']['cols']
cmp('A1 V2b', '열 목록', [c for c in v2b_hdr if c not in ('주의', '가중 기준')], cols)
emb = {(r[0], r[1], r[2], r[3]): r for r in D['v2b']['rows']}
cmp('A1 V2b', '행 수', len(v2b_src), len(D['v2b']['rows']))
cmp('A1 V2b', '키 중복 없음', len(D['v2b']['rows']), len(emb))
for s in v2b_src:
    k = (s['주거유형'], s['층수3'], s['구조군'], s['지하층'])
    e = emb.get(k)
    if e is None:
        cmp('A1 V2b', str(k), 'present', 'missing')
        continue
    for i, c in enumerate(cols):
        sv = s[c]
        if c in ('주거유형', '층수3', '구조군', '지하층', '점수표 등급'):
            cmp('A1 V2b', f'{k} {c}', sv, e[i])
        elif c == '외삽 표시':
            cmp('A1 V2b', f'{k} {c}', sv if sv != '' else None, e[i])
        else:
            cmp('A1 V2b', f'{k} {c}', num(sv), e[i])
cmp('A1 V2b', '가중기준', sorted({s['가중 기준'] for s in v2b_src}), [D['v2b']['가중기준']])

# ---------------------------------------------------------------- V4 (17 x 22)
v4_hdr, v4_src = read_csv_dicts(ML / '결과_표/V4_유성구_유형별_우선순위.csv')
vcols = D['v4']['cols']
cmp('A2 V4', '열 목록', [c for c in v4_hdr if c != '주의'], vcols)
cmp('A2 V4', '행 수', len(v4_src), len(D['v4']['rows']))
cmp('A2 V4', '주의', sorted({s['주의'] for s in v4_src}), [D['v4']['주의']])
embv = {(r[0], r[1], r[2]): r for r in D['v4']['rows']}
for s in v4_src:
    k = (s['구조군'], s['층수3'], s['주거유형'])
    e = embv[k]
    for i, c in enumerate(vcols):
        sv = s[c]
        if c in ('구조군', '층수3', '주거유형', '점수표 등급', '비고'):
            cmp('A2 V4', f'{k} {c}', sv, e[i])
        else:
            cmp('A2 V4', f'{k} {c}', num(sv), e[i])

# ---------------------------------------------------------------- V1
V1 = json.loads((ML / '설정/V1_M1점수표.json').read_text(encoding='utf-8'))
v1 = D['v1']
cmp('A3 V1', '점수', V1['점수'], v1['점수'])
cmp('A3 V1', '점수 순서(층수3)', list(V1['점수']['층수3']), list(v1['점수']['층수3']))
cmp('A3 V1', 'ab 주', V1['총점→확률']['주(2023 검증 연도 보정)'], v1['ab'])
cmp('A3 V1', 'ab 학습', V1['총점→확률']['학습 적합(2021–22)'], v1['ab_학습'])
cmp('A3 V1', '식', V1['총점→확률']['식'], v1['식'])
cmp('A3 V1', '1점', V1['1점'], v1['1점'])
cmp('A3 V1', '기준범주', V1['기준범주(계수 0)'], v1['기준범주'])
cmp('A3 V1', '변수', V1['변수'], v1['변수'])
cmp('A3 V1', '설명', V1['설명'], v1['설명'])
cmp('A3 V1', '학습자료', V1['학습자료'], v1['학습자료'])
cmp('A3 V1', '위험등급 원문', V1['위험등급'], v1['위험등급_원문'])
# 등급 경계를 원문에서 직접 해석
want_g = [('낮음', 0.0, 0.10), ('보통', 0.10, 0.25), ('높음', 0.25, 0.50), ('매우 높음', 0.50, None)]
for (nm, lo, hi), g in zip(want_g, v1['위험등급']):
    cmp('A3 V1', f'등급 {nm}', (nm, lo, hi), (g['등급'], g['하한'], g['상한']))
for fn, key in (('V1_M1점수표_범주별점수.csv', '범주별'), ('V1_M1점수표_점수별확률.csv', '점수별')):
    hdr, src = read_csv_dicts(ML / '결과_표' / fn)
    cmp('A3 V1', key + ' 열', hdr, v1[key]['cols'])
    cmp('A3 V1', key + ' 행 수', len(src), len(v1[key]['rows']))
    for s, e in zip(src, v1[key]['rows']):
        for i, c in enumerate(hdr):
            sv = s[c]
            v = num(sv) if c not in ('변수', '범주', '기준 범주', '위험 등급') else sv
            cmp('A3 V1', f'{key} {s[hdr[0]]} {c}', v, e[i])
# 점수 = 범주별점수 CSV의 점수 열
hdr, src = read_csv_dicts(ML / '결과_표/V1_M1점수표_범주별점수.csv')
for s in src:
    cmp('A3 V1', f'CSV 점수 {s["변수"]} {s["범주"]}', int(s['점수']), V1['점수'][s['변수']][s['범주']])

# ---------------------------------------------------------------- T33 / T33c
keep33 = ['정보시점', '변수', '범주', '기준', '판정 모형', 'OR', 'OR_하한', 'OR_상한', '표준화 위험차(%p)', '위험차_하한', '위험차_상한', '등급']
hdr, src = read_csv_dicts(ST3 / '결과_표/T33_최종요인목록.csv')
cmp('A4 T33', '열', keep33, D['t33']['cols'])
cmp('A4 T33', '행 수', len(src), len(D['t33']['rows']))
for s, e in zip(src, D['t33']['rows']):
    for i, c in enumerate(keep33):
        v = s[c] if c in ('정보시점', '변수', '범주', '기준', '판정 모형', '등급') else num(s[c])
        cmp('A4 T33', f'{s["변수"]}|{s["범주"]} {c}', v, e[i])
keep33c = ['변수', '범주', 'OR', 'OR_하한', 'OR_상한', '조정 위험차(%p)', '위험차_하한', '위험차_상한', '실질 크기 충족']
hdr, src = read_csv_dicts(ST3 / '결과_표/T33c_A보충요인.csv')
cmp('A4 T33', 'T33c 열', keep33c, D['t33c']['cols'])
for s, e in zip(src, D['t33c']['rows']):
    for i, c in enumerate(keep33c):
        if c in ('변수', '범주'):
            v = s[c]
        elif c == '실질 크기 충족':
            v = (s[c] == 'True')
        else:
            v = num(s[c])
        cmp('A4 T33', f'T33c {s["범주"]} {c}', v, e[i])

# ---------------------------------------------------------------- V3 M2 / M1
M2 = json.loads((ML / '설정/V3_M2_로지스틱계수.json').read_text(encoding='utf-8'))
for k, v in D['m2'].items():
    cmp('A5 V3', f'M2 {k}', M2[k], v)
for var, d in M2['계수'].items():
    for cat, c in d.items():
        cmp('A5 V3', f'M2 계수 {var} {cat}', c, D['m2']['계수'][var][cat])
M1 = json.loads((ML / '설정/V3_M1_로지스틱계수.json').read_text(encoding='utf-8'))
for k in ('모형', '알고리즘', '학습자료'):
    cmp('A5 V3', f'M1 {k}', M1[k], D['m1'][k])
cmp('A5 V3', '범주 주거유형(순서)', M1['범주']['주거유형'], D['categories']['주거유형'])
cmp('A5 V3', '범주 구조군(순서)', M1['범주']['구조군'], D['categories']['구조군'])
cmp('A5 V3', '범주 층수3(순서)', list(V1['점수']['층수3']), D['categories']['층수3'])
cmp('A5 V3', '범주 지하층', ['없음', '있음', '모름'], D['categories']['지하층'])
for k in ('주거유형', '구조군', '지하층'):
    cmp('A5 V3', f'범주정의 {k}', M1['범주정의'][k], D['category_def'][k])
cmp('A5 V3', 'labels 기타', '기타 주택·비닐하우스·컨테이너·기숙사', D['labels']['기타'])

# ---------------------------------------------------------------- 성능·기준선·합계
hdr, t04 = read_csv_dicts(ML / '결과_표/T04a_시험지표_2024.csv')
def t04row(model):
    r = [x for x in t04 if x['시험자료'] == '전체' and x['표본'] == 'D1' and x['확률'] == '보정' and x['모형'] == model and x['지표'] == '포착20']
    assert len(r) == 1
    return {'값': float(r[0]['값']), '하한': float(r[0]['하한']), '상한': float(r[0]['상한'])}
cmp('A6 성능·기준선', 'perf M1', t04row('D1/M1/logit'), D['perf']['M1'])
cmp('A6 성능·기준선', 'perf M0', t04row('D1/M0/m0'), D['perf']['M0'])
cmp('A6 성능·기준선', 'perf M1 표시 47.7', '47.7', js_fixed(t04row('D1/M1/logit')['값'] * 100, 1))
cmp('A6 성능·기준선', 'perf M0 표시 39.3', '39.3', js_fixed(t04row('D1/M0/m0')['값'] * 100, 1))
# 결과_요약 1절 표의 0.477/0.393과 같은지
hdr, t01 = read_csv_dicts(ML / '결과_표/T01a_분할_표본.csv')
T01 = {(r['분할'], r['부분']): r for r in t01}
cmp('A6 성능·기준선', 'perf 시험 화재', int(T01[('a_D1', '시험')]['화재']), D['perf']['시험']['화재'])
cmp('A6 성능·기준선', 'perf 시험 번진', int(T01[('a_D1', '시험')]['번진 화재']), D['perf']['시험']['번진'])
n_all = sum(int(T01[('a_D1', p)]['화재']) for p in ('학습', '검증', '시험'))
k_all = sum(int(T01[('a_D1', p)]['번진 화재']) for p in ('학습', '검증', '시험'))
cmp('A6 성능·기준선', '기준선 화재', n_all, D['baseline']['화재'])
cmp('A6 성능·기준선', '기준선 번진', k_all, D['baseline']['번진'])
cmp('A6 성능·기준선', '기준선 비율', k_all / n_all, D['baseline']['비율'])
# c_C1(2021–24 학습, 대전 포함) - 대전 = 같은 값인지 (다른 경로 검산)
cmp('A6 성능·기준선', '기준선 화재(c_C1-대전)', int(T01[('c_C1', '학습')]['화재']) - int(T01[('a_D1', '대전')]['화재']), n_all)
cmp('A6 성능·기준선', '기준선 번진(c_C1-대전)', int(T01[('c_C1', '학습')]['번진 화재']) - int(T01[('a_D1', '대전')]['번진 화재']), k_all)
mo = [s for s in v2b_src if s['지하층'] == '모름']
def ssum(rows, c):
    return sum(int(s[c]) for s in rows)
cmp('A6 성능·기준선', 'totals 학습', [int(T01[('a_D1', '학습')]['화재']), int(T01[('a_D1', '학습')]['번진 화재'])], D['totals']['학습'])
cmp('A6 성능·기준선', 'totals 전국', [n_all, k_all], D['totals']['전국'])
cmp('A6 성능·기준선', 'totals 대전', [int(T01[('a_D1', '대전')]['화재']), int(T01[('a_D1', '대전')]['번진 화재'])], D['totals']['대전'])
cmp('A6 성능·기준선', 'totals 유성구', [sum(int(s['유성구 화재(2021–2024)']) for s in v4_src), sum(int(s['관측 번진 화재']) for s in v4_src)], D['totals']['유성구'])
cmp('A6 성능·기준선', 'V2b 모름 전국 합 = T01a', [n_all, k_all], [ssum(mo, '전국 2021–24(대전 제외) 건수'), ssum(mo, '전국 2021–24(대전 제외) 번진 건수')])

# ---------------------------------------------------------------- B0 근거 파일끼리의 독립 재계산
v2_hdr, v2 = read_csv_dicts(ML / '결과_표/V2_M1_범주조합별_예측확률.csv')
F3 = lambda f9: '1층' if f9 == '1층' else ('2~5층' if f9 in ('2층', '3층', '4층', '5층') else '6층 이상')
# (a) V2의 9구간 확률 = V3 M1 계수 식
a, b = M1['확률보정(2023 검증 연도 Platt)']['a'], M1['확률보정(2023 검증 연도 Platt)']['b']
def m1_z(t, f9, s, bs):
    C = M1['계수']
    return M1['절편'] + C['주거유형'][t] + C['층수9'][f9] + C['구조군'][s] + C['지하층'][bs]
for r in v2:
    z = m1_z(r['주거유형'], r['층수 범주(9구간)'], r['구조군'], r['지하층'])
    cmp('B0 근거 재계산', 'V2 보정확률=V3 M1 식', sigmoid(a + b * z), float(r['예측확률_최종M1(2023 보정)']), 1e-12)
    cmp('B0 근거 재계산', 'V2 원확률=V3 M1 식', sigmoid(z), float(r['예측확률_최종M1(원)']), 1e-12)
# (b) V2b 확률 = V2 9구간 확률을 학습 분포(같은 주거유형·층수3)로 가중 평균
cnt9 = defaultdict(int)   # (t, f3, f9) 학습 건수
cntb = defaultdict(int)   # (t, f3, base) 학습 건수
for r in v2:
    t, f9, s, bs = r['주거유형'], r['층수 범주(9구간)'], r['구조군'], r['지하층']
    n = int(r['학습(2021–22 전국, 대전 제외) 건수'])
    cnt9[(t, F3(f9), f9)] += n
    cntb[(t, F3(f9), bs)] += n
P2 = {(r['주거유형'], r['층수 범주(9구간)'], r['구조군'], r['지하층']): (float(r['예측확률_최종M1(2023 보정)']), float(r['예측확률_최종M1(원)'])) for r in v2}
F9 = M1['범주']['층수9']
BS = ['없음', '있음', '미상']
recomp_v2b = {}
for s in v2b_src:
    t, f3, st, lab = s['주거유형'], s['층수3'], s['구조군'], s['지하층']
    f9s = [f for f in F9 if F3(f) == f3]
    n9 = sum(cnt9[(t, f3, f)] for f in f9s)
    assert n9 >= 10, (t, f3)  # 모든 칸이 '같은 주거유형·층수3' 가중
    w9 = {f: cnt9[(t, f3, f)] / n9 for f in f9s}
    nb = sum(cntb[(t, f3, x)] for x in BS)
    wb = {x: cntb[(t, f3, x)] / nb for x in BS}
    pb = {x: sum(w9[f] * P2[(t, f, st, x)][0] for f in f9s) for x in BS}
    pr = {x: sum(w9[f] * P2[(t, f, st, x)][1] for f in f9s) for x in BS}
    if lab == '모름':
        p = sum(wb[x] * pb[x] for x in BS); p0 = sum(wb[x] * pr[x] for x in BS)
    else:
        p, p0 = pb[lab], pr[lab]
    recomp_v2b[(t, f3, st, lab)] = p
    cmp('B0 근거 재계산', f'V2b 보정확률 재계산 {t}|{f3}|{st}|{lab}', p, float(s['예측확률_최종M1(2023 보정)']), 1e-12)
    cmp('B0 근거 재계산', f'V2b 원확률 재계산 {t}|{f3}|{st}|{lab}', p0, float(s['예측확률_최종M1(원)']), 1e-12)
# (c) V2b 건수 = V2 건수 합(층수9 -> 층수3, '모름' = 없음+있음+미상)
cntcols = ['학습(2021–22 전국, 대전 제외) 건수', '학습(2021–22 전국, 대전 제외) 번진 건수', '전국 2021–24(대전 제외) 건수',
           '전국 2021–24(대전 제외) 번진 건수', '대전 2021–24 건수', '대전 2021–24 번진 건수', '유성구 2021–24 건수', '유성구 2021–24 번진 건수']
agg = defaultdict(lambda: defaultdict(int))
for r in v2:
    k3 = (r['주거유형'], F3(r['층수 범주(9구간)']), r['구조군'])
    for c in cntcols:
        agg[k3 + (r['지하층'],)][c] += int(r[c])
        agg[k3 + ('모름',)][c] += int(r[c])
for s in v2b_src:
    k = (s['주거유형'], s['층수3'], s['구조군'], s['지하층'])
    for c in cntcols:
        cmp('B0 근거 재계산', f'V2b 건수 = V2 합 {k} {c}', agg[k][c], int(s[c]))
    n = int(s['학습(2021–22 전국, 대전 제외) 건수'])
    flag = '학습 자료 없음(외삽)' if n == 0 else ('드묾(학습 10건 미만)' if n < 10 else '')
    cmp('B0 근거 재계산', f'V2b 외삽 표시 규칙 {k}', flag, s['외삽 표시'])
    tot = V1['점수']['구조군'][s['구조군']] + V1['점수']['층수3'][s['층수3']] + V1['점수']['주거유형'][s['주거유형']]
    cmp('B0 근거 재계산', f'V2b 점수표 총점 {k}', tot, int(s['점수표 총점']))
    ab = V1['총점→확률']['주(2023 검증 연도 보정)']
    ps = sigmoid(ab['a'] + ab['b'] * tot)
    cmp('B0 근거 재계산', f'V2b 점수표 확률 {k}', ps, float(s['점수표 예측확률(2023 보정)']), 1e-15)
    gr = '낮음' if ps < 0.10 else ('보통' if ps < 0.25 else ('높음' if ps < 0.50 else '매우 높음'))
    cmp('B0 근거 재계산', f'V2b 점수표 등급 {k}', gr, s['점수표 등급'])
# V1 점수별확률 = 식
hdr, s2 = read_csv_dicts(ML / '결과_표/V1_M1점수표_점수별확률.csv')
for r in s2:
    t_ = int(r['총점']); ab = V1['총점→확률']['주(2023 검증 연도 보정)']; abl = V1['총점→확률']['학습 적합(2021–22)']
    cmp('B0 근거 재계산', f'V1 점수별 {t_} 주', sigmoid(ab['a'] + ab['b'] * t_), float(r['예측 확대 확률(2023 보정, 주)']), 1e-15)
    cmp('B0 근거 재계산', f'V1 점수별 {t_} 학습', sigmoid(abl['a'] + abl['b'] * t_), float(r['예측 확대 확률(학습 적합)']), 1e-15)
# (d) V4 평균 예측 확률 = V2 유성구 건수로 가중 평균한 9구간 확률 / E = n x 평균 / 순위
ysn = defaultdict(int); ysp = defaultdict(float); ysk = defaultdict(int)
for r in v2:
    n = int(r['유성구 2021–24 건수'])
    if n:
        k3 = (r['구조군'], F3(r['층수 범주(9구간)']), r['주거유형'])
        ysn[k3] += n; ysk[k3] += int(r['유성구 2021–24 번진 건수']); ysp[k3] += n * float(r['예측확률_최종M1(2023 보정)'])
cmp('B0 근거 재계산', 'V4 칸 수 = V2 유성구 칸 수', len(v4_src), len(ysn))
E = {}; MP = {}
for s in v4_src:
    k = (s['구조군'], s['층수3'], s['주거유형'])
    cmp('B0 근거 재계산', f'V4 화재 수 {k}', ysn[k], int(s['유성구 화재(2021–2024)']))
    cmp('B0 근거 재계산', f'V4 번진 {k}', ysk[k], int(s['관측 번진 화재']))
    cmp('B0 근거 재계산', f'V4 평균 예측 {k}', ysp[k] / ysn[k], float(s['평균 예측 확대 확률(전국 M1, 2023 보정)']), 1e-12)
    cmp('B0 근거 재계산', f'V4 E {k}', ysp[k], float(s['기대 확대 건수(전국 기준)']), 1e-9)
    E[k] = float(s['기대 확대 건수(전국 기준)']); MP[k] = float(s['평균 예측 확대 확률(전국 M1, 2023 보정)'])
    tot = V1['점수']['구조군'][k[0]] + V1['점수']['층수3'][k[1]] + V1['점수']['주거유형'][k[2]]
    cmp('B0 근거 재계산', f'V4 점수표 총점 {k}', tot, int(s['점수표 총점']))
    # 대전 보정 E: 보정 확률의 로짓에 대전 절편·기울기(T07c, 2023 보정 행)를 적용
dj = [r for r in read_csv_dicts(ML / '결과_표/T07c_대전_보정절편기울기.csv')[1] if r['모형'].startswith('M1·로지스틱') and r['확률'] == '2023 보정'][0]
al, be = float(dj['보정절편']), float(dj['보정기울기'])
edj = defaultdict(float)
for r in v2:
    n = int(r['유성구 2021–24 건수'])
    if n:
        k3 = (r['구조군'], F3(r['층수 범주(9구간)']), r['주거유형'])
        p = float(r['예측확률_최종M1(2023 보정)'])
        edj[k3] += n * sigmoid(logit(p) + al)   # 절편만 옮김(기울기 1 고정, 칼리브레이션 인 더 라지)
for s in v4_src:
    k = (s['구조군'], s['층수3'], s['주거유형'])
    cmp('B0 근거 재계산', f'V4 대전 보정 E {k}', edj[k], float(s['기대 확대 건수(대전 보정, 참고·표본 안 값)']), 1e-9)
rank_b = {k: i + 1 for i, k in enumerate(sorted(E, key=lambda k: -E[k]))}
for s in v4_src:
    k = (s['구조군'], s['층수3'], s['주거유형'])
    cmp('B0 근거 재계산', f'V4 부담 순위 {k}', rank_b[k], int(s['부담 순위(기대 확대 건수)']))
    cmp('B0 근거 재계산', f'V4 건당 위험 순위 {k}', 1 + sum(1 for x in MP.values() if x > MP[k]), int(s['건당 위험 순위(평균 예측 확률)']))
cmp('B0 근거 재계산', 'V4 E 합 표시', '35.4', js_fixed(sum(E.values()), 1))
cmp('B0 근거 재계산', 'V4 대전보정 E 합 표시', '29.2', js_fixed(sum(float(s['기대 확대 건수(대전 보정, 참고·표본 안 값)']) for s in v4_src), 1))

# ---------------------------------------------------------------- 결과 저장
summary = {g: {'n': v['n'], 'bad': v['bad'], 'maxdiff': v['maxdiff'], 'ex': v['ex']} for g, v in G.items()}
json.dump(summary, open(OUT / 'check1_summary.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1, default=str)
tot_n = sum(v['n'] for v in G.values()); tot_bad = sum(v['bad'] for v in G.values())
for g, v in G.items():
    print(f'{g:22s} 대조 {v["n"]:6d}  불일치 {v["bad"]:4d}  최대 차이 {v["maxdiff"]:.3g}')
    for ex in v['ex'][:5]:
        print('    예:', ex)
print('합계', tot_n, '불일치', tot_bad)
