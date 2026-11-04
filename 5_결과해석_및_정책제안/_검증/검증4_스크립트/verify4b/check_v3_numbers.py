# -*- coding: utf-8 -*-
"""검증 ⓑ(verify4b): 제안서 v3에서 v2 대비 바뀌거나 새로 들어간 문장·표의 수치를 원 자료와 대조한다.
읽기만 한다. 출력은 이 스크립트 폴더의 check_v3_numbers_result.csv.
실행: PYTHONDONTWRITEBYTECODE=1 /home/junseong/work/빅데이터_경진대회/.venv/bin/python -I check_v3_numbers.py
"""
import re, csv, sys
from pathlib import Path
import pandas as pd

BASE = Path('/home/junseong/work/빅데이터_경진대회/경진대회_메인')
OUT = Path(__file__).resolve().parent / 'check_v3_numbers_result.csv'
md = (BASE / '000_평가제안서/평가제안서_20261104.md').read_text(encoding='utf-8').split('\n')
L = lambda n: md[n - 1]

agg = pd.read_csv(BASE / '5_결과해석_및_정책제안/정책제안/_build/대전_집계_결과.csv')
A = {r['항목']: (r['값'], r['정의·조건']) for _, r in agg.iterrows()}
cell = pd.read_csv(BASE / '5_결과해석_및_정책제안/정책제안/_build/대전_유성구_칸별.csv')
T4 = BASE / '4_머신러닝/결과_표'
T3 = BASE / '3_상관관계_및_통계_분석/결과_표'
t33 = pd.read_csv(T3 / 'T33_최종요인목록.csv')
t10 = pd.read_csv(T3 / 'T10_오즈비_조정전후.csv')
t22 = pd.read_csv(T3 / 'T22_사후정보_층화분석.csv')
t04a = pd.read_csv(T4 / 'T04a_시험지표_2024.csv')
t04e = pd.read_csv(T4 / 'T04e_주거유형별_성능_2024.csv')
t05i = pd.read_csv(T4 / 'T05i_점수표_시험평가_2024.csv')
t07b = pd.read_csv(T4 / 'T07b_대전_OE.csv')
v1s = pd.read_csv(T4 / 'V1_M1점수표_범주별점수.csv')
v1p = pd.read_csv(T4 / 'V1_M1점수표_점수별확률.csv')
v4 = pd.read_csv(T4 / 'V4_유성구_유형별_우선순위.csv')
t19b = pd.read_csv(BASE / '2_EDA/결과_표/T19b_시도별_자탐기록률.csv')
readme1 = (BASE / '1_데이터_전처리/README.md').read_text(encoding='utf-8')
summ4 = (BASE / '4_머신러닝/결과_요약.md').read_text(encoding='utf-8')
proto = (BASE / '5_결과해석_및_정책제안/분석시스템_시제품/README.md').read_text(encoding='utf-8')
st3 = Path(sys.argv[1]).read_text(encoding='utf-8') if len(sys.argv) > 1 else ''

rows = []
def chk(line, claim, expected, source, note=''):
    present = claim in L(line)
    ok = present and (str(expected) == claim or expected is True)
    rows.append(dict(줄=line, 본문표기=claim, 원자료값=expected, 일치='예' if ok else '아니오',
                     본문에있음='예' if present else '아니오', 출처=source, 비고=note))

pct = lambda x, d=1: f"{x*100:.{d}f}%"
f1 = lambda x: f"{x:.1f}"; f2 = lambda x: f"{x:.2f}"; f3 = lambda x: f"{x:.3f}"
def g(k): return float(A[k][0])

# --- 대전 집계(대전_집계_결과.csv)
n_dj, o_dj = int(g('대전 화재 수')), int(g('대전 번진 화재 수'))
chk(38, '1,142건', f"{n_dj:,}건", '대전_집계_결과.csv 대전 화재 수')
chk(38, '16%', f"{g('대전 7점 이상 화재 수')/n_dj*100:.0f}%", '대전_집계_결과.csv 183/1142')
chk(38, '40%', f"{g('대전 번진 화재 중 7점 이상 유형 비중')*100:.0f}%", '대전_집계_결과.csv 62/155')
chk(38, '155건 중 62건', f"{o_dj}건 중 {int(g('대전 7점 이상 번진 화재 수'))}건", '대전_집계_결과.csv')
chk(38, '10%', f"{g('유성구 7점 이상 화재 수')/g('유성구 화재 수')*100:.0f}%", '대전_집계_결과.csv 25/242')
chk(38, '79%', f"{g('유성구 철근콘크리트 다가구(2~5층)·아파트(6층 이상) 화재 비중')*100:.0f}%", '대전_집계_결과.csv 191/242')
chk(31, '22건', f"{int(g('유성구 번진 화재 수'))}건", '대전_집계_결과.csv 유성구 번진')
chk(120, '1,142건', f"{n_dj:,}건", '대전_집계_결과.csv')
chk(120, '번진 155건', f"번진 {o_dj}건", '대전_집계_결과.csv')
chk(120, '0.83배', f"{g('대전 관측/기대'):.2f}배", '대전_집계_결과.csv 0.828')
chk(120, '(0.82)', f"({g('대전 7점 이상 관측/기대'):.2f})", '대전_집계_결과.csv')
chk(120, '(0.83)', f"({g('대전 7점 미만 관측/기대'):.2f})", '대전_집계_결과.csv')
chk(138, '0.83(7점 이상 0.82, 7점 미만 0.83)', f"{g('대전 관측/기대'):.2f}(7점 이상 {g('대전 7점 이상 관측/기대'):.2f}, 7점 미만 {g('대전 7점 미만 관측/기대'):.2f})", '대전_집계_결과.csv')
chk(138, '34칸', f"{len(cell)}칸", '대전_유성구_칸별.csv 행 수')
chk(140, '16%(183건)', f"{g('대전 7점 이상 화재 수')/n_dj*100:.0f}%({int(g('대전 7점 이상 화재 수'))}건)", '대전_집계_결과.csv')
ci = re.findall(r'([\d.]+)%~([\d.]+)%', A['대전 번진 화재 중 7점 이상 유형 비중'][1])[0]
chk(140, '40%(62건, 95% CI 32~48%)', f"{g('대전 번진 화재 중 7점 이상 유형 비중')*100:.0f}%({int(g('대전 7점 이상 번진 화재 수'))}건, 95% CI {float(ci[0]):.0f}~{float(ci[1]):.0f}%)", '대전_집계_결과.csv 정확 이항')
r_hi = g('대전 7점 이상 번진 화재 수')/g('대전 7점 이상 화재 수'); r_lo = g('대전 7점 미만 번진 화재 수')/g('대전 7점 미만 화재 수')
chk(140, '33.9%', pct(r_hi), '대전_집계_결과.csv 62/183')
chk(140, '9.7%', pct(r_lo), '대전_집계_결과.csv 93/959')
chk(140, '약 3.5배', f"약 {r_hi/r_lo:.1f}배", '62/183 ÷ 93/959', f"{r_hi/r_lo:.3f}")
chk(140, '38%', f"{g('대전(유성구 외) 번진 화재 중 7점 이상 유형 비중')*100:.0f}%", '대전_집계_결과.csv 51/133')
chk(140, '22건 중 11건', f"{int(g('유성구 번진 화재 수'))}건 중 {int(g('유성구 7점 이상 번진 화재 수'))}건", '대전_집계_결과.csv')
chk(141, '10%(25건)', f"{g('유성구 7점 이상 화재 수')/g('유성구 화재 수')*100:.0f}%({int(g('유성구 7점 이상 화재 수'))}건)", '대전_집계_결과.csv')
chk(141, '18%', f"{g('대전(유성구 외) 7점 이상 화재 수')/g('대전(유성구 외) 화재 수')*100:.0f}%", '대전_집계_결과.csv 158/900')
chk(141, '79%', f"{g('유성구 철근콘크리트 다가구(2~5층)·아파트(6층 이상) 화재 비중')*100:.0f}%", '대전_집계_결과.csv')
chk(141, '61%', f"{g('대전(유성구 외) 철근콘크리트 다가구(2~5층)·아파트(6층 이상) 화재 비중')*100:.0f}%", '대전_집계_결과.csv 549/900')
c = cell.set_index(['구조군', '층수3', '주거유형'])
dg = c.loc[('철근콘크리트계', '2~5층', '다가구·다중')]; ap = c.loc[('철근콘크리트계', '6층 이상', '아파트')]
chk(141, '11.9%, 9.5%', f"{pct(dg['대전_건당위험(평균 예측)'])}, {pct(ap['대전_건당위험(평균 예측)'])}", '대전_유성구_칸별.csv')
chk(141, '6.7%, 3.9%', f"{pct(dg['유성구_번진']/dg['유성구_화재'])}, {pct(ap['유성구_번진']/ap['유성구_화재'])}", '대전_유성구_칸별.csv 6/89, 4/102')
chk(142, '연 2.75건', f"연 {g('유성구 7점 이상 번진 화재 연 건수'):.2f}건", '대전_집계_결과.csv 11/4')
chk(163, '연 2.75건', f"연 {g('유성구 7점 이상 번진 화재 연 건수'):.2f}건", '대전_집계_결과.csv')
chk(163, '0.24', f2(g('유성구 검정력 2년')), '대전_집계_결과.csv 유성구 검정력 2년')
chk(163, '연 15.5건', f"연 {g('대전 7점 이상 번진 화재 연 건수'):.1f}건", '대전_집계_결과.csv 62/4')
chk(163, '1년 0.63', f"1년 {g('대전 검정력 1년'):.2f}", '대전_집계_결과.csv')
chk(163, '2년 0.93', f"2년 {g('대전 검정력 2년'):.2f}", '대전_집계_결과.csv')
chk(155, '화재의 16%', f"화재의 {g('대전 7점 이상 화재 수')/n_dj*100:.0f}%", '대전_집계_결과.csv')
chk(155, '번진 화재의 40%(62/155)', f"번진 화재의 {g('대전 번진 화재 중 7점 이상 유형 비중')*100:.0f}%({int(g('대전 7점 이상 번진 화재 수'))}/{o_dj})", '대전_집계_결과.csv')
chk(157, '유성구 화재의 79%', f"유성구 화재의 {g('유성구 철근콘크리트 다가구(2~5층)·아파트(6층 이상) 화재 비중')*100:.0f}%", '대전_집계_결과.csv')
chk(157, '대전 평균 예측 9.5~11.9%', f"대전 평균 예측 {ap['대전_건당위험(평균 예측)']*100:.1f}~{dg['대전_건당위험(평균 예측)']*100:.1f}%", '대전_유성구_칸별.csv')
chk(191, '0.83배', f"{g('대전 관측/기대'):.2f}배", '대전_집계_결과.csv')

# --- 표 3 (대전_유성구_칸별.csv)
tab3 = [(126, '철근콘크리트계', '2~5층', '다가구·다중'), (127, '철근콘크리트계', '6층 이상', '아파트'),
        (128, '조적계', '1층', '단독'), (129, '조적계', '2~5층', '단독'), (130, '철근콘크리트계', '2~5층', '연립·다세대'),
        (131, '철근콘크리트계', '2~5층', '단독'), (132, '가설·경량', '1층', '기타'), (133, '기타·혼합', '1층', '단독'),
        (134, '철근콘크리트계', '1층', '단독')]
for ln, s, f, h in tab3:
    r = c.loc[(s, f, h)]
    cells = [x.strip() for x in L(ln).strip('|').split('|')]
    exp = [f"{s} · {f} · {h}", f"{int(r['점수표_총점'])}점", f"{int(r['대전_화재'])} ({int(r['대전_번진'])})",
           f"{int(r['유성구_화재'])} ({int(r['유성구_번진'])})", pct(r['대전_건당위험(평균 예측)']), f1(r['대전_E'])]
    for k, (got, e) in enumerate(zip(cells, exp)):
        if k == 0:
            continue
        # 한 칸에 수치가 2개인 열(화재(번진))은 2개로 센다
        nnum = 2 if '(' in e else 1
        for j in range(nnum):
            rows.append(dict(줄=ln, 본문표기=got, 원자료값=e, 일치='예' if got == e else '아니오', 본문에있음='예',
                             출처='대전_유성구_칸별.csv', 비고=f"{s}·{f}·{h} 열{k}" + (f" 값{j+1}" if nnum == 2 else '')))
# 합계·전체 행
hi7 = cell['점수표_총점'] >= 7
exp135 = ['7~15점', f"**{int(cell.loc[hi7,'대전_화재'].sum())} ({int(cell.loc[hi7,'대전_번진'].sum())})**",
          f"**{int(cell.loc[hi7,'유성구_화재'].sum())} ({int(cell.loc[hi7,'유성구_번진'].sum())})**", '—', f1(cell.loc[hi7, '대전_E'].sum())]
got135 = [x.strip() for x in L(135).strip('|').split('|')][1:]
for got, e in zip(got135, exp135):
    if e == '—':
        continue
    nnum = 2 if '(' in e else (2 if '~' in e else 1)
    for j in range(nnum):
        rows.append(dict(줄=135, 본문표기=got, 원자료값=e, 일치='예' if got == e else '아니오', 본문에있음='예', 출처='대전_유성구_칸별.csv(7점 이상 34칸 중 해당 칸 합)', 비고='합계 행'))
exp136 = [f"{int(cell['대전_화재'].sum()):,} ({int(cell['대전_번진'].sum())})", f"{int(cell['유성구_화재'].sum())} ({int(cell['유성구_번진'].sum())})", '—', f1(cell['대전_E'].sum())]
got136 = [x.strip() for x in L(136).strip('|').split('|')][2:]
for got, e in zip(got136, exp136):
    if e == '—':
        continue
    nnum = 2 if '(' in e else 1
    for j in range(nnum):
        rows.append(dict(줄=136, 본문표기=got, 원자료값=e, 일치='예' if got == e else '아니오', 본문에있음='예', 출처='대전_유성구_칸별.csv 합', 비고='전체 행'))

# 표 3 행 선택 규칙(대전 기대 상위 6칸 + 화재 5건 이상 칸 중 건당 위험 상위 3칸)
top6 = cell.sort_values('대전_E', ascending=False).head(6)
rest = cell[(cell['대전_화재'] >= 5) & (~cell.index.isin(top6.index))].sort_values('대전_건당위험(평균 예측)', ascending=False).head(3)
sel = set(map(tuple, pd.concat([top6, rest])[['구조군', '층수3', '주거유형']].values))
shown = set((s, f, h) for _, s, f, h in tab3)
rows.append(dict(줄=138, 본문표기='상위 6칸 + 화재 5건 이상 칸 중 건당 위험 상위 3칸', 원자료값='앞 6칸 제외 시 일치' if sel == shown else '불일치',
                 일치='예' if sel == shown else '아니오', 본문에있음='예', 출처='대전_유성구_칸별.csv',
                 비고='앞 6칸을 빼지 않으면 상위 3칸 중 하나(조적계·1층·단독)가 앞 6칸과 겹친다'))

# --- 3단계
t10d = t10[(t10['변수'] == '주거유형') & (t10['범주'] == '단독')].iloc[0]
chk(35, '7.12', f2(t10d['조정전 OR']), 'T10 단독 조정전 OR')
chk(35, '1.21', f2(t10d['M1 OR']), 'T10 단독 M1 OR')
chk(35, '0.99~1.46', f"{t10d['M1_하한']:.2f}~{t10d['M1_상한']:.2f}", 'T10 단독 M1 CI')
st = t33[t33['변수'] == '구조군']
chk(35, 'OR 1.76~3.08', f"OR {st['OR'].min():.2f}~{st['OR'].max():.2f}", 'T33 구조군 6개 M1 OR 범위')
chk(77, 'OR 1.76~3.08', f"OR {st['OR'].min():.2f}~{st['OR'].max():.2f}", 'T33 구조군 6개 M1 OR 범위')
chk(155, 'OR 1.76~3.08', f"OR {st['OR'].min():.2f}~{st['OR'].max():.2f}", 'T33')
chk(155, '6개 군 모두 강건', True if (len(st) == 6 and (st['등급'] == '강건').all()) else False, 'T33 구조군 등급')
yf = st.set_index('범주')['Y_far OR']
chk(77, '목조 OR 3.15', f"목조 OR {yf['목조계']:.2f}", 'T33 Y_far OR / 3단계 4.7절')
chk(77, '가설·경량 3.87', f"가설·경량 {yf['가설·경량']:.2f}", 'T33 Y_far OR / 3단계 4.7절')
rows.append(dict(줄=35, 본문표기='더 엄격한 기준(발화층 밖 확대)에서도 컸다', 원자료값=f"Y_far OR 범위 {yf.min():.2f}~{yf.max():.2f}(6개 모두 >1)",
                 일치='예' if (yf > 1).all() else '아니오', 본문에있음='예', 출처='T33 Y_far OR', 비고='구간은 T33에 없음(점추정만)'))
r22 = t22.iloc[0]
chk(36, '−15.1%p', f"−{abs(r22['조정 전 위험차(%p)']):.1f}%p", 'T22 자탐 기록 있음 조정 전')
chk(36, '+2.8%p', f"+{r22['MH 위험차(%p)']:.1f}%p", 'T22 MH 위험차')
chk(156, '−15.1%p', f"−{abs(r22['조정 전 위험차(%p)']):.1f}%p", 'T22')
chk(156, '+2.8%p', f"+{r22['MH 위험차(%p)']:.1f}%p", 'T22')
chk(156, '8.5~46.7%', f"{t19b['기록률(%)'].min():.1f}~{t19b['기록률(%)'].max():.1f}%", '2_EDA T19b 시도별 자탐 기록률')
t33i = t33.set_index(['변수', '범주'])
chk(155, 'OR 1.85', f"OR {t33i.loc[('시간대','0~5시'),'인명피해 있음']:.2f}", 'T33 0~5시 인명피해')
chk(155, '사망 2.68', f"사망 {t33i.loc[('시간대','0~5시'),'사망 있음']:.2f}", 'T33 0~5시 사망')
chk(155, 'OR 1.57', f"OR {t33i.loc[('발화요인','전기적 요인'),'OR']:.2f}", 'T33 전기적 요인')
chk(155, '1.59', f"{t33i.loc[('착화물','침구,직물류'),'OR']:.2f}", 'T33 침구·직물')
chk(157, '가구 2.09는 대체로 유지', f"가구 {t33i.loc[('착화물','가구'),'OR']:.2f}는 {t33i.loc[('착화물','가구'),'등급']}", 'T33 가구')

# --- 4단계
def m(t, name, met, src='전체'):
    r = t[(t['시험자료'] == src) & (t['표본'] == 'D1') & (t['확률'] == '보정') & (t['이름'] == name) & (t['지표'] == met)].iloc[0]
    return r
m1p = m(t04a, 'M1·로지스틱(탄력망)', '포착20'); m0p = m(t04a, 'M0·M0(유형 평균)', '포착20')
chk(37, '47.7%', pct(m1p['값']), 'T04a M1 포착20')
chk(37, '39.3%', pct(m0p['값']), 'T04a M0 포착20')
chk(105, '0.77', f2(m(t04a, 'M1·로지스틱(탄력망)', 'ROC_AUC')['값']), 'T04a M1 ROC-AUC')
e = t04e[(t04e['모형'] == 'M1·로지스틱(탄력망)') & (t04e['표본'] == 'D1')].set_index('주거유형')['유형 안 ROC_AUC']
chk(105, '0.55(아파트)', f"{e['아파트']:.2f}(아파트)", 'T04e')
chk(105, '0.68(기타)', f"{e['기타']:.2f}(기타)", 'T04e')
chk(105, '79%', f"{g('유성구 철근콘크리트 다가구(2~5층)·아파트(6층 이상) 화재 비중')*100:.0f}%", '대전_집계_결과.csv')
chk(105, '아파트 0.55', f"아파트 {e['아파트']:.2f}", 'T04e')
chk(105, '다가구·다중 0.60', f"다가구·다중 {e['다가구·다중']:.2f}", 'T04e (0.602)')
chk(157, 'ROC-AUC 0.55', f"ROC-AUC {e['아파트']:.2f}", 'T04e')
chk(107, '2024년 전체 0.99', f"2024년 전체 {m(t04a,'M1·로지스틱(탄력망)','O/E')['값']:.2f}", 'T04a M1 O/E 전체')
chk(107, '빼면 1.14', f"빼면 {m(t04a,'M1·로지스틱(탄력망)','O/E','작은반복 제외')['값']:.2f}", 'T04a M1 O/E 작은반복 제외')
ob = t07b[(t07b['모형'] == 'M1·로지스틱(탄력망)') & (t07b['확률'] == '2023 보정')].set_index('구분')['O/E']
chk(107, '대전 0.83', f"대전 {ob['대전 전체']:.2f}", 'T07b')
chk(107, '유성구 0.62', f"유성구 {ob['유성구']:.2f}", 'T07b')
chk(158, '관측/기대 0.62~1.14', f"관측/기대 {ob['유성구']:.2f}~{m(t04a,'M1·로지스틱(탄력망)','O/E','작은반복 제외')['값']:.2f}", 'T07b·T04a')
p5 = t05i[(t05i['지표'] == '포착20')].iloc[0]['값']
chk(104, '47.7%', pct(p5), 'T05i 점수표 포착20')
chk(158, '47.7%', pct(p5), 'T05i 점수표 포착20')
pts = v1s.groupby('변수')['점수'].max()
chk(104, '구조(0~5점)', f"구조(0~{int(pts['구조군'])}점)", 'V1 범주별점수 구조군 최대')
chk(104, '지상 층수(0~6점)', f"지상 층수(0~{int(pts['층수3'])}점)", 'V1 층수3 최대')
chk(104, '주거유형(0~4점', f"주거유형(0~{int(pts['주거유형'])}점", 'V1 주거유형 최대')
chk(104, '(0~15점)', f"(0~{int(pts.sum())}점)", 'V1 최대 합')
pp = v1p.set_index('총점')
chk(104, '10점(예측 확대 확률 43.6%, 높음)', f"10점(예측 확대 확률 {pp.loc[10,'예측 확대 확률(2023 보정, 주)']*100:.1f}%, {pp.loc[10,'위험 등급']})", 'V1 점수별확률')
chk(104, '2점(8.9%, 낮음)', f"2점({pp.loc[2,'예측 확대 확률(2023 보정, 주)']*100:.1f}%, {pp.loc[2,'위험 등급']})", 'V1 점수별확률')
sc = v1s.set_index(['변수', '범주'])['점수']
chk(104, '조적계·단층·단독은 10점', f"조적계·단층·단독은 {int(sc[('구조군','조적계')]+sc[('층수3','1층')]+sc[('주거유형','단독')])}점", 'V1 점수 합')
chk(104, '철근콘크리트계·6층 이상·아파트는 2점', f"철근콘크리트계·6층 이상·아파트는 {int(sc[('구조군','철근콘크리트계')]+sc[('층수3','6층 이상')]+sc[('주거유형','아파트')])}점", 'V1 점수 합')
chk(104, '0.003 미만', True if 'AP 0.003 미만' in summ4 else False, '결과_요약 1차 결과 읽기 2')
chk(116, '10·25·50%', True if ('낮음 <10%' in (BASE/'4_머신러닝/README.md').read_text(encoding='utf-8') and '높음 25~50%' in (BASE/'4_머신러닝/README.md').read_text(encoding='utf-8')) else False, '4단계 README V1 등급 기준')
chk(143, '17칸', f"{len(v4)}칸", 'V4 행 수')
chk(143, '40,271건', True if '40,271' in proto else False, '시제품 README 기준선')
chk(143, '24.8%', True if '24.8%' in proto else False, '시제품 README 기준선')
chk(158, '4개 탭', True if '탭 4개' in proto else False, '시제품 README 기능(탭 4개)')

# --- 1단계
chk(24, '74,403쌍', True if '74,403쌍에서 모두 일치' in readme1 else False, '1단계 README 65줄')
chk(173, '0.25%, 4.61%', True if 'A 0.25%, B 4.61%' in readme1 else False, '1단계 README 66줄')
chk(173, '0행, 1행', True if 'A 0행, B 1행' in readme1 else False, '1단계 README 66줄')
chk(173, '1행 미만', True if '기대 오결합은 1행 미만' in readme1 else False, '1단계 README 66줄')
if st3:
    chk(77, '목조 OR 3.15, 가설·경량 3.87', True if '목조 OR 3.15, 가설·경량 3.87' in st3 else False, '3단계 보고서 4.7절(pdftotext)')

with open(OUT, 'w', encoding='utf-8-sig', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
    w.writeheader(); w.writerows(rows)
bad = [r for r in rows if r['일치'] != '예']
print('대조 항목', len(rows), '불일치', len(bad))
for r in bad:
    print(r)

# --- 바뀌지 않은 부분 표본 재확인(표 2): v2 검증 뒤 원 자료가 바뀌지 않았는지
rows2 = []
t07a = pd.read_csv(T4 / 'T07a_대전_지표.csv')
def fmt_ci(v, lo, hi, p=False):
    return (f"{v*100:.1f}% ({lo*100:.1f}~{hi*100:.1f})" if p else f"{v:.3f} ({lo:.3f}~{hi:.3f})")
spec = [(94, 'M0·M0(유형 평균)'), (95, 'M1·로지스틱(탄력망)')]
for ln, nm in spec:
    cells = [x.strip().replace('**', '') for x in L(ln).strip('|').split('|')]
    for k, met in [(2, 'AP'), (3, 'ROC_AUC'), (4, '포착20')]:
        r = m(t04a, nm, met)
        e = fmt_ci(r['값'], r['하한'], r['상한'], p=(met == '포착20'))
        rows2.append(dict(줄=ln, 본문표기=cells[k], 원자료값=e, 일치='예' if cells[k] == e else '아니오', 본문에있음='예', 출처='T04a', 비고='변경 없음 표본'))
for ln, mod in [(98, 'D1/M0/m0'), (99, 'D1/M1/logit')]:
    cells = [x.strip() for x in L(ln).strip('|').split('|')]
    for k, met in [(2, 'AP'), (3, 'ROC_AUC'), (4, '포착20')]:
        sub = t07a[(t07a['표본'] == 'D1') & (t07a['모형'] == mod) & (t07a['지표'] == met)]
        if len(sub) == 0:
            rows2.append(dict(줄=ln, 본문표기=cells[k], 원자료값='T07a에서 모형 이름 못 찾음', 일치='확인 필요', 본문에있음='예', 출처='T07a', 비고=mod)); continue
        r = sub.iloc[0]
        e = fmt_ci(r['값'], r['하한'], r['상한'], p=(met == '포착20'))
        rows2.append(dict(줄=ln, 본문표기=cells[k], 원자료값=e, 일치='예' if cells[k] == e else '아니오', 본문에있음='예', 출처='T07a', 비고='변경 없음 표본'))
r5 = t05i.set_index('지표')
cells = [x.strip() for x in L(97).strip('|').split('|')]
for k, met in [(2, 'AP'), (3, 'ROC_AUC'), (4, '포착20')]:
    r = t05i[t05i['지표'] == met].iloc[0]
    e = fmt_ci(r['값'], r['하한'], r['상한'], p=(met == '포착20'))
    rows2.append(dict(줄=97, 본문표기=cells[k], 원자료값=e, 일치='예' if cells[k] == e else '아니오', 본문에있음='예', 출처='T05i', 비고='변경 없음 표본'))
with open(OUT.with_name('check_unchanged_sample_result.csv'), 'w', encoding='utf-8-sig', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows2[0].keys())); w.writeheader(); w.writerows(rows2)
print('변경 없음 표본(표 2)', len(rows2), '불일치', sum(r['일치'] != '예' for r in rows2))
for r in rows2:
    if r['일치'] != '예': print(r)
