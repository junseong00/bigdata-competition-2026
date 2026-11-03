# 검증 ③: '모형–관측 차이' 표시 규칙(네 조건)을 V2b 원본에서 따로 계산한다.
# 시제품의 JS·verify.py·README 표를 쓰지 않는다. Wilson 구간은 statsmodels(있으면)와 직접 식 두 경로로 구한다.
import csv
import json
import math
import sys
from pathlib import Path

sys.dont_write_bytecode = True
BASE = Path('/home/junseong/work/빅데이터_경진대회/경진대회_메인')
V2B = BASE / '4_머신러닝/결과_표/V2b_M1_층수3구간_예측확률.csv'
OUT = Path(__file__).resolve().parent

try:
    from statsmodels.stats.proportion import proportion_confint
except Exception:  # pragma: no cover
    proportion_confint = None
from statistics import NormalDist

Z = NormalDist().inv_cdf(0.975)


def wilson_direct(k, n, z=Z):
    # 교과서 식: (p̂ + z²/2n ± z·sqrt(p̂(1−p̂)/n + z²/4n²)) / (1 + z²/n)
    ph = k / n
    den = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / den
    h = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


rows = list(csv.DictReader(open(V2B, encoding='utf-8-sig')))
assert len(rows) == 378
res = []
for r in rows:
    n = int(r['전국 2021–24(대전 제외) 건수'])
    k = int(r['전국 2021–24(대전 제외) 번진 건수'])
    p = float(r['예측확률_최종M1(2023 보정)'])
    key = ' · '.join([r['주거유형'], r['층수3'], r['구조군'], r['지하층']])
    d = {'조합': key, 'n': n, 'k': k, 'p': p}
    if n >= 30:
        lo, hi = wilson_direct(k, n)
        if proportion_confint is not None:
            lo2, hi2 = proportion_confint(k, n, alpha=0.05, method='wilson')
            assert abs(lo - lo2) < 1e-12 and abs(hi - hi2) < 1e-12, (key, lo, lo2, hi, hi2)
        out = (p < lo) or (p > hi)
        obs = k / n
        orr = (obs / (1 - obs)) / (p / (1 - p)) if k < n else float('inf')
        diff = obs - p
        big = (orr >= 1.25 or orr <= 0.80) and abs(diff) >= 0.02
        d.update(lo=lo, hi=hi, wilson_out=out, orr=orr, diff=diff, big=big, flag=out and big)
    else:
        d.update(flag=False, wilson_out=None)
    res.append(d)

c12 = [d for d in res if d.get('wilson_out')]
c1234 = [d for d in res if d['flag']]
print('조건 1·2(처음 규칙) 조합 수:', len(c12))
print('조건 1~4(최종 규칙) 조합 수:', len(c1234))
print('빠진 조합:')
for d in c12:
    if not d['flag']:
        print(f"  {d['조합']}: n={d['n']} k={d['k']} 관측 {d['k']/d['n']*100:.1f}% 모형 {d['p']*100:.1f}% OR {d['orr']:.4f} 차이 {d['diff']*100:+.1f}%p")
print('최종 13조합:')
for d in c1234:
    print(f"  {d['조합']}: {d['n']:,}건 {d['k']}번 관측 {d['k']/d['n']*100:.1f}% 모형 {d['p']*100:.1f}% Wilson {d['lo']*100:.1f}~{d['hi']*100:.1f}% OR {d['orr']:.4f} 차이 {d['diff']*100:+.1f}%p")
# 경계 사례(조건 2 충족·오즈비가 기준과 가까움)와 큰 차이인데 꼬리표가 없는 조합(관측 30건 미만 포함)
print('관측 30건 이상인데 차이 ≥ 5%p, 꼬리표 없음:')
for d in res:
    if d['n'] >= 30 and not d['flag'] and abs(d['k'] / d['n'] - d['p']) >= 0.05:
        print(f"  {d['조합']}: {d['n']}건 관측 {d['k']/d['n']*100:.1f}% 모형 {d['p']*100:.1f}% Wilson밖={d['wilson_out']} OR {d['orr']:.3f}")
json.dump(res, open(OUT / 'misfit_independent.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=0, default=str)
