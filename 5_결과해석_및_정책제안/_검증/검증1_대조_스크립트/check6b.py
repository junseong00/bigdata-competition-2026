import sys; sys.dont_write_bytecode = True
exec(open('check6_build.py', encoding='utf-8').read().split('results = []')[0])
results = []
def case(name, mut, expect):
    root = setup(name); mut(root); rc, log, out = run(root)
    results.append((name, rc, rc != 0 and expect in log, not out.exists(), [l for l in log.splitlines() if '[멈춤]' in l][:1]))
def t10(r):
    s = (r / V4).read_text(encoding='utf-8-sig').splitlines()
    assert s[1].endswith(','), s[1][-20:]
    s[1] = s[1] + '설비가 있는 건물은 번지지 않는다'
    (r / V4).write_text('﻿' + '\n'.join(s) + '\n', encoding='utf-8'); refresh_v0(r, 'V4_유성구우선순위')
V4 = '4_머신러닝/결과_표/V4_유성구_유형별_우선순위.csv'
case('T10 V4 비고에 금지 문장 + V0 SHA 갱신', t10, '쓰지 않는 문장')
def t14(r):
    # V0 목록 자체를 바꿔 다른 파일 SHA로 바꿔치기(목록과 파일을 함께 바꾸면 빌드는 따라간다: V0 자체는 고정하지 않음)
    edit(r / '4_머신러닝/결과_표/V2b_M1_층수3구간_예측확률.csv', '0.30167364685659603', '0.40167364685659603'); refresh_v0(r, 'V2b_층수3구간확률')
case('T14 (참고) V2b 확률 변경 + V0 SHA 함께 갱신', t14, '[멈춤]')
for x in results: print(x)
