# 검증 ③: 제안서 본문 숫자 가운데 작성_메모.md(출처표)와 정책 문서 수치_출처표.csv 어디에도 없는 것을 찾는다(느슨한 대조).
import re
import sys
from pathlib import Path

sys.dont_write_bytecode = True
B = Path('/home/junseong/work/빅데이터_경진대회/경진대회_메인')
HERE = Path(__file__).resolve().parent
doc = (HERE / 'docx_text.txt').read_text(encoding='utf-8')
doc = doc.split('참고문헌')[0]   # 참고문헌의 권·쪽·DOI 번호는 뺀다
memo = (B / '000_평가제안서/작성_메모.md').read_text(encoding='utf-8')
src = (B / '5_결과해석_및_정책제안/정책제안/수치_출처표.csv').read_text(encoding='utf-8-sig')
pol = (B / '5_결과해석_및_정책제안/정책제안/결과해석_정책제안_20261104.md').read_text(encoding='utf-8')
num = re.compile(r'(?<![\w.])[−+-]?\d[\d,]*(?:\.\d+)?')


def norm(s):
    return s.replace('−', '-').replace(',', '')


pool_memo = {norm(x).lstrip('+-') for x in num.findall(memo)}
pool_src = {norm(x).lstrip('+-') for x in num.findall(src)}
pool_pol = {norm(x).lstrip('+-') for x in num.findall(pol)}
seen = {}
for m in num.finditer(doc):
    v = norm(m.group(0)).lstrip('+-')
    if v in ('1', '2', '3', '4', '5', '6', '7', '8', '9', '0', '10', '11', '12'):
        continue
    if re.fullmatch(r'20\d\d', v):   # 연도
        continue
    ctx = doc[max(0, m.start() - 30): m.end() + 20].replace('\n', ' ')
    where = []
    if v in pool_memo:
        where.append('메모')
    if v in pool_src:
        where.append('출처표')
    if v in pool_pol:
        where.append('정책본문')
    seen.setdefault(v, (where, ctx))
miss = {k: v for k, v in seen.items() if not v[0]}
print('제안서 본문 숫자(중복 제거, 한 자리 정수·연도 제외):', len(seen))
print('메모·출처표·정책 본문 어디에도 없는 숫자:', len(miss))
for k, (w, ctx) in miss.items():
    print(f'  {k:>10}  …{ctx}…')
only_pol = {k: v for k, v in seen.items() if v[0] == ['정책본문']}
print('정책 본문에만 있는 숫자(출처표·메모에는 없음):', len(only_pol))
for k, (w, ctx) in only_pol.items():
    print(f'  {k:>10}  …{ctx}…')
