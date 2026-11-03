# 6. 재현: _build를 임시 폴더에 복사해(원래 폴더 구조를 흉내) 빌드하고, 입력을 일부러 바꿔 멈춤 조건을 시험한다.
import sys, os, shutil, subprocess, json, hashlib, re
sys.dont_write_bytecode = True
from pathlib import Path
from common import BASE, PROTO, OUT, sha256
PY = '/home/junseong/work/빅데이터_경진대회/.venv/bin/python'
INPUTS = ['4_머신러닝/설정/V0_화면용_자료_목록.json', '4_머신러닝/설정/V1_M1점수표.json', '4_머신러닝/설정/V3_M1_로지스틱계수.json',
          '4_머신러닝/설정/V3_M2_로지스틱계수.json', '4_머신러닝/결과_표/V1_M1점수표_범주별점수.csv', '4_머신러닝/결과_표/V1_M1점수표_점수별확률.csv',
          '4_머신러닝/결과_표/V2_M1_범주조합별_예측확률.csv', '4_머신러닝/결과_표/V2b_M1_층수3구간_예측확률.csv', '4_머신러닝/결과_표/V4_유성구_유형별_우선순위.csv',
          '4_머신러닝/결과_표/T04a_시험지표_2024.csv', '4_머신러닝/결과_표/T01a_분할_표본.csv',
          '3_상관관계_및_통계_분석/결과_표/T33_최종요인목록.csv', '3_상관관계_및_통계_분석/결과_표/T33c_A보충요인.csv']
REL_BUILD = '5_결과해석_및_정책제안/분석시스템_시제품/_build'
ROOT = OUT / 'repro'

def setup(name):
    root = ROOT / name / '경진대회_메인'
    if root.parent.exists(): shutil.rmtree(root.parent)
    for rel in INPUTS:
        (root / rel).parent.mkdir(parents=True, exist_ok=True); shutil.copy2(BASE / rel, root / rel)
    (root / REL_BUILD).mkdir(parents=True)
    for f in ('build_html.py', 'template.html'):
        shutil.copy2(PROTO / '_build' / f, root / REL_BUILD / f)
    return root

def run(root):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='4')
    p = subprocess.run([PY, str(root / REL_BUILD / 'build_html.py')], capture_output=True, text=True, env=env, cwd=str(root.parent))
    out_html = root / '5_결과해석_및_정책제안/분석시스템_시제품/화재확대위험_조회_시제품.html'
    return p.returncode, (p.stdout + p.stderr), out_html

def edit(path, old, new, count=1):
    s = path.read_text(encoding='utf-8-sig') if path.suffix == '.csv' else path.read_text(encoding='utf-8')
    assert old in s, (path, old[:60])
    s = s.replace(old, new, count)
    if path.suffix == '.csv':
        path.write_text('\ufeff' + s, encoding='utf-8')
    else:
        path.write_text(s, encoding='utf-8')

def refresh_v0(root, key):
    v0p = root / '4_머신러닝/설정/V0_화면용_자료_목록.json'
    v0 = json.loads(v0p.read_text(encoding='utf-8'))
    v0['파일'][key]['SHA256'] = sha256(root / v0['파일'][key]['경로'])
    v0p.write_text(json.dumps(v0, ensure_ascii=False, indent=2), encoding='utf-8')

def repin(root, key, rel):
    bp = root / REL_BUILD / 'build_html.py'
    s = bp.read_text(encoding='utf-8')
    old = re.search(r'"%s": \("%s",\s*"([0-9a-f]{64})"' % (re.escape(key), re.escape(rel)), s).group(1)
    bp.write_text(s.replace(old, sha256(root / rel)), encoding='utf-8')

results = []
# ---- 0. 그대로 빌드: 원본 HTML과 빌드 시각 빼고 같은가
root = setup('t0_same')
rc, log, out = run(root)
orig = (PROTO / '화재확대위험_조회_시제품.html').read_text(encoding='utf-8')
new = out.read_text(encoding='utf-8') if out.exists() else ''
norm = lambda s: re.sub(r'"빌드":"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d"', '"빌드":"X"', s)
results.append(('T0 그대로 빌드', rc, norm(orig) == norm(new), log.strip().splitlines()[-2:]))
# 원본 _build 폴더와 대상 폴더가 바뀌지 않았는지(해시)
# ---- 멈춤 조건
cases = []
def case(name, mut, expect):
    root = setup(name)
    mut(root)
    rc, log, out = run(root)
    stopped = rc != 0
    results.append((name, rc, stopped and (expect in log), (not out.exists()), [l for l in log.splitlines() if '[멈춤]' in l][:1]))

V2B = '4_머신러닝/결과_표/V2b_M1_층수3구간_예측확률.csv'
V4 = '4_머신러닝/결과_표/V4_유성구_유형별_우선순위.csv'
case('T1 V2b 확률 한 자리 변경(SHA 그대로)', lambda r: edit(r / V2B, '0.30167364685659603', '0.30167364685659604'), 'SHA-256 불일치')
case('T2 T33 값 변경(고정 SHA 그대로)', lambda r: edit(r / '3_상관관계_및_통계_분석/결과_표/T33_최종요인목록.csv', '0.8997454697974837', '0.8997454697974838'), '고정한 값과 다르다')
def t3(r):
    edit(r / V2B, ',같은 주거유형·층수3의 학습 분포,14,1,24,2,0,0,0,0,,8,', ',같은 주거유형·층수3의 학습 분포,14,1,24,2,0,0,0,0,,9,'); refresh_v0(r, 'V2b_층수3구간확률')
case('T3 V2b 점수표 총점 변경 + V0 SHA 갱신', t3, '점수표 총점이 V1 점수와 다르다')
def t4(r):
    edit(r / V2B, ',같은 주거유형·층수3의 학습 분포,14,1,24,2,0,0,0,0,,8,', ',같은 주거유형·층수3의 학습 분포,14,1,24,2,0,0,0,0,드묾(학습 10건 미만),8,'); refresh_v0(r, 'V2b_층수3구간확률')
case('T4 V2b 외삽 표시 변경 + V0 SHA 갱신', t4, '외삽 표시가 학습 건수 규칙과 다르다')
def t5(r):
    s = (r / V4).read_text(encoding='utf-8-sig').splitlines()
    s[1] = s[1].replace(',13,10.912503684602482,1,', ',13,10.912503684602482,2,'); (r / V4).write_text('\ufeff' + '\n'.join(s) + '\n', encoding='utf-8'); refresh_v0(r, 'V4_유성구우선순위')
case('T5 V4 부담 순위 변경 + V0 SHA 갱신', t5, '부담 순위가 기대 확대 건수 순서와 다르다')
def t6(r):
    edit(r / '4_머신러닝/결과_표/T01a_분할_표본.csv', 'a_D1,시험,2024–2024,10163,2376', 'a_D1,시험,2024–2024,10163,2377'); repin(r, 'T01a_분할_표본', '4_머신러닝/결과_표/T01a_분할_표본.csv')
case('T6 T01a 시험 번진 수 변경 + 고정 SHA 갱신', t6, '기준선 건수')
def t7(r):
    edit(r / '4_머신러닝/결과_표/T04a_시험지표_2024.csv', 'D1/M1/logit,M1·로지스틱(탄력망),포착20,0.4767410951621478', 'D1/M1/logit,M1·로지스틱(탄력망),포착20,0.4787410951621478'); repin(r, 'T04a_시험지표_2024', '4_머신러닝/결과_표/T04a_시험지표_2024.csv')
case('T7 T04a 포착20 47.7→47.9 + 고정 SHA 갱신', t7, '성능 수치가 허용 문구와 다르다')
case('T8 템플릿에 금지 문장 삽입', lambda r: edit(r / REL_BUILD / 'template.html', '개별 건물이 아니라 유형 단위다.', '개별 건물이 아니라 유형 단위다. 아파트가 다가구보다 위험하다.'), '쓰지 않는 문장')
case('T9 템플릿에 외부 주소 삽입', lambda r: edit(r / REL_BUILD / 'template.html', '<title>', '<link rel="icon" href="https://example.com/x.ico"><title>'), '외부 요청')
def t10(r):
    s = (r / V4).read_text(encoding='utf-8-sig').splitlines()
    s[1] = s[1][:-1] + '설비가 있는 건물은 번지지 않는다' if s[1].endswith(',') else s[1]
    (r / V4).write_text('\ufeff' + '\n'.join(s) + '\n', encoding='utf-8'); refresh_v0(r, 'V4_유성구우선순위')
case('T10 V4 비고에 금지 문장 + V0 SHA 갱신', t10, '쓰지 않는 문장')
def t11(r):
    s = (r / V2B).read_text(encoding='utf-8-sig').splitlines()
    (r / V2B).write_text('\ufeff' + '\n'.join(s[:-1]) + '\n', encoding='utf-8'); refresh_v0(r, 'V2b_층수3구간확률')
case('T11 V2b 행 하나 삭제 + V0 SHA만 갱신', t11, '행 수 불일치')
def t12(r):
    # 표현만 다른 금지 문장(빌드 목록 밖): '다가구보다 아파트가 위험'
    edit(r / REL_BUILD / 'template.html', '개별 건물이 아니라 유형 단위다.', '개별 건물이 아니라 유형 단위다. 다가구보다 아파트가 더 위험하다.')
case('T12 (참고) 어순만 바꾼 금지 문장', t12, '쓰지 않는 문장')
def t13(r):
    edit(r / REL_BUILD / 'template.html', '개별 건물이 아니라 유형 단위다.', '개별 건물이 아니라 유형 단위다. 상위 20%를 점검하면 번진 화재의 절반 가까이를 막을 수 있다.')
case('T13 (참고) 변형된 성능 과장 문장', t13, '쓰지 않는 문장')
for r_ in results: print(r_)
json.dump(results, open(OUT / 'check6_results.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
