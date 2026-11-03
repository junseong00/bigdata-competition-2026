# 독립 검증용 공통 도우미 (검증 대상 _build 코드는 쓰지 않는다)
import csv, json, re, math, hashlib
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

BASE = Path('/home/junseong/work/빅데이터_경진대회/경진대회_메인')
PROTO = BASE / '5_결과해석_및_정책제안/분석시스템_시제품'
HTML = PROTO / '화재확대위험_조회_시제품.html'
ML = BASE / '4_머신러닝'
ST3 = BASE / '3_상관관계_및_통계_분석'
OUT = Path('/tmp/claude-1004/-home-junseong-work----------/ed58cdea-7de7-4e74-93e7-87e98ffe42bd/scratchpad/verify1')


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for ch in iter(lambda: f.read(1 << 20), b''):
            h.update(ch)
    return h.hexdigest()


def read_csv_dicts(p):
    with open(p, encoding='utf-8-sig', newline='') as f:
        r = csv.reader(f)
        hdr = next(r)
        rows = [dict(zip(hdr, row)) for row in r]
    return hdr, rows


def embedded_data(html_path=HTML):
    html = Path(html_path).read_text(encoding='utf-8')
    m = re.search(r'<script id="data" type="application/json">(.*?)</script>', html, re.S)
    return json.loads(m.group(1).replace('<\\/', '</'))


def num(s):
    """CSV 문자열 -> 수(정수 모양이면 int, 아니면 float). 빈칸은 None."""
    if s == '':
        return None
    if re.fullmatch(r'-?\d+', s):
        return int(s)
    return float(s)


def js_fixed(x, d):
    """JS Number.prototype.toFixed(d): 이진 double의 정확한 값을 d자리로, 동점이면 큰 쪽."""
    q = Decimal(1).scaleb(-d)
    v = Decimal(x)
    if v >= 0:
        return str(v.quantize(q, rounding=ROUND_HALF_UP))
    return '-' + str((-v).quantize(q, rounding=ROUND_HALF_UP))


def pct1(x):
    return js_fixed(x * 100, 1) + '%'


def ratio_txt(x):
    return js_fixed(x, 2) if x < 1 else js_fixed(x, 1)


def int_txt(n):
    return f'{int(n):,}'


def sigmoid(z):
    return 1.0 / (1.0 + math.exp(-z))


def logit(p):
    return math.log(p / (1 - p))
