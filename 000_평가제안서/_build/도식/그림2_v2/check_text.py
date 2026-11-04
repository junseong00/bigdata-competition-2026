# 새 그림 2(렌더된 DOM)의 글이 지금 그림 2(프레임워크.html)의 글과 같은지 대조한다.
import re, html, sys
src = open("/home/junseong/work/빅데이터_경진대회/경진대회_메인/000_평가제안서/_build/도식/프레임워크.html", encoding="utf-8").read()
body = src.split("<body>", 1)[1]
def txt(s): return html.unescape(re.sub(r"<[^>]+>", "", s)).strip()
exp = []
exp += [txt(m) for m in re.findall(r"<h1>(.*?)</h1>", body, re.S)]
exp += [txt(m) for m in re.findall(r'<div class="lead">(.*?)</div>', body, re.S)]
exp += [txt(m) for m in re.findall(r'<span class="chip">(.*?)</span>', body, re.S)]
exp += [txt(m) for m in re.findall(r'<span class="ttl">(.*?)</span>', body, re.S)]
exp += [txt(m) for m in re.findall(r"<li>(.*?)</li>", body, re.S)]
for m in re.findall(r'<div class="(?:core|sup)">(.*?)</div>', body, re.S):
    k, t = re.match(r'<span class="k">(.*?)</span>(.*)', m, re.S).groups(); exp += [txt(k), txt(t)]
exp += [txt(m) for m in re.findall(r'<div class="st">(.*?)</div>', body, re.S)]
for m in re.findall(r'<div class="lane l\d">(.*?)</div>', body, re.S):
    a, b, c = re.match(r'<span class="in">(.*?)</span>(.*?)<span class="to">(.*?)</span>', m, re.S).groups(); exp += [txt(a), txt(b), txt(c)]
exp += [x.strip() for x in txt(re.search(r'<div class="foot">(.*?)</div>', body, re.S).group(1)).split(" · ")]
exp += ["해마다 갱신"]
emph_src = [txt(m) for m in re.findall(r"<b>(.*?)</b>", body, re.S)]

dom = open(sys.argv[1], encoding="utf-8").read()
root = dom.split('<div id="root">', 1)[1]
root = re.sub(r"<(svg|script|style)\b.*?</\1>", " ", root, flags=re.S)
norm = lambda s: re.sub(r"\s+", "", s)
nt = norm(html.unescape(re.sub(r"<[^>]+>", "\n", root)))
missing = [e for e in exp if norm(e) not in nt]
print(f"원본 글 조각 {len(exp)}개 중 새 그림에 없는 것 {len(missing)}개:", missing)
rest = nt
for e in sorted(exp, key=len, reverse=True):
    rest = rest.replace(norm(e), "", 1)
print("원본 조각을 모두 지운 뒤 새 그림에 남은 글:", repr(rest[:200]) if rest else "없음")
emph_new = [html.unescape(re.sub(r"<[^>]+>", "", m)) for m in re.findall(r'<b class="[^"]*text-fire[^"]*">(.*?)</b>', root, re.S)]
print("주황 강조 숫자 — 원본:", emph_src, "| 새 그림:", emph_new, "| 같음:", emph_src == emph_new)
sys.exit(1 if missing or rest or emph_src != emph_new else 0)
