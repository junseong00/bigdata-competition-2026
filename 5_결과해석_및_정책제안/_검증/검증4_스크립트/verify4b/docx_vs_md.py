import sys, re
from docx import Document
docx_path, md_path = sys.argv[1], sys.argv[2]
d = Document(docx_path)
# walk body in order: paragraphs and tables
from docx.oxml.ns import qn
body = d.element.body
out = []
for child in body.iterchildren():
    if child.tag == qn('w:p'):
        t = ''.join(n.text or '' for n in child.iter(qn('w:t')))
        if t.strip(): out.append(t.strip())
    elif child.tag == qn('w:tbl'):
        for tr in child.iter(qn('w:tr')):
            cells = []
            for tc in tr.iter(qn('w:tc')):
                ct = ' '.join((''.join(n.text or '' for n in p.iter(qn('w:t')))).strip() for p in tc.iter(qn('w:p')))
                cells.append(ct.strip())
            out.append(' | '.join(cells))
docx_text = '\n'.join(out)
open('docx_text.txt','w',encoding='utf-8').write(docx_text)
md = open(md_path, encoding='utf-8').read()
def norm(s):
    s = re.sub(r'!\[[^\]]*\]\([^)]*\)', '', s)
    s = s.replace('**','').replace('#','')
    s = re.sub(r'^\s*[-|]+\s*$', '', s, flags=re.M)
    s = re.sub(r'[\s|•\-–—]+', '', s)
    return s
a, b = norm(docx_text), norm(md)
print('docx chars', len(a), 'md chars', len(b), 'equal', a == b)
# find first differences via difflib on tokens
import difflib
sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
n=0
for op, i1, i2, j1, j2 in sm.get_opcodes():
    if op != 'equal':
        n+=1
        if n<=40:
            print(op, 'DOCX:', a[max(0,i1-15):i2+15], '|| MD:', b[max(0,j1-15):j2+15])
print('diff ops', n)
