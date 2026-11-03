import sys
from docx import Document
p = sys.argv[1]
d = Document(p)
body = d.element.body
from docx.table import Table
from docx.text.paragraph import Paragraph
out=[]
for child in body.iterchildren():
    tag = child.tag.split('}')[1]
    if tag == 'p':
        t = Paragraph(child, d).text
        if t.strip(): out.append(t)
    elif tag == 'tbl':
        tb = Table(child, d)
        for r in tb.rows:
            cells=[]
            prev=None
            for c in r.cells:
                if c._tc is prev: continue
                prev=c._tc
                cells.append(c.text.replace('\n',' / '))
            out.append(' | '.join(cells))
print('\n'.join(out))
# headers/footers
for s in d.sections:
    for p in s.footer.paragraphs:
        print('FOOTER:', p.text)
    for p in s.header.paragraphs:
        print('HEADER:', p.text)
