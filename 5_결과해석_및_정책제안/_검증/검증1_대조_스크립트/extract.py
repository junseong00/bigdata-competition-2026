import json, re, sys
p = sys.argv[1]
html = open(p, encoding='utf-8').read()
m = re.search(r'<script id="data" type="application/json">(.*?)</script>', html, re.S)
d = json.loads(m.group(1))
json.dump(d, open('data.json','w',encoding='utf-8'), ensure_ascii=False, indent=1)
def show(o, pre='', depth=0):
    if isinstance(o, dict):
        for k,v in o.items():
            if isinstance(v,(dict,list)):
                print('  '*depth + f'{k}: {type(v).__name__}({len(v)})')
                if depth < 2: show(v, pre+k+'.', depth+1)
            else:
                s = repr(v)
                print('  '*depth + f'{k}: {s[:150]}')
    elif isinstance(o, list):
        if o and isinstance(o[0], (dict,list)) and depth<2:
            print('  '*depth + f'[0]: {repr(o[0])[:300]}')
show(d)
