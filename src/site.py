"""Build site/index.html from src/site_template.html and results/*.json, then check every number in it.

.venv/bin/python src/site.py      (exit code 1 if a number does not match; loads no model)
Each number in the page names its source in a hidden data-r or data-ci attribute. The check reads the
finished page and looks the values up again, without using the builder's code. Digits with no source
(int8, block sizes, axis marks) are written to logs/site.log to review by hand.
"""

import json
import re
import sys
from decimal import ROUND_HALF_EVEN, Decimal
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PAGE = ROOT / "site/index.html"
F = {}


# --- build ---
def get(ref):
    f,p=ref.split(':'); F.setdefault(f,json.loads((ROOT/f'results/{f}.json').read_text()))
    o=F[f]
    for k in p.split('/'): o=o[int(k)] if isinstance(o,list) else o[k]
    return o
def num(v,f):
    d=int(f[-1]); s=f'{abs(v):.{d}f}'
    if float(s)==0: return s
    return ('\u2212' if v<0 else '+' if '+' in f else '')+s
def N(ref,f='1',x=1):
    return f'<span data-r="{ref}"'+(f' data-x="{x}"' if x!=1 else '')+f'>{num(get(ref)*x,f)}</span>'
def base(m,v,l,what):
    if v=='block32': return f'phase4_test:variants/block32/belebele/{l}/recall@1/{what}'
    if l=='eng_Latn': return f'tax:test/belebele/{m}/{v}/hin_Latn/recall@1/loss_english'
    return f"tax:test/belebele/{m}/{v}/{l}/recall@1/{'tax' if what=='tax' else 'loss_hindi'}"
NAME={'fp32':'Full precision','dyn8':'Plain int8, per layer','dyn8pc':'Plain int8, per channel','ship':'Shipped recipe','block32':'Small-block fix'}
def line(m,v,l,script):
    b=base(m,v,l,'tax'); q=get(b); c='up' if q['low']>0 else 'down' if q['high']<0 else 'flat'
    return (f'<div class="line {c}" data-ci="{b}" style="--p:{q["points"]:.2f};--l:{q["low"]:.2f};--h:{q["high"]:.2f}">'
      f'<span class="script">{script}</span><span class="track" aria-hidden="true"><i></i><b></b></span>'
      f'<span class="val"><strong>{N(b+"/points","+1")}</strong> <small>{N(b+"/low","+1")} to {N(b+"/high","+1")}</small></span></div>')
def chart(m,vs):
    return ''.join(f'<div class="recipe"><h4>{NAME[v]}</h4>{line(m,v,"hin_Latn","Roman")}{line(m,v,"hin_Deva","Devanagari")}</div>\n' for v in vs)
def rows(m,vs):
    o=''
    for v in vs:
        if v=='fp32':
            c=''.join(f'<td role="cell" data-h="{h}">{N(f"metrics:scores/test/belebele/{m}/fp32/{l}/recall@1","1",100)}%</td>' for l,h in L)
        else: c=''.join(f'<td role="cell" data-h="{h}">{N(base(m,v,l,"loss")+"/points","1")}</td>' for l,h in L)
        mb=f'phase4_test:variants/{v}/model_mb' if v=='block32' else f'sizes:{m}/{v}/model_mb'
        o+=(f'<tr role="row"><th role="rowheader" scope="row">{NAME[v]}</th>{c}<td role="cell" data-h="Size, MB">{N(mb,"0")}</td>'
            f'<td role="cell" data-h="Speed, ms">{N(f"latency:{m}/{v}/median_ms","1")}</td></tr>\n')
    return o
L=(('eng_Latn','English'),('hin_Deva','Hindi, Devanagari'),('hin_Latn','Hindi, Roman'))
def build():
    t=(ROOT / 'src/site_template.html').read_text()
    t=re.sub(r'\{\{chart (\S+) (\S+)\}\}',lambda m:chart(m[1],m[2].split(',')),t)
    t=re.sub(r'\{\{rows (\S+) (\S+)\}\}',lambda m:rows(m[1],m[2].split(',')),t)
    A={'BT':'tax:test/belebele/','ST':'tax:test/support/','P':'phase4_test:','M':'metrics:scores/test/'}
    def sub(m):
        p=m[1].split('|'); ref=p[0]
        for k,a in A.items():
            if ref.startswith(k+'~'): ref=a+ref[len(k)+1:]
        if len(p)==1: # full interval
            return f'{N(ref+"/points","+1")} (interval {N(ref+"/low","+1")} to {N(ref+"/high","+1")})'
        return N(ref,p[1],int(p[2]) if len(p)>2 else 1)
    t=t.replace('{{tax:draws|c}}',f'<span data-r="tax:draws">{get("tax:draws"):,}</span>')
    bele=len(set(get('ranks/e5-base-fp32:tasks/0/passage')))
    t=t.replace('{{BELE}}',f'<span data-r="ranks/e5-base-fp32:tasks/0/passage" data-f="unique">{bele}</span>')
    t=re.sub(r'\{\{([^}]+)\}\}',sub,t)
    PAGE.write_text(t)


# --- check ---
def val(ref):
    f,p=ref.split(':'); o=json.load(open(ROOT / f'results/{f}.json'))
    for k in p.split('/'): o=o[int(k)] if isinstance(o,list) else o[k]
    return o
bad, loose, n = [], [], 0
class P(HTMLParser):
    skip=False;cur=None
    def handle_starttag(s,t,a):
        global n
        a=dict(a)
        if t=='style': s.skip=True
        if 'data-r' in a: s.cur=a
        if 'data-ci' in a:
            q=val(a['data-ci']); st=dict(x.split(':') for x in a['style'].split(';'))
            for c,k in(('--p','points'),('--l','low'),('--h','high')):
                n+=1
                if abs(float(st[c])-q[k])>.00501 or abs(q[k])>10: bad.append(('chart',a['data-ci'],k))
            want='up' if q['low']>0 else 'down' if q['high']<0 else 'flat'
            if want not in a['class'].split(): bad.append(('colour',a['data-ci']))
    def handle_endtag(s,t):
        if t=='style': s.skip=False
    def handle_data(s,d):
        global n
        if s.skip: return
        if s.cur:
            a=s.cur;s.cur=None;v=val(a['data-r'])
            if a.get('data-f')=='unique': v=len(set(v))
            v=v*float(a.get('data-x',1)); x=d.replace('\u2212','-').replace(',','')
            dp=len(x.split('.')[1]) if '.' in x else 0
            n+=1
            if Decimal(v).quantize(Decimal(1).scaleb(-dp),ROUND_HALF_EVEN)!=Decimal(x): bad.append((a['data-r'],d,v))
        elif re.search(r'\d',d): loose.append(re.findall(r'.{0,22}\d+.{0,14}',d))

if __name__ == "__main__":
    build()
    html = PAGE.read_text()
    P().feed(html)
    for x in re.findall(r"\{\{.*?\}\}", html):
        bad.append(("not filled in", x))
    if not n:
        bad.append(("no numbers found",))
    (ROOT / "logs").mkdir(exist_ok=True)
    (ROOT / "logs/site.log").write_text("\n".join(["wrong:", *map(str, bad), "digits without a source:", *map(str, loose)]) + "\n")
    print(f"site/index.html: {n} numbers checked, {len(bad)} wrong", *bad[:5], sep="\n  " if bad else "")
    sys.exit(bool(bad))
