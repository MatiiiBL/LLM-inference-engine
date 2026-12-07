import re,sys,glob,os
R=sys.argv[1]
IDLE=('__psynch_cvwait','__workq_kernreturn','__semwait','mach_msg2_trap','__ulock_wait','kevent','__select','read ')
def short(s):
    s=re.sub(r'\s+\(in [^)]*\)$','',s)
    s=s.replace('std::__function::__func<std::reference_wrapper<','fn<')
    s=re.sub(r'\(anonymous namespace\)::','',s)
    s=s.replace('minillm::','')
    # drop parameter lists for readability
    out=''; d=0
    for ch in s:
        if ch=='(' : d+=1; out+= '(' if d==1 else ''; continue
        if ch==')' : d-=1; out+= ')' if d==0 else ''; continue
        if d==0 or ch in '': out+=ch
    out=out.replace('()','(…)')
    return out[:150]
def parse(f):
    L=open(f,errors='replace').read().split('\n')
    i=[k for k,l in enumerate(L) if l.startswith('Sort by top of stack')][0]
    rows=[]
    for l in L[i+1:]:
        m=re.match(r'^\s+(.*?)\s+(\d+)$',l)
        if not m: break
        rows.append((m.group(1),int(m.group(2))))
    return rows
for kind in ('decode','prefill1024'):
  for t in ('base','new'):
    agg={}
    for f in sorted(glob.glob(f'{R}/prof_{kind}_{t}_r*.sample.txt')):
        for s,c in parse(f): agg[s]=agg.get(s,0)+c
    tot=sum(agg.values()); idle=sum(c for s,c in agg.items() if s.split()[0].startswith(IDLE))
    busy=tot-idle
    att=sum(c for s,c in agg.items() if 'attention' in s or 'attend' in s)
    print(f'\n### {kind} {t}: samples={tot} idle(blocked)={idle} busy={busy}  attention self={att} = {100*att/busy:.1f}% of busy, {100*att/tot:.1f}% of all')
    print('| # | function (self) | samples | % busy |\n|---|---|---|---|')
    for k,(s,c) in enumerate(sorted(((s,c) for s,c in agg.items() if not s.split()[0].startswith(IDLE)),key=lambda x:-x[1])[:15]):
        print(f'| {k+1} | `{short(s)}` | {c} | {100*c/busy:.1f} |')
