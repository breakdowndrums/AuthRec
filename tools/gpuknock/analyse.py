"""analyse.py <dir> <label>... [-c]: GPU busy %, clock and busy x MHz per knock-out step, from run.sh's files (no numpy
needed); -c: also what the clocks were allowed, who used the CPU and (METER=1) the battery's current."""
import sys
FLAGS=[a for a in sys.argv if a=='-c']; sys.argv=[a for a in sys.argv if a!='-c']
K=(sys.argv.pop(1).rstrip('/')+'/')
# What a step leaves out, by bit (Renderer.knock); one step can combine them. 2048 isn't a part: it is the
# other way through the GPU, with a baseline of its own.
LONG=2048
WHOLE={319:'encoder frame handed over, not drawn',191:'nothing at all (no encoder draw)',63:'only an empty encoder draw'}
BITS=[(1,'upload'),(2,'prep'),(8,'develop'),(512,"dials' pyramid"),(1024,"dials' last pass"),(32,'log written'),(4,'encoder draw but 1x1'),
      (64,"viewfinder's image"),(16,'viewfinder'),(128,'encoder frame'),(256,'encoder draw'),(4096,"RAW from the camera's buffer (copied)")]
def name(k):
    way,k='the long way' if k&LONG else '',k&~LONG
    what='' if k==0 else WHOLE.get(k) or 'no '+', '.join(n for b,n in BITS if k&b)
    return ': '.join(x for x in (way,what) if x) or 'whole pipeline'
CPU=['all','app','camera HAL','cameraserver','codec','compositor','system']
def varint(b,i):
    v=0;s=0
    while True:
        c=b[i];i+=1;v|=(c&0x7f)<<s;s+=7
        if c<0x80: return v,i
def fields(b):
    i=0;n=len(b)
    while i<n:
        k,i=varint(b,i);f=k>>3;w=k&7
        if w==0: v,i=varint(b,i)
        elif w==2:
            l,i=varint(b,i);v=b[i:i+l];i+=l
        elif w==1: v=b[i:i+8];i+=8
        elif w==5: v=b[i:i+4];i+=4
        else: raise ValueError(w)
        yield f,w,v
def clock(label):
    ev=[]
    data=open(K+label+'.trace','rb').read()
    for f,w,v in fields(data):
        if f!=1 or w!=2: continue
        for f2,w2,v2 in fields(v):
            if f2!=1 or w2!=2: continue            # TracePacket.ftrace_events
            try:
                for f3,w3,v3 in fields(v2):
                    if f3!=2 or w3!=2: continue    # FtraceEventBundle.event
                    ts=None;st=None
                    for f4,w4,v4 in fields(v3):
                        if f4==1 and w4==0: ts=v4
                        elif w4==2 and f4>2:
                            d=dict((a,c) for a,b_,c in fields(v4) if b_==0)
                            if 2 in d: st=d[2]
                    if ts and st: ev.append((ts/1e9,st))
            except Exception: pass
    ev.sort()
    return ev
def mhz(v): return v/1e6 if v>1e7 else v/1e3 if v>100000 else v
def mean_clock(ev,a,b):
    """Time-weighted clock over [a,b]; None while no change has been seen yet."""
    cur=None
    for ts,st in ev:
        if ts<=a: cur=st
        else: break
    if cur is None: return None
    acc=0;last=a
    for ts,st in ev:
        if ts<=a: continue
        if ts>=b: break
        acc+=mhz(cur)*(ts-last);last=ts;cur=st
    acc+=mhz(cur)*(b-last)
    return acc/(b-a)
for label in sys.argv[1:]:
    ev=clock(label)
    rows=[l.split() for l in open(K+label+'.busy.txt') if len(l.split()) in (3,15,16)]
    samp=[(float(r[0]),int(r[1]),int(r[2])) for r in rows]
    more=[(float(r[0]),[int(x) for x in r[3:]]) for r in rows if len(r)>=15]
    def also(a,b):
        """The clocks' caps over [a,b] (GPU level; MHz of the four CPU clusters) and the CPU time each took, % of a core."""
        m=[r for r in more if a<=r[0]<=b]
        if len(m)<3: return ''
        t=m[-1][0]-m[0][0]; caps=[sum(r[1][i] for r in m)/len(m) for i in range(5)]
        use=[(m[-1][1][5+i]-m[0][1][5+i])/t for i in range(len(CPU))]
        ma=[r[1][12]/1000 for r in m if len(r[1])>12]
        return '      caps: GPU level %.1f, CPU %s MHz; CPU: %s'%(caps[4],'/'.join('%.0f'%(c/1000) for c in caps[:4]),', '.join('%s %.0f'%x for x in zip(CPU,use)))+('; battery %.0f mA'%(sum(ma)/len(ma)) if ma else '')
    steps=[];thread={}
    for l in open(K+label+'.steps.txt'):
        p=l.split()
        if p and p[0]=='knocked': thread[int(p[3].rstrip(':'))]=l.split(': ',1)[1].strip()  # the GL thread's own numbers for the step
        if len(p)>=6 and p[0]=='knock': steps.append((int(p[1]),int(p[3]),float(p[5])))
    # Only changes from the recording's start on count. The trace shows a jump to 630-720 MHz when
    # the app starts and often nothing after it until the governor next moves, yet the viewfinder's
    # busy % is the same before a recording ("680 MHz") and after it ("231 MHz"): the way back down
    # isn't traced. A clip without a change after its start (2K) has no known clock.
    if steps: ev=[e for e in ev if e[0]>=steps[0][2]-2]
    freqs=sorted(set(round(mhz(s)) for _,s in ev))
    print(f"{label}: {len(ev)} clock changes, clocks seen {freqs} MHz, {len(samp)} busy samples, {len(steps)} steps")
    res=[]
    for i,(k,idx,t) in enumerate(steps):
        if k<0 or i+1>=len(steps): continue
        a=t+1.5; b=steps[i+1][2]
        bs=0;tt=0;work=0;wt=0;cl=0;unk=0
        for j in range(1,len(samp)):
            t0,t1=samp[j-1][0],samp[j][0]
            if t0<a or t1>b or samp[j][2]==0: continue
            frac=samp[j][1]/samp[j][2]; dt=t1-t0
            bs+=frac*dt; tt+=dt
            m=mean_clock(ev,t0,t1)
            if m is None: unk+=dt; continue
            work+=frac*m*dt; cl+=m*dt; wt+=dt
        if tt==0: continue
        res.append((k,idx,100*bs/tt, cl/wt if wt else 0, 100*work/wt if wt else 0, unk, wt))
    base={}
    for way in (0,LONG):
        b=[r[4] for r in res if r[0]==way and r[6]>0]
        if not b: continue
        base[way]=sum(b)/len(b)
        print(f"   baseline ({name(way)}) busy x MHz: {' '.join('%.0f'%(x/100) for x in b)} -> mean {base[way]/100:.0f}")
    for k,idx,busy,cl,work,unk,wt in res:
        b0=base.get(k&LONG,0)
        print(f"   step {idx:2d} knock {k:4d} {name(k):36s} busy {busy:5.1f} %"+(' [clock not known]' if wt==0 else f" at {cl:4.0f} MHz -> {work/100:6.1f} (busy x MHz)"
            +('' if k in (0,LONG) or not b0 else '  %+5.1f %% of the whole'%(100*(work-b0)/b0))+(f'  [{unk:.1f} s clock unknown]' if unk else ''))
            +(f'  | {thread[idx]}' if idx in thread else ''))
        a=steps[idx][2]+1.5; line=also(a,steps[idx+1][2] if idx+1<len(steps) else a+4.5)
        if line and '-c' in FLAGS: print(line)
