"""Show how well your calibration captures cover each gaze angle (counts per 10-degree cell).
Usage: python gaze_coverage.py [capture folder or .bin ...]   (default: live ModelData folder)"""
import struct, sys, os, glob
FMT='=ffffffffffffffffqqqiii'; SZ=struct.calcsize(FMT)
GOOD=1<<30; GAZE=1<<0
def scan(path):
    rows=[]
    with open(path,'rb') as f:
        while True:
            h=f.read(SZ)
            if len(h)<SZ: break
            v=struct.unpack(FMT,h)
            ll,rl=v[20],v[21]
            if ll<0 or rl<0 or ll>10<<20 or rl>10<<20: break
            f.seek(ll+rl,1)
            rows.append(v)
    return rows
def grid(pts, lo=-45, hi=45, step=10):
    edges=list(range(lo,hi+1,step)); n=len(edges)-1
    g=[[0]*n for _ in range(n)]; out=0
    for p,y in pts:
        if not(lo<=p<hi and lo<=y<hi): out+=1; continue
        g[int((p-lo)//step)][int((y-lo)//step)]+=1
    print("      yaw->"+"".join(f"{e:>6}" for e in edges[:-1]))
    for i in range(n): print(f"pitch{edges[i]:>4} "+"".join(f"{c:>6}" for c in g[i]))
    print(f"  outside +/-45 (clipped in training): {out}")
paths=[]
APPDATA=os.environ.get("APPDATA") or os.environ.get("XDG_CONFIG_HOME") or os.path.expanduser("~/.config")  # same as babble_model.py
for a in (sys.argv[1:] or [os.path.join(APPDATA,"ProjectBabble","ModelData")]): paths+= sorted(glob.glob(os.path.join(a,'*.bin'))) if os.path.isdir(a) else [a]
allL=[]; allR=[]
for p in paths:
    r=scan(p); g=[v for v in r if v[19]&GOOD and v[19]&GAZE]
    print(f"{os.path.basename(p):14} frames={len(r):6} good+gaze={len(g):6}")
    allL+=[(v[5],v[6]) for v in g]; allR+=[(v[7],v[8]) for v in g]
for name,pts in (("LEFT",allL),("RIGHT",allR)):
    if not pts: continue
    ps=[p for p,_ in pts]; ys=[y for _,y in pts]
    print(f"\n{name} eye: n={len(pts)} pitch[{min(ps):.1f},{max(ps):.1f}] yaw[{min(ys):.1f},{max(ys):.1f}]  (counts per 10deg cell)")
    grid(pts)
