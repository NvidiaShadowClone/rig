"""Run with the engine folder on sys.path, or pass a different engine folder as argument."""
import sys,time
from pathlib import Path
import numpy as np
sys.path.insert(0,sys.argv[1] if len(sys.argv)>1 else str(Path(__file__).resolve().parents[1]/'engine'))
import weights

def main():
    n=300000
    a=np.arange(n,dtype=np.int32)
    e=np.column_stack([np.tile(a,3),np.concatenate([(a+j)%n for j in (1,500,501)])])
    w=np.zeros((n,51),np.float32)
    w[a,(a//500)%51]=1
    mask=np.ones_like(w,dtype=bool)
    t=time.monotonic()
    if hasattr(weights,'smooth_series'):
        source=weights.smooth_series(w,e,mask,w)
    else:
        source=((i,weights.smooth_candidate(w,e,mask,w,i)) for i in (6,18))
    for count,q in source:
        print(count,weights.verify(q,mask),flush=True)
        del q
    print('Seconds',time.monotonic()-t)
    if sys.platform.startswith('linux'):
        import resource
        print('Peak RSS (KiB)',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)

if __name__=='__main__':main()
