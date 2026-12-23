"""Local worker sizing. Resource probes are advisory, not input limits."""
from pathlib import Path
import os,sys

def free_ram():
    try:
        if sys.platform=='win32':
            import ctypes as c
            class Status(c.Structure):
                _fields_=[('length',c.c_uint32),('load',c.c_uint32),('total',c.c_uint64),
                          ('available',c.c_uint64),('remaining',c.c_uint64*5)]
            status=Status()
            status.length=c.sizeof(status)
            if c.windll.kernel32.GlobalMemoryStatusEx(c.byref(status)):return status.available
        elif sys.platform.startswith('linux'):
            amount=int(Path('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0])*1024
            root=Path('/sys/fs/cgroup')
            if (root/'memory.max').is_file():
                limit=(root/'memory.max').read_text().strip()
                if limit!='max':amount=min(amount,max(0,int(limit)-int((root/'memory.current').read_text())))
            return amount
        elif hasattr(os,'sysconf'):
            pages=os.sysconf('SC_AVPHYS_PAGES')
            if pages>0:return pages*os.sysconf('SC_PAGE_SIZE')
    except (OSError,ValueError,IndexError,AttributeError):pass
    return None

def worker_count(request=0):
    cores=os.cpu_count() or 1
    try:cores=min(cores,len(os.sched_getaffinity(0)))
    except (OSError,AttributeError):pass
    try:
        quota,period=Path('/sys/fs/cgroup/cpu.max').read_text().split()
        if quota!='max':cores=min(cores,max(1,int(quota)//int(period)))
    except (OSError,ValueError,ZeroDivisionError):pass
    if request>0:return max(1,min(request,cores))
    ram=free_ram()
    cap=2 if ram is None else 1 if ram<2*1024**3 else 2 if ram<5*1024**3 else 4
    return max(1,min(cap,cores-1))

def worker_env():
    env=os.environ.copy()
    for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
        env[key]='1'
    if sys.platform.startswith('linux'):
        # Some Blender distributions use jemalloc, others use glibc.
        # Bound unused arenas and relinquish large mappings between stages.
        env.setdefault("MALLOC_CONF","narenas:2,retain:false,dirty_decay_ms:250,muzzy_decay_ms:0")
        env.setdefault("MALLOC_ARENA_MAX","2")
    return env
