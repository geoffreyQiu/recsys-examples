"""Record native NVML device-busy sample timestamps for later window-weighted joins."""
import argparse
import csv
import ctypes as C
from pathlib import Path
import time

class Value(C.Union):
    _fields_=[('ui',C.c_uint),('ull',C.c_ulonglong),('d',C.c_double)]

class Sample(C.Structure):
    _fields_=[('timestamp',C.c_ulonglong),('value',Value)]

class Util(C.Structure):
    _fields_=[('gpu',C.c_uint),('memory',C.c_uint)]

def monitor(out,stop):
    lib=C.CDLL('libnvidia-ml.so.1')
    def check(code):
        if code:raise RuntimeError(f'NVML error {code}')
    check(lib.nvmlInit_v2())
    count=C.c_uint()
    check(lib.nvmlDeviceGetCount_v2(C.byref(count)))
    devices=[]
    for i in range(count.value):
        h,uid=C.c_void_p(),C.create_string_buffer(96)
        check(lib.nvmlDeviceGetHandleByIndex_v2(i,C.byref(h)))
        check(lib.nvmlDeviceGetUUID(h,uid,96))
        devices.append((h,uid.value.decode()))
    last=[0]*len(devices)
    mode=[None]*len(devices)
    with out.open('x',buffering=65536) as fp:
        w=csv.writer(fp)
        w.writerow(['uuid','timestamp_us','busy_pct','method'])
        while True:
            for i,(h,uid) in enumerate(devices):
                if mode[i]!='poll':
                    kind,n=C.c_uint(),C.c_uint(1024)
                    buf=(Sample*1024)()
                    rc=lib.nvmlDeviceGetSamples(h,1,C.c_ulonglong(last[i]),C.byref(kind),C.byref(n),buf)
                    if rc==0:
                        if kind.value!=1:raise ValueError(f'expected NVML unsigned int, got {kind.value}')
                        for s in buf[:n.value]:
                            if s.timestamp<=last[i]:continue
                            if s.value.ui>100:raise ValueError(s.value.ui)
                            w.writerow((uid,s.timestamp,s.value.ui,'native'))
                            last[i]=s.timestamp
                        mode[i]='native'
                    elif rc==6:pass   # NVML_ERROR_NOT_FOUND: no newer sample yet
                    elif rc==3 and mode[i] is None:mode[i]='poll'
                    else:check(rc)
                if mode[i]=='poll':
                    v=Util()
                    check(lib.nvmlDeviceGetUtilizationRates(h,C.byref(v)))
                    w.writerow((uid,time.time_ns()//1000,v.gpu,'poll'))
            fp.flush()
            if stop.exists():break
            time.sleep(.25)
    lib.nvmlShutdown()

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('out',type=Path)
    parser.add_argument('stop',type=Path)
    a=parser.parse_args()
    monitor(a.out,a.stop)
