import argparse
import ctypes
import csv
import sys
import time
from datetime import datetime

class Utilization(ctypes.Structure):
    _fields_ = [('gpu', ctypes.c_uint), ('memory', ctypes.c_uint)]

parser = argparse.ArgumentParser()
parser.add_argument('--interval', type=float, default=1.0)
args = parser.parse_args()
lib = ctypes.CDLL(r'C:\Windows\System32\nvml.dll')
lib.nvmlInit_v2.restype = ctypes.c_int
lib.nvmlDeviceGetHandleByIndex_v2.argtypes = [ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p)]
lib.nvmlDeviceGetHandleByIndex_v2.restype = ctypes.c_int
lib.nvmlDeviceGetUtilizationRates.argtypes = [ctypes.c_void_p, ctypes.POINTER(Utilization)]
lib.nvmlDeviceGetUtilizationRates.restype = ctypes.c_int
lib.nvmlErrorString.argtypes = [ctypes.c_int]
lib.nvmlErrorString.restype = ctypes.c_char_p
lib.nvmlShutdown.restype = ctypes.c_int
writer = csv.writer(sys.stdout, lineterminator='\n')
writer.writerow(['timestamp_local', 'gpu_utilization_pct', 'memory_controller_utilization_pct', 'nvml_status'])
sys.stdout.flush()
while True:
    status = lib.nvmlInit_v2()
    handle = ctypes.c_void_p()
    if status == 0:
        status = lib.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(handle))
    metrics = Utilization()
    if status == 0:
        status = lib.nvmlDeviceGetUtilizationRates(handle, ctypes.byref(metrics))
    now = datetime.now().astimezone().isoformat(timespec='milliseconds')
    if status == 0:
        writer.writerow([now, metrics.gpu, metrics.memory, 'OK'])
    else:
        writer.writerow([now, '', '', lib.nvmlErrorString(status).decode('ascii', 'replace')])
    sys.stdout.flush()
    lib.nvmlShutdown()
    time.sleep(args.interval)
