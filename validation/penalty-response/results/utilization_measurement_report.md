# CPU and GPU Utilization Measurement

> **Historical standalone GPU run (2026-11-06):** this report predates the fresh CPU-vs-CUDA comparison recorded on 2026-11-17. Use [`cpu_gpu_comparison_report.md`](cpu_gpu_comparison_report.md) for current measurements, exit-code capture, idle baselines, and updated utilization values. This report is retained as an earlier independent utilization capture.

**Date:** 2026-11-06  
**Scene:** `validation/penalty-response/scenes/contact_100x100.scn`  
**Run:** 5,000 batch steps, `dt=0.01`, on the RTX 4050 Laptop GPU

## Results

| Measurement | Result | Scope |
|---|---:|---|
| SOFA simulation duration | 22.1423 s | SOFA's batch log, 5,000 iterations |
| SOFA-reported rate | 225.812 steps/s | Synthetic batch scene; no GUI or haptics |
| SOFA process CPU time | 20.047 s | Windows process CPU accounting |
| Process CPU utilization | 84.65% of one logical processor | `100 × process CPU seconds / measured process wall seconds` |
| Logical processors | 20 | `Environment.ProcessorCount` |
| Process CPU, normalized to whole machine | 4.23% | `84.65 / 20`; this is the SOFA process share, not total system usage |
| GPU busy, mean | 25.48% | Device-wide `nvidia-smi` utilization, 108 samples at about 200 ms intervals during the process window |
| GPU busy, peak sample | 53% | Device-wide peak sample during that window |
| GPU memory-controller utilization, mean | 0% | `nvidia-smi utilization.memory`; this is not VRAM capacity/occupancy |

## How to interpret this

SOFA used about **0.85 of one logical CPU core on average** in this workload, or **4.23% of the machine's aggregate 20-logical-processor capacity**. This is the SOFA process only; it is not a measurement of all processes on the computer.

The RTX 4050 reported **25.48% mean device-wide busy time** over the measured run window. This is a whole-device metric, so any concurrent desktop/application GPU work is included. Nsight Systems' earlier WDDM GPU metric samples were all zero despite CUDA kernels in the trace; this measurement uses `nvidia-smi` polling instead. Windows per-process `GPU Engine` counters did not provide a usable CUDA compute-engine attribution, so do not describe 25.48% as SOFA-only GPU utilization.

The measured GPU busy percentage is a time average across the run, not SM occupancy and not a percentage of all GPU cores that stayed active. Nsight Compute's achieved occupancy/throughput figures are per-kernel counters and answer a different question. See `nsight_gpu_profile_report.md` for kernel and transfer data.

This is an integration benchmark on a synthetic flat mesh. It does not establish utilization or frame rate for the final GUI/haptics scene or representative anatomical tissue. The batch loop rate is not directly equivalent to interactive FPS.

## Method

The 25.48% result above came from the original `nvidia-smi` 200 ms polling capture. Later long polling attempts returned `Unknown Error`, so the reusable `measure_utilization.ps1` script has since been changed to use `nvml_gpu_sampler.py`. That sampler reinitializes NVML for each query; valid samples arrive roughly once per second. The PowerShell script samples the SOFA process's `TotalProcessorTime` while it is alive. CPU utilization is calculated as:

```text
one-core CPU % = 100 × (SOFA process CPU seconds / SOFA process wall seconds)
whole-machine share % = one-core CPU % / 20 logical processors
GPU busy % = arithmetic mean of device GPU utilization samples in the process window
```

The GPU sample window is selected by timestamps between process launch and process exit. NVML's memory utilization reports how busy the memory controller was, not how much VRAM was allocated. For an idle-baseline and CPU-vs-GPU comparison on the same workload, see [`cpu_gpu_comparison_report.md`](cpu_gpu_comparison_report.md); it uses a later capture and a persistent sampler that reinitializes NVML for each sample because repeated queries in one NVML session returned errors on this driver.

## Evidence files

- `measure_utilization.ps1` — measurement script.
- `utilization_summary.txt` and `utilization_summary.json` — calculated values.
- `util_sofa_cpu_samples.csv` — sampled cumulative CPU seconds for the SOFA process.
- `util_nvidia_smi.csv` — raw timestamped samples from the original capture (108 samples fell inside the measured process interval).
- `util_sofa_5000.log` — SOFA output; includes the 5,000-iteration completion line and rate.
- `util_sofa_5000_stderr.log`, `util_nvidia_smi_stderr.log` — stderr captures.

The SOFA stderr capture includes optional-plugin autoload messages such as missing `MultiThreading` and other components. SOFA's batch log nevertheless records all 5,000 iterations as completed. This measurement does not claim a warning-free startup or record the process exit code.

## Limits

- The GPU utilization percentage is device-wide and can include other applications.
- The run is finite and scene-specific; it is not representative of GUI rendering, haptics, or a full surgical model.
- CPU percentage is process CPU time divided by elapsed time; it can exceed 100% if the process uses multiple cores. The normalized 4.23% is this process's share of the machine's logical CPU capacity.
- The utility script's process exit code was not captured. Successful completion is evidenced by SOFA's own `5000 iterations done` log line; do not cite this run as an exit-code check.
