from pathlib import Path
import csv
import math


ROOT = Path(__file__).resolve().parent


def read_frames(filename):
    frames = []
    current_time = None
    with (ROOT / filename).open() as stream:
        for line in stream:
            if line.startswith("T="):
                current_time = float(line.split("=", 1)[1])
            elif line.startswith("  X="):
                values = [float(item) for item in line.split("=", 1)[1].split()]
                frames.append((current_time, values))
    return frames


gpu = read_frames("fem_cpu_gpu_gpu_positions.txt")
cpu = read_frames("fem_cpu_gpu_cpu_positions.txt")
if len(gpu) != len(cpu):
    raise SystemExit(f"frame count mismatch: GPU={len(gpu)} CPU={len(cpu)}")

rows = []
overall_max = 0.0
overall_rms_sq = 0.0
overall_components = 0
overall_node_l2 = 0.0
for (tg, gv), (tc, cv) in zip(gpu, cpu):
    if tg != tc or len(gv) != len(cv):
        raise SystemExit(f"frame shape/time mismatch: GPU t={tg}, CPU t={tc}")
    errors = [a - b for a, b in zip(gv, cv)]
    max_component = max(map(abs, errors), default=0.0)
    rms = math.sqrt(sum(e * e for e in errors) / max(1, len(errors)))
    max_node = max(
        math.sqrt(errors[i] ** 2 + errors[i + 1] ** 2 + errors[i + 2] ** 2)
        for i in range(0, len(errors), 3)
    )
    overall_max = max(overall_max, max_component)
    overall_node_l2 = max(overall_node_l2, max_node)
    overall_rms_sq += sum(e * e for e in errors)
    overall_components += len(errors)
    rows.append((tg, len(gv) // 3, max_component, rms, max_node))

csv_path = ROOT / "fem_cpu_gpu_position_errors.csv"
with csv_path.open("w", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(("time_scene_units", "vertices", "max_abs_component_error", "rms_component_error", "max_node_l2_error"))
    writer.writerows(rows)

print(f"frames compared: {len(rows)}; vertices per frame: {rows[0][1] if rows else 0}")
print(f"overall max abs component error: {overall_max:.9e} scene units")
print(f"overall RMS component error: {math.sqrt(overall_rms_sq/max(1, overall_components)):.9e} scene units")
print(f"overall max per-node L2 error: {overall_node_l2:.9e} scene units")
print(f"CSV: {csv_path}")
for target in (0.3, 0.5, 0.99):
    row = min(rows, key=lambda entry: abs(entry[0] - target))
    print(f"t={row[0]:.2f}: max component={row[2]:.9e}, RMS={row[3]:.9e}, max node-L2={row[4]:.9e}")
