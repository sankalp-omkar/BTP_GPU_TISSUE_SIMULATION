from pathlib import Path
import csv
import math


ROOT = Path(__file__).resolve().parent


def read_state(path: Path):
    frames = {}
    time = None
    with path.open() as stream:
        for line in stream:
            if line.startswith("T="):
                time = float(line.split("=", 1)[1])
            elif line.startswith("  X="):
                values = [float(v) for v in line.split("=", 1)[1].split()]
                if len(values) % 3:
                    raise ValueError(f"{path}: coordinate count is not divisible by 3")
                frames[time] = values
    return frames


active = read_state(ROOT / "state_active.txt")
zero = read_state(ROOT / "state_zero.txt")
if active.keys() != zero.keys():
    raise SystemExit("Active and zero-stiffness snapshots have different times")
if not active:
    raise SystemExit("No WriteState frames found")

initial_active = active[min(active)]
initial_zero = zero[min(zero)]
if len(initial_active) != len(initial_zero):
    raise SystemExit("Active and zero-stiffness snapshots have different node counts")

rows = []
max_difference = (-1.0, None)
for time in sorted(active):
    av, zv = active[time], zero[time]
    if len(av) != len(zv) or len(av) != len(initial_active):
        raise SystemExit(f"Snapshot shape mismatch at t={time}")
    per_node_diff = []
    active_displacements = []
    zero_displacements = []
    squared_components = 0.0
    for i in range(0, len(av), 3):
        active_displacements.append(math.dist(av[i:i+3], initial_active[i:i+3]))
        zero_displacements.append(math.dist(zv[i:i+3], initial_zero[i:i+3]))
        d = math.dist(av[i:i+3], zv[i:i+3])
        per_node_diff.append(d)
    max_node_difference = max(per_node_diff, default=0.0)
    if max_node_difference > max_difference[0]:
        max_difference = (max_node_difference, time)
    for a, z in zip(av, zv):
        squared_components += (a - z) ** 2
    rows.append({
        "time": time,
        "nodes": len(av) // 3,
        "node0_active_z": av[2],
        "node0_zero_z": zv[2],
        "node0_z_difference": av[2] - zv[2],
        "max_node_L2_active_vs_zero": max_node_difference,
        "rms_component_active_vs_zero": math.sqrt(squared_components / len(av)),
        "max_displacement_active": max(active_displacements, default=0.0),
        "max_displacement_zero": max(zero_displacements, default=0.0),
    })

out = ROOT / "active_zero_position_comparison.csv"
with out.open("w", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

target = min(rows, key=lambda row: abs(row["time"] - 0.04))
print(f"frames={len(rows)} nodes={rows[0]['nodes']}")
print(f"t={target['time']:.2f}: node0 z active={target['node0_active_z']:.8g}, zero={target['node0_zero_z']:.8g}, delta={target['node0_z_difference']:.8g}")
print(f"maximum active-vs-zero per-node L2={max_difference[0]:.8g} at t={max_difference[1]:.2f}")
print(f"t={rows[-1]['time']:.2f}: max displacement active={rows[-1]['max_displacement_active']:.8g}, zero={rows[-1]['max_displacement_zero']:.8g}")
print(f"CSV={out}")
