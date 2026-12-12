import glob
import math
import os
import xml.etree.ElementTree as ET


def load_points(path):
    root = ET.parse(path).getroot()
    raw = list(map(float, root.find('.//Points/DataArray').text.split()))
    return [raw[i:i + 3] for i in range(0, len(raw), 3)]


for prefix in ('tearing_state', 'tearing_gravity0_state', 'tearing_stiff_state', 'tearing_slow_state', 'tearing_veryslow_state', 'tearing_damped_state'):
    paths = sorted(
        glob.glob(f'validation/integration/audit_scenes/{prefix}*.vtu'),
        key=lambda p: int(os.path.basename(p).split('state')[1].split('.')[0]),
    )
    if not paths:
        continue
    initial = load_points(paths[0])
    print(prefix)
    for path in [paths[0], *paths[::10], paths[-1]]:
        points = load_points(path)
        count = min(len(initial), len(points))
        displacement = [math.dist(initial[i], points[i]) for i in range(count)]
        finite = all(math.isfinite(c) for p in points for c in p)
        ymin, ymax = min(p[1] for p in points), max(p[1] for p in points)
        zmin, zmax = min(p[2] for p in points), max(p[2] for p in points)
        print(
            f'  {os.path.basename(path):34s} n={len(points):4d} finite={finite!s:5s} '
            f'maxDisp={max(displacement):8.3f} meanDisp={sum(displacement)/count:8.3f} '
            f'y=[{ymin:8.3f},{ymax:8.3f}] z=[{zmin:8.3f},{zmax:8.3f}]'
        )
