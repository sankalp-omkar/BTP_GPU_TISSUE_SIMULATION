import xml.etree.ElementTree as ET
import math, glob, os
for path in sorted(glob.glob(r'validation/integration/audit_scenes/tearing_state*.vtu')):
    root=ET.parse(path).getroot()
    points=root.find('.//Points/DataArray')
    vals=list(map(float, (points.text or '').split()))
    pts=[vals[i:i+3] for i in range(0,len(vals),3)]
    finite=[p for p in pts if all(math.isfinite(x) for x in p)]
    mins=[min(p[k] for p in finite) for k in range(3)]
    maxs=[max(p[k] for p in finite) for k in range(3)]
    means=[sum(p[k] for p in finite)/len(finite) for k in range(3)]
    maxrad=max(math.sqrt(sum(x*x for x in p)) for p in finite)
    maxabs=max(abs(x) for p in finite for x in p)
    print(os.path.basename(path), 'n=',len(pts),'finite=',len(finite),'min=',*[round(x,5) for x in mins],'max=',*[round(x,5) for x in maxs],'mean=',*[round(x,5) for x in means],'max_radius=',round(maxrad,5),'max_abs=',round(maxabs,5))
