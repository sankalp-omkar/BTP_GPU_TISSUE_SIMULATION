import xml.etree.ElementTree as ET, math, glob, os

def load(p):
 root=ET.parse(p).getroot(); a=root.find('.//Points/DataArray'); v=list(map(float,(a.text or '').split()));return [v[i:i+3] for i in range(0,len(v),3)]
files=sorted(glob.glob(r'validation/integration/audit_scenes/deformation_state*.vtu'),key=lambda p:int(os.path.basename(p).split('state')[1].split('.')[0]))
base=load(files[0])
for p in files:
 pts=load(p); ds=[math.dist(base[i],pts[i]) for i in range(min(len(base),len(pts)))]; finite=all(math.isfinite(x) for v in pts for x in v); mins=[min(v[k] for v in pts) for k in range(3)]; maxs=[max(v[k] for v in pts) for k in range(3)];
 print(os.path.basename(p),'n=',len(pts),'finite=',finite,'maxDisp=',round(max(ds),6),'meanDisp=',round(sum(ds)/len(ds),6),'bbox=',*[round(x,4) for x in mins],*[round(x,4) for x in maxs])
