import xml.etree.ElementTree as ET, math, glob, os

def load(p):
 r=ET.parse(p).getroot(); a=r.find('.//Points/DataArray'); v=list(map(float,(a.text or '').split()));return [v[i:i+3] for i in range(0,len(v),3)]
files=sorted(glob.glob(r'validation/integration/audit_scenes/tearing_state*.vtu'))
base=load(files[0])
for p in files:
 pts=load(p); common=min(len(base),len(pts)); ds=[math.dist(base[i],pts[i]) for i in range(common)];
 print(os.path.basename(p), 'n',len(pts),'maxDisp',round(max(ds),6),'meanDisp',round(sum(ds)/len(ds),6),'p95',round(sorted(ds)[int(.95*(len(ds)-1))],6))
