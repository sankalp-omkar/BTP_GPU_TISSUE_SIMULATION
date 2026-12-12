import xml.etree.ElementTree as ET, glob, os, collections

def mesh(path):
 root=ET.parse(path).getroot(); pts=root.find('.//Points/DataArray'); pv=list(map(float,(pts.text or '').split())); n=len(pv)//3
 conn=root.find('.//Cells/DataArray[@Name="connectivity"]'); offs=root.find('.//Cells/DataArray[@Name="offsets"]')
 if conn is None:
  arr=root.findall('.//Cells/DataArray'); print('arrays',[(x.attrib,x.text[:20] if x.text else '') for x in arr]); return
 c=list(map(int,(conn.text or '').split())); o=list(map(int,(offs.text or '').split()));tris=[]; start=0
 for end in o: tris.append(c[start:end]);start=end
 ec=collections.Counter()
 for t in tris:
  for i in range(len(t)):
   a,b=t[i],t[(i+1)%len(t)];ec[tuple(sorted((a,b)))]+=1
 bd=sum(v==1 for v in ec.values()); non=sum(v>2 for v in ec.values());
 print(os.path.basename(path),'points',n,'cells',len(tris),'boundaryEdges',bd,'nonManifoldEdges',non,'edgeUse',collections.Counter(ec.values()))
for p in sorted(glob.glob(r'validation/integration/audit_scenes/tearing_state*.vtu'),key=lambda p:int(os.path.basename(p).split('state')[1].split('.')[0])):
 mesh(p)
