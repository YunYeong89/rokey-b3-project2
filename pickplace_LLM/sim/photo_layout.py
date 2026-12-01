"""사진 3장(2212x1659 로 줄인 좌표)에서 카메라 3대와 상품 위치를 같이 푸는 계산 — data/fixed_shelf_photo.json 의 근거.
축척: 350ml 캔(지름 66 · 높이 122mm). 원점 = 로봇 받침 중심, +x 봉투, -y 매대, z=0 탁자. 실행: python3 sim/photo_layout.py
상자 좌표는 Grounding DINO tiny 결과를 사람이 보듯 확대해 다듬은 값 (이름이 틀린 것은 고침)."""
import numpy as np, json
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R
N=np.nan; W,H=2212,1659; C0=np.array([W/2,H/2])
# base frame: +x 봉투쪽, -y 매대쪽, z=0 탁자
bolt={2:{'A0':(1081,1258),'A1':(1133,1351),'A2':(1201,1474),'A3':(1291,1641),'B0':(879,1271),'B1':(905,1369),'B2':(938,1500),'C0':(662,1285),'C1':(657,1389),'C2':(649,1531),'E2':(438,1553)},
 3:{'A3':(297,1391),'B3':(228,1326),'C3':(170,1269),'D3':(121,1221),'A2':(508,1318),'B2':(429,1263),'C2':(360,1216),'E2':(320,1187)},
 1:{'A0':(1381,1138),'B0':(1395,1218),'C0':(1412,1318),'D0':(1433,1445),'A1':(1596,1140),'A2':(1815,1139)}}
hole={1:{(1,-1):(1557,1034),(1,1):(1753,1035)},2:{(1,-1):(1418,1306),(1,1):(1527,1416),(-1,1):(1749,1400)},3:{(1,1):(638,1387),(-1,1):(755,1470),(-1,-1):(949,1379)}}
# bbox l,r,t,b
bb={'ramen_f':{1:(414,569,661,834),2:(880.5,976,719,828),3:(1192,1279,753.5,855.8)},
'ramen_b':{1:(224,389,661,839),2:(851.8,N,708,809),3:(N,1328,742.5,837.9)},
'lime':{1:(583,671,617,788),2:(1065,1126,717,836),3:(1305.7,1368.7,758,879.4)},
'cokeA':{1:(N,734,604,758),2:(1182,1249.5,722,839.5),3:(1401,1471.5,767.4,898)},
'cokeB':{1:(567,N,580,718),2:(1283.6,1343.3,714,822.6),3:(1610.8,1683.6,764.5,897.4)},
'gold':{1:(564,N,565,N),2:(1389,N,712,814),3:(1797,1877,767,908)},
'cider':{1:(675,737,558,N),2:(1407.5,1460,713,830),3:(1718,1784,768.5,924.5)},
'tunaL':{1:(428.6,554.7,1272.7,1359),2:(857.7,934.7,1096,1152.4),3:(1208,1278.6,1101,1154.8)},
'tunaR':{1:(N,597,1217.5,1303.7),2:(940,1017.6,1095,1149),3:(1265,1340,1120,1176.8)}}
names=list(bb); BK=sorted({k for d in bolt.values() for k in d})
kind=lambda n:'ramen' if n[:3]=='ram' else 'tuna' if n[:4]=='tuna' else 'cider' if n=='cider' else 'can'
th=np.linspace(0,2*np.pi,24,endpoint=False); circ=np.c_[np.cos(th),np.sin(th)]
def prof(k,d):
    if k=='can': return [(0,25),(9,33),(105,33),(120,27),(122,27)]
    if k=='cider': return [(0,d[0]-5),(8,d[0]),(d[1]-10,d[0]),(d[1],d[0]-2)]
    if k=='ramen': return [(0,d[2]),(d[1]-6,d[0]-2),(d[1],d[0])]
    return [(0,d[0]-1),(3,d[0]),(d[1]-2,d[0]),(d[1],d[0])]
# params
def unpack(p):
    i=0; o={}
    o['f']=np.exp(p[0:3]); i=3; o['cam']={}
    for c in(1,2,3): o['cam'][c]=(p[i:i+3],p[i+3:i+6]*1000); i+=6
    o['s'],o['zh'],o['zu'],o['zl']=p[i:i+4]*100; i+=4
    o['cx']=dict(zip('ABCDE',p[i:i+5]*100)); i+=5
    o['ry']=dict(zip('0123',p[i:i+4]*100)); i+=4
    o['P']={n:p[i+2*k:i+2*k+2]*100 for k,n in enumerate(names)}; i+=2*len(names)
    o['dim']={'cider':p[i:i+2]*100,'ramen':p[i+2:i+5]*100,'tuna':p[i+5:i+7]*100}; i+=7
    o['bp']=p[i:i+2]*100; i+=2   # base offset relative to bolts handled: hole center=0
    return o
def proj(o,c,X):
    rv,C=o['cam'][c]; Q=R.from_rotvec(rv).apply(np.atleast_2d(X)-C); z=np.maximum(Q[:,2:],50)
    return o['f'][c-1]*Q[:,:2]/z+C0
def look(C,t):
    z=np.array(t,float)-C; z/=np.linalg.norm(z); x=np.cross(z,[0,0,1]); x/=np.linalg.norm(x); y=np.cross(z,x)
    return R.from_matrix(np.array([x,y,z])).as_rotvec()
def res(p,detail=False):
    o=unpack(p); r=[]; D=[]
    def add(tag,v,s): r.extend(np.asarray(v)/s); D.append((tag,np.round(v,1)))
    for c,d in bolt.items():
        for k,uv in d.items(): add(f'{c}{k}',proj(o,c,[o['cx'][k[0]],o['ry'][k[1]],0])[0]-uv,2.5)
    for c,d in hole.items():
        for (a,b),uv in d.items(): add(f'{c}h{a}{b}',proj(o,c,[a*o['s'],b*o['s'],o['zh']])[0]-uv,4)
    for n in names:
        k=kind(n); pr=prof(k,o['dim'].get(k)); z0=o['zl'] if k=='tuna' else o['zu']
        X=np.vstack([np.c_[circ*rr+o['P'][n],np.full(24,z0+h)] for h,rr in pr])
        for c,bx in bb[n].items():
            u=proj(o,c,X); q=np.array([u[:,0].min(),u[:,0].max(),u[:,1].min(),u[:,1].max()])-bx
            add(f'{c}{n}',q[~np.isnan(q)],2.5)
    lf=np.log(o['f']); 
    r+=list((lf-lf.mean())/0.03)+[(lf.mean()-np.log(1750))/0.25]
    r+=list((o['dim']['cider']-[26.5,134])/[2,4])+list((o['dim']['ramen']-[49,106,35])/[2,4,3])+list((o['dim']['tuna']-[42,42])/[3,4])+[(o['zh']-18)/8]+list(o['bp'])
    return D if detail else np.array(r)
if __name__=='__main__':
    best=None
    rng=np.random.default_rng(0)
    for t in range(2):
        j=lambda s:rng.normal(0,s,3)
        cs={1:np.array([1500,-200,700])+j(150),2:np.array([300,1200,700])+j(150),3:np.array([-700,900,900])+j(150)}
        tg={1:(0,-300,150),2:(150,-400,150),3:(150,-350,150)}
        p=list(np.log([1750]*3))
        for c in(1,2,3): p+=list(look(cs[c],tg[c]))+list(cs[c]/1000)
        p+=[.9,.18,2.5,-.2]+[2,3,4,5,4.6]+[-2,-1,0,1]
        x0={'ramen_f':(300,-780),'ramen_b':(330,-850),'lime':(150,-760),'cokeA':(60,-760),'cokeB':(-60,-820),'gold':(-200,-850),'cider':(-200,-780),'tunaL':(330,-780),'tunaR':(240,-780)}
        for n in names: p+=list(np.array(x0[n])/100)
        p+=[.265,1.34,.49,1.06,.35,.42,.42,0,0]
        try: s=least_squares(res,p,loss='soft_l1',max_nfev=300,x_scale='jac')
        except Exception as e: continue
        if best is None or s.cost<best.cost: best=s; print(t,round(s.cost,1),np.round(np.exp(s.x[:3])))
    o=unpack(best.x); pass
    J=best.jac; cov=np.linalg.pinv(J.T@J)*2*best.cost/max(1,J.shape[0]-J.shape[1]); sd=np.sqrt(np.diag(cov))
    ss=unpack(sd)
    print('obs',J.shape)
    for k in('s','zh','zu','zl'): print(k,round(o[k],1),'±',round(ss[k],1))
    print('cols',{k:round(v) for k,v in o['cx'].items()},'rows',{k:round(v) for k,v in o['ry'].items()})
    for c in o['cam']: print('cam',c,np.round(o['cam'][c][1]),'f',round(o['f'][c-1]))
    for n in names: print(n,np.round(o['P'][n]),'±',np.round(ss['P'][n]))
    print(o['dim'])
    for t,v in res(best.x,True):
        if len(v) and np.abs(v).max()>5: print('  resid',t,v)
