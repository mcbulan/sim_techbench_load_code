"""v24: slow drift is applied to control sessions, and false alarms per hour are measured.
Control = 49 sessions (5.68 hours). Drift is a linear ramp from 0 to the full level over the session in normalized feature space.
Models: boosting (trained in each fold only on the training fold) and Mamba-only 60 epochs (fold weights).
Case types: imu_bias, imu_gain, emg_drift (random sign), mdf_shift (a fraction of the training signature, MDF and MNF downwards)."""
import json, os, sys, zlib, numpy as np, torch
from data import load_sessions, Normalizer, Item, collate, node_index, modality_mask
from models import build
from train import make_folds, forward
from evaluate import alarms, ALPHA, THETA, THETA_LOW, NCONS
from sklearn.ensemble import HistGradientBoostingClassifier
torch.set_num_threads(2)
S=load_sessions('data/v5_train/npz'); folds=make_folds([s.subject for s in S],5)
RES='results_v5_ep60/MambaOnly_calib_ep60'
lg=json.load(open(os.path.join(RES,'log.json')))['args']
idx=torch.from_numpy(node_index()); mm=torch.from_numpy(modality_mask(lg['modality']))
def is_ctl(s): return bool(int(s.fatigue_off)) or float(s.onset_t)<=0
SPEC=np.array([78+3*c+j for c in range(22) for j in (1,2)])
CASES=[('clean',0),('imu_bias',1.0),('imu_bias',2.0),('imu_gain',0.25),('imu_gain',0.5),
       ('emg_drift',1.0),('emg_drift',2.0),('mdf_shift',0.25),('mdf_shift',0.5),('mdf_shift',1.0)]
def drift(z,raw_over_sd,kind,lev,sig,rng):
    z=z.copy(); T=z.shape[0]; r=np.linspace(0,1,T)[:,None].astype(np.float32)
    if kind=='imu_bias': z[:,:78]+=lev*r*rng.choice([-1.0,1.0],78).astype(np.float32)[None]
    elif kind=='imu_gain': z[:,:78]+=lev*r*raw_over_sd[:,:78]
    elif kind=='emg_drift': z[:,78:144]+=lev*r*rng.choice([-1.0,1.0],66).astype(np.float32)[None]
    elif kind=='mdf_shift': z[:,SPEC]+=lev*r*sig[SPEC][None]
    return np.clip(z,-8,8).astype(np.float32)
out={c[0]+':'+str(c[1]):{m:dict(n_alarm=0,hours=0.0,sess_alarm=0,n=0) for m in ('gbm','mamba')} for c in CASES}
sigs={}
for k,ts in enumerate(folds):
    tr=[s for s in S if s.subject not in ts]; te=[s for s in S if s.subject in ts and is_ctl(s)]
    nm=Normalizer('calib').fit(tr)
    X=np.concatenate([nm.transform(s) for s in tr]); y=np.concatenate([s.F>=0.2 for s in tr])
    clf=HistGradientBoostingClassifier(max_iter=200,learning_rate=0.1,random_state=0).fit(X,y)
    # training signature: mean of late fatigue (F>=0.4) minus the mean of control sessions, in normalized space
    late=[];ctl=[]
    for s in tr:
        z=nm.transform(s)
        if is_ctl(s): ctl.append(z[24:])
        else: late.append(z[s.F>=0.4])
    sig=np.concatenate(late).mean(0)-np.concatenate(ctl).mean(0); sigs[k]=float(np.abs(sig[SPEC]).mean())
    model=build(lg['model']); model.load_state_dict(torch.load(os.path.join(RES,f'fold{k}.pt'),map_location='cpu')); model.eval()
    for s in te:
        z0=nm.transform(s); rawsd=((s.x)/nm.sd).astype(np.float32)
        for ci,(kind,lev) in enumerate(CASES):
            reps=1 if kind in('clean','imu_gain','mdf_shift') else 3
            for r in range(reps):
                rng=np.random.default_rng(1000*k+10*r+zlib.crc32(s.name.encode())%97)
                z=z0 if kind=='clean' else drift(z0,rawsd,kind,lev,sig,rng)
                p1=clf.predict_proba(z)[:,1]
                it=Item(s,nm); it.x=torch.from_numpy(z)
                with torch.no_grad(): o=forward(model,collate([it])['x'],idx,mm)
                p2=torch.sigmoid(o['fat'])[0].numpy()
                for m,p in (('gbm',p1),('mamba',p2)):
                    a,_=alarms(p,THETA,THETA_LOW,NCONS,ALPHA); d=out[kind+':'+str(lev)][m]
                    d['n_alarm']+=len(a); d['hours']+=float(s.t_end[-1])/3600; d['sess_alarm']+=int(len(a)>0); d['n']+=1
    print('fold',k,'done',flush=True)
for key,v in out.items():
    for m,d in v.items(): d['fa_h']=round(d['n_alarm']/d['hours'],2); d['frac_sess']=round(d['sess_alarm']/d['n'],2); d['hours']=round(d['hours'],2)
    print(key,{m:(d['fa_h'],d['frac_sess'],d['n']) for m,d in v.items()},flush=True)
out['_sig_mean_abs_spec']=sigs
json.dump(out,open('results_v24/drift.json','w'),indent=1)
