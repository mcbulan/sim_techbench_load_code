"""Threshold independent metric: the true fatigue level F at the moment the first alarm is given."""
import json, numpy as np
from evaluate import load_preds, alarms, THETA, THETA_LOW, NCONS, ALPHA
R='results_v5_baselines/'
M = {'Clock': R+'B1c_clock_cal', 'Oracle label clock': R+'B3_clock_oracle_label', 'MDF threshold': R+'B5_mdf_threshold',
     'CUSUM MDF': R+'B6_cusum_mdf','CUSUM sEMG': R+'B7_cusum_emg', 'Boosting': R+'B4_gbm_features', 'State space': 'results_v5_ep60/MambaOnly_calib_ep60'}
out={}
for nm,p in M.items():
    P=load_preds(p); fs=[]; none=0; n=0
    for k,d in P.items():
        if int(d['fatigue_off']) or float(d['onset_t'])<=0: continue
        n+=1; idx,_=alarms(d['p_fat'],THETA,THETA_LOW,NCONS,ALPHA)
        if len(idx)==0: none+=1; continue
        fs.append(float(np.asarray(d['F'])[idx[0]]))
    fs=np.array(fs)
    out[nm]=dict(n=n,no_alarm=none,F_med=float(np.median(fs)),F_q25=float(np.percentile(fs,25)),F_q75=float(np.percentile(fs,75)),
                 frac_F_lt_0p1=float((fs<0.1).mean()),frac_F_ge_0p1_lt_0p4=float(((fs>=0.1)&(fs<0.4)).mean()),frac_F_ge_0p4=float((fs>=0.4).mean()))
    r=out[nm]; print('%-20s n=%d noalarm=%d F_med=%.2f [%.2f,%.2f] <0.1:%.2f  0.1-0.4:%.2f  >=0.4:%.2f'%(nm,n,none,r['F_med'],r['F_q25'],r['F_q75'],r['frac_F_lt_0p1'],r['frac_F_ge_0p1_lt_0p4'],r['frac_F_ge_0p4']))
json.dump(out,open('results_v22/first_alarm_F.json','w'),indent=1)
