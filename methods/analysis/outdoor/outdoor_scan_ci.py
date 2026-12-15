"""Scan-level (cluster) bootstrap of the per-image CSV written by outdoor_rescore.py, plus lighting-label groups.

Usage: python methods/analysis/outdoor/outdoor_scan_ci.py PER_IMAGE.csv
"""
from methods.common import ROOT as PROJECT_ROOT
import csv, collections, numpy as np
import sys
S=sys.argv[1]
lab={int(r["index"]):r for r in csv.DictReader(open(f"{PROJECT_ROOT}/results/studies/lighting/diode_lighting_review_2026-12-12.csv"))}
D=collections.defaultdict(dict)
for r in csv.DictReader(open(S)): D[r["set"]][int(r["index"])]=(float(r["official"]),float(r["ls"]))
idx=sorted(D["base"]); print("n",len(idx))
rng=np.random.default_rng(0)
def ci(x): lo,hi=np.percentile(x,[2.5,97.5]); return f"[{lo:+6.2f},{hi:+6.2f}]"
for dom in ["outdoor","indoor"]:
    ii=[i for i in idx if lab[i]["domain"]==dom]
    sc=collections.defaultdict(list)
    for j,i in enumerate(ii): sc[lab[i]["scene"]+"/"+lab[i]["scan"]].append(j)
    keys=list(sc); print(f"\n== {dom} n={len(ii)} scans={len(keys)} scenes={len({k.split('/')[0] for k in keys})}")
    bi=rng.integers(0,len(ii),(5000,len(ii)))
    bc=[np.concatenate([sc[keys[k]] for k in rng.integers(0,len(keys),len(keys))]) for _ in range(5000)]
    for col,name in ((0,"official"),(1,"LS")):
        B=np.array([D["base"][i][col] for i in ii])
        print(f" {name}: base mean {B.mean()*100:.2f}")
        for s in ["r1024","flip","s1","s2s1","four"]:
            X=np.array([D[s][i][col] for i in ii])
            im=(X[bi].mean(1)/B[bi].mean(1)-1)*100
            cl=np.array([(X[j].mean()/B[j].mean()-1)*100 for j in bc])
            per=[(X[sc[k]].mean()/B[sc[k]].mean()-1)*100 for k in keys]
            print(f"  {s:6s} {X.mean()*100:5.2f} {(X.mean()/B.mean()-1)*100:+6.2f}%  image-CI {ci(im)}  scan-CI {ci(cl)}  scans better/worse {sum(p<0 for p in per)}/{sum(p>0 for p in per)}  per-scan range {min(per):+.1f}..{max(per):+.1f}")
    if dom=="outdoor":
        B=np.array([D["base"][i] for i in ii]); X=np.array([D["s1"][i] for i in ii]); F=np.array([D["four"][i] for i in ii])
        print(" per scan (LS): n, base, s1 change, four change, share of base LS error")
        for k,v in sorted(sc.items(),key=lambda kv:-B[kv[1],1].sum()):
            v=np.array(v); print(f"  {k} n={len(v):2d} base {B[v,1].mean()*100:5.2f} s1 {(X[v,1].mean()/B[v,1].mean()-1)*100:+6.1f}% four {(F[v,1].mean()/B[v,1].mean()-1)*100:+6.1f}% share {B[v,1].sum()/B[:,1].sum()*100:4.1f}%")
        for g in ["clear","possible_only","not_detected"]:
            m=np.array([lab[i]["union"]==g for i in ii])
            print(f" label {g:13s} n={m.sum():3d} official base {B[m,0].mean()*100:5.2f} share {B[m,0].sum()/B[:,0].sum()*100:4.1f}% | LS base {B[m,1].mean()*100:5.2f} share {B[m,1].sum()/B[:,1].sum()*100:4.1f}% | s1 LS {(X[m,1].mean()/B[m,1].mean()-1)*100:+6.1f}% four LS {(F[m,1].mean()/B[m,1].mean()-1)*100:+6.1f}%")
        o=np.argsort(-B[:,0])[:39]; print(" top10pct official share %.1f, of which clear %d possible %d"%(B[o,0].sum()/B[:,0].sum()*100,sum(lab[ii[j]]["union"]=="clear" for j in o),sum(lab[ii[j]]["union"]=="possible_only" for j in o)))
        m=np.array([lab[i]["union"]=="clear" and i!=330 for i in ii]); print(" clear w/o 330 n=%d: LS base %.2f s1 %+.1f%% four %+.1f%%"%(m.sum(),B[m,1].mean()*100,(X[m,1].mean()/B[m,1].mean()-1)*100,(F[m,1].mean()/B[m,1].mean()-1)*100))
        for nm,m in (("scan196",np.array([lab[i]["scan"]=="scan_00196" for i in ii])),):
            c=np.array([lab[i]["union"]=="clear" for i in ii])
            for t,mm in (("clear",m&c),("not clear",m&~c)): print(f" {nm} {t} n={mm.sum()} LS base {B[mm,1].mean()*100:.2f} s1 {(X[mm,1].mean()/B[mm,1].mean()-1)*100:+.1f}%")
