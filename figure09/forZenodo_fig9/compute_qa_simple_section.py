"""Bounded batches of direct field-line bounce integrals on a simple QA section.

At the selected pitch each (s,eta) has one root with positive dB/dtheta and
positive field-line derivative. This avoids the gridding of merged branches.
"""
import argparse
import json
from pathlib import Path
import resource
import time

import numpy as np
from firm3d.field.boozermagneticfield import BoozerRadialInterpolant

from bundle_support import PACKAGE_ROOT, data_root, figure_font

BASE = data_root()
FIELD = PACKAGE_ROOT/'inputs/qa_boozmn.nc'


def main():
    p=argparse.ArgumentParser();p.add_argument("--bcrit",type=float,default=5.4)
    p.add_argument("--ns",type=int,default=48);p.add_argument("--neta",type=int,default=128)
    p.add_argument("--smin",type=float,default=.005);p.add_argument("--smax",type=float,default=.995)
    args=p.parse_args();start=time.time()
    out=BASE/f"qa_Bcrit_{args.bcrit:.3f}";out.mkdir(exist_ok=True)
    f=BoozerRadialInterpolant(str(FIELD),3,no_K=True)
    s=np.linspace(args.smin,args.smax,args.ns);eta=np.linspace(0,2*np.pi,args.neta,endpoint=False)
    ss,ee=np.meshgrid(s,eta,indexing="ij");ss,ee=ss.ravel(),ee.ravel()
    all_j=np.empty_like(ss);all_th=np.empty_like(ss);all_zend=np.empty_like(ss)
    all_bt=np.empty_like(ss);all_line=np.empty_like(ss);all_res=np.empty_like(ss)
    x,w=np.polynomial.legendre.leggauss(96);u_quad=np.pi*x/2

    def B(s,t,z,derivatives=False):
        a,b,c=np.broadcast_arrays(s,t,z)
        f.set_points(np.ascontiguousarray(np.c_[a.ravel(),b.ravel(),c.ravel()]))
        v=f.modB()[:,0].copy().reshape(a.shape)
        if derivatives:return v,f.dmodBdtheta()[:,0].copy().reshape(a.shape),f.dmodBdzeta()[:,0].copy().reshape(a.shape)
        return v

    for lo in range(0,len(ss),32):
        hi=min(lo+32,len(ss));sc=ss[lo:hi];ec=ee[lo:hi];z=-ec/f.nfp
        th=np.full_like(sc,np.pi/2)
        for _ in range(25):
            b,bt,bz=B(sc,th,z,True);res=b-args.bcrit
            if np.max(abs(res))<1e-10:break
            th-=np.clip(res/bt,-.25,.25)
        if np.max(abs(res))>1e-8:raise RuntimeError("Mirror root not converged")
        f.set_points(np.ascontiguousarray(np.c_[sc,th,z]))
        io=f.iota()[:,0].copy();G=f.G()[:,0].copy();I=f.I()[:,0].copy()
        line=io*bt+bz
        if not np.all((bt>0)&(line>0)):raise RuntimeError("Selected root changed branch")
        distance=np.linspace(1e-6,2*np.pi/max(np.min(abs(io)),.1)*1.5,513)
        b=B(sc[:,None],th[:,None]-io[:,None]*distance,z[:,None]-distance)
        g=b-args.bcrit
        hit=(g[:,:-1]<0)&(g[:,1:]>=0)
        if not np.all(hit.any(axis=1)):raise RuntimeError("No partner mirror in scan")
        index=hit.argmax(axis=1)
        left=distance[index];right=distance[index+1]
        for _ in range(38):
            mid=(left+right)/2
            v=B(sc,th-io*mid,z-mid)-args.bcrit
            left=np.where(v<0,mid,left);right=np.where(v>=0,mid,right)
        end=(left+right)/2
        distance_q=end[:,None]/2*(1+np.sin(u_quad))
        b=B(sc[:,None],th[:,None]-io[:,None]*distance_q,z[:,None]-distance_q)
        integrand=np.sqrt(np.maximum(1-b/args.bcrit,0))*abs(G+io*I)[:,None]/b
        j=(integrand*np.cos(u_quad)*w).sum(axis=1)*end*np.pi/4
        all_j[lo:hi]=j;all_th[lo:hi]=th;all_zend[lo:hi]=z-end
        all_bt[lo:hi]=bt;all_line[lo:hi]=line;all_res[lo:hi]=res
        if lo%1024==0:print(f"Actions {hi}/{len(ss)}, elapsed {time.time()-start:.1f}s",flush=True)
    shape=(len(s),len(eta))
    np.savez_compressed(out/"simple_section.npz",s=s,eta=eta,J=all_j.reshape(shape),
        theta=all_th.reshape(shape),zeta_partner=all_zend.reshape(shape),
        B_residual=all_res.reshape(shape),chi_slope=all_bt.reshape(shape),line_slope=all_line.reshape(shape),Bcrit=args.bcrit)
    report=dict(Bcrit=args.bcrit,ns=len(s),neta=len(eta),s_window=[args.smin,args.smax],finite_fraction=float(np.isfinite(all_j).mean()),
        J_range=[float(all_j.min()),float(all_j.max())],max_B_residual=float(abs(all_res).max()),
        min_chi_slope=float(all_bt.min()),min_line_slope=float(all_line.min()),
        runtime_seconds=time.time()-start,peak_RSS_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024**2,
        J_definition="Energy-normalized one-way field-line integral sqrt(1-B/Bcrit) dl, in meters")
    (out/"section_summary.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2),flush=True)


if __name__=="__main__":main()
