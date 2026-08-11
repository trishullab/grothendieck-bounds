#!/usr/bin/env python
"""
Certificate (ii), medium dual band — band driver for the full-S^3 envelope certificate.

Reuses the EXACT module-level interval mathematics from envelope_core.py (build_panels,
tail_upper, Ubar, d_lower); ONLY the c-band tiling endpoints (cmin, cmax) are parametrized, so
the medium band [c_M, 12] can be split into parallel sub-bands, each with its own log,
per-band worst margin, and no global timeout.  The branch-and-bound logic (even-disk d0=0.08
grid, circumradius rho = hw*sqrt2, hw >= 6e-4 box floor, monotonicities J(c) <= J(cL),
d(c) >= d(cU), bisect-on-fail) is copied verbatim from envelope_core.main.

Usage:  $FLINT scripts/envelope_band.py CMIN CMAX [TLIMIT=3000] [NBANDS=16] [PREC=256]

The full [c_M, 12] range is certified by the eight sub-bands listed in README.md / run_all.sh
(their union has no hole: band 7 [4.0, 6.0] overlaps band 6 [3.5, 4.083]).  Each prints a line
    RESULT: boxes=... worst-margin=... certified c in [CMIN, CMAX] ...
and the certificate for the band is the (positive) worst margin together with the certified
c-range equalling [CMIN, CMAX].
"""
import sys, math, time
from flint import arb, ctx
from envelope_core import build_panels, tail_upper, Ubar, d_lower

def main():
    cmin=float(sys.argv[1]); cmax=float(sys.argv[2])
    TLIMIT=float(sys.argv[3]) if len(sys.argv)>3 else 3000.0
    nbands=int(sys.argv[4]) if len(sys.argv)>4 else 16
    prec=int(sys.argv[5]) if len(sys.argv)>5 else 256
    ctx.prec=prec
    S=8.0; npan=480
    t0=time.time()
    panels=build_panels(S,npan); tailU=arb(tail_upper(S).upper())
    print("BAND (FQ_1) envelope certificate: c in [%.6f,%.6f] TLIMIT=%.0f nbands=%d npan=%d prec=%d tail=%.2e"%(
        cmin,cmax,TLIMIT,nbands,npan,prec,float(tailU.mid())), flush=True)
    def resolve_band(cL0,cU0):
        dU=d_lower(cU0)
        d0=0.08
        stk=[]
        n=int(math.ceil(1.0/d0))
        for i in range(0,n+1):
            for j in range(-n,n+1):
                a0=i*d0; a2=j*d0
                if a0*a0+a2*a2 <= (1+2*d0)**2:
                    stk.append((a0,a2,d0,0))
        worst=arb(1e9); fl=[]; nb=0
        while stk:
            if time.time()-t0>TLIMIT: return (None,worst,fl,nb)
            a0,a2,hw,dep=stk.pop(); nb+=1
            rho=hw*math.sqrt(2.0)
            U=Ubar(a0,a2,rho,cL0,panels,tailU)
            m=dU-U
            if bool(m>0):
                if bool(m<worst): worst=m
            else:
                if hw<6e-4:
                    fl.append((a0,a2,hw,float(m.mid())))
                else:
                    h2=hw/2
                    for da in (-h2,h2):
                        for db in (-h2,h2):
                            stk.append((a0+da,a2+db,h2,dep+1))
        return (len(fl)==0,worst,fl,nb)
    cs=[cmin*(cmax/cmin)**(i/nbands) for i in range(nbands+1)]
    c_top=cmin; worst=arb(1e9); total=0; last_fail=None
    bstk=[(cs[i],cs[i+1]) for i in range(nbands)][::-1]
    while bstk:
        cL,cU=bstk.pop()
        ok,w,fl,nb=resolve_band(cL,cU); total+=nb
        if ok is None:
            print("  [TIME CAP] in band c~[%.4f,%.4f]; certified up to c=%.6f boxes=%d %.0fs"%(cL,cU,c_top,total,time.time()-t0), flush=True); break
        if bool(w<worst): worst=w
        if ok:
            c_top=cU
            print("  band [%.5f,%.5f] OK worst-in-band=%.3e boxes=%d cum=%.0fs"%(cL,cU,float(w.mid()),nb,time.time()-t0), flush=True)
        else:
            if (cU-cL)/cL>1e-3:
                cM2=math.sqrt(cL*cU); bstk.append((cM2,cU)); bstk.append((cL,cM2)); continue
            last_fail=(cL,cU,fl); break
    print("RESULT: boxes=%d worst-margin=%.3e certified c in [%.6f, %.6f] %.0fs"%(total,float(worst.mid()),cmin,c_top,time.time()-t0), flush=True)
    if last_fail:
        cl,cu,fl=last_fail; fl.sort(key=lambda x:x[3])
        print("  FAIL band [%.5f,%.5f]; narrowest worst boxes:"%(cl,cu), flush=True)
        for f in fl[:5]: print("    a0=%.4f a2=%.4f hw=%.5f margin=%.3e"%f, flush=True)

if __name__=="__main__": main()
