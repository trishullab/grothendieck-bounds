import numpy as np
from numpy.polynomial.hermite import hermgauss
from math import sqrt, pi, comb
import scipy.special as sc

eta=0.136419125
s3=0.34101124
s5=0.05276111
S=sqrt(s3*s3+s5*s5)

def hermite_orthonormal_vals(x, nmax):
    x=np.asarray(x, dtype=np.float64)
    H=np.empty((nmax+1, x.size), dtype=np.float64)
    H[0]=1.0
    if nmax>=1:
        H[1]=x
    for n in range(1,nmax):
        H[n+1]=(x*H[n]-sqrt(n)*H[n-1])/sqrt(n+1)
    return H

def compute_b(M=80, Q=220):
    nodes, weights = hermgauss(Q)
    z = np.sqrt(2.0)*nodes
    w = weights/np.sqrt(np.pi)
    x=z.copy(); wx=w.copy(); wz=w.copy()
    HZ=hermite_orthonormal_vals(z, M)
    HX=hermite_orthonormal_vals(x, M)
    H3x=(x**3-3*x)/sqrt(6.0)
    U=(z[:,None] + eta*H3x[None,:])/S
    phi = np.exp(-0.5*U*U)/sqrt(2*pi)
    c3=(s3/S)**2; c5=(s5/S)**2
    bcoef=np.zeros(M+1)
    HZ_w=HZ*wz[None,:]
    HX_w=HX*wx[None,:]
    Kmax=M//3
    # Hermites at -U up to Kmax-1
    Hminus_list=[]
    if Kmax>=1:
        Hminus_list.append(np.ones_like(U))  # H_0(-U)
    if Kmax>=2:
        Hminus_list.append(-U)               # H_1(-U)
        for n in range(1,Kmax-1):
            # from H_n and H_{n-1} compute H_{n+1}
            Hnext=((-U)*Hminus_list[n] - sqrt(n)*Hminus_list[n-1])/sqrt(n+1)
            Hminus_list.append(Hnext)
    for k in range(Kmax+1):
        if k==0:
            Qk=sc.erf(U/np.sqrt(2.0))
        else:
            Qk=2*phi*Hminus_list[k-1]/sqrt(k)
        C=HZ_w @ Qk @ HX_w.T  # (M+1,M+1)
        # distribute
        for beta3 in range(k+1):
            beta5=k-beta3
            resdeg=3*beta3+5*beta5
            if resdeg>M: continue
            weight=comb(k,beta3)*(c3**beta3)*(c5**beta5)
            sign_res=-1 if (beta3%2) else 1
            maxbase=M-resdeg
            # sum over a,b with base degree d
            for b in range(maxbase+1):
                sign_b=-1 if (b%2) else 1
                vals=C[:maxbase-b+1,b]**2
                bcoef[resdeg+b:resdeg+b+len(vals)] += (pi/2)*weight*sign_res*sign_b*vals
    return bcoef

if __name__=='__main__':
    M=80; Q=220
    b=compute_b(M,Q)
    for m in range(1,20,2):
        print(m, b[m])
    print('tail41-80 eta0', np.sum(np.abs(b[43::2])))
    print('eta0 upto80', np.sum(np.abs(b[3::2])))
    print('eta1 upto80', np.sum(np.arange(M+1)[3::2]*np.abs(b[3::2])))
