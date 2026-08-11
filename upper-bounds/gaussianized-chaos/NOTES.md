# Gaussianized 3/5 Krivine scheme — derivations and certification plan

Source: `assets/pdf_text/gaussianized_chaos_krivine_note.tex`
("A Gaussianized Third- and Fifth-Chaos Krivine Scheme").

Goal: a **complete, machine-checked (Arb) certificate** that

    K_G  <=  pi / (2 gamma)  <  pi/(2 rho_*) = 1.78221397819137...,

with gamma = 0.8815624 (target), beating Krivine's hyperplane bound by ~3.9e-5.

`rho_* = arsinh(1) = log(1+sqrt2) = 0.8813735870195429...`.

--------------------------------------------------------------------------------
## 1. The scheme

Orthonormal probabilist Hermite `H_n` (`E[H_m(Z)H_n(Z)] = delta_mn`, `Z~N(0,1)`):
`H_0=1, H_1=x, H_3=(x^3-3x)/sqrt6, H_5=(x^5-10x^3+15x)/sqrt120`.
Recurrence: `sqrt(n+1) H_{n+1} = x H_n - sqrt(n) H_{n-1}`.
Hermite covariance: `E[H_m(X)H_n(Y)] = delta_mn t^n` for corr(X,Y)=t.

Limiting rounding functions (4 Gaussian coords z,x,r3,r5 each side):

    f(z,x,r3,r5) = sgn( z + eta H_3(x) + s3 r3 + s5 r5 )
    g(z,x,r3,r5) = sgn( z - eta H_3(x) - s3 r3 + s5 r5 )      [deg-3 anti-aligned, deg-5 aligned]

Paired correlations: rho_Z=t, rho_X=t, rho_3=t^3, rho_5=t^5.
Arcsine-normalized correlation:  H(t) = (pi/2) E[f g] = sum_{m odd>=1} b_m t^m.

Parameters (two-reservoir):
    eta = 0.136419125,  s3 = 0.34101124,  s5 = 0.05276111.
    S = sqrt(s3^2+s5^2), alpha = s3/S, beta = s5/S.
    -> S=0.345068689589145, alpha=0.988241617650167, beta=0.152900311131734.

--------------------------------------------------------------------------------
## 2. Coefficient formula (paper Thm 4.1)

Reservoir threshold coeffs (R~N(0,1)):  q_k(u) = E_R[ sgn(u+R) H_k(R) ].
    q_0(u) = erf(u/sqrt2)
    q_k(u) = 2 phi(u) H_{k-1}(-u) / sqrt(k),  k>=1,  phi(u)=(2pi)^{-1/2} e^{-u^2/2}.
Useful: q_k'(u) = 2 phi(u) H_k(-u).   (derived; clean.)
Also H_{k-1}(-u) = (-1)^{k-1} H_{k-1}(u).

Two-dimensional integrals (only Z,X ~ N(0,1) independent):
    C_{a,b,k} = E_{Z,X}[ H_a(Z) H_b(X) q_k( (Z + eta H_3(X)) / S ) ].

Weighted-degree coefficient formula:
    b_m = (pi/2) * sum_{a+b+3 b3+5 b5 = m}  (-1)^{b+b3} C(k,b3) alpha^{2b3} beta^{2b5} C_{a,b,k}^2,
    where k = b3+b5,  C(k,b3) = ordinary binomial.   Only odd m occur.

Energy identity (Parseval; f in {-1,1}):  sum_{a,b,k} C_{a,b,k}^2 = 1.
  (Because A_{a,b,b3,b5} = C_{a,b,k} sqrt(C(k,b3)) alpha^{b3} beta^{b5} are the orthonormal
   Hermite coeffs of f, sum of squares = E[f^2] = 1, and sum_{b3+b5=k} C(k,b3)alpha^{2b3}beta^{2b5}
   = (alpha^2+beta^2)^k = 1.)

--------------------------------------------------------------------------------
## 3. Rotation reduction of C_{a,b,k}  (KEY — for speed AND the tail bound)

Write q_k((z+c)/S) = E_R[ sgn(z+c+S R) H_k(R) ], c = eta H_3(x). Then the inner (Z,R)
integral, with (Z,R) iid N(0,1), is

    D_{a,k}(c) := E_{Z,R}[ H_a(Z) H_k(R) sgn(Z + S R + c) ].

Rotate (Z,R) -> (W1,W2) orthonormal with
    cos = tau = 1/sqrt(1+S^2),   sin = sig = S/sqrt(1+S^2),   tau^2+sig^2=1,
    W1 = tau Z + sig R   (= (Z+SR)/sqrt(1+S^2)),   W2 = -sig Z + tau R,
    Z = tau W1 - sig W2,   R = sig W1 + tau W2,
    sgn(Z+SR+c) = sgn( sqrt(1+S^2) W1 + c ) = sgn( W1 + c*tau ).

Hermite addition (orthonormal): H_n(cos u + sin v) = sum_p sqrt(C(n,p)) cos^p sin^{n-p} H_p(u) H_{n-p}(v).
Hermite product (linearization): H_p H_q = sum_r L^r_{p,q} H_r,
    L^r_{p,q} = C(p,s) C(q,s) s! sqrt(r!) / sqrt(p! q!),  s=(p+q-r)/2,  r in {|p-q|,..,p+q} step 2.
E_{W1}[H_r(W1) sgn(W1+c tau)] = q_r(c tau).   E_{W2}[H_{a-p}H_{k-q}] = delta_{a-p,k-q}.

=>  D_{a,k}(c) = tau^a sig^k * sum_{p=max(0,a-k)}^{a} (-1)^{a-p} sqrt(C(a,p) C(k, k-a+p))
                                * sum_r L^r_{p, k-a+p} q_r(c*tau),     q := k-a+p.

(Checks: D_{a,0}(c) = tau^a q_a(c tau);  D_{0,k}(c) = sig^k q_k(c tau).)

Then a SINGLE 1D integral over X:
    C_{a,b,k} = E_X[ H_b(X) D_{a,k}( eta H_3(X) ) ].

Leading geometric factors:  |C_{a,b,k}| <= tau^a sig^k * (combinatorial) * (X-integral of bounded q_r).
  tau^2 = 1/(1+S^2) ~ 0.8942,   sig^2 = S^2/(1+S^2) ~ 0.1058.

Edge values used as unit tests:
  C_{1,0,0} = tau E_X[q_1(eta tau H_3(X))],  q_1(u)=sqrt(2/pi) e^{-u^2/2}.   (drives b_1)
  C_{0,b,0} = E_X[H_b(X) erf(eta tau H_3(X)/sqrt2)]  (pure-X; smooth, NOT a raw sign).

--------------------------------------------------------------------------------
## 4. Admissibility (Wiener-algebra contraction)

Wiener algebra A: ||U||_1 = sum |u_n|, sub-multiplicative. H(t) = b_1 t + E(t), E = sum_{m>=3} b_m t^m.
    eta0 = sum_{m>=3} |b_m|,   eta1 = sum_{m>=3} m |b_m|.

**Simple certificate (paper Thm 6.2).** If
    eta1 < b1   AND   gamma + eta0 < b1,
then sum_n |A_n| gamma^n < 1 (A_n = [zeta^n] H^{-1}), hence K_G <= pi/(2 gamma).
 (Proof: U=H^{-1}(gamma w) is the unique fixed point of Phi(U)=(gamma w - E(U))/b1 on the
  unit ball of A; ||Phi(U)||_1 <= (gamma+eta0)/b1 < 1, Lipschitz const eta1/b1 < 1.)

This is the PRIMARY target: it only needs b1 (lower), eta0 (upper), eta1 (upper).
Numerically b1-eta0 ~ 0.8815625, so the simple cert reaches essentially the same
gamma ~ 0.8815624 as the sharp a-posteriori one.

**A-posteriori certificate (paper Thm 6.5, sharper, optional).** N=21, K=41:
  P_N(w)=sum_{n<=N} A_n gamma^n w^n,  p_N=||P_N||_1,  eps_K=sum_{m>K}|b_m|,  L=sum_{m>=3} m|b_m|,
  r_{N,K}=|| T_{>N}( H_{<=K}(P_N(w)) - gamma w ) ||_1,  R_N=(r_{N,K}+eps_K)/(b1-L).
  If L<b1, p_N<1, p_N+R_N<1  =>  sum|A_n|gamma^n<1.

--------------------------------------------------------------------------------
## 5. What must be certified (checklist)

C1. b_m enclosures for m<=41 (or 201): b1>0.88157380; finite parts of eta0, eta1.
C2. Coefficient tail: sum_{m>41}|b_m| < 1e-8  (eps budget ~9e-9 after the 43..201 finite part).
C3. Weighted tail: sum_{m>=3} m|b_m| < 1.58e-4.
C4. (a-posteriori only) p_21 < 0.9999992590, r_{21,41} < 5.574e-7.
C5. Apply theorem -> K_G <= pi/(2 gamma).

Tail strategy (paper Sec 7-8 + our rotation):
  tilde b_m := sum_{wdeg=m} C(k,b3) alpha^{2b3} beta^{2b5} C_{a,b,k}^2 >= |b_m|/(pi/2).
  Gen. fn:  Psi(T) = sum_m tilde b_m T^m = sum_{a,b,k} C_{a,b,k}^2 T^{a+b} P(T)^k,  P(T)=alpha^2 T^3+beta^2 T^5.
  For T0>1 with Psi(T0)<inf:
     sum_{m>M} |b_m|     <= (pi/2) T0^{-(M+1)} Psi(T0),
     sum_{m>M} m|b_m|    <= (pi/2) T0^{-M}     Psi'(T0).
  Convergence of Psi(T0): need T0 < 1/tau^2 = 1+S^2 ~ 1.119 (a-dir, geometric tau^2),
     sig^2 P(T0) < 1 (k-dir; at T0=1.1, sig^2 P ~ 0.143 < 1, geometric),
     and Gaussian-Sobolev (superpolynomial) decay in b (X-dir).
  Bound Psi(T0) = [computed head over a box a+b+3k<=M2] + [analytic tail], using
     |C_{a,b,k}| <= tau^a sig^k * G_{a,b,k} for the analytic tail (G from |q_r|<=2K/sqrt(2pi r),
     Cramer bound K~1.0865, plus combinatorial sums; X-direction via Sobolev norm of the
     smooth functions Theta_{a,k}(x)=D_{a,k}(eta H_3(x))).

--------------------------------------------------------------------------------
## 6. Reusable machinery from kg_certificate (vendored at `vendor/kg_certificate`)

- arb_utils: certified_lt/gt/positive/nonnegative, to_arb, arb_list_to/from_json (sha-pinning).
- bseries/hermite.py: hermite_probabilists_arb / _orthonormal_arb (+acb), compute_g_j_arb (==q_k via q_k(u)=g_k(-u)).
- bseries/gaussian.py: normal_pdf_arb, erf_normalized_arb.
- bseries/gauss_legendre.py: certify_gl_nodes_weights (via arb.legendre_p_root), scaling, Cauchy panel error pattern.
- bseries/series_ops.py: revert_series (arb_series.reversion -> A_n), linear_combination.
- head_majorant.py: head_majorant_sum = sum_{n<=N}|A_n|gamma^n.
- tail_bound.py: cauchy_geometric_tail (formula reusable for geometric tails).

NEW code needed: q_k (direct), D_{a,k} closed form (+ linearization L^r_{p,q}), C_{a,b,k} certified
2D (rotation-1D + Cauchy remainder, cross-checked vs brute tensor-GL), b_m assembly, Psi tail bound,
Wiener contraction certificate (Thm 6.2 / 6.5).

Float-free policy in the trusted core: every comparison via certified_* ; coefficients serialized
exactly + sha256-pinned; certify.py produces certificate.json, check.py re-derives independently.
