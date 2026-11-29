# A15: Parameter coverage and critical scaling of augmented joint learning

Scope: continuous-time linear equality-constrained quadratic learning. This is a classical augmented primal-dual flow; the application-specific scaling interpretation is a research candidate, not a priority claim.

Let Fh=P theta, objective (h-y)^T Q(h-y)/2, Q SPD, P full column rank. For finite invertible F, the KKT conditions reproduce the original equilibrium objective and exact adjoint F^T lambda=Q(h-y), P^T lambda=0. With c=Fh-P theta and delta>0, use h'=-Q(h-y)+F^T lambda-delta F^T c, theta'=-P^T lambda+delta P^T c, lambda'=-c. No inverse application is required; the forward state is NOT the original physical forward trajectory, and feasibility/adjoint stationarity need not hold during training.

Center at a stationary solution. Let x=(h,theta), C=[F,-P], D=diag(Q,0)+delta C^T C. Then x'=-D x+C^T lambda, lambda'=-C x. D SPD since x^T D x=h^T Q h+delta||Fh-P theta||^2 and P injective. Assume C full row rank. Energy derivative is -x^T D x; the largest invariant set with x=0 has C^T lambda=0, hence the origin. The linear flow is Hurwitz.

## Two-sided spectral rate bounds

Write chi=lambda_min(CC^T)>0, dmin=lambda_min(D), dmax=lambda_max(D), nu=-max Re sigma(M), M=[-D,C^T;-C,0]. Then

    nu >= min(dmin/2, chi/dmax)
    nu <= 2 chi/dmin when chi < dmin^2/4.

Proof: an eigenpair at s!=0 has x!=0 and satisfies (s^2 I+sD+C^T C)x=0. Project with x*/||x||^2. The resulting real-coefficient scalar quadratic has linear coefficient at least dmin; nonreal roots have real part <=-dmin/2. Real negative eigenvalues s=-r with r>=dmin/2 also satisfy the lower bound. For 0<r<dmin/2, eliminate x: r lambda=C(D-rI)^-1 C^T lambda, lambda!=0. Therefore r>=chi/dmax. For the upper bound, let phi(r)=lambda_min(C(D-rI)^-1 C^T)-r on [0,2chi/dmin]. phi(0)>0; at r0=2chi/dmin<dmin/2, use the unit eigenvector of CC^T associated with chi and (D-r0 I)^-1 <= 2I/dmin to get phi(r0)<=0. Continuity gives r in (0,r0] for which the Schur complement is singular, hence eigenvalue -r. The stated rates concern the spectral abscissa, not a uniform finite-time norm prefactor.

If dmin stays bounded below and dmax bounded above, nu=Theta(chi) as chi->0. If F tends to a singular symmetric limit F0 and P fixed, chi has a positive limit precisely when ker(F0) intersects ker(P^T) only at zero. In that case the full joint rate remains bounded away from zero (with uniform D). If the intersection is nontrivial, the limiting dual is nonunique. At finite positive gap the original problem is well-defined. At the limit the original inverse-based implicit model need not be defined; the result is about the limiting constrained dynamics.

## Two-mode scaling

F=diag(eps,1), Q=I, P=(p,sqrt(1-p^2))^T, delta=1. Here trace(CC^T)=2+eps^2, det(CC^T)=p^2+eps^2*(2-p^2). Hence chi=Theta(eps^2+p^2); D uniformly SPD and bounded. For p=.5 eps^a, the joint rate scales as eps^(2 min(a,1)). With p=.5, there is no vanishing spectral gap. For p=0, the critical coordinate is decoupled from theta; its h/lambda block has polynomial s^2+(1+eps^2)s+eps^2=(s+1)(s+eps^2). The slow mode does NOT influence the parameter trajectory in this exactly decoupled case. Thus a slow full-state mode is not automatically slow optimization or slow deployed equilibrium loss. Conversely, a uniform full-state spectral rate does not by itself guarantee uniform time to a fixed relative loss or feasibility tolerance (prefactors, initialization, accuracy of equilibrium inference, and work must be measured).

## Reproduction

python research/async_cat/a15_task_coverage.py --out a15_results.json

272 checks: 119 two-mode configurations (7 overlap laws, 17 gaps from 1e-1 to 1e-5), 150 random SPD noncommuting F,Q with orthonormal P columns and randomized penalty, 3 exact dark-mode checks. Upper bound applicable in 237 of the 269 nonduplicate system configurations. Exponents from last seven gaps: 2.3037e-8, .5010442, 1.0003445, 1.5158764, 2.0000000, 2.0000000, 2.0000000 for a=0,.25,.5,.75,1,2, and p=0 respectively. Floating point eigensolves; not interval arithmetic.

## Literature and next gate

Augmented primal-dual gradient flows are established, including partial strong convexity (https://arxiv.org/abs/2410.02192), linear equality constraints (https://arxiv.org/abs/1803.01825), and tight rate bounds (https://ieeexplore.ieee.org/document/10383202/). No novelty claim for the underlying flow or generic saddle rate theorem. Next gate: distinguish full-state convergence from equilibrium task loss and feasibility, compare against standard augmented primal-dual controls and calibrated reduced-space optimization with charged F/F^T/P/P^T applications, then test nonlinear networks. At this stage no discrete-time rate guarantee, no neural training results, and no Nature Communications readiness. Do not claim removal of critical slowing of ordinary equilibrium inference or exact per-step gradient tracking.
