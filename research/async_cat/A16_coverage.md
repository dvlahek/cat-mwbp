# A16: Rank-limited coverage and deployed equilibrium error

## Sharp rank budget

Let F be square, with singular values 0<sigma_1<=...<=sigma_n, and 1<=m<n, g>0. Among n-by-m matrices P with spectral norm <=g,

    max lambda_min(FF^T+PP^T) = min(sigma_1^2+g^2,sigma_(m+1)^2).

The first upper bound follows by testing a left singular vector for sigma_1. For the second, the span of the m+1 smallest left singular vectors intersects ker(P^T) nontrivially by dimension. A unit vector in the intersection has Rayleigh quotient at most sigma_(m+1)^2. Both bounds are attained by P=g U_m with U_m the m smallest left singular vectors. This is a classical rank-update argument, related to spectral deflation, not a priority claim. Changing P changes the model class in general. Invertible coordinate changes theta=S phi keep range(P) and hence ker(P^T) unchanged. In particular they cannot cover an exactly missing critical direction. Uniform conclusions require bounded norms; scaling coordinates arbitrarily changes the dynamics and its cost.

## Discrete deployment audit

Use A15 primal-dual flow with penalty 1, step t=.2 and update primal x=(h,theta) before dual lambda. Centered update x+=(I-tD)x+t C^T lambda, lambda+=lambda-t C x+. The A14 quadratic matrix polynomial criterion applies with K=D, coupling C^T, eta=1. It is strictly stable iff 2tD+t^2 C^T C <4I, for D SPD and C full row rank. The script checks the strict condition.

With c=Fh-Ptheta and deployed state h_eq=F^-1 Ptheta,

    h_eq-h = -F^-1 c.

Hence ||h_eq-h*|| <= ||h-h*|| + ||F^-1 c||; the raw residual alone only bounds the second term by ||c||/sigma_min(F). At an optimal feasible state, the excess equilibrium loss for Q=I is exactly ||h_eq-h*||^2/2 by least-squares orthogonality.

Two-dimensional case F=diag(eps,1), P=(p,sqrt(1-p^2))^T. Use p=0,.5,1 and two unit targets: one in range(F^-1 P), and fixed mixed target y=(1,1)^T/sqrt(2). Start all states and parameters at zero. For fixed 0<p<1, mixed target and fixed t, the first two primal updates give h_1=t y, theta_1=0, lambda_1=-t^2 F y, theta_2=t^2(1+t) P^T F y. Thus the slow component of h_eq(theta_2) grows like p*t^2(1+t)*sqrt(1-p^2)*y_2/eps, whereas the optimal output remains bounded. The peak deployment error is Omega(1/eps). It is also O(1/eps) for p=.5: the centered update remains strictly Schur stable at eps=0 and depends continuously on eps, so its powers are uniformly bounded near zero; the stationary state and initial error are bounded in this example. This shows that a uniform full-state spectral rate does not imply a uniform deployment-error bound. The observed settling-time increase is numerical, not a proved matching lower bound. For p=0, the dark coordinate is completely decoupled from theta; slow full-state dynamics need not imply slow task optimization.

## Reproduce

    python research/async_cat/a16_coverage.py --out a16_results.json

198 rank configurations, 2376 random matrices, 2376 contracted invertible reparametrization checks, max rank formula discrepancy 8.881784197001252e-16. Reparametrization test specifically uses diagonal S with entries in [.2,1], so PP^T dominates PS(PS)^T; not a search of all reparametrizations. 36 discrete trajectories, 6000 updates each, gaps 1e-1 to 1e-6. Settlement is first index after last violation of absolute error 1e-5 in the recorded horizon, null if not settled by the cap. No extrapolation beyond horizon. Mixed p=.5 full-state settlement 186 to 193, deployed settlement 196 to 372, peak deployed error 1.5845 to 200523.0763. Representable p=.5 deployed settlement 164 to 168 and peak about 1. Mixed p=0 full-state never settles by cap but deployed settlement 82 at every gap. Mixed p=1 deployed settlement 97 at every gap. No large neural network or measured runtime.

## Decision

Do not claim that A15 removes critical slowing of deployed equilibrium inference or training. Rank coverage is a precise architectural constraint, but expressivity, finite-time feasibility amplification, loss alignment, and the cost of identifying critical singular vectors matter. Next test a nonlinear implicit model with a fixed function class, local or inexpensive feasibility control, actual deployed loss and charged operator applications. Compare standard augmented primal-dual and reduced-space training; do not assume spectral coverage alone is a new method. Related work: https://arxiv.org/abs/2410.02192 and https://doi.org/10.1137/040608301.
