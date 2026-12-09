"""Shared helpers of the longitudinal-data chapter (Volume 2, folder Cap17): constrained longitudinal (MMRM) fit with CS, AR(1), and unstructured covariance."""
from pathlib import Path
import numpy as np, pandas as pd
from scipy import optimize
HERE = Path(__file__).resolve().parent
MONTHS = np.arange(0, 25, 3); J = len(MONTHS)
def load():
    p = pd.read_csv(HERE / "data/patients.csv"); v = pd.read_csv(HERE / "data/visits.csv"); v = v.merge(p, on="patient_id"); v["j"] = (v.month // 3).astype(int)
    p["age9"] = p.age - 9; v["age9"] = v.age - 9; return p, v
def design_rows(vis_i, covs=("age9", "male", "atopy"), tv=()):
    """Design of the constrained model: one mean per visit (9), a program effect at each follow-up visit (8, none at baseline), covariates, optional time-varying covariates."""
    j = vis_i.j.to_numpy(); arm = vis_i.program.to_numpy(); X = np.zeros((len(vis_i), J + (J - 1) + len(covs) + len(tv)))
    X[np.arange(len(j)), j] = 1
    for r, (jj, a) in enumerate(zip(j, arm)):
        if jj > 0: X[r, J + jj - 1] = a
    for k, c in enumerate(covs): X[:, J + J - 1 + k] = vis_i[c].to_numpy()
    for k, c in enumerate(tv): X[:, J + J - 1 + len(covs) + k] = vis_i[c].to_numpy()
    return X
def sigma_matrix(theta, kind):
    if kind == "cs":
        s2 = np.exp(theta[0]); sb = np.exp(theta[1]); return sb * np.ones((J, J)) + s2 * np.eye(J)
    if kind == "ar1":
        s2 = np.exp(theta[0]); rho = np.tanh(theta[1]); idx = np.arange(J); return s2 * rho ** np.abs(idx[:, None] - idx[None, :])
    if kind == "ar1h":   # AR(1) correlation with visit-specific variances
        sd = np.exp(theta[:J]); rho = np.tanh(theta[J]); idx = np.arange(J); return np.outer(sd, sd) * rho ** np.abs(idx[:, None] - idx[None, :])
    L = np.zeros((J, J)); L[np.tril_indices(J)] = theta; L[np.diag_indices(J)] = np.exp(np.diag(L)); return L @ L.T
def n_cov(kind): return {"cs": 2, "ar1": 2, "ar1h": J + 1, "un": J * (J + 1) // 2}[kind]
def theta0(kind, s=10.0):
    if kind == "cs": return np.log([s ** 2 * 0.4, s ** 2 * 0.6])
    if kind == "ar1": return np.array([np.log(s ** 2), np.arctanh(0.7)])
    if kind == "ar1h": return np.r_[np.full(J, np.log(s)), np.arctanh(0.7)]
    L = np.zeros((J, J)); L[np.tril_indices(J)] = 0.0; L[np.diag_indices(J)] = np.log(s); return L[np.tril_indices(J)]
def prepare(v, covs=("age9", "male", "atopy"), tv=()):
    """Group the children by the set of visits they attended, so that each covariance sub-matrix is inverted once per pattern."""
    groups = {}
    for pid, g in v.sort_values(["patient_id", "j"]).groupby("patient_id"):
        key = tuple(g.j.to_numpy()); groups.setdefault(key, []).append((design_rows(g, covs, tv), g.fev1.to_numpy()))
    return [(np.array(k), np.stack([x for x, _ in lst]), np.stack([y for _, y in lst])) for k, lst in groups.items()]
def gls(subj, S, reml=True):
    p = subj[0][1].shape[2]; A = np.zeros((p, p)); b = np.zeros(p); ld = 0.0; invs = []
    for j, Xs, ys in subj:
        Sj = S[np.ix_(j, j)]; Si = np.linalg.inv(Sj); invs.append(Si); m = Xs.shape[0]
        A += np.einsum("mkp,kl,mlq->pq", Xs, Si, Xs); b += np.einsum("mkp,kl,ml->p", Xs, Si, ys); ld += m * np.linalg.slogdet(Sj)[1]
    beta = np.linalg.solve(A, b); q = 0.0
    for (j, Xs, ys), Si in zip(subj, invs):
        r = ys - Xs @ beta; q += np.einsum("mk,kl,ml->", r, Si, r)
    ll = -0.5 * (ld + q + (np.linalg.slogdet(A)[1] if reml else 0.0)); return beta, A, ll
def fit_mmrm(v, kind="un", covs=("age9", "male", "atopy"), tv=()):
    subj = prepare(v, covs, tv)
    f = lambda th: -gls(subj, sigma_matrix(th, kind))[2]
    t0 = theta0(kind)
    if kind == "un":
        tl = np.tril_indices(J); isdiag = tl[0] == tl[1]; bounds = [(0.0, 5.0) if d_ else (-40.0, 40.0) for d_ in isdiag]
    else: bounds = [(-10.0, 10.0)] * len(t0)
    r = optimize.minimize(f, t0, method="L-BFGS-B", bounds=bounds, options={"maxiter": 400})
    for _ in range(4):   # restart from the solution until the restricted log-likelihood stops changing (L-BFGS-B can stop early)
        r2 = optimize.minimize(f, r.x, method="L-BFGS-B", bounds=bounds, options={"maxiter": 1000, "ftol": 1e-13, "gtol": 1e-7}); done = abs(r2.fun - r.fun) < 1e-3; r = r2
        if done: break
    S = sigma_matrix(r.x, kind); beta, A, ll = gls(subj, S)
    return dict(beta=beta, cov=np.linalg.inv(A), S=S, ll=ll, kind=kind, npar=n_cov(kind), converged=r.success, subj=subj)
