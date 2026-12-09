"""Shared helpers of Chapter 16 (Volume 2): recurrent admissions in heart failure."""
from pathlib import Path
import numpy as np, pandas as pd
from scipy.special import gammaln
HERE = Path(__file__).resolve().parent
X = ["program", "age10", "nyha34", "lvef_low", "diabetes"]
def load():
    p = pd.read_csv(HERE / "data/patients.csv"); a = pd.read_csv(HERE / "data/admissions.csv"); p["age10"] = (p.age - 70) / 10
    return p, a
def counting(p, a):
    """Counting-process data in (start, stop]; death or administrative end censors the recurrent process.
    start is shifted by 0.5 because statsmodels treats entry as inclusive."""
    g = a.groupby("patient_id").day.apply(sorted).to_dict(); rows = []
    for r in p.itertuples():
        ts = [t for t in g.get(r.patient_id, []) if t <= r.end_day]; prev = 0; k = 0
        for t in ts:
            rows.append((r.patient_id, prev, t, 1, k)); prev = t; k += 1
        if r.end_day > prev: rows.append((r.patient_id, prev, r.end_day, 0, k))
    c = pd.DataFrame(rows, columns=["patient_id", "start", "stop", "event", "k"])
    c["gap"] = c.stop - c.start; c["start_e"] = c.start + 0.5
    return c.merge(p[["patient_id"] + X], on="patient_id")
def km(time, event):
    ut = np.unique(time[event == 1]); S = 1.0; out = [(0.0, 1.0)]
    for t in ut: S *= 1 - ((time == t) & (event == 1)).sum() / (time >= t).sum(); out.append((float(t), S))
    return pd.DataFrame(out, columns=["t", "S"])
def surv_at(tab, t):
    return float(tab.S[tab.t <= t].iloc[-1])
def rmst(time, event, tau):
    tab = km(time, event); t = tab.t.values; S = tab.S.values; m = t < tau
    t, S = t[m], S[m]; nxt = np.r_[t[1:], tau]; return float(np.sum(S * (np.minimum(nxt, tau) - t)))
def mcf(p, a, tau_max, terminal=True):
    """Mean cumulative function. terminal=False: Sum d/n (death treated as censoring: rate if death did not occur).
    terminal=True: Sum S(t-) d/n with S the Kaplan-Meier estimate of survival (death as event, administrative censoring)."""
    S = km(p.end_day.values, p.died.values); days = np.arange(1, tau_max + 1)
    end = p.end_day.values; cnt = a.groupby("day").size().reindex(days, fill_value=0).values
    atrisk = np.array([(end >= t).sum() for t in days]); Sprev = np.array([surv_at(S, t - 1) for t in days])
    inc = cnt / np.maximum(atrisk, 1); inc = np.where(atrisk > 0, inc, 0)
    return np.cumsum(inc * (Sprev if terminal else 1.0)), atrisk
def breslow(c, lp, z, tmax=None):
    """Breslow baseline jumps with weights z*exp(lp) over (start, stop] risk sets; returns (times, dLambda)."""
    ev = c[c.event == 1]; ts = np.unique(ev.stop.values); w = z * np.exp(lp); dl = []
    start = c.start.values; stop = c.stop.values
    for t in ts:
        dl.append(((ev.stop.values == t).sum()) / w[(start < t) & (stop >= t)].sum())
    return ts, np.array(dl)
def gamma_frailty(c, theta, iters=40):
    """EM for a gamma-frailty Andersen-Gill model with fixed variance theta. Returns beta, marginal log-likelihood."""
    import statsmodels.api as sm
    n = c.patient_id.nunique(); ids = c.patient_id.values; Xm = c[X].values; z_i = np.ones(n); a = 1.0 / theta
    pid = np.sort(c.patient_id.unique()); idx = {u: i for i, u in enumerate(pid)}; ii = np.array([idx[u] for u in ids]); d_i = np.bincount(ii, weights=c.event.values, minlength=n)
    beta = np.zeros(len(X)); off = np.zeros(len(c))
    for _ in range(iters):
        m = sm.PHReg(c.stop.values, Xm, status=c.event.values, entry=c.start_e.values, offset=off, ties="breslow").fit(disp=0); beta = m.params
        lp = Xm @ beta; ts, dl = breslow(c, lp, z_i[ii])
        cum = np.cumsum(dl); 
        def L0(t): j = np.searchsorted(ts, t, side="right"); return 0.0 if j == 0 else cum[j - 1]
        H = np.array([L0(s) - L0(b) for s, b in zip(c.stop.values, c.start.values)]) * np.exp(lp)
        H_i = np.bincount(ii, weights=H, minlength=n); z_new = (a + d_i) / (a + H_i)
        if np.max(np.abs(z_new - z_i)) < 1e-6: z_i = z_new; break
        z_i = z_new; off = np.log(z_i[ii])
    ev = c.event.values == 1; ll = np.sum(np.log(dl)) + np.sum((lp)[ev]) if len(dl) else 0
    # recompute the jumps as the profile requires: sum over events of log(dLambda at its time)
    jump = dict(zip(ts, dl)); ll = sum(np.log(jump[t]) for t in c.stop.values[ev]) + lp[ev].sum()
    ll += np.sum(a * np.log(a) - gammaln(a) + gammaln(a + d_i) - (a + d_i) * np.log(a + H_i))
    return beta, ll, z_i

def robust_cox(c, strata=None, cols=None, time="stop", start="start", beta=None):
    """Cox (Breslow) on counting-process rows with the cluster-robust sandwich variance by patient (score residuals).
    The risk set at t is start < t <= stop; stratum-specific baselines. Returns (beta, model_se, robust_se)."""
    import statsmodels.api as sm
    cols = cols or X; Xm = c[cols].values.astype(float); st = np.zeros(len(c), int) if strata is None else np.asarray(strata)
    kw = dict(status=c.event.values, ties="breslow", strata=st if strata is not None else None)
    ent = (c[start].values + 0.5) if start in c else None
    m = sm.PHReg(c[time].values, Xm, entry=ent, **kw).fit(disp=0); b = m.params; lp = Xm @ b; w = np.exp(lp)
    ids = c.patient_id.values; uid, ii = np.unique(ids, return_inverse=True); U = np.zeros((len(uid), Xm.shape[1]))
    s0 = c[start].values; s1 = c[time].values; ev = c.event.values == 1
    for s in np.unique(st):
        msk = st == s
        for t in np.unique(s1[msk & ev]):
            risk = msk & (s0 < t) & (s1 >= t); dm = risk & ev & (s1 == t); wr = w[risk]; den = wr.sum()
            xbar = (wr[:, None] * Xm[risk]).sum(0) / den; dl = dm.sum() / den
            # dN_i - Y_i w_i dLambda
            idx = np.where(risk)[0]; coef = (dm[idx].astype(float) - w[idx] * dl)
            np.add.at(U, ii[idx], coef[:, None] * (Xm[idx] - xbar))
    A = m.cov_params(); V = A @ (U.T @ U) @ A
    return b, m.bse, np.sqrt(np.diag(V))
