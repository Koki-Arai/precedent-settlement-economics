"""Replication code: "Precedent, Settlement and the Use of Economics in Court".
Prints every number reported in Sections 5-7 of the article. Needs numpy and scipy only."""
import numpy as np
from scipy.optimize import brentq
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve
from scipy.special import log_ndtr
from scipy.stats import norm

BASE = dict(q=20., c=.25, D=.5, kap=1., m=1., r=0., zeta=.25, beta=1., s0=0.)  # D = C/psi, eta = 1
DELTA = .0125
X = np.geomspace(1e-3, 1e5, 16000)


def court(K, **kw):
    """Weight, use a, trial share tau, judgments j, decisions J and precedent flow g at stock K."""
    p = {**BASE, **kw}
    K = np.maximum(np.asarray(K, float), 1e-12)
    P = K*p["q"]/(K+p["q"])
    lam, sig = P/(P+p["kap"]), np.sqrt(P)/(P+p["kap"])
    a = 2*norm.sf(np.sqrt(p["kap"])*p["c"]/(p["m"]*p["beta"]*lam))
    tau = norm.sf(p["D"]/np.hypot(p["beta"]*sig, p["s0"]))
    return dict(P=P, lam=lam, sig=sig, a=a, tau=tau, j=a*p["m"]*tau,
                J=a*(p["m"]*tau+p["r"]), g=a*(p["m"]*tau+p["zeta"]*p["r"]))


def flow(K, **kw):
    return court(K, **kw)["g"]


def steady(delta=DELTA, eta=1., **kw):
    f = lambda k: eta*flow(k, **kw)-delta*k
    y = f(X)
    i = np.where(np.sign(y[:-1])*np.sign(y[1:]) < 0)[0]
    return [brentq(lambda z: float(f(z)), X[n], X[n+1]) for n in i]


def path(K, T, b=0., dt=.05, **kw):
    out = []
    for n in range(int(T/dt)):
        s = court(K, **kw)
        out.append((n*dt, K, float(s["a"]), float(s["j"])))
        K += dt*(float(s["g"])+b-DELTA*K)
    return np.array(out)


def bstar(**kw):
    z = X[X < KU]
    return (DELTA*z-flow(z, **kw)).max()


def planner(w=1., chi=.5, rate=.03, N=1600):
    """Planner picks the claim threshold t(K); policy iteration on a grid."""
    k = np.geomspace(.003, 40, N)
    s = court(k); P, l, am, tau = s["P"], s["lam"], s["a"], s["tau"]
    th = np.linspace(0, 6, 601); at = 2*norm.sf(th); m2 = 2*(th*norm.pdf(th)+norm.sf(th))
    W = w*np.outer(l*(2-l), m2)-np.outer(w*tau*l**2/P+chi*tau+BASE["c"], at); n = np.arange(N)

    def value(i):
        mu = at[i]*tau-DELTA*k
        f = np.maximum(mu, 0)/np.r_[np.diff(k), 1]; f[-1] = 0
        b = np.maximum(-mu, 0)/np.r_[1, np.diff(k)]; b[0] = 0
        return spsolve(diags([rate+f+b, -f[:-1], -b[1:]], [0, 1, -1], format="csc"), W[n, i]), mu
    i = np.abs(th[None]-(BASE["c"]/l)[:, None]).argmin(1)
    for _ in range(500):
        V, _mu = value(i); s = np.diff(V)/np.diff(k); df, db = np.r_[s, 0], np.r_[0, s]
        mu = np.outer(tau, at)-(DELTA*k)[:, None]
        new = (W+np.where(mu > 0, mu*df[:, None], mu*db[:, None])).argmax(1)
        if (new == i).all():
            break
        i = new
    V, mu = value(i)
    return k, at[i], am, k[np.where(np.diff(np.sign(mu)) != 0)[0]]


def filing_gain(t, P):
    """Gain of the marginal plaintiff (theta = t) from filing when the court also infers from who files.
    Plaintiff files iff theta >= t, defendant iff theta <= -t; kappa = 1."""
    x, w = np.polynomial.hermite_e.hermegauss(121); w = w/w.sum()
    z = t+x/np.sqrt(P); lz, s = P/(1+P)*z, 1/np.sqrt(1+P)

    def mean(lo, hi):                      # posterior mean of theta truncated to (lo, hi)
        a, b = (lo-lz)/s, (hi-lz)/s; f = a > 0
        A, B = np.where(f, -b, a), np.where(f, -a, b)
        lb = log_ndtr(B); L = lb+np.log1p(-np.exp(np.minimum(log_ndtr(A)-lb, -1e-15)))
        m = np.exp(norm.logpdf(A)-L)-np.exp(norm.logpdf(B)-L)
        return lz+s*np.where(f, -m, m)
    if t >= 0:
        return w@mean(t, np.inf)           # otherwise nobody files and the estimate is 0
    return w@(mean(t, -t)-mean(-np.inf, t))


KU, KH = steady()

if __name__ == "__main__":
    def row(name, delta=DELTA, eta=1., **kw):
        z = steady(delta, eta, **kw)
        if not z:
            print(f"  {name:34s} no positive steady state"); return
        s = court(z[-1], **kw)
        print(f"  {name:34s} Ku={z[0]:.3f} Kh={z[-1]:.2f} n={len(z)} lam={float(s['lam']):.3f} "
              f"a={float(s['a']):.3f} tau={float(s['tau']):.3f} j={float(s['j']):.4f} J={float(s['J']):.4f}")
    G = flow(X); KP = X[G.argmax()]; jh = float(flow(KH))
    print("Table 3: baseline and comparative statics")
    row("baseline"); row("c = 0.20", c=.2); row("C/psi = 0.6", D=.6); row("delta halved", delta=DELTA/2); row("eta doubled", eta=2.)
    print("peak: Kp=%.3f Pp=%.3f jp=%.4f  j_inf=%.4f  delta*=%.4f  reversal if delta<%.4f" %
          (KP, KP*20/(KP+20), G.max(), float(flow(1e9)), (G/X).max(), G.max()/KP))
    p = path(1.2*KU, 600); print("transition: peak at t=%.0f, fall from peak %.3f" % (p[p[:, 3].argmax(), 0], 1-p[-1, 3]/p[:, 3].max()))
    kl = brentq(lambda z: float(flow(z))-jh, KU, KP); s = court(kl)
    print("same count: K=%.3f a=%.3f tau=%.3f 1/K=%.2f sigma=%.3f | K=%.2f sigma=%.3f" %
          (kl, s["a"], s["tau"], 1/kl, s["sig"], KH, court(KH)["sig"]))
    rng = np.random.default_rng(0); n, R = 0, []
    for _ in range(5000):
        kw = dict(q=10**rng.uniform(0, np.log10(50)), c=rng.uniform(.05, .8), D=rng.uniform(.1, 1.2))
        s = court(X, **kw); i = s["j"].argmax(); jinf = s["j"][-1]
        if s["j"][i] > jinf*(1+1e-6):
            n += 1; t = .5*(s["j"][i]+jinf)
            R.append(s["a"][i:][np.argmax(s["j"][i:] < t)]/s["a"][:i][np.argmax(s["j"][:i] > t)])
    print("random draws: two stocks %.3f, ratio of use median %.2f max %.2f" % (n/5000, np.median(R), max(R)))
    print("400 courts that differ in ...")
    rng = np.random.default_rng(4)
    for name in ("c", "delta", "C/psi", "all"):
        o = []
        for _ in range(400):
            kw, d = {}, DELTA
            if name in ("c", "all"): kw["c"] = .25*np.exp(rng.normal(0, .2))
            if name in ("delta", "all"): d = DELTA*np.exp(rng.normal(0, .4))
            if name in ("C/psi", "all"): kw["D"] = .5*np.exp(rng.normal(0, .1))
            z = steady(d, **kw)
            if len(z) == 2:
                s = court(z[-1], **kw); o.append((float(s["a"]), float(s["j"])))
        o = np.array(o); print(f"  {name:6s} corr(a,j) = {np.corrcoef(o.T)[0, 1]:.2f}  n={len(o)}")
    print("Table 5: the Rule 702 amendment")
    A, B2 = dict(q=5., c=.25, m=.8), dict(q=7., c=.275, m=.7)
    for name, kw in (("no reasons, before", A), ("no reasons, after", B2), ("r=0.10, before", dict(A, r=.1)), ("r=0.15, after", dict(B2, r=.15))):
        row(name, **kw)
    print("gatekeeping from q=1, q x 1.5, cost elasticity:")
    for e in (.1, .3, .6):
        print("  ", e, np.round(steady(q=1.), 3), "->", np.round(steady(q=1.5, c=.25*1.5**e), 3))
    print("Tribunal abolition")
    for b in (1., .8, .6, .5): row(f"beta = {b}", beta=b)
    print("  omega* for K_A = Kh, 1, 0.5:", [round(KU/v, 3) for v in (KH, 1., .5)])
    for w in (.01, .05, .1):
        p = path(w*KH, 900); hit = p[:, 2] >= .95*float(court(KH)["a"])
        print(f"  omega={w}: use at start {p[0, 2]:.3f}, 95% recovery at {p[hit.argmax(), 0] if hit.any() else None}, end {p[-1, 2]:.3f}")
    print("Leaving K = 0")
    print("  c = 0, no reasons: steady states", np.round(steady(c=0.), 3), "flow/loss at K=.01: %.4f" % (float(flow(.01, c=0.))/(DELTA*.01)))
    print("  subsidy share needed at Ku/2: %.3f" % (brentq(lambda s: float(flow(.5*KU, c=.25-s))-DELTA*.5*KU, 0, .2499)/.25))
    print("  c = 0 with reasons: smallest r with zeta = .25: %.5f" % (bstar(c=0.)/.25))
    for r in (.01, .1):
        p = path(1e-9, 60, dt=.01, c=0., r=r); print(f"  c = 0, r = {r}: passes Ku at t={p[(p[:, 1] > KU).argmax(), 0]:.1f}")
    b = bstar(); print("  b* = %.5f (%.1f%% of the mature flow); with c = .15: %.5f" % (b, 100*b/jh, bstar(c=.15)))
    z = np.linspace(1e-6, KU, 20000)
    for k in (2, 5): print(f"  supply {k} b*: periods to threshold {np.trapezoid(1/(flow(z)+k*b-DELTA*z), z):.0f}")
    print("Baseline disagreement s0 at c = 0.25 (Table 4)")
    for v in (0., .1, .2, .3, .5):
        z = steady(s0=v); j = court(X, s0=v)["j"]; i = j.argmax(); jk = float(court(z[-1], s0=v)["j"])
        k1 = brentq(lambda k: float(court(k, s0=v)["j"])-jk, 1e-2, X[i])
        print("  s0=%.1f Ku=%.3f Kh=%.2f Kp=%.2f fall %.3f use at first stock %.3f at Kh %.3f" %
              (v, z[0], z[-1], X[i], 1-jk/j[i], court(k1)["a"], court(z[-1])["a"]))
    print("Starting from zero with c = 0")
    F = np.r_[0., np.geomspace(1e-9, KU, 40000)]
    def ku(v): return steady(s0=v)[0]
    def gap(v, r=0.):
        f = F[F <= ku(v)]
        return (flow(f, c=0., s0=v, r=r)-DELTA*f).min()
    sb = brentq(gap, .02, .5); print("  critical s0 = %.3f, share tried at zero stock %.2g" % (sb, norm.sf(.5/sb)))
    for v in (.1, .15, .2, .3):
        out = []
        for r in (0., .01, .1):
            f = np.linspace(0, ku(v), 200001); d = flow(f, c=0., s0=v, r=r)-DELTA*f
            out.append(np.inf if d.min() <= 0 else np.trapezoid(1/d, f))
        print("  s0=%.2f Ku=%.3f periods to Ku with r = 0, 0.01, 0.1:" % (v, ku(v)), np.round(out, 1))
    print("Share of random courts with Kh > Kp")
    rng = np.random.default_rng(5); n = 0
    for _ in range(5000):
        kw = dict(q=10**rng.uniform(0, np.log10(50)), c=rng.uniform(.05, .8), D=rng.uniform(.1, 1.2))
        G1 = flow(X, **kw); d = rng.uniform(.02, .98)*(G1/X).max(); n += np.where(G1 > d*X)[0][-1] > G1.argmax()
    print("  %.3f" % (n/5000))
    print("Paths with falling and rising counts")
    for k0 in (.12, 12.):
        p = path(k0, 100); print("  start K=%.2f: a %.3f -> %.3f, j %.5f -> %.5f" % (k0, p[0, 2], p[-1, 2], p[0, 3], p[-1, 3]))
    print("Court that infers from filing: smallest gain over |theta| <= 5 (cost 0.25)")
    for k in (1e-4, .01, .13, .5, 1., 1.69, 5.88, 10., 15., 20.):
        P = k*20/(k+20); T = np.r_[np.linspace(-5, -.005, 400), np.linspace(0, 5, 401)]
        print("  K=%-7g smallest gain %.3f  judgments tau %.4f" % (k, min(filing_gain(v, P) for v in T), court(k)["tau"]))
    print("Planner")
    for w in (.25, 1., 2.):
        k, ap, am, z = planner(w); i = [np.abs(k-v).argmin() for v in (.12, 1., KH)]
        print("  w =", w, "steady", np.round(z, 3), "planner", np.round(ap[i], 3), "parties", np.round(am[i], 3))
    print("Uniqueness: 4,000 random courts, times the elasticity of g crosses 1")
    rng = np.random.default_rng(1); Z = np.geomspace(1e-3, 1e5, 8000); cnt = {}
    for _ in range(4000):
        q, kp = 10**rng.uniform(-.5, 2.5), 10**rng.uniform(-.7, .7)
        c, D = 10**rng.uniform(-1.3, .3), 10**rng.uniform(-1.5, .3)
        if rng.uniform() < .1: c = 0.
        P = Z*q/(Z+q)
        e = np.gradient(norm.logsf(np.sqrt(kp)*c*(P+kp)/P)+norm.logsf(D*(P+kp)/np.sqrt(P)), np.log(Z))-1
        e = e[np.abs(e) > 1e-7]; k = int((np.diff(np.sign(e)) != 0).sum()); cnt[k] = cnt.get(k, 0)+1
    print("  ", cnt)
