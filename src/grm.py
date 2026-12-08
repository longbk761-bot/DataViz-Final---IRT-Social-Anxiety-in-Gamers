"""Minimal, transparent implementation of Samejima's Graded Response Model (GRM).

Written from scratch in NumPy/SciPy so every step can be explained in the defence.
Results are cross-checked against the `girth` package (see 03_model.py).

Model (item i, categories k = 0..K-1, latent trait theta ~ N(0, 1)):
    P*(Y_i >= k | theta) = 1 / (1 + exp(-(a_i * theta + d_ik)))      k = 1..K-1
    P (Y_i  = k | theta) = P*(Y_i >= k) - P*(Y_i >= k+1)
    Threshold (difficulty) b_ik = -d_ik / a_i  -> theta where P*(Y >= k) = 0.5
Estimation: marginal maximum likelihood with the EM algorithm (Bock & Aitkin, 1981)
over a fixed Gauss-Hermite-type grid of quadrature nodes.

Also provided:
  * EAP scoring with posterior SD and marginal reliability
  * item / test information functions
  * cross-product (XPD) standard errors
  * S-X2 item fit (Orlando & Thissen, 2000; polytomous version, Kang & Chen, 2008)
  * M2-type limited-information fit based on first/second moments (Maydeu-Olivares, 2013)
  * Yen's Q3 residual correlations for local dependence
"""
from __future__ import annotations

import itertools

import numpy as np
from scipy import optimize, stats
from scipy.special import expit

# --- quadrature ----------------------------------------------------------------
THETA = np.linspace(-6, 6, 61)               # nodes
W = stats.norm.pdf(THETA)
W = W / W.sum()                               # prior weights N(0,1)


# --- core probability functions -----------------------------------------------
def cum_probs(a, d, theta=THETA):
    """P*(Y >= k | theta) for k = 0..K, shape (K+1, Q); row 0 = 1, row K = 0."""
    z = a * theta[None, :] + np.asarray(d)[:, None]
    ps = expit(z)
    one = np.ones((1, theta.size))
    zero = np.zeros((1, theta.size))
    return np.vstack([one, ps, zero])


def cat_probs(a, d, theta=THETA):
    """P(Y = k | theta), shape (K, Q)."""
    ps = cum_probs(a, d, theta)
    p = ps[:-1] - ps[1:]
    return np.clip(p, 1e-12, 1.0)


def item_info(a, d, theta=THETA):
    """Fisher information of a GRM item (Samejima, 1969).

    I(theta) = sum_k (P'_k)^2 / P_k, with P'_k = a[P*_k(1-P*_k) - P*_{k+1}(1-P*_{k+1})].
    """
    ps = cum_probs(a, d, theta)
    w = ps * (1 - ps)
    dp = a * (w[:-1] - w[1:])
    p = np.clip(ps[:-1] - ps[1:], 1e-12, 1)
    return (dp ** 2 / p).sum(axis=0)


def expected_score(a, d, theta=THETA):
    p = cat_probs(a, d, theta)
    return (np.arange(p.shape[0])[:, None] * p).sum(axis=0)


# --- parameter packing: d ordered decreasing via d1, log-increments -----------
def _pack(a, d):
    return np.r_[np.log(a), d[0], np.log(-np.diff(d))]


def _unpack(x):
    a = np.exp(x[0])
    d = x[1] - np.r_[0, np.cumsum(np.exp(x[2:]))]
    return a, d


class GRM:
    def __init__(self, n_cat: int = 5):
        self.K = n_cat

    # ---- likelihood pieces ----
    def _loglik_matrix(self, Y, items=None):
        """log P(y_n | theta_q) for every person n and node q -> (N, Q)."""
        items = range(Y.shape[1]) if items is None else items
        L = np.zeros((Y.shape[0], THETA.size))
        for j, i in enumerate(items):
            logp = np.log(cat_probs(self.a[i], self.d[i]))
            L += logp[Y[:, j]]
        return L

    def _posterior(self, Y, items=None):
        L = self._loglik_matrix(Y, items) + np.log(W)[None, :]
        m = L.max(axis=1, keepdims=True)
        P = np.exp(L - m)
        marg = P.sum(axis=1, keepdims=True)
        return P / marg, (np.log(marg) + m).ravel()

    # ---- estimation ----
    def fit(self, Y, max_iter=500, tol=1e-5, verbose=False):
        Y = np.asarray(Y, int)
        N, J = Y.shape
        K = self.K
        # starting values: a = 1, thresholds from marginal proportions
        self.a = np.ones(J)
        self.d = np.zeros((J, K - 1))
        for i in range(J):
            cum = np.array([(Y[:, i] >= k).mean() for k in range(1, K)])
            cum = np.clip(cum, 0.01, 0.99)
            self.d[i] = np.sort(stats.norm.ppf(cum) * 1.7)[::-1] - np.arange(K - 1) * 1e-3
        onehot = [(Y[:, i][:, None] == np.arange(K)[None, :]).astype(float) for i in range(J)]
        prev = -np.inf
        for it in range(max_iter):
            post, ll_n = self._posterior(Y)                # E-step
            ll = ll_n.sum()
            for i in range(J):                              # M-step, item by item
                r = onehot[i].T @ post                       # expected counts (K, Q)

                def nll(x):
                    a, d = _unpack(x)
                    return -(r * np.log(cat_probs(a, d))).sum()

                res = optimize.minimize(nll, _pack(self.a[i], self.d[i]), method="L-BFGS-B")
                self.a[i], self.d[i] = _unpack(res.x)
            if verbose and it % 10 == 0:
                print(f"iter {it:3d}  logLik {ll:.3f}")
            if abs(ll - prev) < tol:
                break
            prev = ll
        self.loglik = self._posterior(Y)[1].sum()
        self.n_iter = it + 1
        self.N = N
        return self

    @property
    def b(self):
        return -self.d / self.a[:, None]

    # ---- scoring ----
    def eap(self, Y, items=None):
        """EAP theta and posterior SD; `items` = column indices of the full item set
        that Y contains (short forms are scored with the full-calibration parameters)."""
        post, _ = self._posterior(np.asarray(Y, int), items)
        m = post @ THETA
        sd = np.sqrt(post @ THETA ** 2 - m ** 2)
        return m, sd

    @staticmethod
    def marginal_reliability(theta, se):
        v = np.var(theta)
        return v / (v + np.mean(se ** 2))

    def test_info(self, items, theta=THETA):
        return sum(item_info(self.a[i], self.d[i], theta) for i in items)

    # ---- standard errors (cross-product of individual score vectors) ----
    def xpd_se(self, Y):
        """Standard errors for (a, d) from the empirical cross-product information."""
        Y = np.asarray(Y, int)
        N, J = Y.shape
        K = self.K
        post, _ = self._posterior(Y)
        S = np.zeros((N, J * K))
        for i in range(J):
            ps = cum_probs(self.a[i], self.d[i])
            w = ps * (1 - ps)                               # (K+1, Q)
            p = cat_probs(self.a[i], self.d[i])             # (K, Q)
            # d log P_k / d a  and  d log P_k / d d_m
            dlogp_da = THETA[None, :] * (w[:-1] - w[1:]) / p
            g = np.zeros((K, K - 1, THETA.size))
            for k in range(K):
                if k >= 1:
                    g[k, k - 1] += w[k]                     # P*_k term
                if k <= K - 2:
                    g[k, k] -= w[k + 1]                     # -P*_{k+1} term
            g = g / p[:, None, :]
            yi = Y[:, i]
            S[:, i * K] = (post * dlogp_da[yi]).sum(1)
            for m in range(K - 1):
                S[:, i * K + 1 + m] = (post * g[yi, m]).sum(1)
        info = S.T @ S
        cov = np.linalg.pinv(info)
        se = np.sqrt(np.diag(cov)).reshape(J, K)
        self.se_a = se[:, 0]
        # delta method for b = -d/a
        se_b = np.zeros((J, K - 1))
        for i in range(J):
            blk = cov[i * K:(i + 1) * K, i * K:(i + 1) * K]
            for m in range(K - 1):
                grad = np.zeros(K)
                grad[0] = self.d[i, m] / self.a[i] ** 2
                grad[1 + m] = -1 / self.a[i]
                se_b[i, m] = np.sqrt(grad @ blk @ grad)
        self.se_b = se_b
        return self.se_a, se_b

    # ---- Lord-Wingersky recursion: P(sum score = s | theta) ----
    def sum_score_dist(self, items):
        dist = np.ones((1, THETA.size))
        for i in items:
            p = cat_probs(self.a[i], self.d[i])
            new = np.zeros((dist.shape[0] + self.K - 1, THETA.size))
            for k in range(self.K):
                new[k:k + dist.shape[0]] += dist * p[k]
            dist = new
        return dist                                         # (S+1, Q)

    # ---- S-X2 item fit ----
    def sx2(self, Y, min_exp=1.0):
        """Orlando-Thissen S-X2 for each item (polytomous extension).

        Observed vs model-expected category proportions conditional on the
        observed total score. Adjacent score groups are merged until every
        expected cell count >= min_exp.
        """
        Y = np.asarray(Y, int)
        N, J = Y.shape
        K = self.K
        total = Y.sum(1)
        full = self.sum_score_dist(range(J)) @ W            # P(S = s)
        out = []
        for i in range(J):
            rest = self.sum_score_dist([j for j in range(J) if j != i])
            p = cat_probs(self.a[i], self.d[i])
            S = full.size
            E = np.zeros((S, K))
            for k in range(K):
                E[k:k + rest.shape[0], k] = (rest * p[k]) @ W
            E = E / np.clip(full[:, None], 1e-300, None)    # P(Y_i = k | S = s)
            O = np.zeros((S, K))
            np.add.at(O, (total, Y[:, i]), 1)
            Ns = O.sum(1)
            # build groups of adjacent total scores
            groups, cur = [], []
            for s in range(S):
                if Ns[s] == 0:
                    continue
                cur.append(s)
                exp_counts = (E[cur] * Ns[cur, None]).sum(0)
                if exp_counts.min() >= min_exp:
                    groups.append(cur)
                    cur = []
            if cur:
                if groups:
                    groups[-1] += cur
                else:
                    groups.append(cur)
            chi = 0.0
            cells = 0
            for g in groups:
                o = O[g].sum(0)
                e = (E[g] * Ns[g, None]).sum(0)
                ok = e > 0
                chi += ((o[ok] - e[ok]) ** 2 / e[ok]).sum()
                cells += ok.sum() - 1
            df = max(cells - K, 1)                          # K free params per item
            pval = stats.chi2.sf(chi, df)
            rmsea = np.sqrt(max(chi - df, 0) / (df * (N - 1)))
            out.append((chi, df, pval, rmsea))
        return np.array(out)

    # ---- moment-based limited-information fit (M2 for ordinal data) ----
    def _moments(self, items):
        """Model-implied E[y_i] and E[y_i y_j] (i<j) + conditional moments."""
        cm = []                                             # E[y^p | theta], p=1..4
        for i in items:
            p = cat_probs(self.a[i], self.d[i])
            k = np.arange(self.K)[:, None]
            cm.append(np.stack([(k ** q * p).sum(0) for q in range(5)]))
        return np.array(cm)                                 # (J, 5, Q)

    def m2(self, Y):
        """M2-type statistic on first- and second-order moments (Maydeu-Olivares, 2013).

        e = sample moments - model moments; Xi = asymptotic covariance of moments;
        Delta = derivative of moments wrt parameters (numerical);
        M = N e' [Xi^-1 - Xi^-1 D (D' Xi^-1 D)^-1 D' Xi^-1] e,  df = #moments - #params.
        """
        Y = np.asarray(Y, int)
        N, J = Y.shape
        pairs = list(itertools.combinations(range(J), 2))
        index = [(i,) for i in range(J)] + pairs

        def model_mom(a, d):
            sv_a, sv_d = self.a.copy(), self.d.copy()
            self.a, self.d = a, d
            cm = self._moments(range(J))
            self.a, self.d = sv_a, sv_d
            mu = [cm[i, 1] @ W for i in range(J)]
            mu += [(cm[i, 1] * cm[j, 1]) @ W for i, j in pairs]
            return np.array(mu), cm

        mu, cm = model_mom(self.a, self.d)
        # sample moments
        z = np.column_stack([Y[:, i] for i in range(J)] + [Y[:, i] * Y[:, j] for i, j in pairs])
        e = z.mean(0) - mu
        # Xi: E[z_a z_b] - mu_a mu_b via conditional independence
        M = len(index)
        Xi = np.empty((M, M))
        for u in range(M):
            for v in range(u, M):
                cnt = {}
                for t in index[u] + index[v]:
                    cnt[t] = cnt.get(t, 0) + 1
                prod = np.ones(THETA.size)
                for t, pw in cnt.items():
                    prod = prod * cm[t, pw]
                Xi[u, v] = Xi[v, u] = prod @ W - mu[u] * mu[v]
        # Delta by central differences in (a, d)
        theta0 = np.c_[self.a, self.d].ravel()
        D = np.zeros((M, theta0.size))
        h = 1e-4
        for k in range(theta0.size):
            tp, tm = theta0.copy(), theta0.copy()
            tp[k] += h
            tm[k] -= h
            P = tp.reshape(J, -1)
            Mn = tm.reshape(J, -1)
            D[:, k] = (model_mom(P[:, 0], P[:, 1:])[0] - model_mom(Mn[:, 0], Mn[:, 1:])[0]) / (2 * h)
        Xinv = np.linalg.inv(Xi)
        A = Xinv @ D
        U = Xinv - A @ np.linalg.solve(D.T @ A, A.T)
        stat = N * e @ U @ e
        df = M - theta0.size
        rmsea = np.sqrt(max(stat - df, 0) / (N * df))
        # SRMSR: residual correlations of item scores
        var = np.array([cm[i, 2] @ W - (cm[i, 1] @ W) ** 2 for i in range(J)])
        mcorr = np.eye(J)
        for (i, j), m_ij in zip(pairs, mu[J:]):
            c = (m_ij - mu[i] * mu[j]) / np.sqrt(var[i] * var[j])
            mcorr[i, j] = mcorr[j, i] = c
        ocorr = np.corrcoef(Y.T)
        iu = np.triu_indices(J, 1)
        srmsr = np.sqrt(np.mean((ocorr[iu] - mcorr[iu]) ** 2))
        return dict(M2=stat, df=df, p=stats.chi2.sf(stat, df), RMSEA=rmsea, SRMSR=srmsr)

    # ---- local dependence ----
    def q3(self, Y):
        Y = np.asarray(Y, int)
        th, _ = self.eap(Y)
        Ehat = np.column_stack([np.interp(th, THETA, expected_score(self.a[i], self.d[i]))
                                for i in range(Y.shape[1])])
        return np.corrcoef((Y - Ehat).T)
