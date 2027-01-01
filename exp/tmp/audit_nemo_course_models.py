# Fit score and candidate-based calibrators, without changing the ranking of the hypotheses.
# Unique-best test Brier unless specified. + includes candidate statistics.
# Corpus | Spline | LDA | SVM | BIC-GMM
# AISHELL2 | 0.49116 | 0.48877 | 0.48926 | 0.49997
# Ali | 0.63362 | 0.61523 | 0.62018 | 0.64753
# ASRU | 0.67369 | 0.67456 | 0.67372 | 0.67372
# TALCS | 0.71834 | 0.74949 | 0.71848 | 0.71834
# AISHELL | 0.06834 | 0.06814 | 0.07073 | 0.06996
import numpy as np
from scipy.special import softmax
from scipy.interpolate import make_smoothing_spline
from sklearn.linear_model import Lasso
from sklearn.mixture import GaussianMixture
from sklearn.svm import LinearSVC
from sklearn.decomposition import PCA
from exp.tmp.audit_nemo_course_data import R, SEED, loss, proj, temperature, tie_avg


def features(s, basis):
    mask = np.isfinite(s)
    k = mask.sum(1, keepdims=True)
    gap = np.where(mask, -s, 0)
    x = np.log1p(gap)
    rank = (s[:, None, :] > s[:, :, None]).sum(2) / (k - 1)
    cols = [x, rank, (s == 0) * 1.0]
    if basis:
        cols.extend(np.maximum(x - a, 0) for a in [1, 2, 3, 4, 5, 6])
        cols.extend(
            [
                x.max(1, keepdims=True) * rank,
                x.max(1, keepdims=True) * (s == 0),
                rank**2,
            ]
        )
        cols = [c * (k == j) for c in cols for j in [2, 3, 4]]
    f = np.stack(cols, 2) * mask[:, :, None]
    return (f - f.sum(1, keepdims=True) / k[:, :, None]) * mask[:, :, None]


TEMPS = [*np.logspace(-1, 5, 61), np.inf]
LAM = [1e-6, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]


def channels(d, extra):
    # Tokens are sorted candidate ranks. Score characteristics do not encode ASR identities.
    s = d["s"]
    mask = np.isfinite(s)
    gap = np.where(mask, -s, 0)
    prev = np.c_[np.zeros(len(s)), gap[:, :-1]]
    adj = np.where(mask, gap - prev, 0)
    k = mask.sum(1, keepdims=True)
    x = np.stack(
        [np.log1p(gap), np.log1p(adj), mask * R / (k - 1), mask.astype(float)], 2
    )
    if extra:
        x = np.concatenate([x, d["f"]], axis=2)
    return x


def vectors(d, extra):
    x = channels(d, extra)
    k = np.isfinite(d["s"]).sum(1)
    u = np.c_[x[:, 1:, 0], x[:, 2:, 1], (k == 2), (k == 3)]
    if extra:
        z = d["f"]
        top = z[:, 0, :]
        mean = z.sum(1) / k[:, None]
        u = np.c_[u, z[:, :, :2].reshape(len(z), -1), top - mean, z[:, :, 2].sum(1)]
    return u


def normalize(x, t):
    mu = x.mean(0)
    sig = np.maximum(x.std(0), 0.05)
    return (x - mu) / sig, (t - mu) / sig


def mat(d, w, extra=False):
    return normalize(vectors(d, extra), vectors(w, extra))


def fit_basis(d, w, lam):
    f = features(d["s"], True)
    a = f.reshape(-1, f.shape[-1])
    g = features(w["s"], True)
    v = np.linalg.solve(
        a.T @ a + np.eye(a.shape[1]) * len(f) * lam, a.T @ d["y"].ravel()
    )
    return g @ v


def reg(x, y, t, lam):
    mu = y.mean(0)
    if lam == 0:
        return mu + t @ np.linalg.lstsq(x, y - mu, rcond=1e-8)[0]
    return mu + t @ np.linalg.solve(
        x.T @ x + np.eye(x.shape[1]) * len(x) * lam, x.T @ (y - mu)
    )


def lda(x, y, t, dim, shrink):
    # Fractional sufficient statistics permit tied reference targets.
    n = y.sum(0)
    keep = n > 0.00001
    mu = (y[:, keep].T @ x) / n[keep, None]
    prior = n[keep] / len(x)
    between = (mu.T * prior) @ mu
    within = x.T @ x / len(x) - between
    vals, u = np.linalg.eigh((1 - shrink) * within + shrink * np.eye(x.shape[1]))
    white = u / np.sqrt(np.maximum(vals, 1e-8))
    _, v = np.linalg.eigh(white.T @ between @ white)
    a = white @ v[:, ::-1][:, :dim]
    cent = mu @ a
    logits = (t @ a) @ cent.T - 0.5 * (cent**2).sum(1) + np.log(prior)
    z = np.zeros((len(t), 4))
    z[:, keep] = softmax(logits, axis=1)
    return z


def linear(d, w, emit, extra):
    y = d["y"]
    x, t = mat(d, w, extra)
    emit("ols", 0, reg(x, y, t, 0))
    for lam in LAM:
        emit("ridge", lam, reg(x, y, t, lam))
    for lam in [0.0001, 0.001, 0.005, 0.02, 0.05]:
        mod = Lasso(alpha=lam, max_iter=30000, tol=1e-5, precompute=True).fit(x, y)
        emit("lasso", lam, mod.predict(t), nz=int(np.count_nonzero(mod.coef_)))
    for a in [0.01, 0.2, 0.7]:
        for dim in [1, 3]:
            emit("rrlda" if dim == 1 else "lda", a, lda(x, y, t, dim, a))
    pca = PCA(svd_solver="full").fit(x)
    for h in [1, 2, 4]:
        a, b = pca.transform(x)[:, :h], pca.transform(t)[:, :h]
        for lam in [0.001, 0.1]:
            emit(
                "pca",
                f"{h}/{lam}",
                reg(a, y, b, lam),
                var=pca.explained_variance_ratio_[:h].sum(),
            )


def svm(d, w, emit, extra):
    x, t = mat(d, w, extra)
    # OVR multiclass SVM. Duplicate tied labels with fractional case weights.
    row, cls = np.nonzero(d["y"])
    for c in [0.001, 0.1, 10.0]:
        model = LinearSVC(C=c, dual=False, max_iter=3000, tol=1e-5).fit(
            x[row], cls, sample_weight=d["y"][row, cls]
        )
        margins = model.decision_function(t)
        if margins.ndim == 1:
            margins = np.stack([-margins, margins], 1)
        for beta in [0.25, 1, 2, 4, 8]:
            z = np.zeros((len(t), 4))
            z[:, model.classes_] = softmax(beta * margins, axis=1)
            emit("svm", f"{c}/{beta}", z)


def smooth(d, w, emit):
    # Regression of the winning rank on the first gap, separately by K.
    # Round to 0.02 for aggregated sufficient statistics, then fit on the original scale.
    x = np.log1p(-d["s"][:, 1])
    t = np.log1p(-w["s"][:, 1])
    y = d["y"]
    buf = {}
    ks = np.isfinite(d["s"]).sum(1)
    kt = np.isfinite(w["s"]).sum(1)
    for k in [2, 3, 4]:
        a = ks == k
        b = kt == k
        if not b.any():
            continue
        if not a.any():
            raise ValueError("absent candidate count")

        def add(m, h, p):
            buf.setdefault((m, h), np.zeros((len(t), 4)))[b, :k] = p

        add("kprior", 0, y[a, :k].mean(0))
        u, ix, cnt = np.unique(
            np.round(x[a] * 50) / 50, return_counts=True, return_inverse=True
        )
        avg = np.zeros((len(u), k))
        np.add.at(avg, ix, y[a, :k])
        avg /= cnt[:, None]
        q = np.clip(t[b], u[0], u[-1])
        for lam in [0.001, 0.1, 1.0, 10.0, 100.0, 1000.0]:
            if len(u) >= 6:
                spl = make_smoothing_spline(
                    u, avg, w=cnt.astype(float), lam=lam, axis=0
                )
                add("spline", lam, spl(q))
            else:
                add("spline", lam, y[a, :k].mean(0))
        loc, back = np.unique(np.round(q * 50) / 50, return_inverse=True)
        for h in [0.1, 0.25, 0.6, 1.2, 3.0]:
            dx = (u[None, :] - loc[:, None]) / h
            wt = softmax(np.log(cnt) - 0.5 * dx**2, axis=1)
            add("kde", h, (wt @ avg)[back])
            for deg in [1, 2]:
                mat = np.stack([dx**i for i in range(deg + 1)], 2)
                cross = mat.transpose(0, 2, 1) * wt[:, None, :]
                # Small diagonal stabilization for nearly empty windows.
                fit = np.linalg.solve(cross @ mat + np.eye(deg + 1) * 1e-6, cross @ avg)
                add("local" + str(deg), h, fit[back, 0, :])
    for (m, h), p in buf.items():
        emit(m, h, p)


def gmm(d, w, emit):
    # Fit univariate mixtures of first-gap distributions by EM.
    x = np.log1p(-d["s"][:, 1:2])
    t = np.log1p(-w["s"][:, 1:2])
    models = [
        GaussianMixture(
            k, random_state=SEED, n_init=3, max_iter=300, reg_covar=1e-4
        ).fit(x)
        for k in range(1, 7)
    ]
    assert all(m.converged_ for m in models)
    r = np.stack([loss(temperature(d["s"], h), d["y"]) for h in TEMPS], 1)
    aic = [float(m.aic(x)) for m in models]
    bic = [float(m.bic(x)) for m in models]
    for label, values in [("gmm_aic", aic), ("gmm_bic", bic)]:
        m = models[np.argmin(values)]
        idx = (m.predict_proba(x).T @ r).argmin(1)
        weights = m.predict_proba(t)
        p = sum(
            weights[:, i : i + 1] * temperature(w["s"], TEMPS[j])
            for i, j in enumerate(idx)
        )
        emit(
            label,
            0,
            p,
            k=m.n_components,
            criteria=values,
            means=m.means_.ravel().tolist(),
            temp=[str(TEMPS[j]) for j in idx],
        )


def classic(d, w, extra=False):
    s = w["s"]
    result = {}

    def emit(m, h, z, **meta):
        name = m + ("_text" if extra else "")
        p = proj(tie_avg(z, s), s)
        result[(name, str(h))] = (p, meta)

    if not extra:
        for m, t in [
            ("uniform", np.inf),
            ("raw", 1.0),
            (
                "temp",
                min(TEMPS, key=lambda h: loss(temperature(d["s"], h), d["y"]).mean()),
            ),
        ]:
            result[(m, "0")] = (temperature(s, t), dict(T=str(t)))
        for lam in np.logspace(-6, 1, 8):
            emit("basis", lam, fit_basis(d, w, lam))
        smooth(d, w, emit)
        gmm(d, w, emit)
    linear(d, w, emit, extra)
    svm(d, w, emit, extra)
    return result
