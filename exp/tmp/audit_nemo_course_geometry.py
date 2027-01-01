# Compare neighborhood preservation on a balanced unlabeled dev sample, using five embeddings.
# Dev | 10-neighbor domain agreement | t-SNE trustworthiness
# Scores | 0.4200 | 0.99696
# Scores + text | 0.5848 | 0.99234
import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import softmax, xlogy
from sklearn.manifold import LocallyLinearEmbedding, TSNE, trustworthiness
from sklearn.decomposition import PCA
from exp.tmp.audit_nemo_course_data import OUT, NAMES, data, save, SEED
from exp.tmp.audit_nemo_course_models import vectors, normalize


def sne(x, perplexity=30, steps=500):
    # Conditional Gaussian SNE, distinct from the symmetric Student-t objective.
    d = cdist(x, x, "sqeuclidean")
    np.fill_diagonal(d, np.inf)
    low, high = (np.full((len(x), 1), -20.0), np.full((len(x), 1), 20.0))
    for _ in range(50):
        mid = (low + high) / 2
        p = softmax(-d * np.exp(mid), axis=1)
        broad = -xlogy(p, p).sum(1, keepdims=True) > np.log(perplexity)
        low = np.where(broad, mid, low)
        high = np.where(broad, high, mid)
    z = np.random.default_rng(SEED).normal(0, 0.001, (len(x), 2))
    m = v = 0
    for step in range(1, steps + 1):
        d = cdist(z, z, "sqeuclidean")
        np.fill_diagonal(d, np.inf)
        q = softmax(-d, axis=1)
        a = p - q + (p - q).T
        grad = 2 * (a.sum(1, keepdims=True) * z - a @ z)
        m = 0.9 * m + 0.1 * grad
        v = 0.999 * v + 0.001 * grad**2
        z -= 0.04 * (m / (1 - 0.9**step)) / (np.sqrt(v / (1 - 0.999**step)) + 1e-8)
    return z


def neighborhood(x, ids):
    d = cdist(x, x)
    np.fill_diagonal(d, np.inf)
    return (ids[d.argsort(1)[:, :10]] == ids[:, None]).mean()


def main():
    rng = np.random.default_rng(SEED)
    ids = np.repeat(np.arange(5), 150)
    a = [data(n, "dev", "all") for n in NAMES]
    sample = [rng.choice(len(d["s"]), 150, replace=False) for d in a]
    stats = {}
    for extra in (0, 1):
        x = np.vstack(
            [vectors(d, extra)[idx] for d, idx in zip(a, sample, strict=True)]
        )
        x, _ = normalize(x, x)
        p = PCA().fit(x)
        # Classical MDS from double-centered squared distances.
        d = cdist(x, x, "sqeuclidean")
        b = -0.5 * (d - d.mean(0) - d.mean(1, keepdims=True) + d.mean())
        eig, vec = np.linalg.eigh(b)
        mds = vec[:, -2:] * np.sqrt(eig[-2:])
        assert np.allclose(
            cdist(mds, mds),
            cdist(p.transform(x)[:, :2], p.transform(x)[:, :2]),
            atol=1e-5,
        )
        z = {
            "PCA": p.transform(x)[:, :2],
            "MDS": mds,
            "LLE": LocallyLinearEmbedding(
                n_neighbors=30, eigen_solver="dense", reg=0.001, random_state=SEED
            ).fit_transform(x),
            "SNE": sne(x),
            "t-SNE": TSNE(
                n_components=2,
                perplexity=30,
                init="pca",
                random_state=SEED,
                max_iter=1000,
                n_jobs=1,
            ).fit_transform(x),
        }
        r = dict(
            original=neighborhood(x, ids),
            variance=p.explained_variance_ratio_.tolist(),
            maps={},
        )
        for k, v in z.items():
            assert np.isfinite(v).all()
            r["maps"][k] = {
                "trust": float(trustworthiness(x, v, n_neighbors=10)),
                "domain": neighborhood(v, ids),
            }
        stats[str(extra)] = r
        print(extra, r, flush=True)
        np.savez_compressed(OUT / f"geometry-{extra}.npz", **z)
    save(OUT / "geometry.json", stats)


if __name__ == "__main__":
    main()
