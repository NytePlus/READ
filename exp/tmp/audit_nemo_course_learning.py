# Examine training dynamics and VAE latent usage on held-out development groups, without test labels.
# Unique-best test Brier unless specified. + includes candidate statistics.
# Corpus | CNN+ 300 train | CNN+ 300 validation, fold 0
# AISHELL2 | 0.47488 | 0.49047
# Ali | 0.60056 | 0.59345
# ASRU | 0.68341 | 0.67888
# TALCS | 0.72113 | 0.72264
# AISHELL | 0.02717 | 0.02989
import numpy as np
import torch
from exp.tmp.audit_nemo_course_data import (
    NAMES,
    OUT,
    SEED,
    data,
    folds,
    subset,
    save,
    loss,
)
from exp.tmp.audit_nemo_course_neural import input_tensor, optimize, infer


def run(n):
    d = data(n, "dev")
    v = folds(d)
    a, b = subset(d, v != 0), subset(d, v == 0)
    x = input_tensor(a, True)
    z = input_tensor(b, True)
    y = torch.tensor(a["y"], dtype=torch.float32)
    r = dict(ntrain=len(x), nval=len(z), curves={})
    for m in ["cnn0", "cnn", "vae", "transformer", "causal", "diffusion"]:
        stats = r["curves"][m] = []
        for i, net in optimize(
            m, x, y, SEED, [1, 5, 10, 20, 40, 60, 100, 140, 220, 300]
        ):
            p = infer(net, x, a["s"])
            q = infer(net, z, b["s"])
            h = dict(steps=i, train=loss(p, a["y"]).mean(), held=loss(q, b["y"]).mean())
            if m == "vae":
                with torch.no_grad():
                    f = z.flatten(1)
                    mu, lv = net.encoder(f).chunk(2, 1)
                    lv = lv.clamp(-8, 5)
                    h["kl"] = (
                        0.5 * (mu.square() + lv.exp() - 1 - lv).sum(1).mean().item()
                    )
                    h["mse"] = (f - net.decoder(mu)).square().mean().item()
                    h["var"] = mu.var(0, unbiased=False).tolist()
            stats.append(h)
        assert all(np.isfinite(row["held"]) for row in stats)
    return r


if __name__ == "__main__":
    torch.set_num_threads(1)
    for n in NAMES:
        p = OUT / f"learning-{n}.json"
        if not p.exists():
            a = run(n)
            save(p, a)
            print(n, a["curves"]["vae"][-1], flush=True)
