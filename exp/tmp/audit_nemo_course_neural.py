# Calibrate with monotone prefix probabilities from small CNN, VAE, causal attention and diffusion networks.
# Unique-best test Brier unless specified. + includes candidate statistics.
# Corpus | CNN+ | VAE+ | Causal+ | Diffusion+
# AISHELL2 | 0.48510 | 0.48956 | 0.48936 | 0.48927
# Ali | 0.60454 | 0.61728 | 0.59889 | 0.61257
# ASRU | 0.67372 | 0.67616 | 0.67372 | 0.67373
# TALCS | 0.71834 | 0.71888 | 0.71834 | 0.70561
# AISHELL | 0.06968 | 0.06835 | 0.06997 | 0.06995
import math
import torch
from torch import nn
from exp.tmp.audit_nemo_course_data import TOP, proj, tie_avg
from exp.tmp.audit_nemo_course_models import channels

STEPS = (20, 60, 140, 300)
ARCH = ["mlp", "cnn0", "cnn", "vae", "transformer", "causal"]


def input_tensor(d, extra):
    x = channels(d, extra)
    x[:, :, :2] /= 5
    if extra:
        x[:, :, 4] /= 3
    return torch.tensor(x, dtype=torch.float32)


def prefix(logits, x):
    logits = logits.masked_fill(x[:, :, 3] == 0, -torch.inf)
    return logits.softmax(1) @ torch.as_tensor(TOP, dtype=x.dtype)


class Head(nn.Module):
    def __init__(self, m, c):
        super().__init__()
        self.name = m
        if m == "mlp":
            self.model = nn.Sequential(
                nn.Flatten(), nn.Linear(4 * c, 32), nn.SiLU(), nn.Linear(32, 4)
            )
        elif m in ["cnn", "cnn0"]:
            self.model = nn.Sequential(
                nn.Conv1d(c, 16, 3, padding=1),
                nn.ReLU(),
                nn.Conv1d(16, 16, 3, padding=1),
                nn.ReLU(),
                nn.Flatten(),
                nn.Dropout(0.2 if m == "cnn" else 0),
                nn.Linear(64, 4),
            )
        elif m == "vae":
            self.encoder = nn.Sequential(
                nn.Linear(c * 4, 32), nn.SiLU(), nn.Linear(32, 6)
            )
            self.decoder = nn.Sequential(
                nn.Linear(3, 32), nn.SiLU(), nn.Linear(32, c * 4)
            )
            self.model = nn.Linear(3, 4)
        elif m in ["transformer", "causal"]:
            self.emb = nn.Linear(c, 16)
            self.pos = nn.Parameter(torch.randn(1, 4, 16) * 0.02)
            self.layer = nn.TransformerEncoderLayer(
                16, 2, 32, dropout=0.1, batch_first=True, norm_first=True
            )
            self.model = nn.Linear(16, 1)
            self.register_buffer("future", torch.ones(4, 4, dtype=torch.bool).triu(1))
        else:
            raise KeyError(m)

    def forward(self, x):
        aux = x.new_zeros(())
        if self.name == "vae":
            a = x.flatten(1)
            mu, logv = self.encoder(a).chunk(2, 1)
            logv = logv.clamp(-8, 5)
            z = (
                mu + torch.randn_like(mu) * torch.exp(0.5 * logv)
                if self.training
                else mu
            )
            rec = (a - self.decoder(z)).square().mean()
            kl = 0.5 * (mu.square() + logv.exp() - 1 - logv).sum(1).mean()
            aux = 0.1 * rec + 0.001 * kl
            logits = self.model(z)
        elif self.name in ["causal", "transformer"]:
            h = self.emb(x) + self.pos
            z = self.layer(
                h,
                src_mask=self.future if self.name == "causal" else None,
                src_key_padding_mask=x[:, :, 3] == 0,
            )
            logits = self.model(z).squeeze(-1)
        else:
            logits = self.model(x.transpose(1, 2) if self.name.startswith("cnn") else x)
        return prefix(logits, x), aux


class Denoise(nn.Module):
    # Conditional velocity prediction on the rank-label vector, 12 deterministic reverse steps.
    T = 12

    def __init__(self, c):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(c * 4 + 6, 48),
            nn.SiLU(),
            nn.Linear(48, 48),
            nn.SiLU(),
            nn.Linear(48, 4),
        )
        self.register_buffer("time", torch.linspace(0, math.pi / 2, self.T + 1))

    def velocity(self, x, z, u, v):
        return self.net(torch.cat([x.flatten(1), z, u, v], 1))

    def noise_loss(self, x, y):
        t = torch.randint(1, self.T + 1, (len(x), 1))
        u, v = self.time[t].cos(), self.time[t].sin()
        eps = torch.randn_like(y)
        z = u * y + v * eps
        target = u * eps - v * y
        return (self.velocity(x, z, u, v) - target).square().sum(1).mean()

    def sample(self, x, draws=16):
        # A fixed, antithetic bank makes scores independent of row order and batch size.
        bank = torch.quasirandom.SobolEngine(4, scramble=True, seed=107)
        z0 = math.sqrt(2) * torch.erfinv(2 * bank.draw(draws // 2) - 1)
        z0 = torch.cat([z0, -z0])
        z = z0.repeat(len(x), 1)
        a = x.repeat_interleave(draws, dim=0)
        for t in range(self.T, 0, -1):
            u = self.time[t].cos().expand(len(z), 1)
            v = self.time[t].sin().expand(len(z), 1)
            velocity = self.velocity(a, z, u, v)
            clean = u * z - v * velocity
            noise = v * z + u * velocity
            z = self.time[t - 1].cos() * clean + self.time[t - 1].sin() * noise
        return z.view(len(x), draws, 4).mean(1)


def optimize(m, x, y, seed, checkpoints=STEPS):
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed + 1000)
    model = Denoise(x.shape[2]) if m == "diffusion" else Head(m, x.shape[2])
    opt = torch.optim.AdamW(model.parameters(), lr=0.005, weight_decay=0.001)
    for i in range(1, max(checkpoints) + 1):
        model.train()
        ix = torch.randint(len(x), (min(192, len(x)),), generator=rng)
        a, b = x[ix], y[ix]
        if m == "diffusion":
            cost = model.noise_loss(a, b)
        else:
            p, aux = model(a)
            cost = (p - b).square().sum(1).mean() + aux
        opt.zero_grad(set_to_none=True)
        cost.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
        opt.step()
        if i in checkpoints:
            model.eval()
            yield i, model


@torch.no_grad()
def infer(model, z, s, draws=16):
    if isinstance(model, Denoise):
        v = (
            torch.cat([model.sample(w, draws) for w in z.split(512)])
            .numpy()
            .astype(float)
        )
        return proj(tie_avg(v, s), s)
    v = torch.cat([model(w)[0] for w in z.split(1024)]).numpy().astype(float)
    return tie_avg(v / v.sum(1, keepdims=True), s)


def neural(d, w, extra, seed, kind):
    torch.set_num_threads(1)
    x, z = input_tensor(d, extra), input_tensor(w, extra)
    y = torch.tensor(d["y"], dtype=torch.float32)
    results = {}
    for m in ARCH if kind == "neural" else ["diffusion"]:
        name = m + ("_text" if extra else "")
        for i, model in optimize(m, x, y, seed):
            p = infer(model, z, w["s"])
            params = sum(v.numel() for v in model.parameters())
            results[name, str(i)] = (p, {"params": params})
    return results
