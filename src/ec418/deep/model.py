"""Phase 7C models, batching, training and scoring (docs/PROTOCOL_PHASE7C.md section 2; locked with the protocol).

Encoder (shared by both models; trained from scratch): 1D CNN over the 32 log-mel channels on the 8 ms grid,
  Conv1d(32, 64, 5) - ReLU - Conv1d(64, 64, 5) - ReLU - Conv1d(64, 64, 3) - ReLU - Conv1d(64, 32, 3) - ReLU,
  stride 1, dilation 1, no padding ("valid"), no normalisation layer, no dropout. Receptive field 13 frames
  (t - 6 ... t + 6) = 256 audio samples = 128 ms centred on the frame centre. Output h_t in R^32 (ReLU).
Run layout: the encoder sees only active columns (E4q-selected and valid). Each maximal run of active columns is laid
  out with CTX = 6 zero frames on both sides (12 between consecutive runs; recordings of a batch are concatenated the
  same way), and the valid convolutions return exactly one h_t per active column. Every h_t therefore depends only on
  its own run's frames and zeros: no audio outside the selection, no other recording, and nothing label-dependent.
Pooling: recording vector = masked mean of h_t within each pooling mask (phase-pooled: S1, systole, diastole -> 96;
  phase-free: {1, 2, 3, 4} -> 32). Patient vector = [mean, max] over the patient's eligible recordings
  (phase-pooled 192, phase-free 64).
Heads (capacity-matched): phase-pooled Linear(192, 32) - ReLU - Linear(32, 1) = 6,209 parameters;
  phase-free Linear(64, 94) - ReLU - Linear(94, 1) = 6,205 parameters. Encoder 49,376 parameters.
Training: AdamW (lr 1e-3, weight decay 1e-4, betas (0.9, 0.999)), BCE-with-logits with pos_weight = n_neg / n_pos of
  the fit's training patients, batches of 16 patients in a seeded order per epoch, at most 30 epochs, early stopping on
  the validation (held-out inner fold) weighted BCE with patience 6, best epoch restored (ties -> earlier epoch).
  Normalisation: per-mel-band mean and SD of the fit's training patients' active frames (SD floor 1e-6).
Seeds: initialisation torch.manual_seed(crc32("p7c-init:{seed}:{r}:{k}:{v}")) on CPU, encoder built before the head
  (identical encoder initialisation in every arm, identical head initialisation in every phase-pooled arm);
  batch order numpy default_rng(crc32("p7c-batch:{seed}:{r}:{k}:{v}:{epoch}")).permutation over the training patients
  sorted by patient_id (identical in every arm).
"""
from __future__ import annotations

import copy
import zlib
from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn

from .frames import N_MELS, runs_of

CTX = 6
EMB = 32
KERNELS = (5, 5, 3, 3)
CHANNELS = (N_MELS, 64, 64, 64, EMB)
PP_HIDDEN, PF_HIDDEN = 32, 94
N_PP_MASKS, N_PF_MASKS = 3, 1
LR, WEIGHT_DECAY, BETAS = 1e-3, 1e-4, (0.9, 0.999)
BATCH_PATIENTS, MAX_EPOCHS, PATIENCE = 16, 30, 6
SD_FLOOR = 1e-6
if sum(k - 1 for k in KERNELS) != 2 * CTX:
    raise RuntimeError("receptive field and run padding disagree")


def crc_seed(*parts) -> int:
    return zlib.crc32(":".join(str(p) for p in parts).encode())


# ------------------------------------------------------------------ data containers
@dataclass
class Rec:
    rec_id: str
    lm: np.ndarray                      # (n_cols, 32) raw log-mel (float32)
    active: np.ndarray                  # (n_cols,) bool: selected and valid
    masks: dict = field(default_factory=dict)   # variant -> (G, n_cols) bool pooling masks (subset of active)
    _layout: tuple | None = None

    def layout(self):
        """(col2in, n_in): position of each active column in this recording's padded input (-1 if inactive)."""
        if self._layout is None:
            pos = np.full(self.active.size, -1, np.int64)
            cur = CTX
            for s, e in runs_of(self.active):
                pos[s:e] = np.arange(cur, cur + e - s)
                cur += (e - s) + 2 * CTX
            if cur == CTX:
                raise ValueError(f"{self.rec_id}: no active column")
            self._layout = (pos, cur - CTX)
        return self._layout


@dataclass
class Patient:
    patient_id: str
    y: int
    recs: list


# ------------------------------------------------------------------ networks
class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        for i, k in enumerate(KERNELS):
            layers += [nn.Conv1d(CHANNELS[i], CHANNELS[i + 1], k), nn.ReLU()]
        self.net = nn.Sequential(*layers)

    def forward(self, x):                # (1, 32, N) -> (1, 32, N - 12)
        return self.net(x)


class PhaseNet(nn.Module):
    """kind 'pp' (phase-pooled, 3 masks) or 'pf' (phase-free, 1 mask)."""

    def __init__(self, kind: str):
        super().__init__()
        if kind not in ("pp", "pf"):
            raise ValueError(kind)
        self.kind = kind
        self.n_masks = N_PP_MASKS if kind == "pp" else N_PF_MASKS
        self.encoder = Encoder()          # built first: identical encoder initialisation in both kinds
        hid = PP_HIDDEN if kind == "pp" else PF_HIDDEN
        self.head = nn.Sequential(nn.Linear(2 * self.n_masks * EMB, hid), nn.ReLU(), nn.Linear(hid, 1))

    def patient_vectors(self, x, P, bounds):
        """bounds: [(start, end)] of each patient's (contiguous) recordings in batch order."""
        h = self.encoder(x)[0].T                                  # (N_out, 32)
        r = (P @ h).reshape(-1, self.n_masks * EMB)               # (n_rec, G*32), rows = (rec, mask) in order
        mean = torch.stack([r[s:e].mean(dim=0) for s, e in bounds])
        mx = torch.stack([r[s:e].amax(dim=0) for s, e in bounds])
        return torch.cat([mean, mx], dim=1)

    def forward(self, x, P, bounds):
        return self.head(self.patient_vectors(x, P, bounds))[:, 0]


def param_counts(kind: str) -> dict:
    m = PhaseNet(kind)
    return dict(encoder=sum(p.numel() for p in m.encoder.parameters()), head=sum(p.numel() for p in m.head.parameters()),
                total=sum(p.numel() for p in m.parameters()))


# ------------------------------------------------------------------ batching
def build_batch(patients, variant: str, n_masks: int, mu, sd, device):
    """Concatenate the patients' recordings into one padded sequence; dense pooling and aggregation matrices."""
    xs, rows, cols, vals = [], [], [], []
    off, seg, n_rec = 0, 0, 0
    rec_of_pat = []
    for p in patients:
        if not p.recs:
            raise ValueError(f"{p.patient_id}: no eligible recording")
        rec_of_pat.append(list(range(n_rec, n_rec + len(p.recs))))
        n_rec += len(p.recs)
        for rec in p.recs:
            pos, n_in = rec.layout()
            m = rec.masks[variant]
            if m.shape != (n_masks, rec.active.size):
                raise ValueError(f"{rec.rec_id}: mask shape {m.shape} for variant {variant}")
            if np.any(m & ~rec.active[None, :]):
                raise ValueError(f"{rec.rec_id}: pooling mask outside the active columns")
            xin = np.zeros((n_in, N_MELS), np.float32)
            act = np.flatnonzero(rec.active)
            xin[pos[act]] = (rec.lm[act] - mu) / sd
            xs.append(xin)
            for g in range(n_masks):
                c = np.flatnonzero(m[g])
                if c.size == 0:
                    raise ValueError(f"{rec.rec_id}: empty pooling mask {g} ({variant})")
                rows.append(np.full(c.size, seg))
                cols.append(off + pos[c] - CTX)
                vals.append(np.full(c.size, 1.0 / c.size, np.float32))
                seg += 1
            off += n_in
    x = np.concatenate(xs)                                         # (N_in, 32)
    n_out = x.shape[0] - 2 * CTX
    P = torch.zeros((seg, n_out), dtype=torch.float32)
    P[torch.from_numpy(np.concatenate(rows)), torch.from_numpy(np.concatenate(cols))] = torch.from_numpy(np.concatenate(vals))
    bounds = [(r[0], r[-1] + 1) for r in rec_of_pat]
    xt = torch.from_numpy(x.T.copy())[None]
    y = torch.tensor([float(p.y) for p in patients])
    return xt.to(device), P.to(device), bounds, y.to(device)


# ------------------------------------------------------------------ normalisation, training, scoring
def norm_stats(patients):
    s = np.zeros(N_MELS)
    s2 = np.zeros(N_MELS)
    n = 0
    for p in patients:
        for rec in p.recs:
            v = rec.lm[rec.active].astype(np.float64)
            s += v.sum(axis=0)
            s2 += (v ** 2).sum(axis=0)
            n += v.shape[0]
    if n == 0:
        raise ValueError("no active frame for normalisation")
    mu = s / n
    sd = np.sqrt(np.maximum(s2 / n - mu ** 2, 0.0))
    return mu.astype(np.float32), np.maximum(sd, SD_FLOOR).astype(np.float32)


@dataclass
class Fit:
    kind: str
    state: dict
    mu: np.ndarray
    sd: np.ndarray
    best_epoch: int
    epochs_run: int
    history: list


def _batches(patients, order):
    return [[patients[i] for i in order[j:j + BATCH_PATIENTS]] for j in range(0, len(order), BATCH_PATIENTS)]


def _weighted_bce(logits, y, pw):
    return nn.functional.binary_cross_entropy_with_logits(logits, y, pos_weight=pw)


def train(kind: str, train_pats, val_pats, variant: str, seed_key: tuple, device, max_epochs: int = MAX_EPOCHS,
          patience: int = PATIENCE, after_epoch=None) -> Fit:
    """One fit: train on ``train_pats`` (masks ``variant``), early-stop on ``val_pats`` (same variant).
    ``after_epoch`` (P7C-A3, compute only): optional callable(epoch) run after each epoch's bookkeeping, used to release
    memory (gc.collect + torch.mps.empty_cache); it must not touch the model, optimiser or data."""
    train_pats = sorted(train_pats, key=lambda p: p.patient_id)
    val_pats = sorted(val_pats, key=lambda p: p.patient_id)
    y = np.array([p.y for p in train_pats])
    if y.min() == y.max():
        raise ValueError("training patients have one class")
    pw = torch.tensor(float((y == 0).sum() / (y == 1).sum()), device=device)
    mu, sd = norm_stats(train_pats)
    torch.manual_seed(crc_seed("p7c-init", *seed_key))
    model = PhaseNet(kind)
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY, betas=BETAS)
    G = model.n_masks
    val_batches = [build_batch(b, variant, G, mu, sd, device) for b in _batches(val_pats, np.arange(len(val_pats)))]
    best, best_state, best_epoch, wait, hist = np.inf, None, -1, 0, []
    for epoch in range(max_epochs):
        model.train()
        order = np.random.default_rng(crc_seed("p7c-batch", *seed_key, epoch)).permutation(len(train_pats))
        tl = 0.0
        for b in _batches(train_pats, order):
            x, P, bounds, yt = build_batch(b, variant, G, mu, sd, device)
            opt.zero_grad(set_to_none=True)
            loss = _weighted_bce(model(x, P, bounds), yt, pw)
            loss.backward()
            opt.step()
            tl += float(loss.detach().cpu()) * len(b)
        model.eval()
        with torch.no_grad():
            vl = sum(float(_weighted_bce(model(x, P, bounds), yt, pw).cpu()) * yt.numel()
                     for x, P, bounds, yt in val_batches) / len(val_pats)
        hist.append(dict(epoch=epoch, train_loss=tl / len(train_pats), val_loss=vl))
        if vl < best:
            best, best_epoch, wait = vl, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
        if after_epoch is not None:
            after_epoch(epoch)
        if wait >= patience:
            break
    return Fit(kind, best_state, mu, sd, best_epoch, len(hist), hist)


def score(fit: Fit, patients, variant: str, device) -> np.ndarray:
    """P(Present) for ``patients`` (in the given order) with pooling masks ``variant``."""
    model = PhaseNet(fit.kind)
    model.load_state_dict(fit.state)
    model.to(device).eval()
    out = []
    with torch.no_grad():
        for b in _batches(list(patients), np.arange(len(patients))):
            x, P, bounds, _ = build_batch(b, variant, model.n_masks, fit.mu, fit.sd, device)
            out.append(torch.sigmoid(model(x, P, bounds)).cpu().numpy())
    return np.concatenate(out).astype(np.float64) if out else np.zeros(0)


def score_bound(fit: Fit, patients, variant: str, device, **const):
    """Like ``score`` but returns the bound table [patient_id, y, input_sha256, score, <const>]: ID, fingerprint and
    score of each patient are taken from the same batch object the model consumed (never joined by position later)."""
    from .bind import frame, patient_fingerprint
    model = PhaseNet(fit.kind)
    model.load_state_dict(fit.state)
    model.to(device).eval()
    ids, ys, fps, sc = [], [], [], []
    with torch.no_grad():
        for b in _batches(list(patients), np.arange(len(patients))):
            x, P, bounds, _ = build_batch(b, variant, model.n_masks, fit.mu, fit.sd, device)
            s = torch.sigmoid(model(x, P, bounds)).cpu().numpy().astype(np.float64)
            if s.shape != (len(b),):
                raise RuntimeError("batch output size differs from the batch")
            ids += [p.patient_id for p in b]
            ys += [int(p.y) for p in b]
            fps += [patient_fingerprint(p, variant) for p in b]
            sc += s.tolist()
    return frame(ids, ys, fps, sc, **const)


def state_sha256(state: dict) -> str:
    """Checksum of a state dict: SHA-256 over key, dtype, shape and raw bytes of every tensor in sorted key order
    (independent of torch.save's container format)."""
    import hashlib
    h = hashlib.sha256()
    for k in sorted(state):
        t = state[k].detach().cpu().contiguous()
        h.update(f"{k}|{t.dtype}|{tuple(t.shape)}".encode())
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def clone_fit(fit: Fit) -> Fit:
    return copy.deepcopy(fit)
