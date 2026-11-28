"""Textgenerierung mit Trace-Daten für den Inspector."""
from __future__ import annotations

import threading

import torch
import torch.nn.functional as F

from model import TinyGPT, encode, decode, token_label


class ModelHolder:
    """Hält das aktive Modell; austauschbar zur Laufzeit (thread-safe)."""

    def __init__(self):
        self.model: TinyGPT | None = None
        self.name: str | None = None
        self.meta: dict = {}
        self.lock = threading.Lock()

    def set(self, model: TinyGPT, name: str, meta: dict):
        with self.lock:
            self.model, self.name, self.meta = model, name, meta


def _sample(logits, temperature: float, top_k: int, top_p: float):
    if temperature <= 0:
        probs = F.softmax(logits, dim=-1)
        return int(torch.argmax(logits)), probs
    logits = logits / temperature
    if top_k and top_k > 0:
        v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
        logits = logits.masked_fill(logits < v[-1], float("-inf"))
    probs = F.softmax(logits, dim=-1)
    if 0 < top_p < 1:
        sp, si = torch.sort(probs, descending=True)
        cum = torch.cumsum(sp, dim=-1)
        cut = cum - sp > top_p
        sp[cut] = 0
        probs = torch.zeros_like(probs).scatter(0, si, sp)
        probs = probs / probs.sum()
    return int(torch.multinomial(probs, 1)), probs


@torch.no_grad()
def generate_stream(model: TinyGPT, prompt: str, max_new: int = 200,
                    temperature: float = 0.8, top_k: int = 40, top_p: float = 0.95,
                    trace: bool = True):
    """
    Generator: liefert pro neuem Byte ein Dict mit dem Token und (optional)
    allen Daten, die der Inspector visualisiert.
    """
    model.eval()
    bs = model.cfg.block_size
    ids = encode(prompt) or [10]
    pending: list[int] = []  # unvollständige UTF-8-Sequenzen sammeln

    for step in range(max_new):
        ctx = ids[-bs:]
        x = torch.tensor([ctx], dtype=torch.long)
        logits, _, tr = model(x, trace=trace)
        raw = logits[0, -1]
        nxt, probs = _sample(raw.clone(), temperature, top_k, top_p)
        ids.append(nxt)

        pending.append(nxt)
        try:
            text = bytes(pending).decode("utf-8")
            pending = []
        except UnicodeDecodeError:
            text = "" if len(pending) < 4 else decode(pending)
            if len(pending) >= 4:
                pending = []

        ev = {"step": step, "id": nxt, "text": text, "label": token_label(nxt)}
        if trace:
            raw_p = F.softmax(raw, dim=-1)
            top = torch.topk(raw_p, 12)
            T = len(ctx)
            ev["trace"] = {
                "context": [token_label(i) for i in ctx[-64:]],
                "ctx_offset": max(0, T - 64),
                # Attention des letzten Tokens, letzte 64 Positionen: [layer][head][pos]
                "attn": [[h[-1, -64:].tolist() for h in layer] for layer in tr["attn"]],
                "top": [{"label": token_label(int(i)), "p": float(p),
                         "chosen": int(i) == nxt} for p, i in zip(top.values, top.indices)],
                "chosen_p": float(raw_p[nxt]),
                "sampled_p": float(probs[nxt]),
                "entropy": float(-(raw_p * torch.log(raw_p + 1e-12)).sum()),
                "resid_norm": tr["resid_norm"],
                "mlp_norm": tr["mlp_norm"],
                "lens": [[{"label": token_label(i), "p": p} for i, p in layer] for layer in tr["lens"]],
            }
        yield ev


@torch.no_grad()
def analyze(model: TinyGPT, text: str, max_len: int = 96, layer: int = 0) -> dict:
    """Komplette Attention-Matrizen + Vorhersage-Güte für einen festen Text."""
    model.eval()
    ids = encode(text)[-max_len:] or [10]
    x = torch.tensor([ids], dtype=torch.long)
    logits, _, tr = model(x, trace=True)
    probs = F.softmax(logits[0], dim=-1)
    # Wie sicher war das Modell beim jeweils *tatsächlich* folgenden Byte?
    surprise = []
    for t in range(len(ids) - 1):
        p = float(probs[t, ids[t + 1]])
        surprise.append(p)
    emb = model.tok_emb.weight[torch.tensor(ids)]
    return {
        "tokens": [token_label(i) for i in ids],
        "layer": (li := max(0, min(layer, len(tr["attn"]) - 1))),
        "n_layer": len(tr["attn"]),
        "attn": [[[round(v, 4) for v in row] for row in h.tolist()] for h in tr["attn"][li]],
        "next_p": surprise,
        "emb_norm": emb.norm(dim=-1).tolist(),
    }
