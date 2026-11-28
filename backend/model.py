"""
TinyGPT – ein kleines, byte-basiertes Transformer-Sprachmodell.

* Vokabular: 256 Bytes (UTF-8). Dadurch funktioniert jedes Textkorpus
  (auch Deutsch mit Umlauten) ohne neuen Tokenizer, und ein Modell kann
  auf beliebigen Texten weitertrainiert werden.
* Die Forward-Methode kann optional einen "Trace" zurückgeben:
  Attention-Gewichte pro Layer/Head, Residual-Normen und eine
  "Logit-Lens" (welches Token jede Schicht schon vorhersagen würde).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict

import torch
import torch.nn as nn
import torch.nn.functional as F

VOCAB_SIZE = 256
MAX_MODEL_BYTES = 5_000_000  # 5 MB Standard-Obergrenze (per Option abschaltbar)


@dataclass
class GPTConfig:
    vocab_size: int = VOCAB_SIZE
    block_size: int = 256   # Kontextlänge in Bytes
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 128
    dropout: float = 0.1

    def to_dict(self):
        return asdict(self)


def encode(text: str) -> list[int]:
    return list(text.encode("utf-8", errors="replace"))


def decode(ids: list[int]) -> str:
    return bytes(ids).decode("utf-8", errors="replace")


def token_label(i: int) -> str:
    """Lesbare Darstellung eines einzelnen Bytes für die Visualisierung."""
    if i == 10:
        return "⏎"
    if i == 32:
        return "␣"
    if i == 9:
        return "⇥"
    if 33 <= i < 127:
        return chr(i)
    return f"<{i:02X}>"


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0
        self.n_head = cfg.n_head
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd)
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd)
        self.attn_drop = nn.Dropout(cfg.dropout)
        self.resid_drop = nn.Dropout(cfg.dropout)
        mask = torch.tril(torch.ones(cfg.block_size, cfg.block_size))
        self.register_buffer("mask", mask.view(1, 1, cfg.block_size, cfg.block_size), persistent=False)

    def forward(self, x, want_attn: bool = False):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        hs = C // self.n_head
        q = q.view(B, T, self.n_head, hs).transpose(1, 2)
        k = k.view(B, T, self.n_head, hs).transpose(1, 2)
        v = v.view(B, T, self.n_head, hs).transpose(1, 2)

        if not want_attn:
            # schneller Pfad (Training / normales Generieren)
            y = F.scaled_dot_product_attention(
                q, k, v, is_causal=True, dropout_p=self.attn_drop.p if self.training else 0.0
            )
            att = None
        else:
            att = (q @ k.transpose(-2, -1)) / math.sqrt(hs)
            att = att.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))
            att = F.softmax(att, dim=-1)
            y = self.attn_drop(att) @ v

        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_drop(self.proj(y)), att


class Block(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.n_embd)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.n_embd)
        self.mlp = nn.Sequential(
            nn.Linear(cfg.n_embd, 4 * cfg.n_embd),
            nn.GELU(),
            nn.Linear(4 * cfg.n_embd, cfg.n_embd),
            nn.Dropout(cfg.dropout),
        )

    def forward(self, x, want_attn=False):
        a, att = self.attn(self.ln1(x), want_attn)
        x = x + a
        m = self.mlp(self.ln2(x))
        x = x + m
        return x, att, m


class TinyGPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.pos_emb = nn.Embedding(cfg.block_size, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.n_embd)
        self.head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.head.weight = self.tok_emb.weight  # Weight-Tying spart Parameter
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, idx, targets=None, trace: bool = False):
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device)
        x = self.drop(self.tok_emb(idx) + self.pos_emb(pos))

        tr = None
        if trace:
            tr = {"attn": [], "resid_norm": [], "lens": [], "mlp_norm": []}
            tr["resid_norm"].append(x[0, -1].norm().item())
            tr["lens"].append(self._lens(x))

        for blk in self.blocks:
            x, att, m = blk(x, want_attn=trace)
            if trace:
                # Attention des letzten Tokens auf alle vorherigen, pro Head
                tr["attn"].append(att[0, :, :, :].detach())
                tr["resid_norm"].append(x[0, -1].norm().item())
                tr["mlp_norm"].append(m[0, -1].norm().item())
                tr["lens"].append(self._lens(x))

        logits = self.head(self.ln_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss, tr

    def _lens(self, x, k: int = 3):
        """Logit-Lens: was würde das Modell schon nach dieser Schicht vorhersagen?"""
        p = F.softmax(self.head(self.ln_f(x[0, -1])), dim=-1)
        top = torch.topk(p, k)
        return [(int(i), float(v)) for v, i in zip(top.values, top.indices)]


# --------------------------------------------------------------------------- #
# Speichern / Laden
# --------------------------------------------------------------------------- #
def estimate_bytes(cfg: GPTConfig) -> int:
    """Größe des Checkpoints in Bytes (float32), ohne das Modell zu bauen."""
    with torch.device("meta"):
        m = TinyGPT(cfg)
    return m.num_params() * 4 + 4096  # + etwas Overhead für Metadaten


def grow_model(old: TinyGPT, add_layers: int = 0, block_size: int | None = None) -> TinyGPT:
    """
    Vergrößert ein trainiertes Modell, ohne das Gelernte zu verlieren:
    * neue Layer werden oben angehängt und so initialisiert, dass sie zunächst
      nichts verändern (Ausgabe-Projektionen = 0 → Block ist eine Identität);
    * ein längerer Kontext übernimmt die gelernten Positions-Embeddings und
      ergänzt neue Positionen.
    Das vergrößerte Modell liefert anfangs exakt dieselben Vorhersagen und lernt
    dann mit der zusätzlichen Kapazität weiter.
    """
    oc = old.cfg
    nc = GPTConfig(**{**oc.to_dict(),
                      "n_layer": oc.n_layer + max(0, add_layers),
                      "block_size": max(oc.block_size, block_size or oc.block_size)})
    new = TinyGPT(nc)
    sd_old = old.state_dict()
    sd_new = new.state_dict()
    for k, v in sd_old.items():
        if k == "pos_emb.weight":
            sd_new[k][: v.shape[0]] = v
        elif k in sd_new and sd_new[k].shape == v.shape:
            sd_new[k] = v.clone()
    new.load_state_dict(sd_new)
    for blk in new.blocks[oc.n_layer:]:
        for lin in (blk.attn.proj, blk.mlp[2]):
            nn.init.zeros_(lin.weight)
            nn.init.zeros_(lin.bias)
    new.head.weight = new.tok_emb.weight
    return new


def save_model(model: TinyGPT, path: str, meta: dict | None = None):
    sd = {k: v for k, v in model.state_dict().items() if k != "head.weight"}  # getied
    torch.save({"config": model.cfg.to_dict(), "state_dict": sd, "meta": meta or {}}, path)


def load_model(path: str, device="cpu") -> tuple[TinyGPT, dict]:
    ck = torch.load(path, map_location=device, weights_only=True)
    cfg = GPTConfig(**ck["config"])
    model = TinyGPT(cfg)
    model.load_state_dict(ck["state_dict"], strict=False)
    model.head.weight = model.tok_emb.weight
    model.eval()
    return model, ck.get("meta", {})
