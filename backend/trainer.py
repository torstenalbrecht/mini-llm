"""Training im Hintergrund-Thread mit Live-Events (Loss, Beispieltexte)."""
from __future__ import annotations

import copy
import math
import os
import threading
import time
from dataclasses import dataclass, asdict, field

import torch

from model import (GPTConfig, TinyGPT, MAX_MODEL_BYTES, estimate_bytes,
                   save_model, load_model, grow_model)
from engine import generate_stream


@dataclass
class TrainParams:
    corpus: list[str] = field(default_factory=list)  # Dateinamen in data/
    base_model: str | None = None   # None = von Null starten
    save_as: str = "mein-modell"
    steps: int = 2000
    batch_size: int = 32
    lr: float = 3e-3
    warmup: int = 100
    eval_every: int = 100
    sample_prompt: str = "\n"
    allow_large: bool = False       # 5-MB-Grenze aufheben
    # nur relevant beim Weitertrainieren: Modell vergrößern
    add_layers: int = 0
    grow_block_size: int | None = None
    # nur relevant beim Start von Null:
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 128
    block_size: int = 256
    dropout: float = 0.1


class Trainer:
    def __init__(self, data_dir: str, model_dir: str, emit):
        self.data_dir, self.model_dir = data_dir, model_dir
        self.emit = emit  # callable(dict) – thread-safe Broadcast
        self.thread: threading.Thread | None = None
        self.stop_flag = threading.Event()
        self.state = {"running": False, "step": 0, "total": 0, "history": [],
                      "samples": [], "params": None, "message": "bereit"}

    # ------------------------------------------------------------------ #
    def start(self, p: TrainParams):
        if self.state["running"]:
            raise RuntimeError("Es läuft bereits ein Training.")
        if not p.corpus:
            raise ValueError("Bitte mindestens eine Textdatei auswählen.")
        safe = "".join(c for c in p.save_as if c.isalnum() or c in "-_") or "mein-modell"
        p.save_as = safe
        cfg = self.target_config(p)
        if cfg.n_embd % cfg.n_head:
            raise ValueError("n_embd muss durch n_head teilbar sein.")
        size = estimate_bytes(cfg)
        if size > MAX_MODEL_BYTES and not p.allow_large:
            raise ValueError(f"Modell wäre {size/1e6:.1f} MB – Grenze sind 5 MB. "
                             "Option „Größer als 5 MB erlauben“ aktivieren.")
        self.stop_flag.clear()
        self.state.update(running=True, step=0, total=p.steps, history=[], samples=[],
                          params=asdict(p), message="lade Daten …")
        self.thread = threading.Thread(target=self._run, args=(p,), daemon=True)
        self.thread.start()

    def stop(self):
        self.stop_flag.set()

    def target_config(self, p: TrainParams) -> GPTConfig:
        """Architektur des Modells, das am Ende herauskommt."""
        if p.base_model is None:
            return GPTConfig(block_size=p.block_size, n_layer=p.n_layer,
                             n_head=p.n_head, n_embd=p.n_embd, dropout=p.dropout)
        path = os.path.join(self.model_dir, os.path.basename(p.base_model) + ".pt")
        if not os.path.exists(path):
            raise ValueError(f"Modell {p.base_model} nicht gefunden.")
        base = GPTConfig(**torch.load(path, map_location="cpu", weights_only=True)["config"])
        base.n_layer += max(0, p.add_layers)
        base.block_size = max(base.block_size, p.grow_block_size or base.block_size)
        return base

    # ------------------------------------------------------------------ #
    def _load_data(self, files):
        buf = bytearray()
        for f in files:
            path = os.path.join(self.data_dir, os.path.basename(f))
            with open(path, "rb") as fh:
                buf += fh.read() + b"\n\n"
        if len(buf) < 2000:
            raise ValueError("Korpus ist zu klein (min. ~2 KB Text).")
        data = torch.tensor(list(buf), dtype=torch.long)
        n = int(len(data) * 0.9)
        return data[:n], data[n:]

    def _run(self, p: TrainParams):
        try:
            torch.manual_seed(int(time.time()))
            train, val = self._load_data(p.corpus)
            if p.base_model:
                model, meta = load_model(os.path.join(self.model_dir, p.base_model + ".pt"))
                prev_steps = meta.get("steps", 0)
                if p.add_layers > 0 or (p.grow_block_size or 0) > model.cfg.block_size:
                    model = grow_model(model, p.add_layers, p.grow_block_size)
                    self.emit({"type": "train_info", "message":
                               f"Modell vergrößert auf {model.cfg.n_layer} Layer, "
                               f"Kontext {model.cfg.block_size} Bytes"})
            else:
                model = TinyGPT(GPTConfig(block_size=p.block_size, n_layer=p.n_layer,
                                          n_head=p.n_head, n_embd=p.n_embd, dropout=p.dropout))
                prev_steps = 0
            cfg = model.cfg
            bs = cfg.block_size
            if len(val) <= bs + 1:
                val = train[-(bs * 4):]

            opt = torch.optim.AdamW(model.parameters(), lr=p.lr, weight_decay=0.1, betas=(0.9, 0.99))

            def lr_at(it):
                if it < p.warmup:
                    return p.lr * (it + 1) / p.warmup
                r = (it - p.warmup) / max(1, p.steps - p.warmup)
                return p.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, r))))

            def batch(d):
                ix = torch.randint(len(d) - bs - 1, (p.batch_size,))
                x = torch.stack([d[i:i + bs] for i in ix])
                y = torch.stack([d[i + 1:i + bs + 1] for i in ix])
                return x, y

            @torch.no_grad()
            def evaluate():
                model.eval()
                out = {}
                for name, d in (("train", train), ("val", val)):
                    ls = [model(*batch(d))[1].item() for _ in range(8)]
                    out[name] = sum(ls) / len(ls)
                model.train()
                return out

            self.state["message"] = (
                f"{model.num_params():,} Parameter · {model.num_params()*4/1e6:.2f} MB · "
                f"{len(train)+len(val):,} Bytes Text").replace(",", ".")
            self.emit({"type": "train_start", "message": self.state["message"],
                       "params": model.num_params()})

            model.train()
            t0 = time.time()
            ema = None
            for it in range(p.steps):
                if self.stop_flag.is_set():
                    break
                for g in opt.param_groups:
                    g["lr"] = lr_at(it)
                x, y = batch(train)
                _, loss, _ = model(x, y)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item()
                opt.step()

                l = loss.item()
                ema = l if ema is None else 0.95 * ema + 0.05 * l
                self.state["step"] = it + 1
                if it % 10 == 0 or it == p.steps - 1:
                    ev = {"type": "train_step", "step": it + 1, "total": p.steps,
                          "loss": l, "loss_ema": ema, "lr": lr_at(it), "grad_norm": gn,
                          "tok_per_s": (it + 1) * p.batch_size * bs / (time.time() - t0)}
                    self.emit(ev)

                if (it + 1) % p.eval_every == 0 or it == p.steps - 1:
                    ev_loss = evaluate()
                    pt = {"step": it + 1, **ev_loss}
                    self.state["history"].append(pt)
                    sample = self._sample(model, p.sample_prompt)
                    self.state["samples"] = (self.state["samples"] + [{"step": it + 1, "text": sample}])[-20:]
                    self.emit({"type": "train_eval", **pt, "sample": sample})
                    model.train()

            done_steps = self.state["step"]
            model.eval()
            out = os.path.join(self.model_dir, p.save_as + ".pt")
            meta = {"steps": prev_steps + done_steps, "corpus": p.corpus,
                    "params": model.num_params(), "layers": model.cfg.n_layer,
                    "val_loss": self.state["history"][-1]["val"] if self.state["history"] else None,
                    "trained_at": time.strftime("%Y-%m-%d %H:%M"),
                    "base": p.base_model}
            save_model(model, out, meta)
            size = os.path.getsize(out)
            msg = f"gespeichert als „{p.save_as}“ ({size/1e6:.2f} MB, {done_steps} Schritte)"
            self.state["message"] = msg
            self.emit({"type": "train_done", "model": p.save_as, "message": msg,
                       "stopped": self.stop_flag.is_set()})
        except Exception as e:  # noqa: BLE001
            self.state["message"] = f"Fehler: {e}"
            self.emit({"type": "train_error", "message": str(e)})
        finally:
            self.state["running"] = False

    @staticmethod
    def _sample(model, prompt):
        m = copy.deepcopy(model)
        out = "".join(ev["text"] for ev in generate_stream(m, prompt, max_new=160,
                                                          temperature=0.8, trace=False))
        return out
