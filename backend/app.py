"""
Mini-LLM Server
  /            Chat (Eingabe)
  /inspector   Live-Einblick: was das Modell gerade "denkt"
  /train       Training & Modellverwaltung
"""
from __future__ import annotations

import asyncio
import os
import threading
from pathlib import Path

import torch
from fastapi import FastAPI, HTTPException, UploadFile, File, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from model import GPTConfig, TinyGPT, estimate_bytes, load_model, save_model, MAX_MODEL_BYTES
from engine import ModelHolder, generate_stream, analyze
from trainer import Trainer, TrainParams

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.getenv("DATA_DIR", ROOT / "data"))
MODELS = Path(os.getenv("MODEL_DIR", ROOT / "models"))
FRONT = ROOT / "frontend"
DATA.mkdir(parents=True, exist_ok=True)
MODELS.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(max(1, int(os.getenv("TORCH_THREADS", os.cpu_count() or 2))))

app = FastAPI(title="Mini-LLM")
holder = ModelHolder()
gen_lock = threading.Lock()  # eine Generierung gleichzeitig – hält den Inspector eindeutig


# --------------------------------------------------------------------------- #
# Pub/Sub für WebSockets (Thread-sicher)
# --------------------------------------------------------------------------- #
class Hub:
    def __init__(self):
        self.subs: dict[str, set[asyncio.Queue]] = {"trace": set(), "train": set()}
        self.loop: asyncio.AbstractEventLoop | None = None

    def publish(self, channel: str, msg: dict):
        if self.loop is None:
            return
        for q in list(self.subs[channel]):
            self.loop.call_soon_threadsafe(q.put_nowait, msg)

    async def serve(self, ws: WebSocket, channel: str, hello: dict | None = None):
        await ws.accept()
        q: asyncio.Queue = asyncio.Queue(maxsize=2000)
        self.subs[channel].add(q)
        try:
            if hello:
                await ws.send_json(hello)
            while True:
                await ws.send_json(await q.get())
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            self.subs[channel].discard(q)


hub = Hub()
trainer = Trainer(str(DATA), str(MODELS), lambda m: hub.publish("train", m))


def _activate(name: str):
    path = MODELS / f"{name}.pt"
    if not path.exists():
        raise HTTPException(404, f"Modell {name} nicht gefunden")
    model, meta = load_model(str(path))
    holder.set(model, name, meta)
    hub.publish("trace", {"type": "model", **model_info()})


def model_info():
    m = holder.model
    if m is None:
        return {"name": None}
    return {"name": holder.name, "config": m.cfg.to_dict(), "params": m.num_params(),
            "bytes": (MODELS / f"{holder.name}.pt").stat().st_size, "meta": holder.meta}


@app.on_event("startup")
async def startup():
    hub.loop = asyncio.get_running_loop()
    base = MODELS / "base.pt"
    if not base.exists():
        # leeres Grundmodell anlegen, damit der Server sofort läuft
        save_model(TinyGPT(GPTConfig()), str(base), {"steps": 0, "note": "untrainiert"})
    _activate(os.getenv("ACTIVE_MODEL", "base") if (MODELS / f"{os.getenv('ACTIVE_MODEL', 'base')}.pt").exists() else "base")


# --------------------------------------------------------------------------- #
# Seiten
# --------------------------------------------------------------------------- #
@app.get("/")
def page_chat():
    return FileResponse(FRONT / "index.html")


@app.get("/inspector")
def page_inspector():
    return FileResponse(FRONT / "inspector.html")


@app.get("/train")
def page_train():
    return FileResponse(FRONT / "train.html")


app.mount("/static", StaticFiles(directory=FRONT), name="static")


# --------------------------------------------------------------------------- #
# Modelle
# --------------------------------------------------------------------------- #
@app.get("/api/model")
def api_model():
    return model_info()


@app.get("/api/models")
def api_models():
    out = []
    for p in sorted(MODELS.glob("*.pt")):
        try:
            meta = torch.load(p, map_location="cpu", weights_only=True).get("meta", {})
        except Exception:  # noqa: BLE001
            meta = {}
        out.append({"name": p.stem, "bytes": p.stat().st_size, "meta": meta,
                    "active": p.stem == holder.name})
    return out


class NameIn(BaseModel):
    name: str


@app.post("/api/models/activate")
def api_activate(body: NameIn):
    _activate(body.name)
    return model_info()


@app.delete("/api/models/{name}")
def api_delete_model(name: str):
    if name == "base":
        raise HTTPException(400, "Das Grundmodell kann nicht gelöscht werden.")
    if name == holder.name:
        raise HTTPException(400, "Aktives Modell kann nicht gelöscht werden.")
    p = MODELS / f"{os.path.basename(name)}.pt"
    p.unlink(missing_ok=True)
    return {"ok": True}


@app.post("/api/estimate")
def api_estimate(p: TrainParams):
    """Größe des Modells, das ein Training mit diesen Parametern erzeugen würde."""
    try:
        cfg = trainer.target_config(p)
    except ValueError as e:
        raise HTTPException(400, str(e))
    valid = cfg.n_embd % cfg.n_head == 0
    b = estimate_bytes(cfg) if valid else 0
    return {"bytes": b, "params": max(0, (b - 4096) // 4), "valid": valid,
            "over_limit": b > MAX_MODEL_BYTES, "ok": valid and (b <= MAX_MODEL_BYTES or p.allow_large),
            "limit": MAX_MODEL_BYTES, "config": cfg.to_dict()}


# --------------------------------------------------------------------------- #
# Korpus
# --------------------------------------------------------------------------- #
@app.get("/api/corpus")
def api_corpus():
    return [{"name": p.name, "bytes": p.stat().st_size,
             "preview": p.read_bytes()[:300].decode("utf-8", "replace")}
            for p in sorted(DATA.glob("*.txt"))]


@app.post("/api/corpus")
async def api_upload(file: UploadFile = File(...)):
    name = os.path.basename(file.filename or "upload.txt")
    if not name.endswith(".txt"):
        name += ".txt"
    content = await file.read()
    if len(content) > 50 * 1024 * 1024:
        raise HTTPException(400, "Max. 50 MB pro Datei")
    (DATA / name).write_bytes(content)
    return {"ok": True, "name": name}


class TextIn(BaseModel):
    name: str
    text: str


@app.post("/api/corpus/text")
def api_text(body: TextIn):
    name = "".join(c for c in body.name if c.isalnum() or c in "-_ .").strip() or "text"
    if not name.endswith(".txt"):
        name += ".txt"
    (DATA / name).write_text(body.text, encoding="utf-8")
    return {"ok": True, "name": name}


@app.delete("/api/corpus/{name}")
def api_del_corpus(name: str):
    (DATA / os.path.basename(name)).unlink(missing_ok=True)
    return {"ok": True}


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
@app.post("/api/train/start")
def api_train_start(p: TrainParams):
    try:
        trainer.start(p)
    except (RuntimeError, ValueError) as e:
        raise HTTPException(400, str(e))
    return trainer.state


@app.post("/api/train/stop")
def api_train_stop():
    trainer.stop()
    return {"ok": True}


@app.get("/api/train/status")
def api_train_status():
    return trainer.state


@app.websocket("/ws/train")
async def ws_train(ws: WebSocket):
    await hub.serve(ws, "train", {"type": "status", **trainer.state})


# --------------------------------------------------------------------------- #
# Generieren & Inspizieren
# --------------------------------------------------------------------------- #
class AnalyzeIn(BaseModel):
    text: str
    layer: int = 0


@app.post("/api/analyze")
def api_analyze(body: AnalyzeIn):
    # nur ein Layer pro Anfrage – bei großen Modellen wären alle Matrizen zu viel Daten
    with holder.lock:
        return analyze(holder.model, body.text, layer=body.layer)


@app.websocket("/ws/trace")
async def ws_trace(ws: WebSocket):
    await hub.serve(ws, "trace", {"type": "model", **model_info()})


active_stops: set[threading.Event] = set()


@app.post("/api/generate/stop")
def api_gen_stop():
    for s in list(active_stops):
        s.set()
    return {"ok": True}


@app.websocket("/ws/chat")
async def ws_chat(ws: WebSocket):
    """Client sendet {prompt, max_new, temperature, top_k, top_p};
    Server streamt Tokens zurück und spiegelt alles an /ws/trace."""
    await ws.accept()
    loop = asyncio.get_running_loop()
    try:
        while True:
            req = await ws.receive_json()
            q: asyncio.Queue = asyncio.Queue()
            stop = threading.Event()
            active_stops.add(stop)

            def run():
                out = ""
                with gen_lock:
                    model = holder.model
                    hub.publish("trace", {"type": "gen_start", "prompt": req.get("prompt", ""),
                                          "settings": req, "model": holder.name})
                    try:
                        for ev in generate_stream(
                                model, req.get("prompt", ""),
                                max_new=max(1, min(int(req.get("max_new", 200)), 1000)),
                                temperature=float(req.get("temperature", 0.8)),
                                top_k=int(req.get("top_k", 40)),
                                top_p=float(req.get("top_p", 0.95)),
                                trace=True):
                            if stop.is_set():
                                break
                            hub.publish("trace", {"type": "token", **ev})
                            loop.call_soon_threadsafe(q.put_nowait,
                                                      {"type": "token", "text": ev["text"]})
                            out += ev["text"]
                            stop_at = req.get("stop")
                            if stop_at and out.strip() and out.endswith(stop_at):
                                break
                    finally:
                        active_stops.discard(stop)
                        hub.publish("trace", {"type": "gen_end"})
                        loop.call_soon_threadsafe(q.put_nowait, {"type": "done"})

            threading.Thread(target=run, daemon=True).start()
            while True:
                msg = await q.get()
                try:
                    await ws.send_json(msg)
                except Exception:  # noqa: BLE001
                    stop.set()
                    raise
                if msg["type"] == "done":
                    break
    except WebSocketDisconnect:
        pass
