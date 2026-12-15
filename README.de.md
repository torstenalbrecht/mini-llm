[English](README.md) · **Deutsch**

# mini·llm

Ein eigenes, kleines Sprachmodell (GPT-Architektur) mit Weboberflächen.
Das Grundmodell hat **858.880 Parameter** und belegt **3,4 MB** (Limit: 5 MB).

| Seite | URL | Zweck |
|---|---|---|
| Chat | `/` | Text eingeben, das Modell schreibt ihn weiter (Streaming) |
| Inspector | `/inspector` | Live zusehen, wie das Modell arbeitet |
| Training | `/train` | Texte hochladen, trainieren, Modelle verwalten |

## Start

```bash
# Docker / Podman
docker compose up -d --build        # oder: podman compose up -d --build
# → http://localhost:8000

# oder lokal
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
cd backend && uvicorn app:app --port 8000
```

Tipp: Chat und Inspector in zwei Fenstern nebeneinander öffnen. Der Inspector
folgt automatisch jeder Chat-Anfrage.

## Wie das Modell funktioniert

- **Byte-Tokenizer:** Das Vokabular besteht aus den 256 möglichen Bytes. Damit
  versteht jedes Modell jeden UTF-8-Text (auch Umlaute), und man kann ohne neuen
  Tokenizer auf beliebigen Texten weitertrainieren. Der Nachteil: Ein Umlaut belegt
  2 Tokens, und das Modell muss Wörter erst Buchstabe für Buchstabe lernen.
- **Architektur:** 4 Transformer-Blöcke × 4 Attention-Heads, Breite 128,
  Kontext 256 Bytes, Pre-LayerNorm, GELU, gekoppelte Ein- und Ausgabe-Embeddings
  (Weight-Tying).
- **Grundversion:** Trainiert mit 2.000 Schritten auf *Tiny Shakespeare*
  (gemeinfrei, 1,1 MB). Es schreibt also Englisch im Stil eines Theaterstücks.
  Für Deutsch: siehe unten.

Ehrlich gesagt: Ein Modell dieser Größe lernt Rechtschreibung, Wortformen und den
Stil seiner Trainingstexte, aber kein Weltwissen und keine echten Antworten auf
Fragen. Der Chat ist deshalb eine *Fortsetzung* deines Textes und kein Assistent.
Die Größe ist genau richtig, um zu verstehen, wie LLMs arbeiten, und um sie auf
dem eigenen Rechner zu trainieren.

## Inspector

- **Live-Generierung:** Jedes erzeugte Zeichen ist nach der Sicherheit des Modells
  eingefärbt (grün = erwartet, rot = Glücksgriff). Ein Klick auf ein Zeichen zeigt
  den Zustand des Modells genau in diesem Moment.
- **Aufmerksamkeit:** Worauf das letzte Zeichen in jedem Layer und Head schaut.
- **Wahrscheinlichkeiten:** die 12 besten Kandidaten fürs nächste Byte.
- **Logit-Lens:** Was das Modell nach jeder einzelnen Schicht schon vorhersagen
  würde. So sieht man, wie die Entscheidung von Schicht zu Schicht reift.
- **Analyse:** komplette Attention-Matrix für einen festen Text, mit Hover.

## Training

Über die Weboberfläche (`/train`) oder die Kommandozeile:

```bash
# Deutsche Texte von Project Gutenberg laden → data/deutsch.txt
python scripts/download_corpus.py

# Grundmodell auf Deutsch weitertrainieren (Fine-Tuning)
python backend/train_cli.py --corpus deutsch.txt --base base --save-as deutsch --steps 1500 --lr 1e-3

# oder komplett neu von Null
python backend/train_cli.py --corpus deutsch.txt --save-as deutsch-neu --steps 3000
```

- **Weitertrainieren** übernimmt Architektur und Wissen eines vorhandenen Modells.
- **Neu von Null** erlaubt eine eigene Architektur. Die Seite rechnet die Größe
  live aus und blockiert alles über 5 MB.
- **Größer als 5 MB:** Standardmäßig gilt eine Grenze von 5 MB. Mit der Option
  „Größer als 5 MB erlauben“ (CLI: `--allow-large`) fällt sie weg, in beiden Modi.
- **Modell vergrößern:** Beim Weitertrainieren kann man Layer hinzufügen und den
  Kontext verlängern (CLI: `--add-layers 4 --grow-context 512`). Die neuen Layer
  starten neutral: Das vergrößerte Modell liefert zunächst exakt dieselben
  Vorhersagen wie das Original und nutzt die zusätzliche Kapazität erst beim
  Weiterlernen. Neue Kontextpositionen sind anfangs untrainiert, deshalb steigt der
  Loss kurz an.
- Training lässt sich jederzeit stoppen. Der aktuelle Stand wird dann gespeichert.
- Richtwert: Auf 2 CPU-Kernen schafft das Grundmodell etwa 10.000 Bytes/s,
  also rund 0,8 s pro Schritt. Mit `TORCH_THREADS` in `compose.yaml` mehr Kerne
  zuweisen.
- Loss-Orientierung: ~2,5 = Buchstabensalat, ~2,0 = Wortformen, ~1,5 = meist
  echte Wörter mit erkennbarem Stil.

## Struktur

```
backend/
  model.py      TinyGPT, Byte-Tokenizer, Speichern/Laden, Größenschätzung
  engine.py     Sampling (Temperatur/Top-k/Top-p) + Trace-Daten für den Inspector
  trainer.py    Training im Hintergrund-Thread mit Live-Events
  app.py        FastAPI: REST + WebSockets (/ws/chat, /ws/trace, /ws/train)
  train_cli.py  Training ohne Webserver
frontend/       index.html (Chat), inspector.html, train.html – reines HTML/JS, ohne Build
data/           Trainingstexte (.txt)
models/         Checkpoints (.pt); base.pt = Grundversion
```

## API (Auszug)

| Methode | Pfad | |
|---|---|---|
| WS | `/ws/chat` | `{prompt, max_new, temperature, top_k, top_p, stop}` → Token-Stream |
| WS | `/ws/trace` | Live-Trace jeder Generierung |
| WS | `/ws/train` | Trainings-Events |
| POST | `/api/analyze` | `{text}` → Attention-Matrizen |
| GET/POST | `/api/models`, `/api/models/activate` | Modelle |
| GET/POST/DELETE | `/api/corpus` | Trainingstexte |
| POST | `/api/train/start`, `/api/train/stop` | Training |

Achtung: Es gibt keine Authentifizierung. Wenn das öffentlich erreichbar sein soll,
gehört es hinter einen Login (z. B. Keycloak über einen Reverse Proxy), denn
jeder Besucher könnte sonst Training starten und Dateien hochladen.
