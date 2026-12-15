**English** · [Deutsch](README.de.md)

# mini·llm

A small language model of my own (GPT architecture) with web UIs.
The base model has **858,880 parameters** and takes up **3.4 MB** (limit: 5 MB).

| Page | URL | Purpose |
|---|---|---|
| Chat | `/` | Type text, the model continues it (streaming) |
| Inspector | `/inspector` | Watch live how the model works |
| Training | `/train` | Upload texts, train, manage models |

## Running

```bash
# Docker / Podman
docker compose up -d --build        # or: podman compose up -d --build
# → http://localhost:8000

# or locally
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
cd backend && uvicorn app:app --port 8000
```

Tip: open chat and inspector side by side in two windows. The inspector
automatically follows every chat request.

## How the model works

- **Byte tokenizer:** the vocabulary consists of the 256 possible bytes. So
  every model understands any UTF-8 text (including umlauts), and you can keep
  training on any text without a new tokenizer. The downside: an umlaut takes
  2 tokens, and the model has to learn words letter by letter first.
- **Architecture:** 4 transformer blocks × 4 attention heads, width 128,
  context 256 bytes, pre-LayerNorm, GELU, tied input and output embeddings
  (weight tying).
- **Base version:** trained for 2,000 steps on *Tiny Shakespeare*
  (public domain, 1.1 MB). So it writes English in the style of a play.
  For German: see below.

To be honest: a model this size learns spelling, word forms and the
style of its training texts, but no world knowledge and no real answers to
questions. The chat is therefore a *continuation* of your text, not an assistant.
The size is just right for understanding how LLMs work and for training them on
your own computer.

## Inspector

- **Live generation:** every generated character is coloured by the model's
  confidence (green = expected, red = lucky pick). Clicking a character shows
  the model's state at exactly that moment.
- **Attention:** what the last character looks at in each layer and head.
- **Probabilities:** the top 12 candidates for the next byte.
- **Logit lens:** what the model would already predict after each individual layer,
  so you can see how the decision matures from layer to layer.
- **Analysis:** full attention matrix for a fixed text, with hover.

## Training

Via the web UI (`/train`) or the command line:

```bash
# Download German texts from Project Gutenberg → data/deutsch.txt
python scripts/download_corpus.py

# Continue training the base model on German (fine-tuning)
python backend/train_cli.py --corpus deutsch.txt --base base --save-as deutsch --steps 1500 --lr 1e-3

# or train from scratch
python backend/train_cli.py --corpus deutsch.txt --save-as deutsch-neu --steps 3000
```

- **Continue training** keeps the architecture and knowledge of an existing model.
- **From scratch** allows your own architecture. The page calculates the size
  live and blocks anything above 5 MB.
- **Larger than 5 MB:** by default a 5 MB limit applies. With the option
  "Allow larger than 5 MB" (CLI: `--allow-large`) it is lifted, in both modes.
- **Growing the model:** when continuing training you can add layers and
  extend the context (CLI: `--add-layers 4 --grow-context 512`). The new layers
  start neutral: the grown model initially gives exactly the same
  predictions as the original and only uses the extra capacity as it keeps
  learning. New context positions start untrained, so the loss rises briefly.
- Training can be stopped at any time. The current state is saved.
- Rule of thumb: on 2 CPU cores the base model processes about 10,000 bytes/s,
  roughly 0.8 s per step. Assign more cores with `TORCH_THREADS` in `compose.yaml`.
- Loss as orientation: ~2.5 = letter soup, ~2.0 = word forms, ~1.5 = mostly
  real words with a recognisable style.

## Structure

```
backend/
  model.py      TinyGPT, byte tokenizer, save/load, size estimate
  engine.py     sampling (temperature/top-k/top-p) + trace data for the inspector
  trainer.py    training in a background thread with live events
  app.py        FastAPI: REST + WebSockets (/ws/chat, /ws/trace, /ws/train)
  train_cli.py  training without a web server
frontend/       index.html (chat), inspector.html, train.html – plain HTML/JS, no build
data/           training texts (.txt)
models/         checkpoints (.pt); base.pt = base version
```

## API (excerpt)

| Method | Path | |
|---|---|---|
| WS | `/ws/chat` | `{prompt, max_new, temperature, top_k, top_p, stop}` → token stream |
| WS | `/ws/trace` | Live trace of every generation |
| WS | `/ws/train` | Training events |
| POST | `/api/analyze` | `{text}` → attention matrices |
| GET/POST | `/api/models`, `/api/models/activate` | Models |
| GET/POST/DELETE | `/api/corpus` | Training texts |
| POST | `/api/train/start`, `/api/train/stop` | Training |

Warning: there is no authentication. If this is to be publicly reachable,
put it behind a login (e.g. Keycloak via a reverse proxy), otherwise
any visitor could start training and upload files.
