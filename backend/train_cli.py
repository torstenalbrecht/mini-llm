"""
Training über die Kommandozeile (ohne Webserver).

Beispiele:
  python backend/train_cli.py --corpus shakespeare.txt --save-as base --steps 3000
  python backend/train_cli.py --corpus faust.txt --base base --save-as faust --steps 800 --lr 1e-3
  # größer als 5 MB: Grundmodell um 4 Layer und auf 512 Bytes Kontext erweitern
  python backend/train_cli.py --corpus deutsch.txt --base base --add-layers 4 --grow-context 512 \
         --allow-large --save-as deutsch-xl --steps 2000 --lr 1e-3
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from trainer import Trainer, TrainParams  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", nargs="+", required=True, help="Dateien in data/")
    ap.add_argument("--base", default=None, help="Vorhandenes Modell weitertrainieren")
    ap.add_argument("--save-as", default="mein-modell")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--n-layer", type=int, default=4)
    ap.add_argument("--n-head", type=int, default=4)
    ap.add_argument("--n-embd", type=int, default=128)
    ap.add_argument("--block-size", type=int, default=256)
    ap.add_argument("--allow-large", action="store_true", help="5-MB-Grenze aufheben")
    ap.add_argument("--add-layers", type=int, default=0, help="mit --base: Layer hinzufügen")
    ap.add_argument("--grow-context", type=int, default=None, help="mit --base: Kontext verlängern")
    a = ap.parse_args()

    def emit(m):
        t = m["type"]
        if t == "train_step" and (m["step"] - 1) % 50 == 0:
            print(f"Schritt {m['step']:>5}/{m['total']}  loss {m['loss_ema']:.3f}  "
                  f"lr {m['lr']:.2e}  {m['tok_per_s']:.0f} Bytes/s", flush=True)
        elif t == "train_eval":
            print(f"--- Eval {m['step']}: train {m['train']:.3f}  val {m['val']:.3f}\n"
                  f"{m['sample']}\n---", flush=True)
        elif t in ("train_start", "train_info", "train_done", "train_error"):
            print(m["message"], flush=True)

    tr = Trainer(os.getenv("DATA_DIR", str(ROOT / "data")),
                 os.getenv("MODEL_DIR", str(ROOT / "models")), emit)
    tr.start(TrainParams(corpus=a.corpus, base_model=a.base, save_as=a.save_as, steps=a.steps,
                         batch_size=a.batch_size, lr=a.lr, eval_every=a.eval_every,
                         n_layer=a.n_layer, n_head=a.n_head, n_embd=a.n_embd,
                         block_size=a.block_size, allow_large=a.allow_large,
                         add_layers=a.add_layers, grow_block_size=a.grow_context))
    try:
        tr.thread.join()
    except KeyboardInterrupt:
        print("\nStoppe und speichere …")
        tr.stop()
        tr.thread.join()


if __name__ == "__main__":
    main()
