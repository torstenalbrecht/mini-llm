"""
Lädt gemeinfreie deutsche Texte von Project Gutenberg nach data/.

  python scripts/download_corpus.py            # Standardauswahl
  python scripts/download_corpus.py 2229 2407  # eigene Gutenberg-IDs

Anschließend z. B. im Web-Training „Weitertrainieren“ mit base
oder „Neu von Null“ auf deutsch.txt.
"""
import re
import sys
import urllib.request
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"

# Weitere deutschsprachige Bücher: https://www.gutenberg.org/ebooks/search/?query=l.de
DEFAULT = {
    2229: "Goethe – Faust I",
    77905: "Brüder Grimm – Deutsche Märchen",
    22367: "Kafka – Die Verwandlung",
}


def fetch(book_id: int) -> str:
    for url in (f"https://www.gutenberg.org/cache/epub/{book_id}/pg{book_id}.txt",
                f"https://www.gutenberg.org/files/{book_id}/{book_id}-0.txt"):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "mini-llm/1.0"})
            return urllib.request.urlopen(req, timeout=30).read().decode("utf-8", "replace")
        except Exception:  # noqa: BLE001
            continue
    raise RuntimeError(f"Buch {book_id} nicht ladbar")


def strip_gutenberg(t: str) -> str:
    s = re.search(r"\*\*\* ?START OF (THE|THIS) PROJECT GUTENBERG.*?\*\*\*", t)
    e = re.search(r"\*\*\* ?END OF (THE|THIS) PROJECT GUTENBERG", t)
    t = t[s.end() if s else 0: e.start() if e else len(t)]
    return t.replace("\r\n", "\n").strip()


def main():
    ids = [int(a) for a in sys.argv[1:]] or list(DEFAULT)
    out = []
    for i in ids:
        print(f"lade {i} {DEFAULT.get(i, '')} …", end=" ", flush=True)
        try:
            txt = strip_gutenberg(fetch(i))
            out.append(txt)
            print(f"{len(txt.encode())/1e3:.0f} KB")
        except Exception as ex:  # noqa: BLE001
            print(ex)
    if out:
        DATA.mkdir(exist_ok=True)
        p = DATA / "deutsch.txt"
        p.write_text("\n\n".join(out), encoding="utf-8")
        print(f"→ {p} ({p.stat().st_size/1e6:.2f} MB)")


if __name__ == "__main__":
    main()
