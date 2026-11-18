"""Baixa os datasets e grava a versão normalizada em `benchmarks/<nome>/data/<split>.jsonl`.

    python download_data.py              # todos
    python download_data.py liar scifact # só alguns
    python download_data.py --force      # baixa de novo
"""
import argparse

from benchmarks import REGISTRY, get_benchmark

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("datasets", nargs="*", default=list(REGISTRY), help=f"opções: {', '.join(REGISTRY)}")
    ap.add_argument("--force", action="store_true", help="baixa/reprocessa mesmo se já existir")
    args = ap.parse_args()
    for name in args.datasets:
        print(f"== {name}")
        get_benchmark(name).download(force=args.force)
