"""CLI for building persistent FAISS indexes and comparing vision encoders."""

import argparse
import json
from pathlib import Path

from demo_data import prepare_demo
from retrieval import build_index, evaluate, get_encoder, load_manifest, read_image, save_index

TINY = "WinKawaks/vit-tiny-patch16-224@77d1485af66b34d4ed0fe95dbb0c60c7496f950b"
SMALL = "WinKawaks/vit-small-patch16-224@0c08c1829024fa177bd69b6dd09b05ad980854e1"


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="action", required=True)
    demo = commands.add_parser("demo")
    demo.add_argument("path", nargs="?", type=Path, default=Path(".fielddemo"))
    build = commands.add_parser("build")
    build.add_argument("manifest", type=Path)
    build.add_argument("output", type=Path)
    build.add_argument("--encoder", default=TINY)
    build.add_argument("--device", default="cpu")
    build.add_argument("--batch", type=int, default=32)
    bench = commands.add_parser("benchmark")
    bench.add_argument("--catalogue", type=Path)
    bench.add_argument("--queries", type=Path)
    bench.add_argument("--encoders", default=f"demo,{TINY},{SMALL}",
                       help="Comma-separated descriptors or Hugging Face encoders.")
    bench.add_argument("--device", default="cpu")
    bench.add_argument("--batch", type=int, default=32)
    bench.add_argument("--k", type=int, default=3)
    args = cli.parse_args()
    try:
        if args.action == "demo":
            print(*prepare_demo(args.path), sep="\n")
        elif args.action == "build":
            cards = load_manifest(args.manifest)
            index = build_index(cards, get_encoder(args.encoder, args.device), args.batch)
            try:
                save_index(args.output, index, args.manifest)
            finally:
                index.close()
            print(f"Indexed {len(cards)} cards into {args.output}")
        else:
            if bool(args.catalogue) != bool(args.queries):
                raise ValueError("Pass both --catalogue and --queries for a custom benchmark.")
            manifest, queries = (args.catalogue, args.queries) if args.catalogue else prepare_demo(Path(".fielddemo"))
            cards, probes = load_manifest(manifest), load_manifest(queries)
            for encoder_name in args.encoders.split(","):
                encoder = get_encoder(encoder_name.strip(), args.device)
                index = build_index(cards, encoder, args.batch)
                try:
                    index.search(read_image(probes[0].image), args.k)
                    print(json.dumps(evaluate(index, probes, args.k)), flush=True)
                finally:
                    index.close()
    except ValueError as error:
        cli.error(str(error))


if __name__ == "__main__":
    main()
