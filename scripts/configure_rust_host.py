"""Generate a SpireNet real_host_spec for this Python environment and Rust engine."""
import argparse
import json
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vocab-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    import slay_sim
    import spire

    state = slay_sim.SimRun("000000000000", "IRONCLAD", 0, "standard", True).summary()
    if "map_edges" not in state:
        parser.error("rebuild slay_sim from this checkout")
    vocab, catalog = [args.vocab_dir.resolve() / name for name in ("vocab.json", "catalog.json")]
    for path in (vocab, catalog):
        if not path.is_file():
            parser.error(f"missing {path}")
    command = [sys.executable, str(Path(__file__).with_name("rust_host.py").resolve()),
               "--vocab", str(vocab), "--catalog", str(catalog)]
    # JSON strings/arrays of strings are valid TOML basic strings/arrays.
    encode = lambda value: json.dumps(value, ensure_ascii=False)
    config = (f"command = {encode(command)}\nvocab = {encode(str(vocab))}\ncatalog = {encode(str(catalog))}\n"
              f"\n[env]\nPYTHONPATH = {encode(str(Path(spire.__file__).resolve().parents[1]))}\n")
    args.output.write_text(config, encoding="utf-8")
    print(args.output.resolve())


if __name__ == "__main__":
    main()
