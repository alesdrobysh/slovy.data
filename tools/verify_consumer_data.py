#!/usr/bin/env python3
"""Require this repository's published artifacts to match slovy.games exactly."""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS = (
    (Path("pobach/data/vectors.bin"), Path("src/data/vectors.bin")),
    (Path("pobach/data/words.json"), Path("src/data/words.json")),
    (Path("pobach/data/targets.json"), Path("src/data/targets.json")),
    (
        Path("valoshka/data/puzzles.json"),
        Path("src/games/valoshka/data/puzzles.json"),
    ),
)


def digest(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--game-dir",
        type=Path,
        default=ROOT.parent / "slovy.games",
        help="path to the slovy.games checkout (default: ../slovy.games)",
    )
    args = parser.parse_args()
    game_dir = args.game_dir.expanduser().resolve()

    failures = 0
    print(f"\n🔄 Comparing published data with {game_dir}")
    for local_rel, game_rel in ARTIFACTS:
        local_path = ROOT / local_rel
        game_path = game_dir / game_rel
        if not local_path.is_file():
            print(f"  ❌ missing local artifact: {local_path}")
            failures += 1
            continue
        if not game_path.is_file():
            print(f"  ❌ missing consumer file: {game_path}")
            failures += 1
            continue
        local_hash = digest(local_path)
        game_hash = digest(game_path)
        if local_hash != game_hash:
            print(f"  ❌ {local_rel} differs from {game_rel}")
            failures += 1
        else:
            print(f"  ✅ {local_rel} ({local_hash[:12]}…)")

    config_path = game_dir / "src" / "shared" / "config.ts"
    if not config_path.is_file():
        print(f"  ❌ missing consumer config: {config_path}")
        failures += 1
    else:
        config_text = config_path.read_text(encoding="utf-8")
        match = re.search(
            r"""VALOSHKA_EPOCH_DATE\s*=\s*["'](\d{4}-\d{2}-\d{2})""",
            config_text,
        )
        if not match:
            print("  ❌ VALOSHKA_EPOCH_DATE not found in consumer config")
            failures += 1
        else:
            puzzles = json.loads(
                (ROOT / "valoshka" / "data" / "puzzles.json").read_text(
                    encoding="utf-8"
                )
            )
            first_date = puzzles[0]["date"]
            epoch_date = match.group(1)
            if first_date != epoch_date:
                print(
                    f"  ❌ Valoshka first puzzle date {first_date} does not "
                    f"match consumer epoch {epoch_date}"
                )
                failures += 1
            else:
                print(f"  ✅ Valoshka epoch matches first puzzle ({first_date})")

    if failures:
        print(f"\n❌ {failures} consumer compatibility check(s) failed\n")
        return 1
    print("\n✅ All published artifacts are byte-identical\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
