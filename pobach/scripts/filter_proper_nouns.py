#!/usr/bin/env python3
"""
Filter proper nouns from words.json using grammardb POS tags + slouniki coverage.

Logic:
  - Parse BRS + Beldeu headwords → slouniki_words set
  - Query grammardb: NP-tagged lemmas vs NC-tagged lemmas
  - Pure proper nouns (NP only, no NC) → KEEP only if in slouniki
  - Ambiguous (NP+NC) → KEEP only if in slouniki
  - All other words → KEEP

Outputs filtered:
  - words.json
  - targets.json
  - ideal_targets.json / ideal_targets_cleaned.json / ideal_targets_validated.json

Backs up originals to output/backup/.
"""

import json
import os
import re
import shutil
import sqlite3
import sys
import unicodedata
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

BASE_DIR = Path(__file__).parent.parent.parent
SLOUNIKI_DIR = BASE_DIR / "sources" / "slouniki"
BRS_PATH = SLOUNIKI_DIR / "brs" / "brs.dsl"
BELDEU_PATH = SLOUNIKI_DIR / "beldeu" / "beldeu.html"
GRAMMARDB_PATH = BASE_DIR / "vocabulary" / "data" / "grammardb.sqlite3"
ULTIMATE_BUILD_DIR = BASE_DIR / "output" / "ultimate_build"
BACKUP_DIR = BASE_DIR / "output" / "backup"

FILES_TO_FILTER = [
    "words.json",
    "words_.json",
    "targets.json",
    "ideal_targets.json",
    "ideal_targets_cleaned.json",
    "ideal_targets_validated.json",
]

# ---------------------------------------------------------------------------
# Headword normalization (from parse_slouniki.py)
# ---------------------------------------------------------------------------


def normalize_headword(text: str) -> str:
    nfd = unicodedata.normalize("NFD", text)
    stripped = "".join(c for c in nfd if c != "\u0301")
    return unicodedata.normalize("NFC", stripped).lower().rstrip("!")


# ---------------------------------------------------------------------------
# Slouniki parsing
# ---------------------------------------------------------------------------


def parse_brs_headwords(path: str) -> set[str]:
    """Extract all headwords from BRS DSL file."""
    words: set[str] = set()
    if not os.path.exists(path):
        print(f"  ⚠️  BRS not found: {path}")
        return words

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if line and not line.startswith("\t") and not line.startswith("#"):
                hw = normalize_headword(line.strip())
                if hw:
                    words.add(hw)

    return words


def parse_beldeu_headwords(path: str) -> set[str]:
    """Extract all headwords from Beldeu HTML file."""
    words: set[str] = set()
    if not os.path.exists(path):
        print(f"  ⚠️  Beldeu not found: {path}")
        return words

    with open(path, "r", encoding="utf-8") as f:
        content = f.read()

    for m in re.finditer(r'<b class="hw"[^>]*>([^<]+)</b>', content):
        hw = normalize_headword(m.group(1))
        if hw:
            words.add(hw)

    return words


# ---------------------------------------------------------------------------
# Grammardb queries
# ---------------------------------------------------------------------------


def get_proper_noun_sets(db_path: str) -> tuple[set[str], set[str]]:
    """Return (pure_proper, ambiguous) sets.

    pure_proper: words tagged NP but never NC
    ambiguous:   words tagged both NP and NC
    """
    conn = sqlite3.connect(db_path)
    try:
        cursor = conn.cursor()

        cursor.execute(
            'SELECT DISTINCT lemma_clean FROM paradigms WHERE SUBSTR(tag, 1, 2) = "NP" AND lemma_clean != ""'
        )
        proper_raw = {row[0] for row in cursor.fetchall()}
        proper_lower = {p.lower() for p in proper_raw}

        cursor.execute(
            'SELECT DISTINCT lemma_clean FROM paradigms WHERE SUBSTR(tag, 1, 2) = "NC" AND lemma_clean != ""'
        )
        common_raw = {row[0] for row in cursor.fetchall()}
        common_lower = {c.lower() for c in common_raw}

        pure_proper = proper_lower - common_lower
        ambiguous = proper_lower & common_lower

        return pure_proper, ambiguous
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Filtering
# ---------------------------------------------------------------------------


def filter_word_list(
    words: list[str],
    pure_proper: set[str],
    ambiguous: set[str],
    slouniki_words: set[str],
) -> tuple[list[str], set[str]]:
    """Filter a word list, returning (kept, removed)."""
    words_set = set(words)

    to_remove = set()
    to_remove |= words_set & (pure_proper - slouniki_words)
    to_remove |= words_set & (ambiguous - slouniki_words)

    kept = [w for w in words if w not in to_remove]
    return kept, to_remove


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    print("🔍 Filtering proper nouns from word lists")
    print("=" * 60)

    # 1. Parse slouniki dictionaries
    print("\n📖 Parsing slouniki dictionaries...")
    brs_words = parse_brs_headwords(str(BRS_PATH))
    print(f"   BRS headwords: {len(brs_words):,}")

    beldeu_words = parse_beldeu_headwords(str(BELDEU_PATH))
    print(f"   Beldeu headwords: {len(beldeu_words):,}")

    slouniki_words = brs_words | beldeu_words
    print(f"   Union: {len(slouniki_words):,}")

    # 2. Query grammardb
    print(f"\n🗄️  Querying grammardb...")
    if not os.path.exists(GRAMMARDB_PATH):
        print(f"❌ GrammarDB not found: {GRAMMARDB_PATH}")
        sys.exit(1)

    pure_proper, ambiguous = get_proper_noun_sets(str(GRAMMARDB_PATH))
    print(f"   Pure proper nouns (NP only): {len(pure_proper):,}")
    print(f"   Ambiguous (NP+NC): {len(ambiguous):,}")
    print(f"   Pure proper WITH slouniki defs (keep): {len(pure_proper & slouniki_words):,}")
    print(f"   Pure proper WITHOUT slouniki defs (remove): {len(pure_proper - slouniki_words):,}")
    print(f"   Ambiguous WITH slouniki defs (keep): {len(ambiguous & slouniki_words):,}")
    print(f"   Ambiguous WITHOUT slouniki defs (remove): {len(ambiguous - slouniki_words):,}")

    # 3. Create backup
    print(f"\n💾 Backing up to {BACKUP_DIR}/...")
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    for filename in FILES_TO_FILTER:
        src = ULTIMATE_BUILD_DIR / filename
        if src.exists():
            dst = BACKUP_DIR / filename
            shutil.copy2(src, dst)
            print(f"   {filename} → backup/{filename}")

    # 4. Filter each file
    print(f"\n🔧 Filtering files...")
    total_removed = 0
    total_original = 0

    for filename in FILES_TO_FILTER:
        filepath = ULTIMATE_BUILD_DIR / filename
        if not filepath.exists():
            print(f"   ⏭️  {filename} (not found, skipping)")
            continue

        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)

        if isinstance(data, list):
            original = len(data)
            kept, removed = filter_word_list(data, pure_proper, ambiguous, slouniki_words)

            with open(filepath, "w", encoding="utf-8") as f:
                json.dump(kept, f, ensure_ascii=False)
                if original > 500:
                    f.write("\n")

            print(f"   {filename}: {original:,} → {len(kept):,} (-{len(removed):,})")
            total_original += original
            total_removed += len(removed)

        elif isinstance(data, dict):
            original_pool = len(data.get("pool", []))
            original_history = len(data.get("history", {}))

            if "pool" in data:
                kept, removed = filter_word_list(
                    data["pool"], pure_proper, ambiguous, slouniki_words
                )
                data["pool"] = kept
                print(f"   {filename} pool: {original_pool:,} → {len(kept):,} (-{len(removed):,})")
                total_original += original_pool
                total_removed += len(removed)

            if "history" in data:
                kept_hist = {}
                removed_hist = 0
                for day, word in data["history"].items():
                    if word not in (pure_proper - slouniki_words) and word not in (
                        ambiguous - slouniki_words
                    ):
                        kept_hist[day] = word
                    else:
                        removed_hist += 1
                data["history"] = kept_hist
                if removed_hist:
                    print(f"   {filename} history: {original_history} → {len(kept_hist)} (-{removed_hist})")
                total_original += original_history
                total_removed += removed_hist

            with open(filepath, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)

        else:
            print(f"   ⚠️  {filename}: unexpected format ({type(data).__name__}), skipping")

    # 5. Summary
    print(f"\n✅ Done!")
    print(f"   Total words checked: {total_original:,}")
    print(f"   Total removed: {total_removed:,} ({100 * total_removed / max(total_original, 1):.1f}%)")
    print(f"   Backups in: {BACKUP_DIR}/")


if __name__ == "__main__":
    main()
