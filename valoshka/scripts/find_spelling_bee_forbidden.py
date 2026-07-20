"""Find unusable spelling bee words using slouniki dictionary markers.

For a spelling bee, words are unsuitable if:
  - спец: specialized/technical jargon (players don't know them)
  - уст: obsolete/archaic (no modern speaker uses them)
  - гіст: historical terms (not everyday vocabulary)
  - пагард: pejorative/derogatory (offensive)
  - variant spelling (redirect-only definitions: "Тое, што i...")
"""

import json
import re
import sqlite3
from collections import defaultdict

WORDLIST_PATH = "output/spelling_bee/wordlist.json"
FORBIDDEN_PATH = "vocabulary/data/forbidden_words.txt"
DICT_PATH = "vocabulary/data/dictionary.sqlite3"

NICHE_MARKERS = {"спец", "уст", "гіст", "пагард", "абл"}


def main():
    with open(WORDLIST_PATH) as f:
        wordlist = json.load(f)

    with open(FORBIDDEN_PATH) as f:
        existing = {line.strip().lower() for line in f if line.strip() and not line.startswith("#")}

    conn = sqlite3.connect(DICT_PATH)
    cursor = conn.execute("SELECT headword_clean, part_of_speech, definition FROM dictionary_entries")
    all_dict = {}
    for hw, pos, defn in cursor.fetchall():
        if hw not in all_dict:
            all_dict[hw] = []
        all_dict[hw].append((pos or "", defn or ""))
    conn.close()

    new_forbidden = defaultdict(list)

    for word in wordlist:
        if word in existing:
            continue
        entries = all_dict.get(word, [])
        if not entries:
            continue

        all_defns = []
        niche = set()
        for pos_str, defn_str in entries:
            if defn_str:
                all_defns.append(defn_str)
            # Only trust POS tokens from short entries — long ones are
            # concatenated multi-word garbage with tokens from other words.
            if len(pos_str) > 120:
                continue
            tokens = set(t.strip().rstrip(".") for t in pos_str.split("|") if t.strip())
            niche.update(tokens & NICHE_MARKERS)

        # Niche markers (only from clean, short POS entries)
        if niche:
            new_forbidden[f"marker:{','.join(sorted(niche))}"].append(word)
            continue

        # Redirect-only (variant form)
        if all_defns and all(re.match(r"^\s*Тое,?\s*што\s+і", d) for d in all_defns):
            new_forbidden["redirect"].append(word)
            continue

    # Print summary
    total = 0
    print(f"Wordlist: {len(wordlist)} | Already forbidden: {len(existing)}\n")
    print("New candidates by category:")
    for cat in sorted(new_forbidden.keys(), key=lambda k: -len(new_forbidden[k])):
        words = new_forbidden[cat]
        total += len(words)
        label = cat.replace("marker:", "")
        print(f"\n  [{label}] — {len(words)} words")
        for w in words[:8]:
            entries = all_dict.get(w, [])
            defn = entries[0][1][:100] if entries and entries[0][1] else "NODEF"
            print(f"    {w:24s}  {defn}")

    print(f"\n{'='*60}")
    print(f"Total new forbidden candidates: {total}")
    print(f"With existing: {len(existing) + total} total")

    # Write to file (append section)
    with open(FORBIDDEN_PATH, "a", encoding="utf-8") as f:
        f.write(f"\n\n# --- SPELLING BEE: automatically identified ({total} words) ---\n")
        for cat in sorted(new_forbidden.keys(), key=lambda k: -len(new_forbidden[k])):
            label = cat.replace("marker:", "")
            words = new_forbidden[cat]
            f.write(f"\n# {label} ({len(words)} words)\n")
            for w in words:
                f.write(f"{w}\n")

    print(f"\nAppended to {FORBIDDEN_PATH}")
    print("Run: python3 scripts/generate_spelling_bee.py --force to regenerate wordlist")


if __name__ == "__main__":
    main()
