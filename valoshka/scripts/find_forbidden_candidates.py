"""Find unusable words using grammardb + slouniki patterns.

Produces generated review reports under output/forbidden_candidates/.
"""

import sqlite3
import json
import os
import re
from collections import defaultdict

VOCAB_PATH = "output/ultimate_build/words.json"
FORBIDDEN_PATH = "vocabulary/data/forbidden_words.txt"
OUTPUT_TXT = "output/forbidden_candidates/forbidden_candidates.txt"
OUTPUT_JSON = "output/forbidden_candidates/forbidden_candidates.json"
GRAMMARDB_PATH = "vocabulary/data/grammardb.sqlite3"
DICTIONARY_PATH = "vocabulary/data/dictionary.sqlite3"

# Content-word tag prefixes: nouns, verbs, qualitative adjectives
CONTENT = ("NC", "VI", "VT", "VD", "VX", "AQ")

# Function word tags (particles, conjunctions, impersonal predicates)
FUNCTION_TAGS = {"RX", "E", "W", "Z"}
# Interjection
INTERJECTION_TAG = "Y"
# Possessive adjective
POSSESSIVE_ADJ = "APP"
# Pure participle (passive/active, not also qualitative adjective)
PARTICIPLE_TAGS = {"PPPP", "PPPM", "PPRM"}
# Numeral prefixes
NUMERAL_PREFIXES = ("M",)
# Relative adjective tag
RELATIVE_ADJ = "ARP"

# Dictionary markers indicating niche/obsolete usage
NICHE_MARKERS = {"абл", "пагард", "уст", "гіст"}

ETHNONYM_PATTERNS = [
    r"\b[Нн]арод\b", r"\b[Нн]ароды\b", r"\b[Нн]ароднасць\b",
    r"\b[Нн]асельніцтва\b", r"\b[Нн]ацыя\b",
    r"\b[Жж]ыхар[ыае]\b", r"\b[Пп]лемя\b",
]
SQLITE_BATCH_SIZE = 900


def load_set(path):
    with open(path, encoding="utf-8") as f:
        return {line.strip() for line in f if line.strip() and not line.startswith("#")}


def load_vocab():
    with open(VOCAB_PATH, encoding="utf-8") as f:
        return json.load(f)


def get_grammardb_tags(conn, words):
    result = defaultdict(set)
    for start in range(0, len(words), SQLITE_BATCH_SIZE):
        batch = words[start : start + SQLITE_BATCH_SIZE]
        placeholders = ",".join("?" for _ in batch)
        cursor = conn.execute(
            f"SELECT lemma_clean, tag FROM paradigms "
            f"WHERE lemma_clean IN ({placeholders})",
            batch,
        )
        for lemma, tag in cursor:
            result[lemma].add(tag)
    return result


def get_dictionary_data(conn, words):
    result = defaultdict(list)
    for start in range(0, len(words), SQLITE_BATCH_SIZE):
        batch = words[start : start + SQLITE_BATCH_SIZE]
        placeholders = ",".join("?" for _ in batch)
        cursor = conn.execute(
            "SELECT headword_clean, part_of_speech, definition "
            "FROM dictionary_entries "
            f"WHERE headword_clean IN ({placeholders})",
            batch,
        )
        for hw, pos, defn in cursor:
            result[hw].append((pos or "", defn or ""))
    return result


def has_content_tag(tags):
    return any(t.startswith(p) for t in tags for p in CONTENT)


def main():
    os.makedirs(os.path.dirname(OUTPUT_TXT), exist_ok=True)
    vocab = load_vocab()
    forbidden = load_set(FORBIDDEN_PATH)
    candidates = [w for w in vocab if w not in forbidden]
    print(f"Vocabulary: {len(vocab)}, already forbidden: {len(forbidden)}, to analyze: {len(candidates)}")

    conn_g = sqlite3.connect(GRAMMARDB_PATH)
    conn_d = sqlite3.connect(DICTIONARY_PATH)
    g_tags = get_grammardb_tags(conn_g, candidates)
    d_data = get_dictionary_data(conn_d, candidates)
    conn_g.close()
    conn_d.close()

    results = defaultdict(list)  # category -> [(word, reason), ...]
    all_forbidden = set()

    for word in candidates:
        tags = g_tags.get(word, set())
        d_entries = d_data.get(word, [])
        in_dict = len(d_entries) > 0
        in_db = len(tags) > 0

        # Parse dictionary data
        all_defns = [d for _, d in d_entries if d]
        all_pos_tokens = set()
        for pos_str, _ in d_entries:
            all_pos_tokens.update(
                t.strip().rstrip(".") for t in pos_str.split("|") if t.strip()
            )

        # == CATEGORY 1: No DB, no dictionary — place names, foreign words ==
        if not in_db and not in_dict:
            results["1_place_names"].append((word, "not in grammardb or slouniki"))
            all_forbidden.add(word)
            continue

        # == CATEGORY 2: Proper nouns (NP*) — should already be filtered, but catch any ==
        if any(t.startswith("NP") for t in tags):
            results["2_proper_noun"].append((word, f"NP tag: {tags}"))
            all_forbidden.add(word)
            continue

        # == CATEGORY 3: Possessive adjectives (APP) ==
        if POSSESSIVE_ADJ in tags:
            results["3_possessive_adj"].append((word, "possessive adjective"))
            all_forbidden.add(word)
            continue

        # == CATEGORY 4: Numbers ==
        numeral_tags = {t for t in tags if t.startswith(NUMERAL_PREFIXES)}
        if numeral_tags and not has_content_tag(tags):
            results["4_numerals"].append((word, f"numeral: {numeral_tags}"))
            all_forbidden.add(word)
            continue

        # == CATEGORY 5: Pure participles (not also qualitative adjective) ==
        participle_tags = tags & PARTICIPLE_TAGS
        if participle_tags and "AQP" not in tags:
            results["5_participles"].append((word, f"participle: {participle_tags}"))
            all_forbidden.add(word)
            continue

        # == CATEGORY 6: Interjections (no content tags) ==
        if INTERJECTION_TAG in tags and not has_content_tag(tags):
            results["6_interjections"].append((word, "interjection"))
            all_forbidden.add(word)
            continue

        # == CATEGORY 7: Function words (RX, E, W, Z) — only if NOT in slouniki ==
        function_only = tags & FUNCTION_TAGS
        if function_only and not has_content_tag(tags) and not in_dict:
            results["7_obscure_adverbs"].append((word, f"RX/E with no dict entry: {function_only}"))
            all_forbidden.add(word)
            continue

        # == CATEGORY 8: Redirect-only definitions (variant forms) ==
        if all_defns and all(re.match(r"^\s*Тое,?\s*што\s+і", d) for d in all_defns):
            results["8_redirect_variants"].append((word, "redirect-only definition"))
            all_forbidden.add(word)
            continue

        # == CATEGORY 9: ARP with -скi/-цкi suffix AND not in dict (toponymic adj) ==
        if tags == {RELATIVE_ADJ} and not in_dict:
            if word.endswith("скі") or word.endswith("цкі"):
                results["9_toponymic_adj"].append((word, "ARP -скi/-цкi not in dict"))
                all_forbidden.add(word)
                continue

        # == CATEGORY 10: Niche markers (dialect, pejorative, obsolete, historical) ==
        if all_pos_tokens & NICHE_MARKERS:
            niche = all_pos_tokens & NICHE_MARKERS
            results["10_niche_markers"].append((word, f"dict markers: {niche}"))
            all_forbidden.add(word)
            continue

        # == CATEGORY 11: Ethnonym definitions ==
        if all_defns:
            found_ethnonym = False
            for defn in all_defns:
                for pat in ETHNONYM_PATTERNS:
                    if re.search(pat, defn):
                        results["11_ethnonym_defs"].append((word, f"def: {defn[:60]}"))
                        all_forbidden.add(word)
                        found_ethnonym = True
                        break
                if found_ethnonym:
                    break

    # Print summary
    print(f"\n{'='*70}")
    print(f"RESULTS: {len(all_forbidden)} new forbidden candidates in {len(results)} categories")
    print(f"{'='*70}")

    category_order = sorted(
        results.keys(), key=lambda category: int(category.split("_", 1)[0])
    )
    for cat in category_order:
        words = results[cat]
        label = cat.split("_", 1)[1]
        print(f"\n  {label}: {len(words)} words")
        for w, reason in words[:5]:
            print(f"    {w:24s}  {reason}")
        if len(words) > 5:
            print(f"    ... and {len(words) - 5} more")

    # Write output files
    with open(OUTPUT_TXT, "w", encoding="utf-8") as f:
        for cat in category_order:
            label = cat.split("_", 1)[1]
            words = results[cat]
            f.write(f"\n# {label} ({len(words)} words)\n")
            for w, reason in words:
                f.write(f"{w}\n")

    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump({
            "total_new_forbidden": len(all_forbidden),
            "summary": {cat: len(words) for cat, words in results.items()},
            "categories": {
                cat: [{"word": w, "reason": r} for w, r in words]
                for cat, words in results.items()
            }
        }, f, ensure_ascii=False, indent=2)

    print(f"\nWrote {OUTPUT_TXT} ({len(all_forbidden)} words)")
    print(f"Wrote {OUTPUT_JSON}")


if __name__ == "__main__":
    main()
