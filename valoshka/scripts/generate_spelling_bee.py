#!/usr/bin/env python3
"""
Belarusian Spelling Bee — Puzzle Generation Pipeline

Generates daily puzzles from a curated word list (tsblm2022 dictionary
headwords).

Phases:
  0: Build word list from tsblm2022 headwords
  1: Build bitmask index (≤7 unique letters, pangram sets)
  2: Evaluate all puzzle candidates (numpy vectorized)
  3: Filter & rank by quality
  4: Select diverse set of puzzles
  5: Output JSON files

Output: output/spelling_bee/
"""

import argparse
import json
import os
import re
import sys
from datetime import date, datetime, timedelta

import numpy as np
from bs4 import BeautifulSoup
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(os.path.dirname(SCRIPT_DIR))

PATHS = {
    "dictionary_html": os.path.join(ROOT_DIR, "sources", "slouniki", "tsblm2022", "tsblm2022.html"),
    "forbidden_words": os.path.join(ROOT_DIR, "vocabulary", "data", "forbidden_words.txt"),
    "output_dir": os.path.join(ROOT_DIR, "output", "spelling_bee"),
}
DEFAULT_START_DATE = "2026-07-10"

# ---------------------------------------------------------------------------
# Belarusian alphabet & bitmask mapping
# ---------------------------------------------------------------------------

BE_ALPHABET = "абвгдеёжзійклмнопрстуўфхцчшыьэюя"
assert len(BE_ALPHABET) == 32

LETTER_TO_BIT = {ch: i for i, ch in enumerate(BE_ALPHABET)}

# Valid word pattern: 4+ Belarusian Cyrillic chars + apostrophes, no hyphens
BE_WORD_RE = re.compile(r"^[абвгдеёжзійклмнопрстуўфхцчшыьэюя']+$")


def word_to_mask(word: str) -> int:
    """Compute bitmask for a word (ignoring apostrophes)."""
    mask = 0
    for ch in word:
        if ch == "'":
            continue
        bit = LETTER_TO_BIT.get(ch)
        if bit is None:
            return -1
        mask |= 1 << bit
    return mask


def popcount(mask: int) -> int:
    """Count set bits."""
    return bin(mask).count("1")


def mask_to_letters(mask: int) -> list[str]:
    """Convert bitmask back to sorted list of letters."""
    return [ch for ch, bit in LETTER_TO_BIT.items() if mask & (1 << bit)]


# ---------------------------------------------------------------------------
# Phase 0: Build Word List
# ---------------------------------------------------------------------------


def phase0_build_wordlist(force: bool = False) -> list[str]:
    """Parse tsblm2022 headwords, filter, and deduplicate."""
    output_path = os.path.join(PATHS["output_dir"], "wordlist.json")
    if os.path.exists(output_path) and not force:
        print(f"Phase 0: Loading existing wordlist from {output_path}")
        with open(output_path, "r", encoding="utf-8") as f:
            return json.load(f)

    print("\n=== Phase 0: Build Word List ===\n")

    # 1. Parse tsblm2022 headwords
    print("Parsing tsblm2022 headwords...")
    with open(PATHS["dictionary_html"], "r", encoding="utf-8") as f:
        soup = BeautifulSoup(f, "html.parser")

    # Combining acute accent used for stress marks in tsblm2022
    STRESS_MARK = "\u0301"

    headwords = set()
    for tag in soup.find_all("strong", class_="hw"):
        hw = (
            tag.get_text()
            .strip()
            .lower()
            .replace(STRESS_MARK, "")
            .replace("’", "'")
            .replace("ʼ", "'")
            .replace("`", "'")
        )
        if hw:
            headwords.add(hw)
    print(f"  Headwords: {len(headwords):,}")

    combined = headwords
    print(f"  Words (before filtering): {len(combined):,}")

    # 4. Filter: 4+ chars, only valid Belarusian Cyrillic, no hyphens
    forbidden = set()
    if os.path.exists(PATHS["forbidden_words"]):
        with open(PATHS["forbidden_words"], "r", encoding="utf-8") as f:
            forbidden = {line.strip().lower() for line in f if line.strip() and not line.startswith("#")}
    print(f"  Loaded {len(forbidden)} forbidden words")

    valid_words = []
    for word in combined:
        if word in forbidden:
            continue
        # Skip words with hyphens
        if "-" in word:
            continue
        # Must be 4+ characters (not counting apostrophes)
        letters_only = word.replace("'", "")
        if len(letters_only) < 4:
            continue
        # Must match Belarusian Cyrillic pattern
        if not BE_WORD_RE.match(word):
            continue
        valid_words.append(word)

    valid_words.sort()
    print(f"  Valid words (4+ chars, BE Cyrillic only): {len(valid_words):,}")

    # 5. Save
    os.makedirs(PATHS["output_dir"], exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(valid_words, f, ensure_ascii=False, indent=2)
    print(f"  Saved to {output_path}")

    return valid_words


# ---------------------------------------------------------------------------
# Phase 1: Build Bitmask Index
# ---------------------------------------------------------------------------


def phase1_build_index(
    words: list[str],
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Build bitmask index. Returns (answer_masks, pangram_sets, answer_words)."""
    print("\n=== Phase 1: Build Bitmask Index ===\n")

    word_masks = []
    answer_words = []
    answer_masks = []

    for word in words:
        mask = word_to_mask(word)
        if mask < 0:
            continue
        pc = popcount(mask)
        if pc <= 7:
            answer_words.append(word)
            answer_masks.append(mask)
        word_masks.append(mask)

    print(f"  Total words with valid masks: {len(word_masks):,}")
    print(f"  Answer candidates (≤7 unique letters): {len(answer_words):,}")

    # Find distinct 7-letter pangram sets
    pangram_set_masks = set()
    for mask in answer_masks:
        if popcount(mask) == 7:
            pangram_set_masks.add(mask)

    pangram_sets = np.array(sorted(pangram_set_masks), dtype=np.uint32)
    print(f"  Distinct 7-letter sets (pangram sets): {len(pangram_sets):,}")

    answer_masks_np = np.array(answer_masks, dtype=np.uint32)
    return answer_masks_np, pangram_sets, answer_words


# ---------------------------------------------------------------------------
# Phase 2: Evaluate All Puzzle Candidates
# ---------------------------------------------------------------------------


def _score_word(word: str, is_pangram: bool) -> int:
    """Score a single word: 4 letters = 1pt, 5+ = 1pt/letter, pangram = +7."""
    letters_only = word.replace("'", "")
    n = len(letters_only)
    if n == 4:
        score = 1
    else:
        score = n
    if is_pangram:
        score += 7
    return score


def phase2_evaluate_candidates(
    answer_masks_np: np.ndarray,
    pangram_sets: np.ndarray,
    answer_words: list[str],
    min_words: int,
    max_words: int,
    max_infinitive_ratio: float = 0.25,
) -> list[dict]:
    """Evaluate all (7-letter-set, center) combinations. Returns list of puzzle candidates."""
    print("\n=== Phase 2: Evaluate Puzzle Candidates ===\n")

    if len(pangram_sets) == 0:
        print("  No pangram sets found!")
        return []

    candidates = []

    for set_mask in tqdm(pangram_sets, desc="  Evaluating sets", unit="set"):
        set_mask_int = int(set_mask)
        letters = mask_to_letters(set_mask_int)

        # Vectorized: find all answer words that use only letters in this set
        # (word_mask & ~set_mask) == 0 means word uses only letters in set
        not_set = np.uint32(~set_mask_int & 0xFFFFFFFF)
        in_set = (answer_masks_np & not_set) == 0

        # Indices of words that fit this set
        set_indices = np.where(in_set)[0]
        if len(set_indices) == 0:
            continue

        set_word_masks = answer_masks_np[set_indices]

        # For each of 7 possible center letters
        for center_letter in letters:
            center_bit = np.uint32(1 << LETTER_TO_BIT[center_letter])

            # Words must contain center letter
            has_center = (set_word_masks & center_bit) != 0
            valid_indices = set_indices[has_center]

            n_answers = len(valid_indices)
            if n_answers < min_words or n_answers > max_words:
                continue

            # Compute pangrams and score
            valid_masks = answer_masks_np[valid_indices]
            is_pangram_arr = valid_masks == np.uint32(set_mask_int)
            n_pangrams = int(np.sum(is_pangram_arr))

            if n_pangrams < 1:
                continue

            # Compute max_score
            max_score = 0
            puzzle_answers = []
            puzzle_pangrams = []
            for i, idx in enumerate(valid_indices):
                word = answer_words[idx]
                is_pg = bool(is_pangram_arr[i])
                max_score += _score_word(word, is_pg)
                puzzle_answers.append(word)
                if is_pg:
                    puzzle_pangrams.append(word)

            # Hard filter: skip puzzles dominated by infinitives (-ць / -цца)
            n_infinitives = sum(
                1 for w in puzzle_answers if w.endswith("ць") or w.endswith("цца")
            )
            infinitive_ratio = n_infinitives / n_answers
            if infinitive_ratio > max_infinitive_ratio:
                continue

            # Quality score: balance word count, length variety, pangram count,
            # and vocabulary variety (penalise infinitive-heavy puzzles)
            word_count_score = 1.0 - abs(n_answers - 50) / 50.0
            word_count_score = max(0.0, word_count_score)

            # Length variety: count distinct word lengths
            lengths = set()
            for w in puzzle_answers:
                lengths.add(len(w.replace("'", "")))
            length_variety = min(len(lengths) / 6.0, 1.0)

            pangram_bonus = min(n_pangrams / 3.0, 1.0)

            variety_score = 1.0 - infinitive_ratio  # 0..1

            quality = (
                0.35 * word_count_score
                + 0.25 * length_variety
                + 0.20 * pangram_bonus
                + 0.20 * variety_score
            )

            outer = [l for l in letters if l != center_letter]

            candidates.append({
                "set_mask": set_mask_int,
                "center": center_letter,
                "outer": outer,
                "answers": sorted(puzzle_answers),
                "pangrams": sorted(puzzle_pangrams),
                "max_score": max_score,
                "n_answers": n_answers,
                "n_pangrams": n_pangrams,
                "quality": round(quality, 4),
            })

    print(f"  Valid puzzle candidates: {len(candidates):,}")
    return candidates


# ---------------------------------------------------------------------------
# Phase 3: Filter & Rank
# ---------------------------------------------------------------------------


def phase3_filter_and_rank(candidates: list[dict]) -> list[dict]:
    """Sort candidates by quality score descending."""
    print("\n=== Phase 3: Filter & Rank ===\n")
    candidates.sort(key=lambda c: c["quality"], reverse=True)
    print(f"  Top quality: {candidates[0]['quality']:.4f}" if candidates else "  No candidates")
    if len(candidates) >= 10:
        print(f"  10th quality: {candidates[9]['quality']:.4f}")
    print(f"  Total candidates: {len(candidates):,}")
    return candidates


# ---------------------------------------------------------------------------
# Phase 4: Select Diverse Set
# ---------------------------------------------------------------------------


def phase4_select_diverse(candidates: list[dict], count: int) -> list[dict]:
    """Greedy selection: pick top quality, skip puzzles sharing 5+ letters with already-selected."""
    print(f"\n=== Phase 4: Select {count} Diverse Puzzles ===\n")

    selected = []
    selected_masks = []

    for candidate in tqdm(candidates, desc="  Selecting", unit="puzzle"):
        if len(selected) >= count:
            break

        mask = candidate["set_mask"]

        # Check overlap with already-selected puzzles
        too_similar = False
        for sel_mask in selected_masks:
            shared = popcount(mask & sel_mask)
            if shared >= 5:
                too_similar = True
                break

        if too_similar:
            continue

        selected.append(candidate)
        selected_masks.append(mask)

    print(f"  Selected: {len(selected):,} puzzles")
    if len(selected) < count:
        print(f"  Warning: only {len(selected)} diverse puzzles found (requested {count})")
        # Relax the overlap constraint, but keep seven-letter sets unique.
        remaining_needed = count - len(selected)
        selected_mask_set = set(selected_masks)
        for candidate in candidates:
            if remaining_needed <= 0:
                break
            if candidate["set_mask"] not in selected_mask_set:
                selected.append(candidate)
                selected_mask_set.add(candidate["set_mask"])
                remaining_needed -= 1

        # Only reuse a letter set if there are fewer unique sets than requested.
        if remaining_needed:
            selected_set_centers = {
                (candidate["set_mask"], candidate["center"])
                for candidate in selected
            }
            for candidate in candidates:
                if remaining_needed <= 0:
                    break
                key = (candidate["set_mask"], candidate["center"])
                if key not in selected_set_centers:
                    selected.append(candidate)
                    selected_set_centers.add(key)
                    remaining_needed -= 1

        print(f"  After relaxed fill: {len(selected):,} puzzles")

    return selected


# ---------------------------------------------------------------------------
# Phase 5: Output
# ---------------------------------------------------------------------------


def phase5_output(
    selected: list[dict], start_date: str, wordlist_size: int, total_candidates: int
) -> None:
    """Write final JSON output files."""
    print("\n=== Phase 5: Output ===\n")

    base_date = datetime.strptime(start_date, "%Y-%m-%d")

    puzzles = []
    for i, puzzle in enumerate(selected):
        date = (base_date + timedelta(days=i)).strftime("%Y-%m-%d")
        puzzles.append({
            "date": date,
            "center": puzzle["center"],
            "outer": puzzle["outer"],
            "answers": puzzle["answers"],
            "pangrams": puzzle["pangrams"],
            "max_score": puzzle["max_score"],
        })

    # puzzles.json
    puzzles_path = os.path.join(PATHS["output_dir"], "puzzles.json")
    with open(puzzles_path, "w", encoding="utf-8") as f:
        json.dump(puzzles, f, ensure_ascii=False, indent=2)
    print(f"  Saved {len(puzzles)} puzzles to {puzzles_path}")

    # stats.json
    answer_counts = [len(p["answers"]) for p in puzzles]
    score_values = [p["max_score"] for p in puzzles]
    pangram_counts = [len(p["pangrams"]) for p in puzzles]

    stats = {
        "wordlist_size": wordlist_size,
        "total_candidates_evaluated": total_candidates,
        "puzzles_generated": len(puzzles),
        "date_range": {
            "start": puzzles[0]["date"] if puzzles else None,
            "end": puzzles[-1]["date"] if puzzles else None,
        },
        "answer_counts": {
            "min": min(answer_counts) if answer_counts else 0,
            "max": max(answer_counts) if answer_counts else 0,
            "mean": round(sum(answer_counts) / len(answer_counts), 1) if answer_counts else 0,
        },
        "max_scores": {
            "min": min(score_values) if score_values else 0,
            "max": max(score_values) if score_values else 0,
            "mean": round(sum(score_values) / len(score_values), 1) if score_values else 0,
        },
        "pangram_counts": {
            "min": min(pangram_counts) if pangram_counts else 0,
            "max": max(pangram_counts) if pangram_counts else 0,
            "mean": round(sum(pangram_counts) / len(pangram_counts), 1) if pangram_counts else 0,
        },
    }

    stats_path = os.path.join(PATHS["output_dir"], "stats.json")
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print(f"  Saved stats to {stats_path}")


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------


def verify_puzzles(puzzles_path: str) -> bool:
    """Verify generated puzzles for correctness."""
    print("\n=== Verification ===\n")

    with open(puzzles_path, "r", encoding="utf-8") as f:
        puzzles = json.load(f)

    errors = 0
    for i, puzzle in enumerate(puzzles):
        center = puzzle["center"]
        all_letters = set(puzzle["outer"]) | {center}
        if len(all_letters) != 7:
            print(
                f"  ERROR puzzle {i}: expected 7 unique letters, "
                f"got {len(all_letters)}"
            )
            errors += 1

        for word in puzzle["answers"]:
            letters_only = word.replace("'", "")

            # 4+ chars
            if len(letters_only) < 4:
                print(f"  ERROR puzzle {i}: answer '{word}' has < 4 letters")
                errors += 1

            # Contains center letter
            if center not in letters_only:
                print(f"  ERROR puzzle {i}: answer '{word}' missing center '{center}'")
                errors += 1

            # Uses only the 7 letters
            word_letters = set(letters_only)
            if not word_letters.issubset(all_letters):
                extra = word_letters - all_letters
                print(f"  ERROR puzzle {i}: answer '{word}' uses extra letters {extra}")
                errors += 1

        # At least 1 pangram
        if len(puzzle["pangrams"]) < 1:
            print(f"  ERROR puzzle {i}: no pangrams")
            errors += 1

        # Pangrams use all 7 letters
        for pg in puzzle["pangrams"]:
            pg_letters = set(pg.replace("'", ""))
            if pg_letters != all_letters:
                print(f"  ERROR puzzle {i}: pangram '{pg}' doesn't use all 7 letters")
                errors += 1

        # Verify max_score
        expected_score = 0
        pangram_set = set(puzzle["pangrams"])
        for word in puzzle["answers"]:
            expected_score += _score_word(word, word in pangram_set)
        if expected_score != puzzle["max_score"]:
            print(f"  ERROR puzzle {i}: max_score {puzzle['max_score']} != calculated {expected_score}")
            errors += 1

    if errors == 0:
        print(f"  All {len(puzzles)} puzzles verified OK")
    else:
        print(f"  {errors} errors found!")

    # Check diversity
    letter_sets = [frozenset(p["outer"] + [p["center"]]) for p in puzzles]
    for i in range(len(letter_sets)):
        for j in range(i + 1, len(letter_sets)):
            shared = len(letter_sets[i] & letter_sets[j])
            if shared >= 7:
                print(f"  WARNING: puzzles {i} and {j} share all 7 letters")

    return errors == 0


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return parsed


def ratio(value: str) -> float:
    parsed = float(value)
    if not 0 <= parsed <= 1:
        raise argparse.ArgumentTypeError("must be between 0 and 1")
    return parsed


def iso_date(value: str) -> str:
    try:
        date.fromisoformat(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a valid YYYY-MM-DD date") from exc
    return value


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Belarusian Spelling Bee puzzle generation pipeline"
    )
    parser.add_argument(
        "--count",
        type=positive_int,
        default=365,
        help="Number of puzzles to generate (default: 365)",
    )
    parser.add_argument(
        "--min-words",
        type=positive_int,
        default=20,
        help="Minimum answers per puzzle (default: 20)",
    )
    parser.add_argument(
        "--max-words",
        type=positive_int,
        default=100,
        help="Maximum answers per puzzle (default: 100)",
    )
    parser.add_argument(
        "--start-date",
        type=iso_date,
        default=DEFAULT_START_DATE,
        help=f"Start date for puzzle assignment (default: {DEFAULT_START_DATE})",
    )
    parser.add_argument(
        "--max-infinitive-ratio",
        type=ratio,
        default=0.25,
        help="Max fraction of answers that may be infinitives (-ць/-цца) (default: 0.25)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Regenerate even if output exists",
    )
    args = parser.parse_args()
    if args.min_words > args.max_words:
        parser.error("--min-words cannot be greater than --max-words")

    print("Belarusian Spelling Bee — Puzzle Generation")
    print("=" * 50)

    os.makedirs(PATHS["output_dir"], exist_ok=True)

    # Phase 0
    words = phase0_build_wordlist(force=args.force)
    print(f"\nWord list: {len(words):,} words")

    # Phase 1
    answer_masks_np, pangram_sets, answer_words = phase1_build_index(words)

    # Phase 2
    candidates = phase2_evaluate_candidates(
        answer_masks_np,
        pangram_sets,
        answer_words,
        min_words=args.min_words,
        max_words=args.max_words,
        max_infinitive_ratio=args.max_infinitive_ratio,
    )

    if not candidates:
        print("\nNo valid puzzle candidates found!")
        sys.exit(1)

    # Phase 3
    ranked = phase3_filter_and_rank(candidates)

    # Phase 4
    selected = phase4_select_diverse(ranked, count=args.count)
    if len(selected) != args.count:
        print(
            f"\nUnable to generate the requested {args.count} puzzles; "
            f"only {len(selected)} candidates were selected."
        )
        sys.exit(1)

    # Phase 5
    phase5_output(selected, args.start_date, len(words), len(candidates))

    # Verify
    puzzles_path = os.path.join(PATHS["output_dir"], "puzzles.json")
    if not verify_puzzles(puzzles_path):
        print("\nGenerated puzzle verification failed.")
        sys.exit(1)

    print("\nDone.")


if __name__ == "__main__":
    main()
