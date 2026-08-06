#!/usr/bin/env python3
"""
Target Word Generation Pipeline

Evaluates every common noun in the dictionary against its semantic neighborhood
quality to select target words for the game.

3 resumable phases:
  Phase 1: Extract candidates from dictionary + grammardb + vocabulary intersection
  Phase 2: Compute top-500 nearest neighbors for each candidate
  Phase 3: LLM evaluation of neighborhood quality → approved targets

Output: output/target_generation/
"""

import argparse
import json
import os
import sqlite3
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import requests
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Paths (relative to the slovy.data repo root)
# ---------------------------------------------------------------------------

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(os.path.dirname(SCRIPT_DIR))

PATHS = {
    "dictionary_db": os.path.join(ROOT_DIR, "vocabulary", "data", "dictionary.sqlite3"),
    "grammar_db": os.path.join(ROOT_DIR, "vocabulary", "data", "grammardb.sqlite3"),
    "words_json": os.path.join(
        ROOT_DIR, "output", "gemini_translated_compressed", "384d", "words.json"
    ),
    "vectors_bin": os.path.join(
        ROOT_DIR, "output", "gemini_translated_compressed", "384d", "vectors.bin"
    ),
    "existing_targets": os.path.join(
        ROOT_DIR, "output", "ultimate_build", "targets.json"
    ),
    "output_dir": os.path.join(ROOT_DIR, "output", "target_generation"),
}

# Phase output files
CANDIDATES_PATH = lambda: os.path.join(PATHS["output_dir"], "candidates.json")
NEIGHBORS_PATH = lambda: os.path.join(PATHS["output_dir"], "neighbors.jsonl")
EVAL_CHECKPOINT_PATH = lambda: os.path.join(
    PATHS["output_dir"], "evaluation_checkpoint.json"
)
EVAL_REPORT_PATH = lambda: os.path.join(
    PATHS["output_dir"], "evaluation_report.jsonl"
)
APPROVED_PATH = lambda: os.path.join(PATHS["output_dir"], "approved_targets.json")

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

VECTOR_DIMS = 384
NEIGHBOR_BATCH_SIZE = 500
TOP_K_NEIGHBORS = 500

GEMINI_MODEL = "gemini-3-flash-preview"
GEMINI_THINKING_LEVEL = "medium"
EVAL_BATCH_SIZE = 5
MAX_CONCURRENT_EVAL = 5
RATE_LIMIT_DELAY = 0.5
MAX_RETRIES = 3
REQUEST_TIMEOUT = 180
DEFAULT_MIN_SCORE = 6

# ---------------------------------------------------------------------------
# Phase 1: Extract Candidates
# ---------------------------------------------------------------------------


def phase1_extract_candidates(force: bool = False) -> dict:
    """Extract candidate words from dictionary, grammardb, and vocabulary intersection."""
    output_path = CANDIDATES_PATH()
    if os.path.exists(output_path) and not force:
        print(f"Phase 1 output exists: {output_path}")
        print("  Use --force to regenerate")
        with open(output_path, "r", encoding="utf-8") as f:
            return json.load(f)

    print("\n=== Phase 1: Extract Candidates ===\n")

    # 1. Load dictionary headwords
    print("Loading dictionary headwords...")
    conn = sqlite3.connect(PATHS["dictionary_db"])
    cursor = conn.execute("SELECT DISTINCT headword_clean FROM dictionary_entries")
    dict_words = {row[0] for row in cursor}
    conn.close()
    print(f"  Dictionary: {len(dict_words):,} distinct headwords")

    # 2. Load common nouns from grammardb
    print("Loading common nouns from grammardb...")
    conn = sqlite3.connect(PATHS["grammar_db"])
    cursor = conn.execute(
        "SELECT DISTINCT lemma_clean FROM paradigms WHERE tag LIKE 'NC%'"
    )
    grammar_nouns = {row[0] for row in cursor}
    conn.close()
    print(f"  Grammar DB: {len(grammar_nouns):,} common noun lemmas")

    # 3. Load vocabulary (words with embeddings)
    print("Loading vocabulary...")
    with open(PATHS["words_json"], "r", encoding="utf-8") as f:
        vocab_list = json.load(f)
    vocab_set = set(vocab_list)
    print(f"  Vocabulary: {len(vocab_set):,} words with embeddings")

    # 4. Intersect all three sets
    candidates = dict_words & grammar_nouns & vocab_set
    print(f"\n  Intersection: {len(candidates):,} words")

    # 5. Load existing targets and merge
    existing_targets = set()
    if os.path.exists(PATHS["existing_targets"]):
        with open(PATHS["existing_targets"], "r", encoding="utf-8") as f:
            raw = json.load(f)
        if isinstance(raw, dict):
            # New format: {history: {...}, pool: [...]} — load pool
            raw_pool = raw.get("pool", [])
            raw_history = set(raw.get("history", {}).values())
            existing_targets = set(raw_pool) | raw_history
        else:
            # Legacy format: plain array
            existing_targets = set(raw)
        print(f"  Existing targets: {len(existing_targets):,} words")

        # Add existing targets that are in vocabulary (have embeddings)
        targets_in_vocab = existing_targets & vocab_set
        added = targets_in_vocab - candidates
        candidates = candidates | targets_in_vocab
        print(f"  Added from existing targets: {len(added):,} words")

    # Build output
    candidate_list = sorted(candidates)
    result = {
        "candidates": candidate_list,
        "stats": {
            "dictionary_headwords": len(dict_words),
            "grammar_nouns": len(grammar_nouns),
            "vocabulary_size": len(vocab_set),
            "intersection_size": len(candidates),
            "existing_targets_total": len(existing_targets),
            "existing_targets_included": len(existing_targets & candidates),
            "existing_targets_missing": len(existing_targets - candidates),
        },
        "existing_target_flags": {
            w: w in existing_targets for w in candidate_list
        },
    }

    missing = existing_targets - candidates
    if missing:
        result["stats"]["missing_existing_targets"] = sorted(missing)
        print(f"\n  Warning: {len(missing)} existing targets not in candidate set:")
        for w in sorted(missing)[:10]:
            in_dict = w in dict_words
            in_gram = w in grammar_nouns
            in_vocab = w in vocab_set
            print(f"    {w}: dict={in_dict}, grammar={in_gram}, vocab={in_vocab}")
        if len(missing) > 10:
            print(f"    ... and {len(missing) - 10} more")

    # Save
    os.makedirs(PATHS["output_dir"], exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print(f"\n  Saved {len(candidate_list):,} candidates to {output_path}")
    return result


# ---------------------------------------------------------------------------
# Phase 2: Compute Neighbors
# ---------------------------------------------------------------------------


def _load_vectors(words_json_path: str, vectors_bin_path: str):
    """Load and L2-normalize Int8 vectors."""
    with open(words_json_path, "r", encoding="utf-8") as f:
        words = json.load(f)

    vectors_raw = np.fromfile(vectors_bin_path, dtype=np.int8)
    vectors = vectors_raw.reshape(len(words), VECTOR_DIMS).astype(np.float32)

    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1
    vectors = vectors / norms

    return words, vectors


def phase2_compute_neighbors(candidates_data: dict, force: bool = False) -> str:
    """Compute top-500 neighbors for each candidate."""
    output_path = NEIGHBORS_PATH()
    candidate_words = candidates_data["candidates"]

    # Check resume state
    existing_lines = 0
    if os.path.exists(output_path) and not force:
        with open(output_path, "r", encoding="utf-8") as f:
            for existing_lines, line in enumerate(f, start=1):
                try:
                    existing_word = json.loads(line)["word"]
                except (json.JSONDecodeError, KeyError, TypeError) as exc:
                    raise RuntimeError(
                        f"Invalid resume data at {output_path}:{existing_lines}; "
                        "rerun with --force"
                    ) from exc
                expected_word = candidate_words[existing_lines - 1]
                if existing_word != expected_word:
                    raise RuntimeError(
                        f"Resume mismatch at line {existing_lines}: "
                        f"expected {expected_word!r}, got {existing_word!r}; "
                        "rerun with --force"
                    )
        if existing_lines == len(candidate_words):
            print(f"Phase 2 complete: {existing_lines} lines in {output_path}")
            return output_path
        if existing_lines > len(candidate_words):
            raise RuntimeError(
                f"{output_path} has more lines than the candidate list; "
                "rerun with --force"
            )
        print(f"Phase 2 resuming from line {existing_lines}")

    if force and os.path.exists(output_path):
        os.remove(output_path)
        existing_lines = 0

    print("\n=== Phase 2: Compute Neighbors ===\n")

    # Load vectors
    print("Loading vectors...")
    all_words, all_vectors = _load_vectors(PATHS["words_json"], PATHS["vectors_bin"])
    word_to_idx = {w: i for i, w in enumerate(all_words)}
    print(f"  Loaded {len(all_words):,} words, {VECTOR_DIMS}d vectors")

    # Map candidates to indices
    remaining_words = candidate_words[existing_lines:]
    candidate_indices = []
    skipped = 0
    for w in remaining_words:
        idx = word_to_idx.get(w)
        if idx is not None:
            candidate_indices.append((w, idx))
        else:
            skipped += 1
    if skipped:
        raise RuntimeError(
            f"{skipped} candidate(s) have no embedding vector; "
            "regenerate phase 1 or the embeddings before phase 2"
        )

    print(
        f"  Processing {len(candidate_indices):,} candidates in batches of {NEIGHBOR_BATCH_SIZE}"
    )

    with open(output_path, "a", encoding="utf-8") as f_out:
        for batch_start in tqdm(
            range(0, len(candidate_indices), NEIGHBOR_BATCH_SIZE),
            desc="Neighbors",
            unit="batch",
        ):
            batch = candidate_indices[
                batch_start : batch_start + NEIGHBOR_BATCH_SIZE
            ]
            batch_words = [w for w, _ in batch]
            batch_idx = np.array([idx for _, idx in batch])

            # Matrix multiply: (batch_size, 384) @ (384, vocab_size) -> (batch_size, vocab_size)
            batch_vecs = all_vectors[batch_idx]
            similarities = batch_vecs @ all_vectors.T

            for i, word in enumerate(batch_words):
                scores = similarities[i]
                # Get top-500 using argpartition (O(n) instead of O(n log n))
                top_k = min(TOP_K_NEIGHBORS, len(scores))
                top_k_idx = np.argpartition(scores, -top_k)[-top_k:]
                # Sort the top-k by score descending
                top_k_sorted = top_k_idx[np.argsort(scores[top_k_idx])[::-1]]

                neighbors = [
                    {"w": all_words[idx], "s": round(float(scores[idx]), 4)}
                    for idx in top_k_sorted
                ]

                line = json.dumps(
                    {"word": word, "neighbors": neighbors}, ensure_ascii=False
                )
                f_out.write(line + "\n")

    total_lines = existing_lines + len(candidate_indices)
    print(f"\n  Saved {total_lines:,} neighbor lists to {output_path}")
    return output_path


# ---------------------------------------------------------------------------
# Phase 3: LLM Evaluation
# ---------------------------------------------------------------------------


def _build_neighbor_summary(neighbors: list[dict]) -> str:
    """Build a tiered summary of neighbors for the LLM prompt."""
    sections = []

    # Top 20: full list
    top20 = neighbors[:20]
    if top20:
        lines = [f"  {n['w']} ({n['s']:.3f})" for n in top20]
        sections.append("Top 20 neighbors:\n" + "\n".join(lines))

    # #21-50: every 3rd (sample of ~10)
    tier2 = neighbors[20:50:3]
    if tier2:
        lines = [f"  {n['w']} ({n['s']:.3f})" for n in tier2]
        sections.append("#21-50 (sampled):\n" + "\n".join(lines))

    # #51-100: every 5th (sample of ~10)
    tier3 = neighbors[50:100:5]
    if tier3:
        lines = [f"  {n['w']} ({n['s']:.3f})" for n in tier3]
        sections.append("#51-100 (sampled):\n" + "\n".join(lines))

    # #101-250: every 15th (sample of ~10)
    tier4 = neighbors[100:250:15]
    if tier4:
        lines = [f"  {n['w']} ({n['s']:.3f})" for n in tier4]
        sections.append("#101-250 (sampled):\n" + "\n".join(lines))

    # #251-500: every 25th (sample of ~10)
    tier5 = neighbors[250:500:25]
    if tier5:
        lines = [f"  {n['w']} ({n['s']:.3f})" for n in tier5]
        sections.append("#251-500 (sampled):\n" + "\n".join(lines))

    return "\n\n".join(sections)


EVAL_PROMPT_TEMPLATE = """\
You are evaluating Belarusian words for a semantic word-guessing game (like Contexto).
Players guess the target word by submitting words and seeing how semantically close they are.

For each candidate word below, evaluate its suitability as a target word based on:

1. **Commonality** (1-10): Is this a word most Belarusian speakers know? Common everyday words score high.
2. **Guessability / Gradient Quality** (1-10): Do the neighbors form a smooth gradient from obvious to subtle? Good targets have diverse, meaningful neighbors at different similarity levels.
3. **Neighbor Diversity** (1-10): Are the neighbors varied (different topics, word forms) or mostly morphological variants of the same root?
4. **Specificity** (1-10): Is the word concrete and specific enough to guess? Too abstract = hard to approach.

REJECT if ANY of these apply:
- Too specialized/academic/technical (medical, legal, scientific jargon)
- Diminutive form (words ending in -чка, -ка, -ачак, etc. that are diminutives)
- Vulgar, violent, or sexually explicit
- Too abstract (hard to form semantic associations)
- Neighbors are mostly morphological variants of the same root (bad gradient)
- C2 vocabulary level (rare, literary, archaic)

Be strict. This is for a broad audience game — when in doubt, REJECT.

---

{candidates_section}

---

For each word, respond with a JSON array of evaluations:
[
  {{
    "word": "...",
    "commonality": 1-10,
    "guessability": 1-10,
    "neighbor_diversity": 1-10,
    "specificity": 1-10,
    "overall_score": 1-10,
    "verdict": "APPROVE" or "REJECT",
    "reasoning": "Brief explanation"
  }},
  ...
]
"""


def _build_eval_prompt(batch: list[dict]) -> str:
    """Build the evaluation prompt for a batch of candidates with neighbors."""
    sections = []
    for item in batch:
        word = item["word"]
        summary = _build_neighbor_summary(item["neighbors"])
        sections.append(f"### Candidate: {word}\n\n{summary}")

    candidates_section = "\n\n---\n\n".join(sections)
    return EVAL_PROMPT_TEMPLATE.format(candidates_section=candidates_section)


def _retry_delay(attempt: int, status: int) -> float:
    if status == 429:
        return 60.0
    return 2**attempt


def _extract_status(exc: Exception) -> int:
    msg = str(exc)
    for code in (429, 500, 502, 503):
        if str(code) in msg:
            return code
    return 0


def _call_gemini_eval(
    session: requests.Session,
    api_key: str,
    prompt: str,
    expected_words: list[str],
) -> list[dict]:
    """Call Gemini to evaluate a batch of candidates."""
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent"
    n_words = len(expected_words)

    response_schema = {
        "type": "array",
        "items": {
            "type": "object",
            "properties": {
                "word": {"type": "string", "enum": expected_words},
                "commonality": {"type": "integer", "minimum": 1, "maximum": 10},
                "guessability": {"type": "integer", "minimum": 1, "maximum": 10},
                "neighbor_diversity": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 10,
                },
                "specificity": {"type": "integer", "minimum": 1, "maximum": 10},
                "overall_score": {"type": "integer", "minimum": 1, "maximum": 10},
                "verdict": {"type": "string", "enum": ["APPROVE", "REJECT"]},
                "reasoning": {"type": "string"},
            },
            "required": [
                "word",
                "commonality",
                "guessability",
                "neighbor_diversity",
                "specificity",
                "overall_score",
                "verdict",
                "reasoning",
            ],
        },
        "minItems": n_words,
        "maxItems": n_words,
    }

    body = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0,
            "responseMimeType": "application/json",
            "responseSchema": response_schema,
            "thinkingConfig": {
                "includeThoughts": True,
                "thinkingLevel": GEMINI_THINKING_LEVEL,
            },
        },
    }

    last_error = None
    for attempt in range(MAX_RETRIES):
        try:
            resp = session.post(
                url,
                headers={
                    "Content-Type": "application/json",
                    "x-goog-api-key": api_key,
                },
                json=body,
                timeout=REQUEST_TIMEOUT,
            )

            if not resp.ok:
                status = resp.status_code
                if 400 <= status < 500 and status != 429:
                    raise RuntimeError(f"Client error ({status}): {resp.text}")
                raise RuntimeError(f"API error ({status}): {resp.text[:200]}")

            data = resp.json()
            if not data.get("candidates"):
                raise RuntimeError("No candidates in response")

            parts = data["candidates"][0]["content"]["parts"]
            json_text = ""
            for part in parts:
                if not part.get("thought") and part.get("text"):
                    json_text = part["text"]
                    break
            if not json_text:
                raise RuntimeError("No text content in response")

            parsed = json.loads(json_text)
            if not isinstance(parsed, list):
                raise RuntimeError("Response is not an array")

            return _validate_evaluations(parsed, expected_words)

        except Exception as e:
            last_error = e
            status = getattr(e, "status_code", 0) or _extract_status(e)
            if attempt < MAX_RETRIES - 1:
                delay = _retry_delay(attempt, status)
                print(f"  Eval failed (attempt {attempt + 1}): {e}")
                print(f"  Retrying in {delay:.0f}s...")
                time.sleep(delay)

    raise RuntimeError(f"Eval failed after {MAX_RETRIES} attempts: {last_error}")


def _validate_evaluations(
    evaluations: list[dict], expected_words: list[str]
) -> list[dict]:
    """Require exactly one well-formed evaluation for every requested word."""
    if len(evaluations) != len(expected_words):
        raise RuntimeError(
            f"Expected {len(expected_words)} evaluations, got {len(evaluations)}"
        )

    by_word: dict[str, dict] = {}
    score_fields = (
        "commonality",
        "guessability",
        "neighbor_diversity",
        "specificity",
        "overall_score",
    )
    for evaluation in evaluations:
        if not isinstance(evaluation, dict):
            raise RuntimeError("Evaluation response contains a non-object item")
        word = evaluation.get("word")
        if not isinstance(word, str) or word in by_word:
            raise RuntimeError(f"Invalid or duplicate evaluation word: {word!r}")
        for field in score_fields:
            score = evaluation.get(field)
            if (
                not isinstance(score, int)
                or isinstance(score, bool)
                or not 1 <= score <= 10
            ):
                raise RuntimeError(
                    f"Invalid {field} for {word!r}: expected an integer from 1 to 10"
                )
        if evaluation.get("verdict") not in {"APPROVE", "REJECT"}:
            raise RuntimeError(f"Invalid verdict for {word!r}")
        if not isinstance(evaluation.get("reasoning"), str):
            raise RuntimeError(f"Invalid reasoning for {word!r}")
        by_word[word] = evaluation

    expected_set = set(expected_words)
    actual_set = set(by_word)
    if actual_set != expected_set:
        missing = sorted(expected_set - actual_set)
        unexpected = sorted(actual_set - expected_set)
        raise RuntimeError(
            f"Evaluation word mismatch: missing={missing}, unexpected={unexpected}"
        )

    return [by_word[word] for word in expected_words]


def _eval_batch_worker(
    api_key: str,
    batch_idx: int,
    batch: list[dict],
) -> tuple[int, list[dict]]:
    """Worker that evaluates a single batch. Returns (batch_idx, evaluations)."""
    prompt = _build_eval_prompt(batch)
    expected_words = [item["word"] for item in batch]
    with requests.Session() as session:
        evaluations = _call_gemini_eval(
            session, api_key, prompt, expected_words
        )
    return batch_idx, evaluations


def phase3_llm_evaluation(
    candidates_data: dict,
    neighbors_path: str,
    force: bool = False,
    limit: int = 0,
    min_score: int = DEFAULT_MIN_SCORE,
) -> dict:
    """Evaluate candidates using LLM based on their neighborhood quality."""
    output_path = APPROVED_PATH()
    report_path = EVAL_REPORT_PATH()
    checkpoint_path = EVAL_CHECKPOINT_PATH()

    if (
        os.path.exists(output_path)
        and not os.path.exists(checkpoint_path)
        and not force
    ):
        with open(output_path, "r", encoding="utf-8") as f:
            existing_output = json.load(f)
        requested_total = limit or len(candidates_data["candidates"])
        evaluated_total = existing_output.get("stats", {}).get(
            "total_evaluated", 0
        )
        if evaluated_total >= requested_total:
            print(f"Phase 3 output exists: {output_path}")
            print("  Use --force to regenerate")
            return existing_output
        print(
            f"Phase 3 output is incomplete ({evaluated_total:,}/"
            f"{requested_total:,}); resuming"
        )

    print("\n=== Phase 3: LLM Evaluation ===\n")

    api_key = os.environ.get("POBACH_GEMINI_API_KEY")
    if not api_key:
        print("POBACH_GEMINI_API_KEY environment variable not set")
        sys.exit(1)

    # Load neighbors
    print("Loading neighbors...")
    word_neighbors = {}
    with open(neighbors_path, "r", encoding="utf-8") as f:
        for line in f:
            entry = json.loads(line)
            word_neighbors[entry["word"]] = entry["neighbors"]

    candidate_words = candidates_data["candidates"]
    existing_target_flags = candidates_data.get("existing_target_flags", {})

    # Filter to candidates that have neighbors
    eval_words = [w for w in candidate_words if w in word_neighbors]
    if limit:
        eval_words = eval_words[:limit]
    eval_word_set = set(eval_words)
    print(f"  Words to evaluate: {len(eval_words):,}")

    # Load checkpoint
    evaluated = {}
    if os.path.exists(checkpoint_path) and not force:
        with open(checkpoint_path, "r", encoding="utf-8") as f:
            checkpoint = json.load(f)
            evaluated = {
                e["word"]: e
                for e in checkpoint.get("evaluations", [])
                if e.get("word") in eval_word_set
            }
        print(f"  Resuming: {len(evaluated):,} already evaluated")

    if force:
        # Clear prior final/checkpoint/report output before a full rerun.
        for p in [output_path, checkpoint_path, report_path]:
            if os.path.exists(p):
                os.remove(p)

    # Build batches of unevaluated words
    remaining = [w for w in eval_words if w not in evaluated]
    if not remaining:
        print("  All words already evaluated!")
    else:
        print(
            f"  Remaining: {len(remaining):,} words in "
            f"{(len(remaining) + EVAL_BATCH_SIZE - 1) // EVAL_BATCH_SIZE} batches"
        )

        batches = []
        for i in range(0, len(remaining), EVAL_BATCH_SIZE):
            batch_words = remaining[i : i + EVAL_BATCH_SIZE]
            batch = [
                {"word": w, "neighbors": word_neighbors[w]} for w in batch_words
            ]
            batches.append(batch)

        progress = tqdm(total=len(remaining), desc="Evaluating", unit="word")

        with ThreadPoolExecutor(max_workers=MAX_CONCURRENT_EVAL) as executor:
            futures = {}
            for batch_idx, batch in enumerate(batches):
                future = executor.submit(
                    _eval_batch_worker, api_key, batch_idx, batch
                )
                futures[future] = (batch_idx, batch)
                time.sleep(RATE_LIMIT_DELAY / MAX_CONCURRENT_EVAL)

            for future in as_completed(futures):
                batch_idx, batch = futures[future]
                try:
                    _, evaluations = future.result()
                    for ev in evaluations:
                        ev["is_existing_target"] = existing_target_flags.get(
                            ev["word"], False
                        )
                        evaluated[ev["word"]] = ev

                        # Append to audit log
                        with open(report_path, "a", encoding="utf-8") as f_report:
                            f_report.write(
                                json.dumps(ev, ensure_ascii=False) + "\n"
                            )

                    progress.update(len(batch))

                    # Save checkpoint
                    with open(checkpoint_path, "w", encoding="utf-8") as f_cp:
                        json.dump(
                            {"evaluations": list(evaluated.values())},
                            f_cp,
                            ensure_ascii=False,
                        )

                except Exception as e:
                    batch_words = [item["word"] for item in batch]
                    print(f"\n  Batch {batch_idx} failed: {e}")
                    print(f"  Words: {batch_words}")
                    progress.update(len(batch))

        progress.close()

    missing = [w for w in eval_words if w not in evaluated]
    if missing:
        if not os.path.exists(checkpoint_path):
            with open(checkpoint_path, "w", encoding="utf-8") as f_cp:
                json.dump(
                    {"evaluations": list(evaluated.values())},
                    f_cp,
                    ensure_ascii=False,
                )
        raise RuntimeError(
            f"Evaluation incomplete: {len(missing)} word(s) remain, "
            f"including {missing[:10]}. Re-run phase 3 to resume."
        )

    # Build final output
    all_evals = [evaluated[word] for word in eval_words]
    approved = [
        e
        for e in all_evals
        if e["verdict"] == "APPROVE" and e["overall_score"] >= min_score
    ]
    approved.sort(key=lambda e: e["overall_score"], reverse=True)

    rejected = [e for e in all_evals if e not in approved]

    # Stats
    existing_approved = [e for e in approved if e.get("is_existing_target")]
    existing_rejected = [
        e
        for e in all_evals
        if e.get("is_existing_target") and e not in approved
    ]

    result = {
        "approved_words": [e["word"] for e in approved],
        "approved_details": approved,
        "stats": {
            "total_evaluated": len(all_evals),
            "approved": len(approved),
            "rejected": len(rejected),
            "min_score_threshold": min_score,
            "existing_targets_approved": len(existing_approved),
            "existing_targets_rejected": len(existing_rejected),
        },
    }

    if existing_rejected:
        result["stats"]["rejected_existing_targets"] = [
            {"word": e["word"], "score": e["overall_score"], "reason": e["reasoning"]}
            for e in existing_rejected
        ]

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    # Clean up checkpoint on success
    if os.path.exists(checkpoint_path):
        os.remove(checkpoint_path)

    print(f"\n  Total evaluated: {len(all_evals):,}")
    print(f"  Approved: {len(approved):,} (min_score >= {min_score})")
    print(f"  Rejected: {len(rejected):,}")
    print(f"  Existing targets approved: {len(existing_approved):,}")
    print(f"  Existing targets rejected: {len(existing_rejected):,}")
    print(f"\n  Saved to {output_path}")

    return result


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Target word generation pipeline for Pobach"
    )
    parser.add_argument(
        "--phase",
        type=int,
        choices=[1, 2, 3],
        default=None,
        help="Run specific phase (default: all)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Limit number of words to process (for testing)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Rerun even if output exists",
    )
    parser.add_argument(
        "--min-score",
        type=int,
        default=DEFAULT_MIN_SCORE,
        help=f"Minimum overall_score for approval (default: {DEFAULT_MIN_SCORE})",
    )
    args = parser.parse_args()

    print("Target Word Generation Pipeline")
    print("=" * 50)

    os.makedirs(PATHS["output_dir"], exist_ok=True)

    run_phase = args.phase

    # Phase 1
    if run_phase is None or run_phase == 1:
        candidates_data = phase1_extract_candidates(force=args.force)
        print(
            f"\nPhase 1 result: {len(candidates_data['candidates']):,} candidates"
        )
    else:
        # Load existing candidates for phases 2/3
        if not os.path.exists(CANDIDATES_PATH()):
            print(f"Candidates file not found: {CANDIDATES_PATH()}")
            print("Run phase 1 first.")
            sys.exit(1)
        with open(CANDIDATES_PATH(), "r", encoding="utf-8") as f:
            candidates_data = json.load(f)

    # Phase 2
    if run_phase is None or run_phase == 2:
        neighbors_path = phase2_compute_neighbors(
            candidates_data, force=args.force
        )
    else:
        neighbors_path = NEIGHBORS_PATH()

    # Phase 3
    if run_phase is None or run_phase == 3:
        if not os.path.exists(neighbors_path):
            print(f"Neighbors file not found: {neighbors_path}")
            print("Run phase 2 first.")
            sys.exit(1)
        result = phase3_llm_evaluation(
            candidates_data,
            neighbors_path,
            force=args.force,
            limit=args.limit,
            min_score=args.min_score,
        )
        print(f"\nFinal: {len(result['approved_words']):,} approved target words")

    print("\nDone.")


if __name__ == "__main__":
    main()
