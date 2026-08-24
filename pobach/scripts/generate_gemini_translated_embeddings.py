#!/usr/bin/env python3
"""
Gemini Translation + Embedding Pipeline
BE → EN (Gemini Flash thinking) → Embeddings (gemini-embedding-001)

Replaces the previous TypeScript pipeline with a single Python script.
Uses raw HTTP requests (no SDK dependency).

Output files (in output/gemini_translated/):
  - words.json          Belarusian words (filtered)
  - translations.json   English translations (filtered)
  - embeddings_768.bin  Float32 embeddings (768d, L2-normalized)
  - mapping.json        BE→EN mapping for verification
  - filtered_words.json Words that were filtered out
  - checkpoints/        Resume state for long runs
"""

import argparse
import json
import math
import os
import re
import sqlite3
import sys
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import requests
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

PATHS = {
    "vocabulary": "output/ultimate_build/words.json",
    "grammar_db": "vocabulary/data/grammardb.sqlite3",
    "output_dir": "output/gemini_translated",
    "checkpoint_dir": "output/gemini_translated/checkpoints",
    "brs": "sources/slouniki/brs/brs.dsl",
    "beldeu": "sources/slouniki/beldeu/beldeu.html",
}

TRANSLATION_BATCH_SIZE = 50
EMBEDDING_BATCH_SIZE = 100
RATE_LIMIT_DELAY = 0.5  # seconds between batches
MAX_CONCURRENT_TRANSLATIONS = 5  # parallel translation requests

EMBEDDING_DIMS = 768

# ---------------------------------------------------------------------------
# Translation (BE → EN via Gemini Flash thinking mode)
# ---------------------------------------------------------------------------

TRANSLATION_PROMPT = """\
You are a strict filter and translator for a semantic game (Contexto clone).
INPUT: An array of Belarusian words (JSON array).
OUTPUT: JSON object with a "translations" key containing an array of English translations.

**CRITICAL REQUIREMENT - DO NOT SKIP OR ADD ENTRIES**:
- Input has N words → Output MUST have EXACTLY N translations
- Process each word in order, one-to-one mapping
- Never skip a word, never add extra translations
- If input array has 50 words, output translations array MUST have exactly 50 entries

TARGET LANGUAGE: **ENGLISH ONLY**.

CRITICAL NEGATIVE CONSTRAINTS:
1. NO Russian (e.g. "Беларусь" -> "Belorussia" is WRONG. Use "Belarus").
2. NO Transliteration for common words ("Абабак" -> "ababak" is WRONG).

- **Rare Words**: KEEP them! ("Абабіць" -> "upholster" or "beat off").

FILTER OUT (Use "__FILTERED__" placeholder):
1. **All Toponyms**: Every place name — continents, countries, cities, towns, villages, regions, rivers, mountains (e.g. "Амерыка", "Беларусь", "Мінск", "Лондан", "Баранавічы", "Навагрудак", "Коханава", "Хацежына").
2. **Toponym-Derived Adjectives/Nouns**: Words derived from place names with no meaning beyond the place (e.g. "мінскі" → filtered, "баранавіцкі" → filtered, "асіповіцкі" → filtered). Keep adjectives with broad meaning not tied to a specific place (e.g. "беларускі" as a language/culture adjective is borderline — use judgment).
3. **Personal Names**: First names, Last names, nicknames (e.g. "Янка", "Алесь", "Іван", "Загорскі", "Пашкевіч", "Міцкевіч").
4. **Function Words**: Prepositions, particles.
5. **Garbage**: Typos, nonsense.

For filtered words, return the exact string "__FILTERED__" (not translated, not modified).

RULES FOR TRANSLATION:
1. Nouns -> English lemma (e.g., "яблык" → "apple", "яблыня" → "apple tree").
2. Verbs -> English infinitive with "to" (e.g., "бегчы" → "to run", "спяваць" → "to sing").
3. Adjectives -> English adjective form, NOT the base noun. Use the distinct English adjective:
   - Denominal adjectives: "яблычны" → "apple-flavored" (NOT "apple"),
     "драўляны" → "wooden" (NOT "wood"), "сонечны" → "sunny" (NOT "sun").
   - Quality adjectives: translate normally ("вялікі" → "large").
4. Diminutives -> Add "little" or "small" modifier:
   "яблычак" → "small apple" (NOT "apple"), "рачулка" → "small river".

Example Input (11 words):
["Беларусь", "Каханавічы", "бегчы", "Амерыка", "Янка", "Баранавічы", "абабак", "аазіс", "баранавіцкі", "яблычны", "рачулка"]

Example Output (EXACTLY 11 translations, matching input order):
{"translations": ["__FILTERED__", "__FILTERED__", "to run", "__FILTERED__", "__FILTERED__", "__FILTERED__", "boletus", "oasis", "__FILTERED__", "apple-flavored", "small river"]}

Verify: Input length = 11, Output length = 11 ✓

Use your thinking capability to carefully consider:
- Whether each word is a common term worth keeping or an obscure proper noun to filter
- The most accurate English translation for rare or ambiguous Belarusian words
- Ensuring exact 1:1 mapping is maintained"""

DEFINITIONS_PROMPT_EXTENSION = """

INPUT FORMAT: Array of objects with "word" (Belarusian) and "context"
(dictionary definitions — Russian and/or German translations).
Use the context to choose the MOST SEMANTICALLY ACCURATE English translation.
Avoid English homonym collisions.
Example: "космас" with context "RU: космос; DE: Kosmos, Weltall" → "cosmos" (NOT "space")"""

TRANSLATION_MODEL = "gemini-3-flash-preview"
TRANSLATION_THINKING_LEVEL = "medium"
TRANSLATION_MAX_RETRIES = 3
TRANSLATION_TIMEOUT = 180  # seconds (thinking mode can be slow)

EMBEDDING_MODEL = "gemini-embedding-001"
EMBEDDING_TASK_TYPE = "SEMANTIC_SIMILARITY"
EMBEDDING_MAX_RETRIES = 3
EMBEDDING_TIMEOUT = 90  # seconds


class GeminiClientError(RuntimeError):
    """A permanent Gemini request error that must not be retried."""

    def __init__(self, status_code: int, message: str):
        super().__init__(message)
        self.status_code = status_code


def _retry_delay(attempt: int, status: int) -> float:
    """Compute retry delay based on HTTP status code."""
    if status == 429:
        return 60.0
    # Exponential backoff for server errors / unknown
    return 2**attempt


def _format_context(definitions: dict[str, dict[str, str]], word: str) -> str:
    """Format dictionary definitions as context string for translation."""
    entry = definitions.get(word, {})
    parts = []
    if "brs" in entry:
        parts.append(f"RU: {entry['brs']}")
    if "beldeu" in entry:
        parts.append(f"DE: {entry['beldeu']}")
    return "; ".join(parts)


def translate_batch(
    session: requests.Session,
    api_key: str,
    words: list[str],
    temperature: float = 0,
    definitions: dict[str, dict[str, str]] | None = None,
) -> list[str]:
    """Translate a batch of Belarusian words to English via Gemini Flash."""
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{TRANSLATION_MODEL}:generateContent"

    response_schema = {
        "type": "object",
        "properties": {
            "translations": {
                "type": "array",
                "description": "Array of English translations, one for each input word in the same order",
                "items": {
                    "type": "string",
                    "description": "English translation or __FILTERED__ placeholder",
                },
                "minItems": len(words),
                "maxItems": len(words),
            },
        },
        "required": ["translations"],
    }

    # Build prompt and input
    prompt = TRANSLATION_PROMPT
    if definitions is not None:
        prompt += DEFINITIONS_PROMPT_EXTENSION
        # Format as objects with context
        batch_input = [
            {"word": w, "context": _format_context(definitions, w)} for w in words
        ]
        input_text = json.dumps(batch_input, ensure_ascii=False)
    else:
        input_text = json.dumps(words, ensure_ascii=False)

    body = {
        "contents": [
            {
                "parts": [
                    {
                        "text": f"{prompt}\n\nInput words ({len(words)} total):\n{input_text}",
                    }
                ],
            }
        ],
        "generationConfig": {
            "temperature": temperature,
            "responseMimeType": "application/json",
            "responseSchema": response_schema,
            "thinkingConfig": {
                "includeThoughts": True,
                "thinkingLevel": TRANSLATION_THINKING_LEVEL,
            },
        },
    }

    last_error = None
    for attempt in range(TRANSLATION_MAX_RETRIES):
        try:
            resp = session.post(
                url,
                headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
                json=body,
                timeout=TRANSLATION_TIMEOUT,
            )

            if not resp.ok:
                status = resp.status_code
                # Client errors (except 429) — don't retry
                if 400 <= status < 500 and status != 429:
                    raise GeminiClientError(
                        status, f"Client error ({status}): {resp.text}"
                    )
                raise RuntimeError(f"API error ({status}): {resp.text[:200]}")

            data = resp.json()
            if not data.get("candidates"):
                raise RuntimeError("No candidates in response")

            # Find the non-thought text part
            parts = data["candidates"][0]["content"]["parts"]
            json_text = ""
            for part in parts:
                if not part.get("thought") and part.get("text"):
                    json_text = part["text"]
                    break
            if not json_text:
                raise RuntimeError("No text content in response")

            parsed = json.loads(json_text)
            if not isinstance(parsed.get("translations"), list):
                raise RuntimeError("Invalid response: translations is not an array")

            translations = [t.lower() for t in parsed["translations"]]

            if len(translations) != len(words):
                raise RuntimeError(
                    f"Count mismatch: sent {len(words)} words, got {len(translations)} translations"
                )
            return translations

        except GeminiClientError:
            raise
        except Exception as e:
            last_error = e
            status = getattr(e, "status_code", 0) or _extract_status(e)
            if attempt < TRANSLATION_MAX_RETRIES - 1:
                delay = _retry_delay(attempt, status)
                print(f"  ⚠️  Translation failed (attempt {attempt + 1}): {e}")
                print(f"  ⏳ Retrying in {delay:.0f}s...")
                time.sleep(delay)

    raise RuntimeError(
        f"Translation failed after {TRANSLATION_MAX_RETRIES} attempts: {last_error}"
    )


def translate_word(
    session: requests.Session,
    api_key: str,
    word: str,
    temperature: float = 0,
    definitions: dict[str, dict[str, str]] | None = None,
) -> str:
    """Translate a single word (fallback when batch count mismatches)."""
    for attempt in range(TRANSLATION_MAX_RETRIES):
        try:
            result = translate_batch(session, api_key, [word], temperature, definitions)
            return result[0]
        except Exception as e:
            if attempt < TRANSLATION_MAX_RETRIES - 1:
                delay = 2**attempt
                print(
                    f"  ⚠️  Single-word translation failed (attempt {attempt + 1}): {e}"
                )
                time.sleep(delay)
    raise RuntimeError(
        f"Failed to translate '{word}' after {TRANSLATION_MAX_RETRIES} attempts"
    )


def _translate_batch_with_fallback(
    session: requests.Session,
    api_key: str,
    batch_idx: int,
    words: list[str],
    temperature: float = 0,
    definitions: dict[str, dict[str, str]] | None = None,
) -> tuple[int, list[str]]:
    """Translate a batch, falling back to individual words on failure. Returns (batch_idx, translations)."""
    try:
        result = translate_batch(session, api_key, words, temperature, definitions)
        if len(result) != len(words):
            raise RuntimeError("count mismatch")
        return batch_idx, result
    except GeminiClientError:
        raise
    except RuntimeError:
        print(
            f"  ⚠️  Batch {batch_idx} failed, retrying {len(words)} words individually..."
        )
        result = []
        for word in words:
            result.append(
                translate_word(session, api_key, word, temperature, definitions)
            )
        return batch_idx, result


def translate_words(
    session: requests.Session,
    api_key: str,
    words: list[str],
    temperature: float = 0,
    definitions: dict[str, dict[str, str]] | None = None,
    progress: tqdm | None = None,
) -> list[str]:
    """Translate a list of words using concurrent batch requests."""
    batches: list[tuple[int, list[str]]] = []
    for i in range(0, len(words), TRANSLATION_BATCH_SIZE):
        batches.append((len(batches), words[i : i + TRANSLATION_BATCH_SIZE]))

    results: dict[int, list[str]] = {}

    with ThreadPoolExecutor(max_workers=MAX_CONCURRENT_TRANSLATIONS) as executor:
        futures = {}
        for batch_idx, batch_words in batches:
            future = executor.submit(
                _translate_batch_with_fallback,
                session,
                api_key,
                batch_idx,
                batch_words,
                temperature,
                definitions,
            )
            futures[future] = batch_idx
            # Stagger submissions slightly to avoid burst
            time.sleep(RATE_LIMIT_DELAY / MAX_CONCURRENT_TRANSLATIONS)

        for future in as_completed(futures):
            batch_idx, batch_result = future.result()
            results[batch_idx] = batch_result
            if progress:
                progress.update(len(batch_result))

    # Reassemble in order
    translations: list[str] = []
    for i in range(len(batches)):
        translations.extend(results[i])
    return translations


# ---------------------------------------------------------------------------
# Embedding generation (gemini-embedding-001 via batchEmbedContents)
# ---------------------------------------------------------------------------


def generate_embedding_batch(
    session: requests.Session, api_key: str, words: list[str]
) -> list[list[float]]:
    """Generate embeddings for a batch of words."""
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{EMBEDDING_MODEL}:batchEmbedContents"

    body = {
        "requests": [
            {
                "model": f"models/{EMBEDDING_MODEL}",
                "content": {"parts": [{"text": word}]},
                "taskType": EMBEDDING_TASK_TYPE,
                "outputDimensionality": EMBEDDING_DIMS,
            }
            for word in words
        ],
    }

    last_error = None
    for attempt in range(EMBEDDING_MAX_RETRIES):
        try:
            resp = session.post(
                url,
                headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
                json=body,
                timeout=EMBEDDING_TIMEOUT,
            )

            if not resp.ok:
                status = resp.status_code
                if 400 <= status < 500 and status != 429:
                    raise GeminiClientError(
                        status, f"Client error ({status}): {resp.text}"
                    )
                raise RuntimeError(f"API error ({status}): {resp.text[:200]}")

            data = resp.json()
            if not isinstance(data.get("embeddings"), list):
                raise RuntimeError("Invalid response: missing embeddings array")

            embeddings = []
            for idx, emb in enumerate(data["embeddings"]):
                values = emb.get("values")
                if not isinstance(values, list):
                    raise RuntimeError(f"Invalid embedding at index {idx}")
                if len(values) != EMBEDDING_DIMS:
                    raise RuntimeError(
                        f"Embedding {idx} has {len(values)} dimensions; "
                        f"expected {EMBEDDING_DIMS}"
                    )
                if not all(
                    isinstance(value, (int, float)) and math.isfinite(value)
                    for value in values
                ):
                    raise RuntimeError(
                        f"Embedding {idx} contains a non-finite/non-numeric value"
                    )
                embeddings.append(values)

            if len(embeddings) != len(words):
                raise RuntimeError(
                    f"Expected {len(words)} embeddings, got {len(embeddings)}"
                )
            return embeddings

        except GeminiClientError:
            raise
        except Exception as e:
            last_error = e
            status = getattr(e, "status_code", 0) or _extract_status(e)
            if attempt < EMBEDDING_MAX_RETRIES - 1:
                delay = _retry_delay(attempt, status)
                print(f"  ⚠️  Embedding failed (attempt {attempt + 1}): {e}")
                print(f"  ⏳ Retrying in {delay:.0f}s...")
                time.sleep(delay)

    raise RuntimeError(
        f"Embedding failed after {EMBEDDING_MAX_RETRIES} attempts: {last_error}"
    )


def generate_embeddings(
    session: requests.Session, api_key: str, words: list[str]
) -> list[list[float]]:
    """Generate embeddings for all words, batched."""
    all_embeddings: list[list[float]] = []
    for i in range(0, len(words), EMBEDDING_BATCH_SIZE):
        batch = words[i : i + EMBEDDING_BATCH_SIZE]
        batch_embeddings = generate_embedding_batch(session, api_key, batch)
        all_embeddings.extend(batch_embeddings)
    return all_embeddings


def l2_normalize(embeddings: list[list[float]]) -> list[list[float]]:
    """L2-normalize embedding vectors."""
    arr = np.array(embeddings, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    normalized = arr / norms
    return normalized.tolist()


# ---------------------------------------------------------------------------
# Slouniki headword parsing (BRS + Beldeu)
# ---------------------------------------------------------------------------


def normalize_headword(text: str) -> str:
    """Normalize a dictionary headword: strip stress and normalize apostrophes."""
    nfd = unicodedata.normalize("NFD", text)
    stripped = "".join(c for c in nfd if c != "\u0301")
    normalized = unicodedata.normalize("NFC", stripped).lower().rstrip("!")
    return (
        normalized.replace("’", "'").replace("ʼ", "'").replace("`", "'")
    )


def parse_brs_headwords(path: str) -> set[str]:
    """Extract all headwords from BRS DSL file."""
    words: set[str] = set()
    if not os.path.exists(path):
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
        return words
    with open(path, "r", encoding="utf-8") as f:
        content = f.read()
    for m in re.finditer(r'<b class="hw"[^>]*>([^<]+)</b>', content):
        hw = normalize_headword(m.group(1))
        if hw:
            words.add(hw)
    return words


def load_slouniki_words() -> set[str]:
    """Load union of BRS + Beldeu headwords as a set of known dictionary words."""
    brs_words = parse_brs_headwords(PATHS["brs"])
    beldeu_words = parse_beldeu_headwords(PATHS["beldeu"])
    return brs_words | beldeu_words


# ---------------------------------------------------------------------------
# Proper noun filtering via grammardb
# ---------------------------------------------------------------------------


def load_proper_nouns(db_path: str) -> tuple[set[str], set[str], set[str], set[str]]:
    """Load proper noun lemmas from grammardb, including toponym-derived adjectives.

    Returns (proper_nouns, common_nouns, toponym_adjectives, slouniki_words):
      - proper_nouns: NP-tagged lemma_clean values (capitalized, e.g. "Мінск").
      - common_nouns: NC + adjective lemma_clean values (lowercase). Used for
        ambiguity detection: e.g. "Сонечны" is NP but "сонечны" is also AQP.
      - toponym_adjectives: Lowercase ARP lemmas deterministically identified as
        toponym-derived (e.g. "асіповіцкі", "баранавіцкі", "галубоўскі").
        These bypass the common_nouns ambiguity check.
      - slouniki_words: BRS + Beldeu headwords. Well-known proper nouns with
        dictionary definitions (e.g. "мінск", "беларусь", "каляды") are kept
        even when they lack a common-noun counterpart in grammardb.

    NOTE: SQLite LOWER() does not handle Cyrillic; Python .lower() is used instead.
    """
    conn = sqlite3.connect(db_path)

    # NP lemmas = proper nouns (stored capitalized in grammardb, e.g. 'Мінск')
    cursor = conn.execute(
        "SELECT DISTINCT lemma_clean FROM paradigms WHERE tag LIKE 'NP%'"
    )
    proper_nouns = {row[0] for row in cursor}

    # NC + adjective lemmas = "common words" for ambiguity check.
    # Including adjectives catches cases like "Сонечны" (NP, a settlement) vs
    # "сонечны" (AQP, common adjective meaning "sunny") — the latter should win.
    cursor = conn.execute(
        "SELECT DISTINCT lemma_clean FROM paradigms WHERE tag LIKE 'NC%'"
        " OR tag LIKE 'AQ%' OR tag LIKE 'AR%'"
    )
    common_nouns = {row[0] for row in cursor}

    # Build a lowercase set of all NP forms for cross-referencing ARP adjectives.
    # SQLite LOWER() doesn't handle Cyrillic, so fetch raw and lower in Python.
    cursor = conn.execute("""
        SELECT DISTINCT f.form_text_clean
        FROM forms f
        JOIN variants v ON f.variant_id = v.id
        JOIN paradigms p ON v.pdg_id = p.pdg_id
        WHERE p.tag LIKE 'NP%'
    """)
    np_forms_lower: set[str] = {row[0].lower() for row in cursor}
    np_forms_lower.update(lemma.lower() for lemma in proper_nouns)

    # Prefix set for -скі/-оўскі/-аўскі stem matching (stem length ≥ 5)
    _MIN_PREFIX = 5
    np_prefix_set: set[str] = set()
    for form in np_forms_lower:
        for length in range(_MIN_PREFIX, len(form) + 1):
            np_prefix_set.add(form[:length])

    # Detect ARP adjectives derived from toponyms via two patterns.
    # These are returned as toponym_adjectives (lowercase) and bypass the
    # common_nouns ambiguity check in is_proper_noun().
    #
    # Pattern 1 (-іцкі type): strip 'кі', apply ц→ч alternation, exact NP form match.
    #   e.g. асіповіцкі → strip 'кі' → асіповіц (ends ц) → ч → асіповіч
    #        → exact match with Асіповіч (genitive form of Асіповічы) ✓
    #
    # Pattern 2 (-скі/-оўскі/-аўскі type): strip suffix, check stem is NP form prefix.
    #   e.g. галубоўскі → strip 'оўскі' → галуб → prefix of галубоўка ✓
    toponym_adjectives: set[str] = set()
    cursor = conn.execute(
        "SELECT DISTINCT lemma_clean FROM paradigms WHERE tag = 'ARP'"
    )
    for (arp_lemma,) in cursor:
        arp_lower = arp_lemma.lower()

        if arp_lower.endswith('кі'):
            stem = arp_lower[:-2]
            if len(stem) >= 4 and stem.endswith('ц'):
                if stem[:-1] + 'ч' in np_forms_lower:
                    toponym_adjectives.add(arp_lower)
                    continue

        for suffix in ('оўскі', 'аўскі', 'скі'):
            if arp_lower.endswith(suffix):
                stem = arp_lower[:-len(suffix)]
                if len(stem) >= _MIN_PREFIX and stem in np_prefix_set:
                    toponym_adjectives.add(arp_lower)
                break

    conn.close()
    slouniki_words = load_slouniki_words()
    return proper_nouns, common_nouns, toponym_adjectives, slouniki_words


def is_proper_noun(
    word: str,
    proper_nouns: set[str],
    common_nouns: set[str],
    toponym_adjectives: set[str] | None = None,
    slouniki_words: set[str] | None = None,
) -> bool:
    """Return True only if word should be filtered as a proper/toponym word.

    A word is filtered when:
      1. It's a toponym-derived adjective ( -скі/-цкі type).
      2. Its capitalized form is an NP lemma AND has neither a common-word
         entry in grammardb nor a dictionary definition in BRS/Beldeu.

    Well-known proper nouns with slouniki definitions (e.g. "мінск", "беларусь",
    "каляды") are kept even when grammardb only knows them as NP-tagged entries.
    """
    if not word:
        return False
    if toponym_adjectives and word in toponym_adjectives:
        return True
    capitalized = word[0].upper() + word[1:]
    if capitalized not in proper_nouns:
        return False
    if word in common_nouns:
        return False
    if slouniki_words and word in slouniki_words:
        return False
    return True


# ---------------------------------------------------------------------------
# Checkpointing
# ---------------------------------------------------------------------------


def save_checkpoint(
    be_words: list[str],
    translations: list[str],
    embeddings: list[list[float]],
    last_index: int,
    filtered_words: list[str] | None = None,
) -> None:
    os.makedirs(PATHS["checkpoint_dir"], exist_ok=True)

    meta = {
        "belarusianWords": be_words,
        "translations": translations,
        "filteredWords": filtered_words or [],
        "lastIndex": last_index,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    with open(
        os.path.join(PATHS["checkpoint_dir"], "checkpoint.json"), "w", encoding="utf-8"
    ) as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    if embeddings:
        arr = np.array(embeddings, dtype=np.float32)
        arr.tofile(os.path.join(PATHS["checkpoint_dir"], "embeddings.bin"))
    else:
        embeddings_path = os.path.join(PATHS["checkpoint_dir"], "embeddings.bin")
        if os.path.exists(embeddings_path):
            os.remove(embeddings_path)


def load_checkpoint() -> dict | None:
    json_path = os.path.join(PATHS["checkpoint_dir"], "checkpoint.json")
    bin_path = os.path.join(PATHS["checkpoint_dir"], "embeddings.bin")

    if not os.path.exists(json_path):
        return None

    with open(json_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    embeddings: list[list[float]] = []
    if os.path.exists(bin_path):
        arr = np.fromfile(bin_path, dtype=np.float32).reshape(-1, EMBEDDING_DIMS)
        embeddings = arr.tolist()

    return {
        "belarusianWords": meta["belarusianWords"],
        "translations": meta["translations"],
        "embeddings": embeddings,
        "filteredWords": meta.get("filteredWords", []),
        "lastIndex": meta["lastIndex"],
    }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _extract_status(exc: Exception) -> int:
    """Try to pull an HTTP status from an exception message."""
    msg = str(exc)
    for code in (429, 500, 502, 503):
        if str(code) in msg:
            return code
    return 0


# ---------------------------------------------------------------------------
# Existing output loader (for incremental runs)
# ---------------------------------------------------------------------------


def _load_existing_output() -> dict | None:
    """Load previously completed output files as a baseline for incremental runs.

    Returns None if output files don't exist or are inconsistent.
    """
    output_dir = PATHS["output_dir"]
    words_path = os.path.join(output_dir, "words.json")
    trans_path = os.path.join(output_dir, "translations.json")
    emb_path = os.path.join(output_dir, f"embeddings_{EMBEDDING_DIMS}.bin")
    filtered_path = os.path.join(output_dir, "filtered_words.json")

    if not all(os.path.exists(p) for p in [words_path, trans_path, emb_path]):
        return None

    with open(words_path, "r", encoding="utf-8") as f:
        words = json.load(f)
    with open(trans_path, "r", encoding="utf-8") as f:
        translations = json.load(f)

    raw = np.fromfile(emb_path, dtype=np.float32)
    if raw.size % EMBEDDING_DIMS:
        print(
            f"  ⚠️  Existing embedding file has {raw.size:,} values, which is "
            f"not divisible by {EMBEDDING_DIMS}; starting fresh"
        )
        return None
    arr = raw.reshape(-1, EMBEDDING_DIMS)
    embeddings = arr.tolist()

    filtered: list[str] = []
    if os.path.exists(filtered_path):
        with open(filtered_path, "r", encoding="utf-8") as f:
            filtered = json.load(f)

    if len(words) != len(translations) or len(words) != len(embeddings):
        common_length = min(len(words), len(translations), len(embeddings))
        print(
            f"  ⚠️  Existing output size mismatch "
            f"(words={len(words)}, trans={len(translations)}, emb={len(embeddings)}), "
            f"recovering the common {common_length:,}-row prefix"
        )
        words = words[:common_length]
        translations = translations[:common_length]
        embeddings = embeddings[:common_length]

    return {
        "words": words,
        "translations": translations,
        "embeddings": embeddings,
        "filtered": filtered,
    }


# ---------------------------------------------------------------------------
# Single-pass pipeline (incremental)
# ---------------------------------------------------------------------------


def run_single_pass(
    session: requests.Session,
    api_key: str,
    words_to_use: list[str],
    temperature: float = 0,
    definitions: dict[str, dict[str, str]] | None = None,
    translation_overrides: dict[str, str] | None = None,
    force_overrides: bool = False,
    proper_nouns: set[str] | None = None,
    common_nouns: set[str] | None = None,
    toponym_adjectives: set[str] | None = None,
    slouniki_words: set[str] | None = None,
    prune_missing: bool = True,
) -> tuple[list[str], list[str], list[list[float]], list[str], list[str]]:
    """Run translation + embedding incrementally.

    Detects already-processed words from checkpoint or existing output
    and only calls Gemini APIs for new words. Words present in
    translation_overrides skip the translation API call entirely.
    If proper_nouns/common_nouns/toponym_adjectives are provided, words that are
    proper nouns or toponym-derived adjectives in grammardb are skipped before
    translation and removed from existing data. slouniki_words allows keeping
    well-known proper nouns that have dictionary definitions.
    When prune_missing is true, cached rows no longer present in words_to_use are
    removed without re-embedding the retained rows.
    Returns (
        be_words,
        translations,
        embeddings,
        grammardb_filtered_words,
        all_filtered_words,
    ).
    """
    grammardb_filtered: list[str] = []

    # Load existing state: checkpoint (crash recovery) > existing output > fresh start
    checkpoint = load_checkpoint()

    if checkpoint is not None:
        be_words: list[str] = checkpoint["belarusianWords"]
        translations: list[str] = checkpoint["translations"]
        embeddings: list[list[float]] = checkpoint["embeddings"]
        if len(be_words) != len(translations) or len(embeddings) > len(translations):
            raise RuntimeError(
                "Checkpoint is inconsistent: "
                f"words={len(be_words)}, translations={len(translations)}, "
                f"embeddings={len(embeddings)}"
            )
        cached_filtered = set(checkpoint["filteredWords"])
        if not cached_filtered:
            filtered_path = os.path.join(PATHS["output_dir"], "filtered_words.json")
            if os.path.exists(filtered_path):
                with open(filtered_path, "r", encoding="utf-8") as f:
                    cached_filtered = set(json.load(f))
        processed_set = set(be_words) | cached_filtered
        print(
            f"\n📂 Loaded checkpoint ({len(be_words):,} words, "
            f"{len(embeddings):,} embeddings)"
        )
    else:
        existing = _load_existing_output()
        if existing:
            be_words = existing["words"]
            translations = existing["translations"]
            embeddings = existing["embeddings"]
            cached_filtered = set(existing["filtered"])
            processed_set = set(be_words) | cached_filtered
            print(
                f"\n📂 Loaded existing output ({len(be_words):,} words, "
                f"{len(existing['filtered']):,} filtered)"
            )
        else:
            be_words = []
            translations = []
            embeddings = []
            cached_filtered = set()
            processed_set = set()

    if prune_missing:
        desired_words = set(words_to_use)
        stale_indices = [
            index for index, word in enumerate(be_words)
            if word not in desired_words
        ]
        if stale_indices:
            print(
                f"   🧹 Removing {len(stale_indices)} cached word(s) no longer "
                "present in the vocabulary"
            )
            for index in reversed(stale_indices):
                be_words.pop(index)
                translations.pop(index)
                if index < len(embeddings):
                    embeddings.pop(index)
        cached_filtered.intersection_update(desired_words)
        processed_set = set(be_words) | cached_filtered

    # Re-process cached words whose manual translation changed. A forced run also
    # refreshes the embedding when the translation text itself is unchanged.
    if translation_overrides:
        cached_translation_by_word = dict(zip(be_words, translations))
        words_to_purge = [
            word
            for word, override in translation_overrides.items()
            if (
                word in cached_filtered
                or (
                    word in cached_translation_by_word
                    and (
                        force_overrides
                        or cached_translation_by_word[word] != override
                    )
                )
            )
        ]
        if words_to_purge:
            action = "Forcing refresh of" if force_overrides else "Updating"
            print(f"   ♻️  {action} {len(words_to_purge)} overridden words")
            be_indices = {w: i for i, w in enumerate(be_words)}

            indices_to_remove = sorted(
                [be_indices[w] for w in words_to_purge if w in be_indices],
                reverse=True,
            )

            for idx in indices_to_remove:
                be_words.pop(idx)
                translations.pop(idx)
                if idx < len(embeddings):
                    embeddings.pop(idx)

            cached_filtered.difference_update(translation_overrides)

            processed_set = set(be_words) | cached_filtered

    # Remove proper nouns from existing data (retroactive cleaning)
    _cn = common_nouns or set()
    _ta = toponym_adjectives or set()
    _sw = slouniki_words or set()
    if proper_nouns or _ta:
        pn_indices = [
            i for i, w in enumerate(be_words)
            if is_proper_noun(w, proper_nouns or set(), _cn, _ta, _sw)
        ]
        if pn_indices:
            removed = [be_words[i] for i in pn_indices]
            grammardb_filtered.extend(removed)
            cached_filtered.update(removed)
            print(f"   🚫 Removing {len(pn_indices)} proper/toponym words from existing data")
            for idx in sorted(pn_indices, reverse=True):
                be_words.pop(idx)
                translations.pop(idx)
                if idx < len(embeddings):
                    embeddings.pop(idx)
            processed_set = set(be_words) | cached_filtered

    # Find new words not yet processed
    new_words = [w for w in words_to_use if w not in processed_set]

    # Pre-filter proper nouns and toponym adjectives from new words before API
    if proper_nouns or _ta:
        _pn = proper_nouns or set()
        pn_new = [w for w in new_words if is_proper_noun(w, _pn, _cn, _ta, _sw)]
        if pn_new:
            grammardb_filtered.extend(pn_new)
            cached_filtered.update(pn_new)
            new_words = [w for w in new_words if not is_proper_noun(w, _pn, _cn, _ta, _sw)]
            print(f"   🚫 Pre-filtered {len(pn_new)} proper/toponym words from new words")

    if not new_words and len(embeddings) >= len(translations):
        print("\n✅ All words already processed!")
        return (
            be_words,
            translations,
            embeddings,
            grammardb_filtered,
            sorted(cached_filtered),
        )

    # Phase 1: Translate only new words
    if new_words:
        # Separate words with manual overrides from words needing API translation
        override_map: dict[str, str] = {}
        words_for_api: list[str] = []
        for w in new_words:
            if translation_overrides and w in translation_overrides:
                override_map[w] = translation_overrides[w]
            else:
                words_for_api.append(w)

        print(
            f"\n⚡ Processing {len(new_words):,} new words "
            f"(skipping {len(processed_set):,} cached)"
        )
        if override_map:
            print(f"   📋 {len(override_map)} word(s) with manual translations")

        # Translate remaining via API
        api_translations: list[str] = []
        if words_for_api:
            n_batches = math.ceil(len(words_for_api) / TRANSLATION_BATCH_SIZE)
            print(f"   Translation batch size: {TRANSLATION_BATCH_SIZE}")
            print(f"   Concurrent workers: {MAX_CONCURRENT_TRANSLATIONS}")
            print(f"   Embedding batch size: {EMBEDDING_BATCH_SIZE}")

            print(
                f"\n📝 Phase 1: Translating {len(words_for_api)} words "
                f"({n_batches} batches, {MAX_CONCURRENT_TRANSLATIONS} workers)..."
            )
            progress = tqdm(total=len(words_for_api), unit="word", desc="Translate")
            api_translations = translate_words(
                session, api_key, words_for_api, temperature, definitions, progress
            )
            progress.close()

        # Merge in original new_words order
        api_iter = iter(api_translations)
        new_translations = [
            override_map[w] if w in override_map else next(api_iter)
            for w in new_words
        ]

        accepted_pairs = [
            (word, translation)
            for word, translation in zip(new_words, new_translations)
            if translation != "__filtered__"
        ]
        llm_filtered = [
            word
            for word, translation in zip(new_words, new_translations)
            if translation == "__filtered__"
        ]
        cached_filtered.update(llm_filtered)
        if llm_filtered:
            print(
                f"   🚫 Translation filter removed {len(llm_filtered)} word(s) "
                "before embedding"
            )

        be_words.extend(word for word, _ in accepted_pairs)
        translations.extend(translation for _, translation in accepted_pairs)

        # Save checkpoint preserving existing embeddings
        save_checkpoint(
            be_words,
            translations,
            embeddings,
            len(be_words),
            sorted(cached_filtered),
        )

    # Phase 2: Embed only translations that don't have embeddings yet
    n_cached = len(embeddings)
    n_to_embed = len(translations) - n_cached

    if n_to_embed > 0:
        translations_to_embed = translations[n_cached:]
        print(
            f"\n🔢 Phase 2: Generating embeddings for {n_to_embed:,} new translations "
            f"(reusing {n_cached:,} cached)..."
        )
        new_embeddings: list[list[float]] = []
        progress = tqdm(total=n_to_embed, unit="word", desc="Embed")
        for i in range(0, len(translations_to_embed), EMBEDDING_BATCH_SIZE):
            batch = translations_to_embed[i : i + EMBEDDING_BATCH_SIZE]
            batch_embeddings = generate_embedding_batch(session, api_key, batch)
            new_embeddings.extend(batch_embeddings)
            progress.update(len(batch))
        progress.close()

        embeddings.extend(l2_normalize(new_embeddings))

    # Final checkpoint
    save_checkpoint(
        be_words,
        translations,
        embeddings,
        len(be_words),
        sorted(cached_filtered),
    )

    return (
        be_words,
        translations,
        embeddings,
        grammardb_filtered,
        sorted(cached_filtered),
    )


# ---------------------------------------------------------------------------
# Multi-temperature pipeline
# ---------------------------------------------------------------------------


def run_multi_temperature(
    session: requests.Session,
    api_key: str,
    words_to_use: list[str],
    temperatures: list[float],
    definitions: dict[str, dict[str, str]] | None = None,
) -> tuple[list[str], list[str], list[list[float]]]:
    """Run translation at multiple temperatures, embed unique translations, average per word.

    Returns (be_words, primary_translations, averaged_embeddings).
    """
    print(f"\n🌡️  Multi-temperature mode: {temperatures}")
    n_words = len(words_to_use)

    # Collect translations per word across all passes
    # word_translations[i] = set of unique translations for words_to_use[i]
    word_translations: list[set[str]] = [set() for _ in range(n_words)]

    for temp_idx, temp in enumerate(temperatures):
        print(
            f"\n--- Temperature pass {temp_idx + 1}/{len(temperatures)}: T={temp} ---"
        )

        progress = tqdm(total=n_words, unit="word", desc=f"T={temp}")
        all_translations = translate_words(
            session, api_key, words_to_use, temp, definitions, progress
        )
        progress.close()

        # Collect unique translations per word
        for i, trans in enumerate(all_translations):
            if trans != "__filtered__":
                word_translations[i].add(trans)

    # Build global dedup list for embedding
    all_unique_translations: list[str] = sorted(
        {t for ts in word_translations for t in ts}
    )
    print(
        f"\n📊 Unique translations across all passes: {len(all_unique_translations):,}"
    )

    # Build lookup: translation → index in all_unique_translations
    trans_to_idx: dict[str, int] = {t: i for i, t in enumerate(all_unique_translations)}

    # Embed all unique translations
    print(
        f"\n🔢 Generating embeddings for {len(all_unique_translations):,} unique translations..."
    )
    all_embeddings_list = generate_embeddings(session, api_key, all_unique_translations)
    all_embeddings_arr = np.array(all_embeddings_list, dtype=np.float32)

    # Average embeddings per word
    print("\n📐 Averaging embeddings per word...")
    be_words: list[str] = []
    primary_translations: list[str] = []
    final_embeddings: list[list[float]] = []

    for i in range(n_words):
        unique_trans = word_translations[i]
        if not unique_trans:
            # All passes filtered this word — skip
            continue

        be_words.append(words_to_use[i])
        # Primary translation: first alphabetically (deterministic)
        primary = sorted(unique_trans)[0]
        primary_translations.append(primary)

        # Average embeddings of all unique translations for this word
        indices = [trans_to_idx[t] for t in unique_trans]
        avg_emb = all_embeddings_arr[indices].mean(axis=0)
        # L2-normalize the average
        norm = np.linalg.norm(avg_emb)
        if norm > 0:
            avg_emb = avg_emb / norm
        final_embeddings.append(avg_emb.tolist())

    return be_words, primary_translations, final_embeddings


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="BE → EN → Gemini Embedding pipeline")
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Process only the first N words (for testing)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print configuration and exit without calling APIs",
    )
    parser.add_argument(
        "--definitions",
        type=str,
        default=None,
        help="Path to definitions.json — uses dictionary context for disambiguation",
    )
    parser.add_argument(
        "--temperatures",
        type=str,
        default=None,
        help="Comma-separated temperatures for multi-pass translation (e.g. '0,0.3,0.7')",
    )
    parser.add_argument(
        "--translations",
        type=str,
        default=None,
        help='Path to JSON with manual BE→EN translations (e.g. {"кампутар": "computer"})',
    )
    parser.add_argument(
        "--force-overrides",
        action="store_true",
        help="Force re-processing of words present in the manual translations file",
    )
    parser.add_argument(
        "--no-grammardb-filter",
        action="store_true",
        help="Disable grammardb proper noun pre-filter (enabled by default when grammardb exists)",
    )
    args = parser.parse_args()

    print("🚀 Gemini Translation + Embedding Pipeline")
    print("   BE → EN (Gemini Flash Thinking) → Embeddings (gemini-embedding-001)")
    print("=" * 70)

    api_key = os.environ.get("POBACH_GEMINI_API_KEY")

    # Load definitions if provided
    definitions: dict[str, dict[str, str]] | None = None
    if args.definitions:
        if not os.path.exists(args.definitions):
            print(f"❌ Definitions file not found: {args.definitions}")
            sys.exit(1)
        with open(args.definitions, "r", encoding="utf-8") as f:
            raw_definitions = json.load(f)
        if not isinstance(raw_definitions, dict):
            print("❌ Definitions file must contain a JSON object")
            sys.exit(1)
        definitions = {}
        for raw_word, entry in raw_definitions.items():
            if not isinstance(raw_word, str) or not isinstance(entry, dict):
                print("❌ Definitions must map word strings to definition objects")
                sys.exit(1)
            word = normalize_headword(raw_word)
            if word in definitions:
                print(
                    f"❌ Definitions contain duplicate normalized word: {word}"
                )
                sys.exit(1)
            definitions[word] = entry
        print(f"📚 Loaded {len(definitions):,} definitions from {args.definitions}")

    # Load manual translation overrides
    translation_overrides: dict[str, str] | None = None
    if args.translations:
        if not os.path.exists(args.translations):
            print(f"❌ Translations file not found: {args.translations}")
            sys.exit(1)
        with open(args.translations, "r", encoding="utf-8") as f:
            raw_overrides = json.load(f)
        if not isinstance(raw_overrides, dict) or not all(
            isinstance(key, str) and isinstance(value, str)
            for key, value in raw_overrides.items()
        ):
            print("❌ Translations file must map word strings to translation strings")
            sys.exit(1)
        translation_overrides = {
            normalize_headword(key): value.lower()
            for key, value in raw_overrides.items()
        }
        if len(translation_overrides) != len(raw_overrides):
            print("❌ Translations contain duplicate normalized words")
            sys.exit(1)
        print(f"📋 Loaded {len(translation_overrides):,} manual translations from {args.translations}")

    # Parse temperatures
    temperatures: list[float] | None = None
    if args.temperatures:
        temperatures = [float(t.strip()) for t in args.temperatures.split(",")]
        print(f"🌡️  Multi-temperature: {temperatures}")

    # Load vocabulary
    if definitions is not None:
        # When --definitions is provided, vocabulary comes from definitions keys
        all_words = sorted(definitions.keys())
        vocab_source = args.definitions
    else:
        vocab_path = PATHS["vocabulary"]
        if not os.path.exists(vocab_path):
            print(f"❌ Vocabulary file not found: {vocab_path}")
            sys.exit(1)
        with open(vocab_path, "r", encoding="utf-8") as f:
            raw_words = json.load(f)
        if not isinstance(raw_words, list) or not all(
            isinstance(word, str) for word in raw_words
        ):
            print("❌ Vocabulary file must contain a JSON array of strings")
            sys.exit(1)
        all_words = list(
            dict.fromkeys(
                normalized
                for word in raw_words
                if (normalized := normalize_headword(word))
            )
        )
        if len(all_words) != len(raw_words):
            print(
                f"⚠️  Vocabulary normalization removed "
                f"{len(raw_words) - len(all_words):,} empty/duplicate entries"
            )
        vocab_source = vocab_path

    print(f"📖 Loaded {len(all_words):,} words from {vocab_source}")

    # Load proper nouns from grammardb for pre-filtering
    proper_nouns: set[str] | None = None
    common_nouns: set[str] | None = None
    toponym_adjectives: set[str] | None = None
    slouniki_words: set[str] | None = None
    if not args.no_grammardb_filter:
        db_path = PATHS["grammar_db"]
        if os.path.exists(db_path):
            proper_nouns, common_nouns, toponym_adjectives, slouniki_words = (
                load_proper_nouns(db_path)
            )
            print(
                f"🚫 Grammardb filter: {len(proper_nouns):,} NP nouns / "
                f"{len(toponym_adjectives):,} toponym adjectives / "
                f"{len(common_nouns):,} common words / "
                f"{len(slouniki_words):,} slouniki headwords"
            )
        else:
            print(f"⚠️  Grammardb not found at {db_path}, skipping proper noun filter")

    words_to_use = all_words[: args.limit] if args.limit else all_words
    if args.limit:
        print(f"⚠️  Test mode: --limit={args.limit}")

    # Cost estimates
    avg_tokens_per_word = 2  # ~7 chars / 4
    n_passes = len(temperatures) if temperatures else 1
    trans_tokens = int(len(words_to_use) * avg_tokens_per_word * 2.5 * n_passes)
    emb_tokens = int(len(words_to_use) * avg_tokens_per_word)
    emb_cost = emb_tokens / 1_000_000 * 0.15

    print(f"\n💰 Cost estimate:")
    print(f"   Translation (Gemini Flash): ~free during preview")
    print(f"   Embeddings (gemini-embedding-001): ~${emb_cost:.3f}")
    print(f"   Estimated tokens: ~{trans_tokens + emb_tokens:,}")
    if n_passes > 1:
        print(f"   Translation passes: {n_passes}")

    if args.dry_run:
        print("\n🏁 Dry run — exiting.")
        return

    if not api_key:
        print("❌ POBACH_GEMINI_API_KEY environment variable not set")
        print("   export POBACH_GEMINI_API_KEY=your_key_here")
        sys.exit(1)

    session = requests.Session()

    # Run the appropriate pipeline
    grammardb_filtered: list[str] = []
    if temperatures and len(temperatures) > 1:
        be_words, translations, embeddings = run_multi_temperature(
            session, api_key, words_to_use, temperatures, definitions
        )
    else:
        temp = temperatures[0] if temperatures else 0
        (
            be_words,
            translations,
            embeddings,
            grammardb_filtered,
            cached_filtered,
        ) = run_single_pass(
            session,
            api_key,
            words_to_use,
            temp,
            definitions,
            translation_overrides,
            args.force_overrides,
            proper_nouns,
            common_nouns,
            toponym_adjectives,
            slouniki_words,
            prune_missing=not bool(args.limit),
        )

    # Filter __FILTERED__ entries (only for single-pass; multi-temp already filters)
    if not (temperatures and len(temperatures) > 1):
        print("\n🔍 Filtering results...")
        filtered_be: list[str] = []
        filtered_trans: list[str] = []
        filtered_emb: list[list[float]] = []
        removed_words_set = set(cached_filtered)

        for idx in range(len(be_words)):
            if translations[idx] != "__filtered__":
                filtered_be.append(be_words[idx])
                filtered_trans.append(translations[idx])
                filtered_emb.append(embeddings[idx])
            else:
                removed_words_set.add(be_words[idx])

        removed_words = sorted(removed_words_set)

        if grammardb_filtered:
            print(f"   Grammardb proper nouns removed: {len(grammardb_filtered)}")
        print(f"   Filtered out (LLM): {len(removed_words) - len(grammardb_filtered)} words")
        print(f"   Final vocabulary: {len(filtered_be)} words")
    else:
        # Multi-temp already excluded filtered words
        filtered_be = be_words
        filtered_trans = translations
        filtered_emb = embeddings
        removed_words = [w for w in words_to_use if w not in set(filtered_be)]
        print(f"\n🔍 Multi-temperature filtering:")
        print(f"   Filtered out: {len(removed_words)} words")
        print(f"   Final vocabulary: {len(filtered_be)} words")

    # Verify normalization
    arr = np.array(filtered_emb, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1)
    bad = int(np.sum(np.abs(norms - 1.0) > 0.001))
    if bad:
        print(f"   ⚠️  {bad} embeddings are not properly normalized")
    else:
        print("   ✅ All embeddings are L2-normalized")

    # Save final outputs
    print(f"\n💾 Saving results to {PATHS['output_dir']}...")
    os.makedirs(PATHS["output_dir"], exist_ok=True)

    with open(
        os.path.join(PATHS["output_dir"], "words.json"), "w", encoding="utf-8"
    ) as f:
        json.dump(filtered_be, f, ensure_ascii=False, indent=2)

    with open(
        os.path.join(PATHS["output_dir"], "translations.json"), "w", encoding="utf-8"
    ) as f:
        json.dump(filtered_trans, f, ensure_ascii=False, indent=2)

    with open(
        os.path.join(PATHS["output_dir"], "filtered_words.json"), "w", encoding="utf-8"
    ) as f:
        json.dump(removed_words, f, ensure_ascii=False, indent=2)

    # Binary embeddings
    emb_array = np.array(filtered_emb, dtype=np.float32)
    emb_array.tofile(os.path.join(PATHS["output_dir"], "embeddings_768.bin"))

    # Mapping for verification
    mapping = [
        {"be": filtered_be[i], "en": filtered_trans[i]} for i in range(len(filtered_be))
    ]
    with open(
        os.path.join(PATHS["output_dir"], "mapping.json"), "w", encoding="utf-8"
    ) as f:
        json.dump(mapping, f, ensure_ascii=False, indent=2)

    # The final output is now durable; future incremental runs can load it directly.
    for checkpoint_name in ("checkpoint.json", "embeddings.bin"):
        checkpoint_path = os.path.join(PATHS["checkpoint_dir"], checkpoint_name)
        if os.path.exists(checkpoint_path):
            os.remove(checkpoint_path)

    print("\n✅ SUCCESS!")
    print(f"   Original vocabulary: {len(all_words):,} words")
    print(f"   Processed: {len(words_to_use):,} words")
    print(f"   Final vocabulary: {len(filtered_be):,} words")
    print(f"   Filtered out total: {len(removed_words)} words")
    if grammardb_filtered:
        print(f"     — grammardb proper nouns: {len(grammardb_filtered)}")
        print(f"     — LLM filter: {len(removed_words) - len(grammardb_filtered)}")
    print(f"   Output directory: {PATHS['output_dir']}")


if __name__ == "__main__":
    main()
