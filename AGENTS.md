# AGENTS.md - slovy.data

Data pipelines for the Belarusian word games at [slovy.games](https://slovy.games) (Pobach, Valoshka). Migrated from the archived `pobach-pipeline` repo on 2026-07-20.

## Approach

**BE→EN translation (Gemini Flash) + English embeddings (gemini-embedding-001)** — best results for Belarusian since multilingual models underrepresent it. Known artifact: English homonyms cause false proximity. ~48% of words share identical raw embeddings (morphological variants → same EN translation) — resolved by float-space jitter before quantization.

## Structure

```
pobach/
  scripts/
    generate_gemini_translated_embeddings.py  # Step 1: BE→EN→embeddings
    compress_gemini_embeddings.py             # Step 2: PCA + Int8 quantization
    generate_targets.py / refine_targets.py / filter_targets_llm.py  # Target pool
    clean_dictionary_llm.py / filter_proper_nouns.py                 # Vocabulary curation
    generate_umap_coords.py                   # 2D UMAP coords (coords.bin)
    check_neighbors.py / get_top_100.py       # Semantic neighbor checking
  data/            # VERSIONED artifacts: vectors.bin, words.json, targets.json
valoshka/
  scripts/
    generate_spelling_bee.py                  # Puzzle generation
    find_spelling_bee_forbidden.py            # Dictionary-marker-based bans
    find_forbidden_candidates.py              # GrammarDB-pattern-based ban candidates
  data/            # VERSIONED artifacts: puzzles.json
vocabulary/
  scripts/
    parse_slouniki.py                         # BRS + Beldeu → vocabulary + definitions
    parse_xml_vocabulary.py                   # XML vocabulary parsing
    convert_grammardb_to_sqlite.py            # GrammarDB XML → SQLite
    convert_html_dictionary.py                # Klyshka HTML → SQLite
  data/            # tracked word lists; *.sqlite3 gitignored
sources/
  slouniki/        # git submodule (verbumby/slouniki)
  grammardb/       # external release, gitignored (see README)
cli/               # playground CLI game
output/            # gitignored intermediates (embedding caches!)
```

## Setup

```bash
python3 -m venv venv && source venv/bin/activate && pip install -r requirements.txt
export POBACH_GEMINI_API_KEY=your_key_here
```

GrammarDB release must be present at `sources/grammardb/` (see README.md).

## Pipeline

**Step 1** — translate + embed:
```bash
python3 pobach/scripts/generate_gemini_translated_embeddings.py
# With manual translation overrides (skip API call):
python3 pobach/scripts/generate_gemini_translated_embeddings.py --translations my_translations.json
```
Incremental: only processes new words. Cache in `output/gemini_translated/`.

**Step 2** — compress to Int8:
```bash
python3 pobach/scripts/compress_gemini_embeddings.py 384
```
PCA → L2 norm → float jitter (ε=0.008) → Int8 quantize → tie-break. Must reprocess all (PCA is global), but no API cost.

**Step 3** — publish + sync manually:
```bash
cp output/gemini_translated_compressed/384d/{vectors.bin,words.json} pobach/data/
cp output/ultimate_build/targets.json pobach/data/
cp pobach/data/* ../slovy.games/src/data/
```

## Adding a Word

1. Add to `output/ultimate_build/words.json`
2. Run Step 1 (incremental — only new words call API)
3. Run Step 2 (local, no cost)
4. Publish (Step 3) and copy to `../slovy.games/src/data/`
5. Verify: `python3 pobach/scripts/check_neighbors.py <word>`

## Data Formats

- `pobach/data/vectors.bin`: Int8Array, 384d per word, loaded via `new Int8Array(await fs.readFile('vectors.bin'))`
- `pobach/data/words.json`: `["word1", "word2", ...]` — index matches vector order
- `pobach/data/targets.json`: `{history: {"0": "word", ...}, pool: [...]}`
- `valoshka/data/puzzles.json`: `[{date, center, outer, answers}, ...]`

## Critical Notes

- Always use the Python virtual environment: `source venv/bin/activate` before running any pipeline commands
- All words must use same pipeline (embedding model consistency)
- Word normalization: lowercase + apostrophe normalization before embedding
- Float jitter is seeded per word index (`JITTER_SEED + idx`) — deterministic
- Pool size determines LCG modulus in the game (auto-optimized)
- Run scripts from the repo root — several use CWD-relative paths
- `output/gemini_translated/` is the API-expensive embedding cache — never delete it
- ⚠️ `vocabulary/data/forbidden_words.txt` (2026-06-24 expansion) has known false positives (`клон`, `палоннік`, `ікона`) — needs a curation pass before regenerating Valoshka puzzles for deployment
