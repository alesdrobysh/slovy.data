# slovy.data

Data pipelines powering [slovy.games](https://slovy.games) — daily Belarusian word games.

This repo generates all game data:

| Game | Published data (versioned in git) | Pipeline |
| --- | --- | --- |
| **Побач** (semantic word guessing) | `pobach/data/{vectors.bin, words.json, targets.json}` | BE→EN translation (Gemini Flash) + English embeddings (`gemini-embedding-001`), PCA + Int8 quantization, LLM-curated target pool |
| **Валошка** (spelling bee) | `valoshka/data/puzzles.json` | Puzzle generation from Klyshka headwords + GrammarDB inflections, curated forbidden-word list |

## Layout

```
pobach/
  scripts/        # embeddings, compression, target selection, analysis
  data/           # VERSIONED final artifacts → copied to slovy.games/src/data/
valoshka/
  scripts/        # puzzle generation + forbidden-word discovery
  data/           # VERSIONED puzzles.json → copied to slovy.games/src/games/valoshka/data/
vocabulary/
  scripts/        # shared source processing (dictionaries, GrammarDB → SQLite)
  data/           # tracked word lists (wiki_10k.*, forbidden_words.txt, …); SQLite DBs are gitignored
sources/
  slouniki/       # git submodule → github.com/verbumby/slouniki (Belarusian dictionaries)
  grammardb/      # external GrammarDB release (gitignored, see below)
cli/              # playground CLI game for testing embeddings
output/           # gitignored intermediate artifacts (embedding caches, build dirs)
```

## Setup

```bash
git clone --recurse-submodules <this-repo>
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
export POBACH_GEMINI_API_KEY=your_key_here   # for translation / LLM steps
```

### GrammarDB (external download)

`convert_grammardb_to_sqlite.py` expects a GrammarDB XML release (files `A1.xml`, `N1.xml`, …) at `sources/grammardb/`. Download a release from [github.com/Belarus/GrammarDB](https://github.com/Belarus/GrammarDB) and place it there, e.g.:

```bash
ln -s ~/Downloads/RELEASE-202601 sources/grammardb
```

The generated `vocabulary/data/grammardb.sqlite3` is gitignored but cached locally — you only need the XML release to rebuild it from scratch.

## Pipelines

### Pobach (run from repo root)

```bash
# 0. One-time: build SQLite DBs from sources
python3 vocabulary/scripts/convert_grammardb_to_sqlite.py
python3 vocabulary/scripts/convert_html_dictionary.py

# 1. BE→EN translations + embeddings (768d) — incremental, only new words hit the API
python3 pobach/scripts/generate_gemini_translated_embeddings.py

# 2. PCA → L2 norm → float jitter → Int8 quantization (local, no API cost)
python3 pobach/scripts/compress_gemini_embeddings.py 384

# 3. Publish: copy current output into the versioned data dir
cp output/gemini_translated_compressed/384d/vectors.bin output/gemini_translated_compressed/384d/words.json pobach/data/
cp output/ultimate_build/targets.json pobach/data/

# 4. Deploy to the game (manual)
cp pobach/data/* ../slovy.games/src/data/
```

Verify quality: `python3 pobach/scripts/check_neighbors.py <word>`

### Valoshka (run from repo root)

```bash
# 1. Generate puzzles → output/spelling_bee/puzzles.json
python3 valoshka/scripts/generate_spelling_bee.py

# 2. Publish + deploy (manual)
cp output/spelling_bee/puzzles.json valoshka/data/
cp valoshka/data/puzzles.json ../slovy.games/src/games/valoshka/data/
```

## Data formats

- `vectors.bin`: Int8Array, 384 dims per word, row order matches `words.json`
- `words.json`: `["word1", "word2", ...]`
- `targets.json`: `{history: {day: word}, pool: [...]}`
- `puzzles.json`: `[{date, center, outer: [...], answers: [...]}, ...]`

## Known follow-ups

- The 2026-06-24 expansion of `vocabulary/data/forbidden_words.txt` (+2,504 words) contains false positives — common words like `клон`, `палоннік`, `ікона` were banned and dropped from regenerated Valoshka puzzles. The list needs a curation pass before the next puzzle rollout.
- The data currently deployed at slovy.games predates this repo's snapshot (older target pool of 1,394 words, older puzzles). Rolling out the versioned data here is a deliberate, separate step.
