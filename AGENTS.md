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
    generate_targets.py                       # Scored target candidates
    generate_umap_coords.py                   # 2D UMAP coords (coords.bin)
    check_neighbors.py                        # Semantic neighbor checking
  data/            # VERSIONED artifacts: vectors.bin, words.json, targets.json
valoshka/
  scripts/
    generate_spelling_bee.py                  # Puzzle generation
    find_forbidden_candidates.py              # GrammarDB-pattern-based ban candidates
  data/            # VERSIONED artifacts: puzzles.json
vocabulary/
  scripts/
    parse_slouniki.py                         # BRS + Beldeu → vocabulary + definitions
    convert_grammardb_to_sqlite.py            # GrammarDB XML → SQLite
    convert_html_dictionary.py                # tsblm2022 HTML → SQLite
  data/            # curated word lists; *.sqlite3 and generated reports gitignored
sources/
  slouniki/        # git submodule (verbumby/slouniki), sparse-checked-out to
                   # the 3 dictionaries actually used: brs, beldeu, tsblm2022
                   # (widen with `git -C sources/slouniki sparse-checkout set <dirs...>`)
  grammardb/       # external release, gitignored (see README)
cli/               # playground CLI game
tools/             # validate_data.py — data integrity checks
output/            # gitignored intermediates (embedding caches!)
```

## Setup

```bash
make setup                                # venv + deps + slouniki submodule
export POBACH_GEMINI_API_KEY=your_key_here
```

GrammarDB release must be present at `sources/grammardb/` (see README.md).
The `venv` already exists in this checkout — all `make` targets use it automatically.

## Pipeline

Prefer the Makefile (`make` lists all targets); it invokes the venv python directly.
Raw equivalents shown for reference.

**Step 1** — translate + embed (`make embed`):
```bash
venv/bin/python pobach/scripts/generate_gemini_translated_embeddings.py
# With manual translation overrides (skip API call): --translations my_translations.json
```
Incremental: only processes new words. Cache in `output/gemini_translated/`.

**Step 2** — compress to Int8 (`make compress DIMS=384`):
PCA → L2 norm → float jitter (ε=0.008) → Int8 quantize → tie-break. Must reprocess all (PCA is global), but no API cost.

**Target curation** (`make targets`) scores candidates under
`output/target_generation/`. Updating `output/ultimate_build/targets.json`
from those scores is intentionally manual: preserve `history`, and treat a pool
change as an epoch-sensitive deploy.

**Step 3** — publish + validate (`make publish`):
copies `output/…/{vectors.bin,words.json,targets.json}` → `pobach/data/` and
`output/spelling_bee/puzzles.json` → `valoshka/data/`, then runs `tools/validate_data.py`.

**Step 4** — deploy manually:
```bash
make verify-game                    # compare with the current game checkout
make deploy GAME_DIR=../slovy.games # copy after an intentional regeneration
```
⚠️ Побач's daily word is chosen by an LCG keyed on **target pool size**
(`game-service.ts`); both games number days from an epoch date (`GAME_EPOCHS`
in `../slovy.games/src/shared/config.ts`). If this regen changed the pool
size/composition or puzzle set enough to shift day-index → word/puzzle
mapping, bump `POBACH_EPOCH_DATE`/`VALOSHKA_EPOCH_DATE` in the same deploy —
otherwise already-played days can retroactively reshuffle for players.

## Adding a Word

1. Add to `output/ultimate_build/words.json`
2. `make embed` (incremental — only new words call API)
3. `make compress` (local, no cost)
4. `make publish` + manual copy to `../slovy.games` (Step 4)
5. Verify: `make check WORD=<word>`

## Data Formats

- `pobach/data/vectors.bin`: Int8Array, 384d per word, loaded via `new Int8Array(await fs.readFile('vectors.bin'))`
- `pobach/data/words.json`: `["word1", "word2", ...]` — index matches vector order
- `pobach/data/targets.json`: `{history: {"0": "word", ...}, pool: [...]}`
- `valoshka/data/puzzles.json`: `[{date, center, outer, answers}, ...]`

## Critical Notes

- Use `make` targets (they run `venv/bin/python` directly) or activate the venv first
- All words must use same pipeline (embedding model consistency)
- Word normalization: lowercase + apostrophe normalization before embedding
- Float jitter is seeded per word index (`JITTER_SEED + idx`) — deterministic
- Pool size determines LCG modulus in the game (auto-optimized)
- Run scripts from the repo root — several use CWD-relative paths
- `output/gemini_translated/` is the API-expensive embedding cache — never delete it
- Published artifacts must remain byte-identical to the consumer checkout until
  an intentional deploy; run `make verify-game` before publishing the repository
