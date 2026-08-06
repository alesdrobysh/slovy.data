# 🧮 slovy.data

**Data pipelines powering [slovy.games](https://slovy.games)** — daily Belarusian word games.

Every word list, embedding, target pool and puzzle the games serve is born here.

| 🎮 Game | 📦 Versioned data | ⚙️ Pipeline |
| --- | --- | --- |
| **Побач** — guess a word by semantic closeness | `pobach/data/` — `vectors.bin` · `words.json` · `targets.json` | BE→EN translation (Gemini Flash) + English embeddings (`gemini-embedding-001`) → PCA → Int8; LLM-curated target pool |
| **Валошка** — spelling bee | `valoshka/data/` — `puzzles.json` (365 daily puzzles) | tsblm2022 headwords → vectorized puzzle search; curated forbidden-word list |

## 🚀 Quickstart

```bash
git clone --recurse-submodules <this-repo> && cd slovy.data
make setup          # venv + deps + slouniki submodule
make test           # pipeline regression tests
make validate       # sanity-check the versioned data
make check WORD=клон  # see it work: semantic neighbors, no API key needed
```

The repo ships with the current deployable data — **validation and the CLI work
offline out of the box**. Regeneration uses local, gitignored caches under
`output/`; an API key is needed only when adding embeddings or running LLM
curation (`export POBACH_GEMINI_API_KEY=…`, see `.env.example`).

## 🗺️ Repo map

```
📁 pobach/
  ├── scripts/     embeddings · compression · target selection · analysis
  └── data/        ⭐ VERSIONED artifacts → copied to slovy.games/src/data/
📁 valoshka/
  ├── scripts/     puzzle generation · forbidden-word discovery
  └── data/        ⭐ VERSIONED puzzles.json → copied to slovy.games/.../valoshka/data/
📁 vocabulary/
  ├── scripts/     dictionaries + GrammarDB → SQLite converters & parsers
  └── data/        curated word lists; generated SQLite databases are gitignored
📁 sources/
  ├── slouniki/    git submodule → verbumby/slouniki, sparse-checked-out to the
  │                3 dictionaries actually used (brs, beldeu, tsblm2022); widen with
  │                `git -C sources/slouniki sparse-checkout set <dirs...>` if you need more
  └── grammardb/   external GrammarDB release (gitignored — see below)
📁 cli/            playground CLI game for poking the embeddings
📁 tools/          validate_data.py (mirrors the game's build-time checks)
📁 output/         gitignored intermediates — incl. the 💰 API-expensive embedding cache
```

## ⚙️ Pipelines

Everything is a `make` target; the repo venv is used automatically — no activation needed.

### Побач

```bash
make db         # one-time: build SQLite DBs from sources/ (needs sources/grammardb)
make embed      # 1. BE→EN translate + embed new words (incremental; needs API key)
make compress   # 2. PCA → L2 norm → float jitter → Int8 (DIMS=384, local, no cost)
make targets    # score target candidates with Gemini (incremental; needs API key)
make publish    # refresh both games' versioned data and validate everything
make verify-game  # prove the published files match ../slovy.games byte-for-byte
```

Adding one word: append it to `output/ultimate_build/words.json`, then `make embed compress publish`.

`make targets` produces scored candidates under `output/target_generation/`.
The publishable `output/ultimate_build/targets.json` remains an intentional
curation boundary because changing its pool changes the daily-word sequence;
preserve its `history` object when updating the pool.

### Валошка

```bash
make puzzles    # generate from tsblm2022 → output/spelling_bee/puzzles.json
make publish    # refresh both games' versioned data and validate everything
```

Puzzle generation defaults to the current Valoshka epoch, `2026-07-10`.

### Deploying to the game

Deployment is a separate, explicit command because data changes affect player
epochs:

```bash
make verify-game                    # current snapshot already matches the game
make deploy GAME_DIR=../slovy.games # after an intentional regeneration
```

⚠️ Побач picks the daily word via an LCG keyed on **target pool size**
(`../slovy.games/src/games/pobach/lib/game-service.ts`), and both games number
days from an epoch date (`GAME_EPOCHS` in
`../slovy.games/src/shared/config.ts`). If the regen changes the pool size/
composition or the puzzle set in a way that would shift what day index N
mapped to, bump the matching `POBACH_EPOCH_DATE`/`VALOSHKA_EPOCH_DATE` as part
of this deploy — otherwise players who already played day N could see it
retroactively reshuffled.

## 📄 Data formats

| File | Format |
| --- | --- |
| `pobach/data/vectors.bin` | `Int8Array`, 384 dims/word, row order matches `words.json` |
| `pobach/data/words.json` | `["word1", "word2", …]` |
| `pobach/data/targets.json` | `{history: {day: word}, pool: […]}` |
| `valoshka/data/puzzles.json` | `[{date, center, outer: [6], answers: […]}, …]` |

## 🧰 GrammarDB (external download)

`make db` expects a GrammarDB XML release (`A1.xml`, `N1.xml`, …) at `sources/grammardb/`.
Grab one from [github.com/Belarus/GrammarDB](https://github.com/Belarus/GrammarDB), e.g.:

```bash
ln -s ~/Downloads/RELEASE-202601 sources/grammardb
```

The built `vocabulary/data/grammardb.sqlite3` is cached locally — the XML
release is only needed for a from-scratch rebuild. Database converters build
and integrity-check a temporary database before atomically replacing a cache.

## 🧹 Generated and local-only files

Large or reproducible files are intentionally excluded from Git:

- `output/` — pipeline intermediates and the API-expensive embedding cache
- `venv/` — local Python environment
- `vocabulary/data/*.sqlite3*` — generated dictionary databases
- `sources/grammardb` — external GrammarDB release

Do not delete `output/gemini_translated/` in a working pipeline checkout: it is
the incremental cache that prevents paying to embed unchanged words again.

The versioned artifacts in this repository are byte-identical to the current
files in `../slovy.games`; `make verify-game` enforces that invariant locally.
