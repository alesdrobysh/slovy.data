# 🧮 slovy.data

**Data pipelines powering [slovy.games](https://slovy.games)** — daily Belarusian word games.

![Python](https://img.shields.io/badge/python-3.13-blue?logo=python&logoColor=white)
![Games](https://img.shields.io/badge/games-Побач_·_Валошка-green)
![Data](https://img.shields.io/badge/words-86%2C770_×_384d-orange)

Every word list, embedding, target pool and puzzle the games serve is born here.

| 🎮 Game | 📦 Versioned data | ⚙️ Pipeline |
| --- | --- | --- |
| **Побач** — guess a word by semantic closeness | `pobach/data/` — `vectors.bin` · `words.json` · `targets.json` | BE→EN translation (Gemini Flash) + English embeddings (`gemini-embedding-001`) → PCA → Int8; LLM-curated target pool |
| **Валошка** — spelling bee | `valoshka/data/` — `puzzles.json` (365 daily puzzles) | Klyshka headwords + GrammarDB inflections → vectorized puzzle search; curated forbidden-word list |

## 🚀 Quickstart

```bash
git clone --recurse-submodules <this-repo> && cd slovy.data
make setup          # venv + deps + slouniki submodule
make validate       # sanity-check the versioned data
make check WORD=клон  # see it work: semantic neighbors, no API key needed
```

The repo ships with current data and all caches — **it works offline out of the box**.
An API key is only needed to *regenerate*: `export POBACH_GEMINI_API_KEY=…` (see `.env.example`).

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
  └── data/        word lists (wiki_10k.*, forbidden_words.txt, …); SQLite gitignored
📁 sources/
  ├── slouniki/    git submodule → verbumby/slouniki (22 Belarusian dictionaries)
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
make publish    # 3. refresh pobach/data + valoshka/data and validate them
```

Adding one word: append it to `output/ultimate_build/words.json`, then `make embed compress publish`.

### Валошка

```bash
make puzzles    # generate → output/spelling_bee/puzzles.json
make publish    # refresh valoshka/data/puzzles.json and validate
```

### Deploying to the game

Deliberately manual (data changes affect player epochs):

```bash
cp pobach/data/* ../slovy.games/src/data/
cp valoshka/data/puzzles.json ../slovy.games/src/games/valoshka/data/
```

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

The built `vocabulary/data/grammardb.sqlite3` is cached locally — the XML release is only needed for a from-scratch rebuild.

## ⚠️ Known follow-ups

> **Forbidden-word list needs a curation pass.** The 2026-06-24 expansion of
> `vocabulary/data/forbidden_words.txt` (+2,504 words) banned common words by mistake —
> `клон`, `палоннік`, `ікона`. Review before the next Valoshka rollout.

> **Deployed game data is older than this snapshot** (target pool 1,394 vs 337 words,
> older puzzles). Rolling this data out is a separate, deliberate deployment.
