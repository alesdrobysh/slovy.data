# 🧮 slovy.data

**Data pipelines powering [slovy.games](https://slovy.games)** — daily Belarusian word games.

This repository contains the pipelines and the data files that ship with Побач and Валошка.

| 🎮 Game | 📦 Versioned data | ⚙️ Pipeline |
| --- | --- | --- |
| **Побач** — guess a word by semantic closeness | `pobach/data/` — `vectors.bin` · `words.json` · `targets.json` | BE→EN translation (Gemini Flash) + English embeddings (`gemini-embedding-001`) → PCA → Int8; LLM-curated target pool |
| **Валошка** — spelling bee | `valoshka/data/` — `puzzles.json` (365 daily puzzles) | tsblm2022 headwords → vectorized puzzle search; curated forbidden-word list |

## 🚀 Quickstart

```bash
git clone https://github.com/alesdrobysh/slovy.data.git
cd slovy.data
make setup          # venv + deps + slouniki submodule
make test           # pipeline regression tests
make validate       # sanity-check the versioned data
make check WORD=клон  # see it work: semantic neighbors, no API key needed
```

Run commands from the repository root. After setup, the checks above work
offline without a Gemini key or a GrammarDB download. To play a round with
Node.js, run `node cli/game.js сонца` and type `exit` to quit. See the
[CLI guide](cli/README.md) for ranks and custom data directories.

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

Run `make` to list the available targets. They use `venv/bin/python` automatically.

### Побач

**Before regenerating embeddings**, restore the working vocabulary at
`output/ultimate_build/words.json` and the cache at `output/gemini_translated/`
from your pipeline checkout. Git excludes both. The published word list
contains only words that passed filtering. Without a cache, `make embed`
can incur API costs for the entire vocabulary.

Set `POBACH_GEMINI_API_KEY` in your shell for `make embed` and `make targets`
(see [.env.example](.env.example)). To add a word, append it to the working
vocabulary. To correct a translation, edit
[`pobach/translation_overrides.json`](pobach/translation_overrides.json).
Use a phrase that distinguishes meanings when English words overlap. For
example, these entries keep two senses of “well” separate.

```json
{
  "добра": "well successfully or in a good manner",
  "калодзеж": "deep water well dug into the ground"
}
```

`make embed` loads the overrides automatically. A changed override skips
automatic translation and requests a new embedding. Unchanged rows reuse
the cache. Compression runs locally over the full vocabulary because PCA
depends on all rows.

```bash
make embed
make compress    # PCA → L2 normalization → seeded jitter → Int8, 384 dimensions
node cli/game.js --data=output/gemini_translated_compressed/384d калодзеж
```

#### Selecting daily targets

Build the [dictionary databases](#grammar-databases) with `make db`, then run
`make targets` against the compressed 384-dimensional data. Review
`output/target_generation/approved_targets.json` and manually update
`output/ultimate_build/targets.json`. Start from the published
[`targets.json`](pobach/data/targets.json) if you have no working copy.

Побач reads contiguous day indexes from `history`, then plays `pool` in order.
Before shuffling future words, move all played entries through the current
Minsk day from the front of `pool` into `history`. Keep historical words
out of the future pool and leave the epoch unchanged to preserve the schedule.

### Валошка

`make puzzles` generates `output/spelling_bee/puzzles.json` starting on
`2026-07-10`. It reuses `output/spelling_bee/wordlist.json` when available.
After changing tsblm2022 or [the forbidden-word list](vocabulary/data/forbidden_words.txt),
rebuild the word list and puzzles together.

```bash
venv/bin/python valoshka/scripts/generate_spelling_bee.py --force
```

### Publishing and deploying

1. Run `make verify-game` before publishing to check for existing differences
   with the game checkout. Review any mismatch before overwriting files.
2. Check **all four inputs** below, even when changing only one game.
   `make publish` copies them in sequence before validating, so a missing
   input can leave a partial update.

   | Source under `output/` | Versioned destination |
   | --- | --- |
   | `gemini_translated_compressed/384d/{vectors.bin,words.json}` | `pobach/data/` |
   | `ultimate_build/targets.json` | `pobach/data/` |
   | `spelling_bee/puzzles.json` | `valoshka/data/` |

3. Run `make publish` and review `git diff --stat`. Use `make check WORD=калодзеж`
   to inspect neighbors in the newly published data.
4. When ready, run `make deploy GAME_DIR=../slovy.games`. This validates the
   data, copies it into the local game checkout and checks byte-for-byte
   equality. It also checks the Валошка epoch against the first puzzle date.

If you intentionally reset a schedule, update the corresponding entry in
`GAME_EPOCHS` in `../slovy.games/src/shared/config.ts` in the same deploy.

## 📄 Data formats

| File | Format |
| --- | --- |
| `pobach/data/vectors.bin` | `Int8Array`, 384 dims/word, row order matches `words.json` |
| `pobach/data/words.json` | `["word1", "word2", …]` |
| `pobach/data/targets.json` | `{history: {day: word}, pool: […]}` |
| `valoshka/data/puzzles.json` | `[{date, center, outer: [6], answers: […]}, …]` |

<a id="grammar-databases"></a>

## 🧰 Dictionary databases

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
