# slovy.data migration — design spec

Date: 2026-07-20
Status: implemented

## Goal

Create `slovy.data` as the single, well-organized home for all data-generation code
that powers [slovy.games](https://slovy.games), migrating it out of the `pobach-pipeline`
repo (which is kept on disk, untouched, as an archive).

## Decisions (from brainstorming with the owner)

1. **Scope**: only code that lived in `pobach-pipeline` — the Pobach embeddings pipeline
   and the Valoshka puzzle pipeline. Sakretna's `articles.json` stays in slovy.games
   (its fetch script was never committed anywhere; recreating it is out of scope).
2. **Old repo**: `pobach-pipeline` stays untouched on disk as an archive. No deletions,
   no commits into it. Its git history preserves the history of every moved script.
3. **Data versioning**: the final generated artifacts are committed to git in
   `slovy.data` (`pobach/data/`, `valoshka/data/`). No sync script — copying to
   slovy.games stays manual and deliberate.
4. **Sources**: `verbum-slouniki` becomes a git submodule
   (`github.com/verbumby/slouniki`, pinned at `6989ea9f`). The GrammarDB release
   (~508 MB, not a git repo) is documented as an external download expected at
   `sources/grammardb/`.
5. **Auxiliary tools**: all pipeline + analysis scripts (incl. `generate_umap_coords.py`)
   and the `cli/` playground move over. `viz/` stays in the archive.
6. **Approach**: fresh git history in the new repo (Approach A); the archive repo
   retains script history, so nothing is lost.

## Why the deployed data differs (investigated during design)

slovy.games runs older snapshots; the pipeline had unreleased work:

- **Valoshka**: deployed puzzles generated 2026-05-06. On 2026-06-24 the forbidden
  list grew by 2,504 words (uncommitted) and puzzles were regenerated but never deployed.
- **Pobach**: deployed data is 86,756 words + a 1,394-word target pool; the pipeline
  snapshot is 86,770 words (+14) + a re-curated 337-word pool. Never deployed.

This repo commits the **current pipeline outputs** as the source-of-truth snapshot.
Rolling them out to slovy.games is a separate, deliberate deployment decision
(player progress/epochs are affected by puzzle and pool changes).

## Layout

```
slovy.data/
├── README.md / AGENTS.md / requirements.txt / .env.example / .gitignore
├── docs/specs/                       # this spec
├── sources/
│   ├── slouniki/                     # git submodule → github.com/verbumby/slouniki
│   └── grammardb/                    # external download (gitignored, documented)
├── pobach/
│   ├── scripts/                      # embeddings, compression, targets, umap, analysis
│   └── data/                         # VERSIONED: vectors.bin, words.json, targets.json
├── valoshka/
│   ├── scripts/                      # puzzle generation, forbidden-word discovery
│   └── data/                         # VERSIONED: puzzles.json
├── vocabulary/
│   ├── scripts/                      # dictionary + GrammarDB → SQLite converters, parsers
│   └── data/                         # tracked word lists; *.sqlite3 gitignored
├── cli/                              # playground CLI game (as-is)
└── output/                           # gitignored intermediates (embedding caches)
```

## Path-change rules applied to moved scripts

Scripts sit one directory deeper than before (`scripts/` → `<game>/scripts/`), so:

1. `__file__`-anchored root computation gained one level
   (`dirname(SCRIPT_DIR)` → `dirname(dirname(SCRIPT_DIR))`,
   `Path(__file__).parent.parent` → `.parent.parent.parent`).
2. Path components remapped: `slouniki/` → `sources/slouniki/`,
   `data/` → `vocabulary/data/`, `grammardb` → `sources/grammardb`.
   `output/…` paths are unchanged.
3. CWD-relative scripts stay CWD-relative (run from repo root) with remapped components.
4. Legacy monorepo paths (`packages/data-pipeline/…`, `../../apps/game-ui/…`,
   `src/data/targets.json`) — already broken in the old repo — were minimally
   repointed to their new-repo equivalents.

No algorithmic changes. Script filenames are unchanged.

## Data carried over

Committed (versioned):
- `pobach/data/`: `vectors.bin` (86,770 × 384 Int8, ~32 MB), `words.json`,
  `targets.json` (28-day history, 337-word pool)
- `valoshka/data/puzzles.json` (365 puzzles, current stricter wordlist)
- `vocabulary/data/`: `wiki_10k.*`, `vocabulary_full.txt`, `forbidden_words.txt`
  (current state, incl. uncommitted June-24 expansion), `forbidden_candidates.*`,
  `remove_candidates.txt`, `validation_reasoning.csv`

Gitignored but copied for operational continuity:
- `output/` (~1.9 GB: the API-expensive `gemini_translated` embedding cache, build dirs)
- `vocabulary/data/*.sqlite3` (~1.2 GB, regenerable via `vocabulary/scripts/convert_*.py`)

## Known follow-ups (not part of the migration)

- `forbidden_words.txt` June-24 expansion bans common words (`клон`, `палоннік`,
  `ікона`) — needs a curation pass before the next Valoshka rollout.
- `cli/game.js` reads `output/data/` (a layout that no longer exists) — playground
  is stale, moved as-is.
- `refine_targets.py` is an early one-shot script superseded by
  `generate_targets.py`; kept for reference.

## Verification

- `python -m py_compile` on all 17 moved scripts.
- Smoke tests run from the new locations with the old repo's venv:
  `check_neighbors.py` (embeddings load + neighbors), `generate_spelling_bee.py --help`-level
  path resolution, `convert_*.py` path resolution.
- `git status` in `pobach-pipeline` unchanged (archive untouched).
