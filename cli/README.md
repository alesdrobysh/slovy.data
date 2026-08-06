# CLI — playground for the Побач embeddings

A small terminal version of Побач for poking at the semantic embeddings directly,
without the web UI.

## Run

```bash
node cli/game.js <секрэтнае_слова>
node cli/game.js --data=output/ultimate_build сонца   # point at a different data dir
```

Defaults to `pobach/data/` (the published `words.json` + `vectors.bin`).

## How it works

- Loads `words.json` (word list) and `vectors.bin` (Int8, 384 dims/word, row order
  matching `words.json`).
- You guess Belarusian words; the game ranks every guess by cosine similarity to
  the secret word (1 = exact match) and reprints the guess table sorted by rank.
- Type `exit` to quit.

## Ranks shown

- `[*]` rank 1 — guessed it
- `[!]` rank ≤ 100
- `[+]` rank ≤ 1000
- `[ ]` rank > 1000

---

## GrammarDB → SQLite conversion

```bash
make db   # or: venv/bin/python vocabulary/scripts/convert_grammardb_to_sqlite.py
```

Converts the GrammarDB XML release at `sources/grammardb/` into
`vocabulary/data/grammardb.sqlite3` (paradigms, variants, inflected forms,
spellchecker word list). See `README.md` at the repo root for the GrammarDB
setup instructions.
