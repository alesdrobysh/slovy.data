# Міні-крыжаванка

The first 30 grids are the original pilot. The next 500 are daily 5×5 puzzles. Each
string in `data/grids.json` is read row by row, with # for a block. Each row
and column contains one contiguous answer. The game numbers starting squares
in reading order. Shared answers use the same clue across the collection.

From the slovy.data root, after setup and installing GrammarDB:

```sh
make db
venv/bin/python vocabulary/scripts/parse_slouniki.py
venv/bin/python mini/scripts/generate.py
```

The seeded search intersects Slouniki TSBLM 2022 entries with GrammarDB
common noun lemmas, excludes the forbidden list, favors Pobach targets and
penalizes reuse. It writes candidate grids and source excerpts with BRS
glosses under `output/mini/daily/`. It leaves the reviewed files alone.

For this collection GPT-6 Luna drafted short Belarusian clues from the
excerpts. Some extracts include only a secondary meaning. Review each
draft for natural wording, sense and giveaways before updating the answer
map in `mini/data/clues.json` and accepting the corresponding grids.

```sh
venv/bin/python mini/scripts/validate.py
cp mini/data/{grids,clues}.json ../slovy.games/src/data/mini/
cd ../slovy.games
npm run dev
```

Visit `/mini?show=true`. The query flag is public and the hub has no link.
The server sends only one puzzle and its clues. Use `&puzzle=1` for the
first pilot grid. The archive stops at today's puzzle.

Puzzle 31 opens on 15 December 2026 in Minsk. New grids open at midnight.
No answer repeats within any ten consecutive days of the new schedule.
The 500th daily grid opens on 27 April 2028. Append more grids before
then to avoid cycling through the archive. Keep published grid order fixed
so archive links and saved games continue to work. Generation rebuilds
a candidate set using current dictionaries and Pobach targets. It does
not automatically preserve daily history beyond the 30 pilot grids.
