"""Generate fully crossed 5x5 grids from local Slouniki and GrammarDB extracts."""

import json
import random
import re
import sqlite3
from pathlib import Path
from collections import Counter, defaultdict


def read(path):
    return json.loads(Path(path).read_text())


def write(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def vocabulary():
    db = sqlite3.connect("vocabulary/data/dictionary.sqlite3")
    db.execute("attach 'vocabulary/data/grammardb.sqlite3' as g")
    gloss = read("output/slouniki/definitions.json")
    banned = set(Path("vocabulary/data/forbidden_words.txt").read_text().split())
    result = {}
    for w, d in db.execute("""select headword_clean, definition from dictionary_entries
        where length(headword_clean) between 3 and 5 and length(definition)>9
        and exists(select 1 from g.paradigms where lemma_clean=headword_clean and tag like 'NC%')
        order by id"""):
        if re.fullmatch("[а-гідеёжзйклмнопрстуўфхцчшыьэюя]+", w) and w not in banned:
            result[w] = [d[:200], gloss.get(w, {}).get("brs", "")[:80]]
    return result


def slots(shape):
    return [
        tuple(
            i * 5 + j if across else j * 5 + i
            for j in range(5)
            if shape[i * 5 + j if across else j * 5 + i] != "#"
        )
        for across in (True, False)
        for i in range(5)
    ]


def enumerate_grids(words, shape):
    """Use one bit per word to filter crossing candidates in parallel."""
    lengths = defaultdict(int)
    index = defaultdict(int)
    for i, word in enumerate(words):
        lengths[len(word)] |= 1 << i
        for j, char in enumerate(word):
            index[j, char] |= 1 << i
    lines = slots(shape)
    edges = {
        s: [
            (t, t.index(k), j)
            for j, k in enumerate(s)
            for t in lines
            if s != t and k in t
        ]
        for s in lines
    }
    grid = list(shape)

    def visit(options, used):
        if not options:
            yield "".join(grid)
            return
        s = min(options, key=lambda k: options[k].bit_count())
        rest = options.copy()
        bits = rest.pop(s) & ~used
        while bits:
            bit = bits & -bits
            bits ^= bit
            word = words[bit.bit_length() - 1]
            current = rest.copy()
            for t, pos, j in edges[s]:
                if t in current:
                    current[t] &= index[pos, word[j]]
                    if not current[t]:
                        break
            else:
                for k, char in zip(s, word):
                    grid[k] = char
                yield from visit(current, used | bit)

    yield from visit({s: lengths[len(s)] for s in lines}, 0)


def answers(grid):
    return frozenset("".join(grid[i] for i in line) for line in slots(grid))


def candidates(defs):
    exclude = set(
        "кал ірад ёлуп халуй кофе уток гурыя одум бац сіп пэр гета угар левы".split()
    )
    words = sorted(set(defs) - exclude)

    layouts = [
        "##.../#..../...../....#/...##",
        "...##/....#/...../#..../##...",
        "##.../...../...../...../...##",
        "...##/...../...../...../##...",
        "##.../##.../...../...##/...##",
        "...##/...##/...../##.../##...",
        "#...#/...../...../...../#...#",
    ]
    for layout in layouts:
        yield from enumerate_grids(words, layout.replace("/", ""))


def select(grids, defs):
    rng = random.Random(530)
    pilot = read("mini/data/pilot.json")
    known = set().union(*(answers(g) for g in pilot))
    targets = read("pobach/data/targets.json")
    common = set(targets["pool"]) | set(targets["history"].values())
    avoid = set(
        "кал ірад ёлуп халуй кофе уток гурыя одум бац сіп пэр гета угар левы сука арап дур лабок зад кагал мулат панос сасок пук".split()
    )
    shapes = {}
    pool = {}
    frequency = Counter()
    seen = set(map(answers, pilot))
    for grid in grids:
        shape = re.sub("[^#]", ".", grid)
        if shape not in shapes:
            shapes[shape] = slots(shape)
        group = frozenset("".join(grid[i] for i in line) for line in shapes[shape])
        if group in seen or group & avoid:
            continue
        seen.add(group)
        frequency.update(group)
        pool[grid] = group
    allowed = (
        known | common | set(sorted(frequency, key=lambda w: (-frequency[w], w))[:860])
    )
    choices = [(g, ws) for g, ws in pool.items() if ws <= allowed]
    print("Eligible", len(choices), flush=True)
    result = []
    used = Counter()
    last = {}
    by_word = defaultdict(set)
    for i, g in enumerate(pilot):
        for w in answers(g):
            by_word[w].add(i - 30)
    # Reject recent repeats and near-duplicates before ranking by reuse.
    for day in range(500):
        best = None
        for g, ws in rng.sample(choices, min(2200, len(choices))):
            if any(day - last.get(w, -100) < 10 for w in ws):
                continue
            penalty = sum(
                used[w] * 2 + (w not in common) + (not defs[w][1]) for w in ws
            )
            if best and penalty >= best[0]:
                continue
            overlap = Counter(i for w in ws for i in by_word[w])
            if max(overlap.values(), default=0) > 5:
                continue
            best = penalty, g, ws
        if not best:
            raise ValueError(day)
        _, g, ws = best
        result.append(g)
        used.update(ws)
        for w in ws:
            last[w] = day
            by_word[w].add(day)
    print(len(used), used.most_common(10))
    write("output/mini/daily/grids.json", pilot + result)
    write(
        "output/mini/daily/source.json", {w: defs[w] for w in sorted(set(used) - known)}
    )


if __name__ == "__main__":
    Path("output/mini/daily").mkdir(parents=True, exist_ok=True)
    definitions = vocabulary()
    select(candidates(definitions), definitions)
