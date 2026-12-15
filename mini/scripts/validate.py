"""Check the reviewed set before copying it to the game."""

from generate import read, slots, vocabulary

grids = read("mini/data/grids.json")
clues = read("mini/data/clues.json")
words = vocabulary()
assert len(set(grids)) == len(grids) == 530
assert grids[:30] == read("mini/data/pilot.json")
used = set()
layouts = set()
previous = []
for index, grid in enumerate(grids):
    assert len(grid) == 25
    lines = slots(grid)
    answers = set()
    for line, step in zip(lines, [1] * 5 + [5] * 5):
        assert len(line) >= 3 and all(b - a == step for a, b in zip(line, line[1:]))
        word = "".join(grid[i] for i in line)
        assert word in words and word not in answers, word
        assert clues[word].strip() and word != clues[word].strip().lower(), word
        answers.add(word)
    assert frozenset(answers) not in layouts
    if index >= 30:
        assert all(len(answers & earlier) <= 5 for earlier in layouts)
        assert all(answers.isdisjoint(earlier) for earlier in previous[-9:])
        previous.append(answers)
    layouts.add(frozenset(answers))
    used.update(answers)
assert used == clues.keys()
print(f"{len(grids)} grids, {len(used)} distinct answers, all checked")
