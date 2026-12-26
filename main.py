"""Exact solver for the 4x4 sliding 15-puzzle (fewest single-tile slides).

Method: A* search guided by additive disjoint pattern databases.
The 15 tiles are split into three disjoint groups of five in two
different ways -- (1, 2, 3, 5, 6), (4, 7, 8, 11, 12),
(9, 10, 13, 14, 15) and (1, 2, 5, 6, 9), (3, 4, 7, 8, 12),
(10, 11, 13, 14, 15) -- and table.txt holds, for each of the six
groups, a precomputed table giving a lower bound on the number of
slides of that group's tiles needed to bring them home, for every
placement of the five tiles (the blank's place is minimised away when
the table is built; see build_tables.py).  Every slide moves a tile
of exactly one group of a split, so the sum of a split's three table
values never overestimates the true remaining number of slides, and
neither does the larger of the two splits' sums: the bound is
admissible.  A* expands boards in order of (slides made + bound)
from a bucket queue, remembering the fewest slides each board was
reached in, and stops only when the solved board itself is taken
from the queue, so every answer is proven optimal by the search
itself.

Input: the only file in /input, holding 1-14 boards back to back, each
4 lines of 4 space-separated integers 0-15 (0 is the blank).  Output:
one line per board in /output/<id>.out, the exact minimum number of
slides to reach 1..15, 0.  With no /input directory (local sample
check) it reads boards from standard input and writes to standard
output instead.
"""

import base64
import lzma
import os
import sys

# Two splits of the tiles into three disjoint groups of five each.
PARTITIONS = (
    ((1, 2, 3, 5, 6), (4, 7, 8, 11, 12), (9, 10, 13, 14, 15)),
    ((1, 2, 5, 6, 9), (3, 4, 7, 8, 12), (10, 11, 13, 14, 15)),
)
# Per tile: (group in first split, place value of its position digit
# in that group's table index, group in second split, place value
# there).  Positions are packed base 16, one digit per tile.
META = [None] * 16
for _split, _partition in enumerate(PARTITIONS):
    for _group, _tiles in enumerate(_partition):
        for _slot, _tile in enumerate(_tiles):
            _entry = list(META[_tile] or (0, 0, 0, 0))
            _entry[_split * 2] = _group
            _entry[_split * 2 + 1] = 1 << (4 * _slot)
            META[_tile] = tuple(_entry)
META = tuple(META)

# For each blank cell: (neighbour cell, table-index delta factor for
# the tile that slides into the blank, bit shift of the neighbour cell
# in the packed board).  A board packs one tile per nibble, cell c at
# bits 4c..4c+3.
MOVES = []
for _cell in range(16):
    _row, _col = divmod(_cell, 4)
    _moves = []
    for _near in (_cell - 4, _cell + 4, _cell - 1, _cell + 1):
        if 0 <= _near < 16 and abs(_near % 4 - _col) + abs(_near // 4 - _row) == 1:
            _moves.append((_near, _cell - _near, 4 * _near))
    MOVES.append(tuple(_moves))
MOVES = tuple(MOVES)

GOAL = 0
for _cell in range(15):
    GOAL |= (_cell + 1) << (4 * _cell)

TABLE_SIZE = 1 << 20  # 16 ** 5 placements per group, six groups


def load_tables():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "table.txt")
    with open(path, "rb") as handle:
        raw = lzma.decompress(base64.b64decode(handle.read()))
    return tuple(
        raw[i * TABLE_SIZE:(i + 1) * TABLE_SIZE] for i in range(6)
    )


def solve(board, tables):
    """Exact minimum number of slides to solve one board (list of 16).

    A* over packed boards.  Each queued node is (packed, blank, g,
    previous blank, i0, i1, i2, j0, j1, j2) where iK / jK are the
    placement indices of group K's tiles in the two splits' tables,
    maintained incrementally: sliding a tile changes exactly one
    digit of one index in each split.  Buckets are indexed by
    f = g + bound and boards are always expanded from the lowest
    non-empty bucket, most slides made first within a bucket.  The
    bound is admissible but, with the blank minimised away, not
    consistent, so a child's f is raised to at least its parent's f
    (pathmax): the raised bound still never overestimates the slides
    remaining from the child, f never decreases along a slide, and
    the first time the solved board is taken from the lowest bucket
    its g is the optimum.  A board reached again in fewer slides is
    queued and expanded again.  Sliding the same tile straight back
    is never generated: it only undoes the previous slide.
    """
    table0, table1, table2, table3, table4, table5 = tables
    i0 = i1 = i2 = j0 = j1 = j2 = 0
    packed = blank = 0
    for cell, tile in enumerate(board):
        packed |= tile << (4 * cell)
        if tile == 0:
            blank = cell
        else:
            group_a, mult_a, group_b, mult_b = META[tile]
            if group_a == 0:
                i0 += cell * mult_a
            elif group_a == 1:
                i1 += cell * mult_a
            else:
                i2 += cell * mult_a
            if group_b == 0:
                j0 += cell * mult_b
            elif group_b == 1:
                j1 += cell * mult_b
            else:
                j2 += cell * mult_b
    if packed == GOAL:
        return 0
    bound_a = table0[i0] + table1[i1] + table2[i2]
    bound_b = table3[j0] + table4[j1] + table5[j2]
    bound = bound_a if bound_a >= bound_b else bound_b
    # buckets[f][g] is a stack of nodes; bucket_top[f] its largest g.
    buckets = [[None] * 96 for _ in range(160)]
    bucket_top = [-1] * 160
    buckets[bound][0] = [(packed, blank, 0, -1, i0, i1, i2, j0, j1, j2)]
    bucket_top[bound] = 0
    seen = {packed: 0}
    seen_get = seen.get
    moves = MOVES
    meta = META
    goal = GOAL
    f = bound
    while True:
        while bucket_top[f] < 0:
            f += 1
        bucket = buckets[f]
        top = bucket_top[f]
        stack = bucket[top]
        packed, blank, g, previous, i0, i1, i2, j0, j1, j2 = stack.pop()
        if not stack:
            bucket[top] = None
            top -= 1
            while top >= 0 and bucket[top] is None:
                top -= 1
            bucket_top[f] = top
        if seen_get(packed, -1) < g:
            continue
        if packed == goal:
            return g
        g += 1
        blank_shift = 4 * blank
        for near, delta, near_shift in moves[blank]:
            if near == previous:
                continue
            tile = (packed >> near_shift) & 15
            child = packed + (tile << blank_shift) - (tile << near_shift)
            if seen_get(child, 999) <= g:
                continue
            seen[child] = g
            group_a, mult_a, group_b, mult_b = meta[tile]
            c0, c1, c2, d0, d1, d2 = i0, i1, i2, j0, j1, j2
            if group_a == 0:
                c0 += delta * mult_a
            elif group_a == 1:
                c1 += delta * mult_a
            else:
                c2 += delta * mult_a
            if group_b == 0:
                d0 += delta * mult_b
            elif group_b == 1:
                d1 += delta * mult_b
            else:
                d2 += delta * mult_b
            bound_a = table0[c0] + table1[c1] + table2[c2]
            bound_b = table3[d0] + table4[d1] + table5[d2]
            child_f = g + (bound_a if bound_a >= bound_b else bound_b)
            if child_f < f:
                child_f = f
            child_bucket = buckets[child_f]
            child_stack = child_bucket[g]
            node = (child, near, g, blank, c0, c1, c2, d0, d1, d2)
            if child_stack is None:
                child_bucket[g] = [node]
                if g > bucket_top[child_f]:
                    bucket_top[child_f] = g
            else:
                child_stack.append(node)


def main():
    if os.path.isdir("/input"):
        names = [name for name in os.listdir("/input") if name.endswith(".in")]
        names.sort()
        name = names[0]
        with open(os.path.join("/input", name), "rb") as handle:
            data = handle.read()
        out_path = os.path.join("/output", name[:-3] + ".out")
    else:
        data = sys.stdin.buffer.read()
        out_path = None
    numbers = list(map(int, data.split()))
    tables = load_tables()
    answers = []
    for start in range(0, len(numbers) - 15, 16):
        answers.append(str(solve(numbers[start:start + 16], tables)))
    text = "\n".join(answers) + "\n"
    if out_path is None:
        sys.stdout.write(text)
    else:
        with open(out_path, "w", encoding="utf-8") as handle:
            handle.write(text)


if __name__ == "__main__":
    main()
