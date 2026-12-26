"""Offline builder for the additive disjoint pattern-database tables.

Two splits of the tiles into three disjoint groups of five each:

    split A: (1, 2, 3, 5, 6), (4, 7, 8, 11, 12), (9, 10, 13, 14, 15)
    split B: (1, 2, 5, 6, 9), (3, 4, 7, 8, 12), (10, 11, 13, 14, 15)

For each group we run a 0-1 BFS over the abstract state space
(positions of the five pattern tiles + blank position).  Sliding a
pattern tile costs 1; sliding any other tile (the blank moving through
filler cells) costs 0.  The goal set is "all pattern tiles home, blank
anywhere else".  The stored table drops the blank: entry[p0 + 16*p1 +
256*p2 + 4096*p3 + 65536*p4] is the minimum abstract distance over all
blank positions, i.e. a lower bound on the number of slides of those
five tiles needed to bring them home.  Summing one split's three
groups is admissible because every real slide moves a tile of exactly
one group of the split, and so is the larger of the two splits' sums.

Entries for position tuples with repeated cells are never queried;
they hold 0.

Output: repo/table.txt, base64 of the lzma-compressed concatenation
of the six 16**5-byte tables.
"""

import base64
import lzma
import os
import sys
import time
from collections import deque

GROUPS = (
    (1, 2, 3, 5, 6), (4, 7, 8, 11, 12), (9, 10, 13, 14, 15),
    (1, 2, 5, 6, 9), (3, 4, 7, 8, 12), (10, 11, 13, 14, 15),
)

NEIGHBORS = []
for cell in range(16):
    row, col = divmod(cell, 4)
    near = []
    if row > 0:
        near.append(cell - 4)
    if row < 3:
        near.append(cell + 4)
    if col > 0:
        near.append(cell - 1)
    if col < 3:
        near.append(cell + 1)
    NEIGHBORS.append(tuple(near))


def build_group(tiles):
    """Return the blankless table (bytes, len 16**5) for one tile group."""
    homes = [tile - 1 for tile in tiles]
    home_index = 0
    for slot, cell in enumerate(homes):
        home_index |= cell << (4 * slot)
    # dist over (pattern positions, blank): 16**6 entries, 255 = unseen.
    dist = bytearray(b"\xff") * (1 << 24)
    queue = deque()
    occupied = set(homes)
    for blank in range(16):
        if blank in occupied:
            continue
        state = home_index | (blank << 20)
        dist[state] = 0
        queue.append(state)
    neighbors = NEIGHBORS
    while queue:
        state = queue.popleft()
        d = dist[state]
        blank = state >> 20
        p0 = state & 15
        p1 = (state >> 4) & 15
        p2 = (state >> 8) & 15
        p3 = (state >> 12) & 15
        p4 = (state >> 16) & 15
        for cell in neighbors[blank]:
            if cell == p0:
                nxt = state + ((blank - cell) << 0) + ((cell - blank) << 20)
                cost = d + 1
            elif cell == p1:
                nxt = state + ((blank - cell) << 4) + ((cell - blank) << 20)
                cost = d + 1
            elif cell == p2:
                nxt = state + ((blank - cell) << 8) + ((cell - blank) << 20)
                cost = d + 1
            elif cell == p3:
                nxt = state + ((blank - cell) << 12) + ((cell - blank) << 20)
                cost = d + 1
            elif cell == p4:
                nxt = state + ((blank - cell) << 16) + ((cell - blank) << 20)
                cost = d + 1
            else:
                nxt = state + ((cell - blank) << 20)
                cost = d
            if cost < dist[nxt]:
                dist[nxt] = cost
                if cost == d:
                    queue.appendleft(nxt)
                else:
                    queue.append(nxt)
    # Collapse the blank away: minimum over its 16 digit values.
    table = bytearray(1 << 20)
    for index in range(1 << 20):
        best = 255
        base = index
        for blank in range(16):
            value = dist[base | (blank << 20)]
            if value < best:
                best = value
        table[index] = 0 if best == 255 else best
    return bytes(table)


def main():
    tables = []
    for tiles in GROUPS:
        start = time.time()
        table = build_group(tiles)
        tables.append(table)
        print(
            "group", tiles, "max", max(table),
            "mean %.2f" % (sum(table) / len(table)),
            "%.1fs" % (time.time() - start),
            flush=True,
        )
    raw = b"".join(tables)
    compressed = lzma.compress(raw, preset=6)
    packed = base64.b64encode(compressed)
    here = os.path.dirname(os.path.abspath(__file__))
    if os.path.basename(here) == "repo":
        out = os.path.join(here, "table.txt")
    else:
        out = os.path.join(here, "repo", "table.txt")
    with open(out, "wb") as handle:
        for i in range(0, len(packed), 2000):
            handle.write(packed[i:i + 2000] + b"\n")
    print("raw", len(raw), "lzma", len(compressed),
          "base64 file", os.path.getsize(out))


if __name__ == "__main__":
    sys.exit(main())
