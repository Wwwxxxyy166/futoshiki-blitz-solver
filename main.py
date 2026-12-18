"""Futoshiki solver: candidate domains, inequality bound propagation, MRV search.

Reads a batch of puzzles from the only file in /input and writes the solved
grids to /output/<id>.out. For local runs, argv[1]/argv[2] (or the
INPUT_PATH/OUTPUT_PATH environment variables) override those paths; with no
/input file present it falls back to stdin/stdout so the brief's sample
command works by hand.
"""

import os
import sys

# For every domain mask over values 1..8 (bit v-1 set means v is possible):
# lowest value, highest value, popcount, and the list of values.
MINV = [0] * 256
MAXV = [0] * 256
POP = [0] * 256
BITS = [[] for _ in range(256)]
for _m in range(1, 256):
    _vals = [v for v in range(1, 9) if _m >> (v - 1) & 1]
    MINV[_m] = _vals[0]
    MAXV[_m] = _vals[-1]
    POP[_m] = len(_vals)
    BITS[_m] = _vals
# GE[v] = mask of values >= v; LE[v] = mask of values <= v (v in 0..9).
GE = [sum(1 << (x - 1) for x in range(max(v, 1), 9)) for v in range(10)]
LE = [sum(1 << (x - 1) for x in range(1, min(v, 8) + 1)) for v in range(10)]


def solve(n, givens, ineq):
    """Return the solved grid as a flat list of n*n ints (unique solution)."""
    cells = n * n
    full = (1 << n) - 1
    dom = [full] * cells
    for i, g in enumerate(givens):
        if g:
            dom[i] = 1 << (g - 1)

    # Peers: same row or column. less[i]: cells that must be > i.
    # greater[i]: cells that must be < i.
    peers = []
    for r in range(n):
        for c in range(n):
            peers.append(
                [r * n + k for k in range(n) if k != c]
                + [k * n + c for k in range(n) if k != r]
            )
    less = [[] for _ in range(cells)]
    greater = [[] for _ in range(cells)]
    for a, b in ineq:  # a < b
        less[a].append(b)
        greater[b].append(a)

    # Longest inequality chains give each cell a static value window:
    # a cell with a chain of L cells below it is at least L+1, and a cell
    # with a chain of U cells above it is at most n-U.
    lo = [1] * cells
    hi = [n] * cells
    for _ in range(cells):
        changed = False
        for a, b in ineq:
            if lo[b] < lo[a] + 1:
                lo[b] = lo[a] + 1
                changed = True
            if hi[a] > hi[b] - 1:
                hi[a] = hi[b] - 1
                changed = True
        if not changed:
            break
    for i in range(cells):
        dom[i] &= GE[lo[i]] & LE[hi[i]]

    units = [[r * n + k for k in range(n)] for r in range(n)] + [
        [k * n + c for k in range(n)] for c in range(n)
    ]

    def propagate(dom, seed):
        """Prune domains in place; return False on contradiction.

        Rules, applied to a fixpoint: a singleton's value leaves its peers;
        a < b forces b above min(a) and a below max(b), so bounds travel
        through empty cells; a value that fits in only one cell of a row or
        column is placed there (hidden single). Only cells reachable from
        `seed` (the cells just changed) need re-checking.
        """
        queue = list(seed)
        inqueue = [False] * cells
        for i in queue:
            inqueue[i] = True
        while True:
            while queue:
                i = queue.pop()
                inqueue[i] = False
                d = dom[i]
                if not d:
                    return False
                if d & (d - 1) == 0:  # singleton: clear value from peers
                    keep = ~d
                    for p in peers[i]:
                        nd = dom[p] & keep
                        if nd != dom[p]:
                            if not nd:
                                return False
                            dom[p] = nd
                            if not inqueue[p]:
                                inqueue[p] = True
                                queue.append(p)
                # Inequality bounds through this cell, both directions.
                above = GE[MINV[d] + 1]  # values > min(i)
                for b in less[i]:  # i < b
                    nd = dom[b] & above
                    if nd != dom[b]:
                        if not nd:
                            return False
                        dom[b] = nd
                        if not inqueue[b]:
                            inqueue[b] = True
                            queue.append(b)
                below = LE[MAXV[d] - 1]  # values < max(i)
                for a in greater[i]:  # a < i
                    nd = dom[a] & below
                    if nd != dom[a]:
                        if not nd:
                            return False
                        dom[a] = nd
                        if not inqueue[a]:
                            inqueue[a] = True
                            queue.append(a)
            # Hidden singles in rows and columns.
            placed = False
            for unit in units:
                for v in range(1, n + 1):
                    bit = 1 << (v - 1)
                    spot = -1
                    for i in unit:
                        if dom[i] & bit:
                            if spot >= 0:
                                spot = -2
                                break
                            spot = i
                    if spot == -1:
                        return False  # value v has nowhere to go
                    if spot >= 0 and dom[spot] != bit:
                        dom[spot] = bit
                        if not inqueue[spot]:
                            inqueue[spot] = True
                            queue.append(spot)
                        placed = True
            if not placed:
                return True

    def search(dom, seed):
        if not propagate(dom, seed):
            return None
        # Most-constrained empty cell first.
        best = -1
        best_pop = n + 1
        for i, d in enumerate(dom):
            p = POP[d]
            if 1 < p < best_pop:
                best_pop = p
                best = i
                if p == 2:
                    break
        if best < 0:
            return dom  # every cell is a singleton: solved
        for v in BITS[dom[best]]:
            child = dom[:]
            child[best] = 1 << (v - 1)
            got = search(child, (best,))
            if got is not None:
                return got
        return None

    solved = search(dom, range(cells))
    return [MINV[d] for d in solved]


def run(data):
    nums = iter(map(int, data.split()))
    t = next(nums, 0)
    out_lines = []
    for _ in range(t):
        n = next(nums)
        k = next(nums)
        givens = [next(nums) for _ in range(n * n)]
        ineq = []
        for _ in range(k):
            r1, c1, r2, c2 = next(nums), next(nums), next(nums), next(nums)
            ineq.append((r1 * n + c1, r2 * n + c2))
        grid = solve(n, givens, ineq)
        for r in range(n):
            out_lines.append(" ".join(map(str, grid[r * n:(r + 1) * n])))
    return ("\n".join(out_lines) + "\n").encode() if out_lines else b""


def main():
    in_path = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("INPUT_PATH")
    out_path = sys.argv[2] if len(sys.argv) > 2 else os.environ.get("OUTPUT_PATH")
    if not in_path:
        try:
            names = os.listdir("/input")
        except OSError:
            names = []
        if names:
            in_path = os.path.join("/input", names[0])
            if not out_path:
                stem = names[0][:-3] if names[0].endswith(".in") else names[0]
                out_path = os.path.join("/output", stem + ".out")
    if in_path:
        with open(in_path, "rb") as f:
            data = f.read()
    else:  # local sample check: stdin in, stdout out
        data = sys.stdin.buffer.read()
    result = run(data)
    if out_path:
        parent = os.path.dirname(out_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(out_path, "wb") as f:
            f.write(result)
    else:
        sys.stdout.buffer.write(result)


if __name__ == "__main__":
    main()
