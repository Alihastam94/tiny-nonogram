# Nonogram Solver — make.fun nonogram-solver-01-run-20261202

A deterministic nonogram solver in a single TypeScript file (`main.ts`, Node 22,
stdlib only). It reads the 10 puzzles from `MAKEFUN_INPUT_DIR` and writes one
`solution.txt` per puzzle to `MAKEFUN_OUTPUT_DIR`.

## How it works

1. **Line solving.** Each row/column clue is solved exactly by a DP over
   placements (forward/backward feasibility tables), computing the cells forced
   in every placement. Lines are propagated to a fixed point through a
   dirty-queue — only lines crossing a changed cell are re-solved. The line
   solver was fuzz-checked against the kit baseline's solver (20,000 random
   cases, 0 mismatches).
2. **Depth-first search** (small puzzles, ≤30 a side). Branches on the
   most-constrained line — the line with the fewest placements above one —
   in deterministic order, with a fixed per-puzzle node/work budget. This
   solves the small and mid puzzles in a handful of nodes.
3. **RRR / Douglas–Rachford** (larger puzzles). The generator keeps only
   puzzles line solving cannot touch, so the 40–70 tier needs a continuous
   method. RRR alternates projections onto the row-satisfying set and the
   column-satisfying set (each projection = the closest placement by DP,
   fuzz-checked against brute force, 5,000 cases, 0 mismatches), with
   relaxation β = 0.2 and a seeded (mulberry32) start. When the two
   projections agree exactly, that grid is a solution. Seeded restarts
   (seeds 2, 1, 3, 7, 4, 6) cover the cases where one start stalls at a
   near-miss. If RRR fails, DFS is the fallback.
4. **Budgeting by work, never by the clock.** All search is cut off by fixed
   iteration/node budgets: 10,000 RRR iterations shared across the whole set
   (5,000 per puzzle, 1,250 per restart), plus per-puzzle DFS node/work caps.
   No clock, no `Math.random`, no environment read other than the two input /
   output directories — the same input always produces the same output.

## Results (practice set)

| puzzle | size | result |
|--------|------|--------|
| i001–i004 | 22×17 – 30×24 | solved (DFS) |
| i005 | 44×43 | solved (RRR, 503 iters) |
| i006 | 49×40 | solved (RRR, 70 iters) |
| i007 | 61×66 | solved (RRR, 2,492 iters) |
| i008–i010 | 60×67 – 65×69 | unsolved (valid-format grids out) |

**Practice score 700,000 / 1,000,000 (7/10)** — the house baseline
(line-guess 1.0.0) scores 2,000/10,000 on the same set. Two fresh sets drawn
with the kit generator scored 7/10 and 7/10, so the result is not overfit to
the practice seeds. `grade-local --driver process`: score 700,000, answered
10/10, passed 1, executions 18.4 s / 18.2 s of the 60 s wall (31%), L1
regrade reproduced byte for byte, eligible ranked yes / prize yes.

The three largest puzzles resist RRR: every tried seed (1–12, 17, 19, 23),
β (0.05–0.2), run length (up to 12,000 iterations), warm starts and
perturbation kicks all converge to a near-miss (projections differ in 2–6
cells) whose agreed cells are themselves unsatisfiable, so no local finish
can rescue them. Simulated annealing, WalkSAT and probing were also tried
and abandoned (see BUILD-NOTES.md).

## Files

- `main.ts` — the whole solver (22,445 bytes)
- `LICENSE` — MIT (the kit starter's licence)
