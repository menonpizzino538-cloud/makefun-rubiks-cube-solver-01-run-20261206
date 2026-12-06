# Rubik's Cube Solver

[![make.fun](https://make.fun/badge/rubiks-cube-solver-01-run-20261206.svg)](https://make.fun/bounty/rubiks-cube-solver-01-run-20261206)
[![rank](https://make.fun/badge/rubiks-cube-solver-01-run-20261206/menonpizzino538-cloud/makefun-rubiks-cube-solver-01-run-20261206/rank.svg)](https://make.fun/bounty/rubiks-cube-solver-01-run-20261206)
[![reward](https://make.fun/badge/rubiks-cube-solver-01-run-20261206/menonpizzino538-cloud/makefun-rubiks-cube-solver-01-run-20261206/reward.svg)](https://make.fun/bounty/rubiks-cube-solver-01-run-20261206)

A from-scratch Kociemba two-phase Rubik's Cube solver in a single TypeScript
file, written for make.fun's
[Build the best Rubik's Cube solver, 6 December 2026](https://make.fun/bounty/rubiks-cube-solver-01-run-20261206)
bounty ($150).

## What it does

Solves scrambled 3x3 cubes from 54-letter Kociemba facelet strings
(`cube.txt`, faces U, R, F, D, L, B) and answers with a short move string in
standard Singmaster notation, e.g. `R U R' U2`. On the kit's practice set it
solves 10/10 cubes in ~53–56 s wall on this throttled dev VM (~27 s CPU; see
NOTES.md for the timing caveat against the 60-second limit), and two runs
produce byte-identical output.

- **Model:** corner/edge cubies (permutation + orientation). The 18 move
  tables are derived at startup from 3D geometry — each sticker is a cubie
  position plus an outward normal, and a face turn is a 90-degree rotation
  of one layer.
- **Phase 1** reaches the subgroup G1 (all cubies oriented, E-slice edges in
  the slice) using twist / flip / slice coordinates with BFS pruning tables
  built at startup.
- **Phase 2** solves inside G1 using corner permutation / UD-edge
  permutation / slice permutation coordinates.
- **Search:** phase-1 depth increases from its lower bound, up to 20
  phase-1 paths per depth are tried, each with a phase-2 IDA* search; the
  shortest solution found is kept and bounds the rest of the search. All
  decisions use fixed node budgets, never wall time, so runs are
  deterministic.
- **Standard library only** (`node:fs`, `node:path`), no network, no
  dependencies. Runs with Node 22+ as `node main.ts`.

## Usage

```sh
# Grader harness mode (the kit's contract): reads <input>/<id>/cube.txt and
# writes <output>/<id>/solution.txt (env vars MAKEFUN_INPUT_DIR /
# MAKEFUN_OUTPUT_DIR, defaults /input and /output)
node main.ts

# Solve every cube.txt under a directory (writes solution.txt next to each)
node main.ts ./instances

# Solve cubes from stdin (one 54-letter string per line)
cat cubes.txt | node main.ts

# Solve a single cube given on the command line
node main.ts URFUUFRDDFDLBRDBUDFRRBFULLDUBLFDRRFBLLUDLRBLFDFBBBLRUU

# With no input, solves 10 built-in demo scrambles
node main.ts

# Self-test: anchors, move laws, 20 random 16-18-move scrambles
node main.ts --selftest
```

Output is one solution per cube, one line per cube on stdout; diagnostics go
to stderr.

## Verification

- `--selftest`: 20/20 random 16–18-move scrambles solved, average 19.9
  moves, max 23 moves.
- Contest-style test on 10 fresh scrambles: 10/10 solved in ~20 s, every
  solution independently verified, two runs byte-identical.
- Kit practice set (harness mode, `MAKEFUN_INPUT_DIR`/`MAKEFUN_OUTPUT_DIR`),
  scored with the kit's own scorer: **594,378 / 1,000,000, passed = 1,
  answered 10/10** (moves 19–24, par 14–16); two runs byte-identical
  (53.2 s and 56.4 s wall locally). House baseline two-phase 1.0.0 scores
  585,405 on the same set.

## License

MIT — see [LICENSE](LICENSE).
