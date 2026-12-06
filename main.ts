// Rubik's Cube solver — from-scratch Kociemba two-phase solver in TypeScript.
// Standard library only (node:fs / node:path), no network, fully deterministic:
// every search decision is driven by fixed node budgets, never by wall time.
//
// Input (flexible, because the harness hands cubes over in cube.txt files):
//   - Grader harness mode (the kit's contract): with no arguments, if the
//     input directory exists (MAKEFUN_INPUT_DIR, default /input), every
//     <id>/cube.txt under it is read and the answer is written to
//     <output>/<id>/solution.txt (MAKEFUN_OUTPUT_DIR, default /output),
//     creating the directory. /input is read-only in the sandbox, so answers
//     must never be written next to cube.txt in this mode.
//   - `node main.ts` with no arguments and no input directory: searches the
//     working directory (and ./instances, /instances, ./input, ./data, /data)
//     for cube.txt files, one 54-letter Kociemba facelet string per file.
//   - arguments that are files/directories: cube.txt files under them.
//   - arguments that are 54-letter cube strings: solved directly.
//   - piped stdin: cube strings, one per line.
// Output: one solution per cube, one line per cube on stdout, moves in
// standard Singmaster notation separated by spaces (e.g. "R U R' U2").
// For every cube read from a file, the same move string is also written to
// solution.txt next to that cube.txt (or to the harness output directory in
// harness mode). Diagnostics go to stderr only, so stdout stays exactly the
// answer lines.
//
// Method:
//   * The cube is modelled as corner/edge cubies (permutation + orientation).
//   * The 18 move tables are *derived* at startup from 3D geometry: each
//     sticker is a (cubie position, outward normal) pair, a face turn is a
//     90-degree rotation of one layer, and the cubie tables follow by
//     tracking where every sticker lands. Two physical anchors are checked
//     in --selftest (the R and U turns of a solved cube).
//   * Phase 1 reaches the subgroup G1 (all cubies oriented, E-slice edges in
//     the slice) using twist / flip / slice coordinates with BFS pruning
//     tables built at startup. Phase 2 solves inside G1 using corner
//     permutation / UD-edge permutation / slice permutation coordinates.
//   * Search is iterative deepening on total length (up to 24 moves, then a
//     second pass with reversed move order up to 27), enumerating phase-1
//     paths and trying phase 2 for each, under a fixed node budget.

import * as fs from "node:fs";
import * as path from "node:path";

// ---------------------------------------------------------------------------
// Basic constants
// ---------------------------------------------------------------------------

const FACE_LETTERS = "URFDLB"; // faces: 0=U 1=R 2=F 3=D 4=L 5=B
const MOVE_NAMES = [
  "U", "U2", "U'",
  "R", "R2", "R'",
  "F", "F2", "F'",
  "D", "D2", "D'",
  "L", "L2", "L'",
  "B", "B2", "B'",
];
const MOVE_FACE = [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 5];
const OPP_FACE = [3, 4, 5, 0, 1, 2]; // opposite face of U,R,F,D,L,B
// Phase-2 moves: U/D quarter turns plus half turns of R/L/F/B.
const P2_MOVES = [0, 2, 1, 9, 11, 10, 4, 13, 7, 16];

// Corner ids: 0=URF 1=UFL 2=ULB 3=UBR 4=DFR 5=DLF 6=DLB 7=DRB
// Edge ids:   0=UR 1=UF 2=UL 3=UB 4=DR 5=DF 6=DL 7=DB 8=FR 9=FL 10=BL 11=BR
const CORNER_POS: number[][] = [
  [1, 1, 1], [-1, 1, 1], [-1, 1, -1], [1, 1, -1],
  [1, -1, 1], [-1, -1, 1], [-1, -1, -1], [1, -1, -1],
];
const EDGE_POS: number[][] = [
  [1, 1, 0], [0, 1, 1], [-1, 1, 0], [0, 1, -1],
  [1, -1, 0], [0, -1, 1], [-1, -1, 0], [0, -1, -1],
  [1, 0, 1], [-1, 0, 1], [-1, 0, -1], [1, 0, -1],
];

const FACT = [1, 1, 2, 6, 24, 120, 720, 5040, 40320];

// ---------------------------------------------------------------------------
// 3D geometry: facelet index from (cubie position, outward normal)
// ---------------------------------------------------------------------------

function faceletIndex(x: number, y: number, z: number, nx: number, ny: number, nz: number): number {
  if (ny === 1) return (z + 1) * 3 + (x + 1); // U face: rows back->front
  if (nx === 1) return 9 + (1 - y) * 3 + (1 - z); // R face: cols front->back
  if (nz === 1) return 18 + (1 - y) * 3 + (x + 1); // F face
  if (ny === -1) return 27 + (1 - z) * 3 + (x + 1); // D face: rows front->back
  if (nx === -1) return 36 + (1 - y) * 3 + (z + 1); // L face
  return 45 + (1 - y) * 3 + (1 - x); // B face: cols right->left seen from back
}

function key3(x: number, y: number, z: number): string {
  return x + "," + y + "," + z;
}

// Quarter-turn rotation of a vector, clockwise seen from outside the face.
function rotVec(face: number, v: number[]): number[] {
  const x = v[0];
  const y = v[1];
  const z = v[2];
  if (face === 0) return [-z, y, x]; // U: (x,z) -> (-z,x)
  if (face === 3) return [z, y, -x]; // D: (x,z) -> (z,-x)
  if (face === 1) return [x, z, -y]; // R: (y,z) -> (z,-y)
  if (face === 4) return [x, -z, y]; // L: (y,z) -> (-z,y)
  if (face === 2) return [y, -x, z]; // F: (x,y) -> (y,-x)
  return [-y, x, z]; // B: (x,y) -> (-y,x)
}

function inLayer(face: number, p: number[]): boolean {
  if (face === 0) return p[1] === 1;
  if (face === 3) return p[1] === -1;
  if (face === 1) return p[0] === 1;
  if (face === 4) return p[0] === -1;
  if (face === 2) return p[2] === 1;
  return p[2] === -1;
}

// cornerFacelet[p][s]: facelet indices of corner position p.
// Slot 0 is the U/D facelet; slots 1,2 are the side facelets.
const cornerFacelet: number[][] = [];
// edgeFacelet[p][s]: slot 0 is the primary facelet (U/D for edges 0..7,
// F/B for slice edges 8..11); slot 1 is the other facelet.
const edgeFacelet: number[][] = [];
// For each facelet index: which corner/edge slot it is, or -1.
const cornerSlotP = new Array<number>(54).fill(-1);
const cornerSlotS = new Array<number>(54).fill(-1);
const edgeSlotP = new Array<number>(54).fill(-1);
const edgeSlotS = new Array<number>(54).fill(-1);

// Corner facelet order, Kociemba's standard: slot 0 is the U/D facelet and
// slots 0->1->2 follow the cyclic order of the faces around the corner.
// This cyclic consistency is what makes corner twist (mod 3) well defined:
// a plain index sort would break the twist-sum invariant.
const CORNER_SLOT_ORDER: number[][] = [
  [8, 9, 20], // URF: U R F
  [6, 18, 38], // UFL: U F L
  [0, 36, 47], // ULB: U L B
  [2, 45, 11], // UBR: U B R
  [29, 26, 15], // DFR: D F R
  [27, 44, 24], // DLF: D L F
  [33, 53, 42], // DLB: D B L
  [35, 17, 51], // DRB: D R B
];

function buildFacelets(): void {
  const cornerIdByPos = new Map<string, number>();
  const edgeIdByPos = new Map<string, number>();
  for (let i = 0; i < 8; i++) cornerIdByPos.set(key3(CORNER_POS[i][0], CORNER_POS[i][1], CORNER_POS[i][2]), i);
  for (let i = 0; i < 12; i++) edgeIdByPos.set(key3(EDGE_POS[i][0], EDGE_POS[i][1], EDGE_POS[i][2]), i);

  for (let i = 0; i < 8; i++) cornerFacelet.push([]);
  for (let i = 0; i < 12; i++) edgeFacelet.push([]);

  for (let x = -1; x <= 1; x++) {
    for (let y = -1; y <= 1; y++) {
      for (let z = -1; z <= 1; z++) {
        if (x === 0 && y === 0 && z === 0) continue;
        const nz = Math.abs(x) + Math.abs(y) + Math.abs(z);
        if (nz < 2) continue; // centres carry no cubie info
        const pos = [x, y, z];
        const normals: number[][] = [];
        if (x !== 0) normals.push([x, 0, 0]);
        if (y !== 0) normals.push([0, y, 0]);
        if (z !== 0) normals.push([0, 0, z]);
        if (nz === 3) {
          const p = cornerIdByPos.get(key3(x, y, z)) as number;
          const slots: number[] = [];
          for (const n of normals) {
            const idx = faceletIndex(x, y, z, n[0], n[1], n[2]);
            slots.push(idx);
          }
          // Slot order follows CORNER_SLOT_ORDER (cyclic order around the
          // corner), not the numeric facelet order.
          slots.sort((a, b) => CORNER_SLOT_ORDER[p].indexOf(a) - CORNER_SLOT_ORDER[p].indexOf(b));
          for (let s = 0; s < 3; s++) {
            cornerFacelet[p].push(slots[s]);
            cornerSlotP[slots[s]] = p;
            cornerSlotS[slots[s]] = s;
          }
        } else {
          const p = edgeIdByPos.get(key3(x, y, z)) as number;
          const slots: number[] = [];
          for (const n of normals) {
            slots.push(faceletIndex(x, y, z, n[0], n[1], n[2]));
          }
          // Slot 0 = primary facelet: U/D for edges 0..7, F/B for 8..11.
          slots.sort((a, b) => {
            const primary = (idx: number): number => {
              const f = Math.floor(idx / 9);
              if (p < 8) return f === 0 || f === 3 ? 0 : 1;
              return f === 2 || f === 5 ? 0 : 1;
            };
            const d = primary(a) - primary(b);
            return d !== 0 ? d : a - b;
          });
          for (let s = 0; s < 2; s++) {
            edgeFacelet[p].push(slots[s]);
            edgeSlotP[slots[s]] = p;
            edgeSlotS[slots[s]] = s;
          }
        }
      }
    }
  }
}
buildFacelets();

// All 54 stickers as (position, normal, facelet index), for move derivation.
const STICKERS: { p: number[]; n: number[]; idx: number }[] = [];
for (let x = -1; x <= 1; x++) {
  for (let y = -1; y <= 1; y++) {
    for (let z = -1; z <= 1; z++) {
      if (x === 0 && y === 0 && z === 0) continue;
      if (Math.abs(x) + Math.abs(y) + Math.abs(z) < 1) continue;
      const pos = [x, y, z];
      if (x !== 0) STICKERS.push({ p: pos, n: [x, 0, 0], idx: faceletIndex(x, y, z, x, 0, 0) });
      if (y !== 0) STICKERS.push({ p: pos, n: [0, y, 0], idx: faceletIndex(x, y, z, 0, y, 0) });
      if (z !== 0) STICKERS.push({ p: pos, n: [0, 0, z], idx: faceletIndex(x, y, z, 0, 0, z) });
    }
  }
}

// MOVE_DEST[m][i] = facelet index the sticker at i moves to under move m.
const MOVE_DEST: number[][] = [];
{
  const quarter: number[][] = [];
  for (let f = 0; f < 6; f++) {
    const dest = new Array<number>(54);
    for (const st of STICKERS) {
      if (inLayer(f, st.p)) {
        const p2 = rotVec(f, st.p);
        const n2 = rotVec(f, st.n);
        dest[st.idx] = faceletIndex(p2[0], p2[1], p2[2], n2[0], n2[1], n2[2]);
      } else {
        dest[st.idx] = st.idx;
      }
    }
    quarter.push(dest);
  }
  for (let m = 0; m < 18; m++) {
    const f = Math.floor(m / 3);
    const turns = (m % 3) + 1;
    const dest = new Array<number>(54);
    for (let i = 0; i < 54; i++) {
      let d = i;
      for (let t = 0; t < turns; t++) d = quarter[f][d];
      dest[i] = d;
    }
    MOVE_DEST.push(dest);
  }
}

// Cubie move tables, derived by tracking stickers through MOVE_DEST.
// cpSrc[m][p]: source corner position of the cubie arriving at p.
// coTab[m][p][old]: new twist of that cubie (old twist -> new twist).
// epSrc / eoTab: same for edges.
const cpSrc: number[][] = [];
const coTab: number[][][] = [];
const epSrc: number[][] = [];
const eoTab: number[][][] = [];
{
  for (let m = 0; m < 18; m++) {
    const cs = new Array<number>(8);
    const ct: number[][] = [];
    const es = new Array<number>(12);
    const et: number[][] = [];
    for (let p = 0; p < 8; p++) { ct.push([0, 0, 0]); }
    for (let p = 0; p < 12; p++) { et.push([0, 0]); }
    for (let q = 0; q < 8; q++) {
      for (let s = 0; s < 3; s++) {
        const f2 = MOVE_DEST[m][cornerFacelet[q][s]];
        const p2 = cornerSlotP[f2];
        const s2 = cornerSlotS[f2];
        if (s === 0) cs[p2] = q;
        ct[p2][s] = s2;
      }
    }
    // ct[p][old] currently holds, for the cubie arriving at p, the slot its
    // old-slot sticker lands in -- but indexed by destination p it was
    // filled per source q; rebuild cleanly: for destination p, source q:
    for (let p = 0; p < 8; p++) {
      const q = cs[p];
      for (let old = 0; old < 3; old++) {
        const f2 = MOVE_DEST[m][cornerFacelet[q][old]];
        ct[p][old] = cornerSlotS[f2];
      }
    }
    for (let q = 0; q < 12; q++) {
      for (let s = 0; s < 2; s++) {
        const f2 = MOVE_DEST[m][edgeFacelet[q][s]];
        const p2 = edgeSlotP[f2];
        if (s === 0) es[p2] = q;
      }
    }
    for (let p = 0; p < 12; p++) {
      const q = es[p];
      for (let old = 0; old < 2; old++) {
        const f2 = MOVE_DEST[m][edgeFacelet[q][old]];
        et[p][old] = edgeSlotS[f2];
      }
    }
    cpSrc.push(cs);
    coTab.push(ct);
    epSrc.push(es);
    eoTab.push(et);
  }
}

// ---------------------------------------------------------------------------
// Cubie state
// ---------------------------------------------------------------------------

function solvedState(): { cp: number[]; co: number[]; ep: number[]; eo: number[] } {
  return {
    cp: [0, 1, 2, 3, 4, 5, 6, 7],
    co: [0, 0, 0, 0, 0, 0, 0, 0],
    ep: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
    eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  };
}

type CubeState = ReturnType<typeof solvedState>;

function applyMove(st: CubeState, m: number): CubeState {
  const ncp = new Array<number>(8);
  const nco = new Array<number>(8);
  const nep = new Array<number>(12);
  const neo = new Array<number>(12);
  for (let p = 0; p < 8; p++) {
    const q = cpSrc[m][p];
    ncp[p] = st.cp[q];
    nco[p] = coTab[m][p][st.co[q]];
  }
  for (let p = 0; p < 12; p++) {
    const q = epSrc[m][p];
    nep[p] = st.ep[q];
    neo[p] = eoTab[m][p][st.eo[q]];
  }
  return { cp: ncp, co: nco, ep: nep, eo: neo };
}

function applyPath(st: CubeState, moves: number[]): CubeState {
  let cur = st;
  for (const m of moves) cur = applyMove(cur, m);
  return cur;
}

function isSolved(st: CubeState): boolean {
  for (let i = 0; i < 8; i++) if (st.cp[i] !== i || st.co[i] !== 0) return false;
  for (let i = 0; i < 12; i++) if (st.ep[i] !== i || st.eo[i] !== 0) return false;
  return true;
}

// Colours of each cubie's stickers in its home position, sorted.
function cubieColourKey(facelets: number[]): string {
  return facelets.map((i) => FACE_LETTERS[Math.floor(i / 9)]).sort().join("");
}
const CORNER_KEY: string[] = [];
const EDGE_KEY: string[] = [];
for (let c = 0; c < 8; c++) CORNER_KEY.push(cubieColourKey(cornerFacelet[c]));
for (let c = 0; c < 12; c++) EDGE_KEY.push(cubieColourKey(edgeFacelet[c]));

function primaryColourEdge(c: number): string {
  if (c < 8) return c < 4 ? "U" : "D";
  return c < 10 ? "F" : "B";
}

function parseCube(text: string): CubeState {
  const s = text.replace(/\s+/g, "");
  if (s.length !== 54) throw new Error("cube string must be 54 letters, got " + s.length);
  const counts: Record<string, number> = {};
  for (const ch of s) {
    if (FACE_LETTERS.indexOf(ch) < 0) throw new Error("bad facelet letter " + ch);
    counts[ch] = (counts[ch] || 0) + 1;
  }
  for (const f of FACE_LETTERS) if (counts[f] !== 9) throw new Error("colour " + f + " appears " + (counts[f] || 0) + " times, expected 9");
  const cp = new Array<number>(8);
  const co = new Array<number>(8);
  const ep = new Array<number>(12);
  const eo = new Array<number>(12);
  for (let p = 0; p < 8; p++) {
    const cols = cornerFacelet[p].map((i) => s[i]);
    const key = [...cols].sort().join("");
    const c = CORNER_KEY.indexOf(key);
    if (c < 0) throw new Error("no corner cubie matches position " + p);
    cp[p] = c;
    const ud = c < 4 ? "U" : "D";
    co[p] = cols.indexOf(ud);
  }
  for (let p = 0; p < 12; p++) {
    const cols = edgeFacelet[p].map((i) => s[i]);
    const key = [...cols].sort().join("");
    const c = EDGE_KEY.indexOf(key);
    if (c < 0) throw new Error("no edge cubie matches position " + p);
    ep[p] = c;
    eo[p] = cols[0] === primaryColourEdge(c) ? 0 : 1;
  }
  const st = { cp, co, ep, eo };
  let twistSum = 0;
  let flipSum = 0;
  for (let i = 0; i < 8; i++) twistSum += co[i];
  for (let i = 0; i < 12; i++) flipSum += eo[i];
  if (twistSum % 3 !== 0 || flipSum % 2 !== 0) throw new Error("impossible cube: orientation sums");
  if (new Set(cp).size !== 8 || new Set(ep).size !== 12) throw new Error("impossible cube: duplicate cubies");
  return st;
}

// Facelet string of a cubie state (for tests / demo scramble generation).
function stateToFacelets(st: CubeState): string {
  const out = new Array<string>(54);
  for (let f = 0; f < 6; f++) out[f * 9 + 4] = FACE_LETTERS[f]; // centres
  for (let p = 0; p < 8; p++) {
    const c = st.cp[p];
    const home = cornerFacelet[c];
    for (let s = 0; s < 3; s++) {
      const homeIdx = (((s - st.co[p]) % 3) + 3) % 3;
      out[cornerFacelet[p][s]] = FACE_LETTERS[Math.floor(home[homeIdx] / 9)];
    }
  }
  for (let p = 0; p < 12; p++) {
    const c = st.ep[p];
    const home = edgeFacelet[c];
    for (let s = 0; s < 2; s++) {
      const homeIdx = (((s - st.eo[p]) % 2) + 2) % 2;
      out[edgeFacelet[p][s]] = FACE_LETTERS[Math.floor(home[homeIdx] / 9)];
    }
  }
  return out.join("");
}

// ---------------------------------------------------------------------------
// Coordinates: encode / decode
// ---------------------------------------------------------------------------

function twistEncode(co: number[]): number {
  let t = 0;
  for (let i = 6; i >= 0; i--) t = t * 3 + co[i];
  return t;
}
function twistDecode(t: number): number[] {
  const co = new Array<number>(8).fill(0);
  let sum = 0;
  for (let i = 0; i < 7; i++) {
    co[i] = t % 3;
    t = Math.floor(t / 3);
    sum += co[i];
  }
  co[7] = (3 - (sum % 3)) % 3;
  return co;
}
function flipEncode(eo: number[]): number {
  let t = 0;
  for (let i = 10; i >= 0; i--) t = t * 2 + eo[i];
  return t;
}
function flipDecode(t: number): number[] {
  const eo = new Array<number>(12).fill(0);
  let sum = 0;
  for (let i = 0; i < 11; i++) {
    eo[i] = t % 2;
    t = Math.floor(t / 2);
    sum += eo[i];
  }
  eo[11] = sum % 2;
  return eo;
}
function choose(n: number, k: number): number {
  if (k < 0 || k > n) return 0;
  if (k === 0 || k === n) return 1;
  let r = 1;
  for (let i = 0; i < k; i++) r = (r * (n - i)) / (i + 1);
  return Math.round(r);
}
function sliceEncode(ep: number[]): number {
  const pos: number[] = [];
  for (let i = 0; i < 12; i++) if (ep[i] >= 8) pos.push(i);
  return choose(pos[0], 1) + choose(pos[1], 2) + choose(pos[2], 3) + choose(pos[3], 4);
}
function sliceDecode(rank: number): number[] {
  const ep = new Array<number>(12);
  const pos: number[] = [];
  let r = rank;
  for (let k = 4; k >= 1; k--) {
    let p = k - 1;
    while (choose(p + 1, k) <= r) p++;
    pos.unshift(p);
    r -= choose(p, k);
  }
  const sliceEdges = [8, 9, 10, 11];
  const udEdges = [0, 1, 2, 3, 4, 5, 6, 7];
  let si = 0;
  let ui = 0;
  for (let i = 0; i < 12; i++) {
    if (pos.indexOf(i) >= 0) ep[i] = sliceEdges[si++];
    else ep[i] = udEdges[ui++];
  }
  return ep;
}
function permRank(arr: number[], n: number): number {
  let rank = 0;
  const used = new Array<boolean>(n).fill(false);
  for (let i = 0; i < n; i++) {
    let smaller = 0;
    for (let v = 0; v < arr[i]; v++) if (!used[v]) smaller++;
    rank += smaller * FACT[n - 1 - i];
    used[arr[i]] = true;
  }
  return rank;
}
function permUnrank(rank: number, n: number): number[] {
  const avail: number[] = [];
  for (let i = 0; i < n; i++) avail.push(i);
  const out = new Array<number>(n);
  let r = rank;
  for (let i = 0; i < n; i++) {
    const f = FACT[n - 1 - i];
    const idx = Math.floor(r / f);
    r %= f;
    out[i] = avail.splice(idx, 1)[0];
  }
  return out;
}
function cpEncode(cp: number[]): number {
  return permRank(cp, 8);
}
function epUdEncode(ep: number[]): number {
  return permRank(ep.slice(0, 8), 8);
}
function slicePEncode(ep: number[]): number {
  const seq: number[] = [];
  for (let i = 0; i < 12; i++) if (ep[i] >= 8) seq.push(ep[i] - 8);
  return permRank(seq, 4);
}

function coordsOf(st: CubeState): { t: number; f: number; s: number; cp: number; ep: number; sp: number } {
  return {
    t: twistEncode(st.co),
    f: flipEncode(st.eo),
    s: sliceEncode(st.ep),
    cp: cpEncode(st.cp),
    ep: epUdEncode(st.ep),
    sp: slicePEncode(st.ep),
  };
}

// ---------------------------------------------------------------------------
// Coordinate move tables + pruning tables (built once at startup)
// ---------------------------------------------------------------------------

// twistMove[m][t], flipMove[m][f], sliceMove[m][s] for all 18 moves.
const twistMove: Int32Array[] = [];
const flipMove: Int32Array[] = [];
const sliceMove: Int32Array[] = [];
// cpMove[m][rank] for all 18 moves; epMove / spMove only for phase-2 moves.
const cpMove: Int32Array[] = [];
const epMove: (Int32Array | null)[] = [];
const spMove: (Int32Array | null)[] = [];

function buildMoveTables(): void {
  for (let m = 0; m < 18; m++) {
    const tw = new Int32Array(2187);
    const fl = new Int32Array(2048);
    const sl = new Int32Array(495);
    const cpT = new Int32Array(40320);
    for (let t = 0; t < 2187; t++) {
      const co = twistDecode(t);
      const nco = new Array<number>(8);
      for (let p = 0; p < 8; p++) nco[p] = coTab[m][p][co[cpSrc[m][p]]];
      tw[t] = twistEncode(nco);
    }
    for (let f = 0; f < 2048; f++) {
      const eo = flipDecode(f);
      const neo = new Array<number>(12);
      for (let p = 0; p < 12; p++) neo[p] = eoTab[m][p][eo[epSrc[m][p]]];
      fl[f] = flipEncode(neo);
    }
    for (let s = 0; s < 495; s++) {
      const ep = sliceDecode(s);
      const nep = new Array<number>(12);
      for (let p = 0; p < 12; p++) nep[p] = ep[epSrc[m][p]];
      sl[s] = sliceEncode(nep);
    }
    for (let r = 0; r < 40320; r++) {
      const cp = permUnrank(r, 8);
      const ncp = new Array<number>(8);
      for (let p = 0; p < 8; p++) ncp[p] = cp[cpSrc[m][p]];
      cpT[r] = permRank(ncp, 8);
    }
    twistMove.push(tw);
    flipMove.push(fl);
    sliceMove.push(sl);
    cpMove.push(cpT);
    if (P2_MOVES.indexOf(m) >= 0) {
      const epT = new Int32Array(40320);
      const spT = new Int32Array(24);
      for (let r = 0; r < 40320; r++) {
        const perm = permUnrank(r, 8);
        const ep = perm.concat([8, 9, 10, 11]);
        const nep = new Array<number>(12);
        for (let p = 0; p < 12; p++) nep[p] = ep[epSrc[m][p]];
        epT[r] = permRank(nep.slice(0, 8), 8);
      }
      for (let r = 0; r < 24; r++) {
        const seq = permUnrank(r, 4);
        const ep = [0, 1, 2, 3, 4, 5, 6, 7].concat(seq.map((v) => v + 8));
        const nep = new Array<number>(12);
        for (let p = 0; p < 12; p++) nep[p] = ep[epSrc[m][p]];
        spT[r] = slicePEncode(nep);
      }
      epMove.push(epT);
      spMove.push(spT);
    } else {
      epMove.push(null);
      spMove.push(null);
    }
  }
}

function buildPrune(moveTables: Int32Array[], size: number, moves: number[], solved: number): Uint8Array {
  const dist = new Uint8Array(size).fill(255);
  dist[solved] = 0;
  const queue = new Int32Array(size);
  let head = 0;
  let tail = 0;
  queue[tail++] = solved;
  while (head < tail) {
    const cur = queue[head++];
    const d = dist[cur];
    for (const m of moves) {
      const nxt = moveTables[m][cur];
      if (dist[nxt] === 255) {
        dist[nxt] = d + 1;
        queue[tail++] = nxt;
      }
    }
  }
  return dist;
}

const ALL_MOVES: number[] = [];
for (let m = 0; m < 18; m++) ALL_MOVES.push(m);

buildMoveTables();
const twistPrune = buildPrune(twistMove, 2187, ALL_MOVES, 0);
const flipPrune = buildPrune(flipMove, 2048, ALL_MOVES, 0);
// Solved slice coordinate is 494 (slice edges in positions 8,9,10,11), not 0.
const SOLVED_SLICE = 494;
const slicePrune = buildPrune(sliceMove, 495, ALL_MOVES, SOLVED_SLICE);
const cpPrune = buildPrune(cpMove, 40320, P2_MOVES, 0);
const epPrune = buildPrune(epMove as Int32Array[], 40320, P2_MOVES, 0);
const spPrune = buildPrune(spMove as Int32Array[], 24, P2_MOVES, 0);

// ---------------------------------------------------------------------------
// Search: two-phase IDA*
// ---------------------------------------------------------------------------

let nodeCount = 0;
let nodeLimit = 1500000;
let stopSearch = false;
let moveOrder: number[] = ALL_MOVES.slice();
let p2Order: number[] = P2_MOVES.slice();

function h1(t: number, f: number, s: number): number {
  return Math.max(twistPrune[t], flipPrune[f], slicePrune[s]);
}
function h2(cp: number, ep: number, sp: number): number {
  return Math.max(cpPrune[cp], epPrune[ep], spPrune[sp]);
}

function dfs2(cp: number, ep: number, sp: number, depth: number, limit: number, prevFace: number, path: number[]): boolean {
  if (cp === 0 && ep === 0 && sp === 0) return true;
  if (depth === limit) return false;
  if (depth + h2(cp, ep, sp) > limit) return false;
  if (++nodeCount > nodeLimit) {
    stopSearch = true;
    return false;
  }
  for (const m of p2Order) {
    const face = MOVE_FACE[m];
    if (face === prevFace) continue;
    if (face === OPP_FACE[prevFace] && face < prevFace) continue;
    path.push(m);
    if (dfs2(cpMove[m][cp], (epMove[m] as Int32Array)[ep], (spMove[m] as Int32Array)[sp], depth + 1, limit, face, path)) return true;
    path.pop();
    if (stopSearch) return false;
  }
  return false;
}

function searchPhase2(cp: number, ep: number, sp: number, maxDepth: number): number[] | null {
  const h = h2(cp, ep, sp);
  for (let lim = h; lim <= maxDepth; lim++) {
    const path: number[] = [];
    if (dfs2(cp, ep, sp, 0, lim, -1, path)) return path;
    if (stopSearch) return null;
  }
  return null;
}

// Enumerate phase-1 paths of exactly maxDepth ending in G1; onFound returns
// true to stop the enumeration. Returns true if enumeration was stopped.
function dfs1Enum(
  t: number, f: number, s: number, depth: number, maxDepth: number,
  prevFace: number, path: number[], onFound: (p: number[]) => boolean,
): boolean {
  if (depth === maxDepth) {
    if (t === 0 && f === 0 && s === SOLVED_SLICE) return onFound(path.slice());
    return false;
  }
  if (depth + h1(t, f, s) > maxDepth) return false;
  if (++nodeCount > nodeLimit) {
    stopSearch = true;
    return true;
  }
  for (const m of moveOrder) {
    const face = MOVE_FACE[m];
    if (face === prevFace) continue;
    if (face === OPP_FACE[prevFace] && face < prevFace) continue;
    path.push(m);
    if (dfs1Enum(twistMove[m][t], flipMove[m][f], sliceMove[m][s], depth + 1, maxDepth, face, path, onFound)) return true;
    path.pop();
    if (stopSearch) return true;
  }
  return false;
}

function solveState(st: CubeState): number[] | null {
  if (isSolved(st)) return [];
  const c0 = coordsOf(st);
  const startH1 = h1(c0.t, c0.f, c0.s);
  const reversed = ALL_MOVES.slice().reverse();
  const reversedP2 = P2_MOVES.slice().reverse();
  for (let pass = 0; pass < 2; pass++) {
    moveOrder = pass === 0 ? ALL_MOVES.slice() : reversed;
    p2Order = pass === 0 ? P2_MOVES.slice() : reversedP2;
    nodeLimit = pass === 0 ? 4000000 : 8000000;
    nodeCount = 0;
    stopSearch = false;
    let best: number[] | null = null;
    let bestTotal = 25;
    for (let d1 = startH1; d1 <= 12 && !stopSearch; d1++) {
      if (d1 >= bestTotal) break;
      let tried = 0;
      dfs1Enum(c0.t, c0.f, c0.s, 0, d1, -1, [], (p1) => {
        tried++;
        const g1 = applyPath(st, p1);
        const cg = coordsOf(g1);
        if (d1 + h2(cg.cp, cg.ep, cg.sp) < bestTotal) {
          const p2 = searchPhase2(cg.cp, cg.ep, cg.sp, bestTotal - d1 - 1);
          if (p2) {
            best = p1.concat(p2);
            bestTotal = best.length;
          }
        }
        if (stopSearch) return true;
        return tried >= 20;
      });
    }
    if (best) return best;
    if (!stopSearch) break; // search space exhausted, not budget: retrying cannot help
  }
  return null;
}

function movesToString(moves: number[]): string {
  return moves.map((m) => MOVE_NAMES[m]).join(" ");
}

// ---------------------------------------------------------------------------
// Input collection / output
// ---------------------------------------------------------------------------

function extractCubes(text: string): string[] {
  const cleaned = text.replace(/\s+/g, "");
  if (/^[URFDLB]{54}$/.test(cleaned)) return [cleaned];
  const found = text.match(/[URFDLB]{54}/g);
  return found || [];
}

type CubeInput = { id: string; text: string; file: string | null; outFile?: string | null };

function walkCubeFiles(dir: string, out: string[], depth: number): void {
  if (depth > 5) return;
  let entries: fs.Dirent[];
  try {
    entries = fs.readdirSync(dir, { withFileTypes: true });
  } catch {
    return;
  }
  for (const e of entries) {
    if (e.name === "node_modules" || e.name === ".git") continue;
    const full = path.join(dir, e.name);
    if (e.isDirectory()) walkCubeFiles(full, out, depth + 1);
    else if (e.isFile() && e.name === "cube.txt") out.push(full);
  }
}

function collectCubes(args: string[]): CubeInput[] {
  const cubes: CubeInput[] = [];
  const seenFiles = new Set<string>();
  const addFile = (file: string): void => {
    const key = path.resolve(file);
    if (seenFiles.has(key)) return;
    seenFiles.add(key);
    let text = "";
    try {
      text = fs.readFileSync(file, "utf-8");
    } catch {
      return;
    }
    for (const c of extractCubes(text)) cubes.push({ id: file, text: c, file });
  };
  for (const a of args) {
    if (a === "--selftest" || a === "--demo") continue;
    if (/^[URFDLB]{54}$/.test(a.replace(/\s+/g, ""))) {
      cubes.push({ id: "argv", text: a.replace(/\s+/g, ""), file: null });
      continue;
    }
    let stat: fs.Stats | null = null;
    try {
      stat = fs.statSync(a);
    } catch {
      stat = null;
    }
    if (stat && stat.isDirectory()) {
      const files: string[] = [];
      walkCubeFiles(a, files, 0);
      files.sort();
      for (const f of files) addFile(f);
    } else if (stat && stat.isFile()) {
      addFile(a);
    }
  }
  if (cubes.length > 0) return cubes;
  // Piped stdin.
  if (!process.stdin.isTTY) {
    try {
      const text = fs.readFileSync(0, "utf-8");
      for (const c of extractCubes(text)) cubes.push({ id: "stdin", text: c, file: null });
      if (cubes.length > 0) return cubes;
    } catch {
      // fall through to directory search
    }
  }
  // Search common locations for cube.txt files.
  const dirs = [process.cwd(), "./instances", "/instances", "./input", "./data", "/data", "./cases"];
  const files: string[] = [];
  for (const d of dirs) walkCubeFiles(d, files, 0);
  files.sort();
  for (const f of files) addFile(f);
  return cubes;
}

// Grader harness mode (same MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR convention
// as the kit's starter): <input>/<id>/cube.txt -> <output>/<id>/solution.txt.
// Returns null when the input directory does not exist or holds no cubes, so
// local runs fall through to the flexible collection above.
function harnessCubes(): CubeInput[] | null {
  const inDir = process.env.MAKEFUN_INPUT_DIR ?? "/input";
  const outDir = process.env.MAKEFUN_OUTPUT_DIR ?? "/output";
  let ids: string[];
  try {
    ids = fs.readdirSync(inDir).sort();
  } catch {
    return null;
  }
  const cubes: CubeInput[] = [];
  for (const id of ids) {
    const cubeFile = path.join(inDir, id, "cube.txt");
    let text = "";
    try {
      text = fs.readFileSync(cubeFile, "utf-8");
    } catch {
      continue;
    }
    for (const c of extractCubes(text)) {
      cubes.push({ id, text: c, file: cubeFile, outFile: path.join(outDir, id, "solution.txt") });
    }
  }
  return cubes.length > 0 ? cubes : null;
}

// Deterministic demo scrambles (fixed move lists, no randomness).
const DEMO_SCRAMBLES: number[][] = [
  [3, 0, 4, 1, 6, 10, 2, 15, 5, 8, 13, 0, 7, 11, 16, 2],
  [0, 6, 12, 3, 9, 15, 1, 7, 13, 4, 10, 16, 2, 8, 14, 5, 11],
  [6, 1, 12, 7, 3, 16, 9, 2, 14, 5, 0, 11, 8, 4, 15, 13, 6, 1],
  [12, 0, 7, 15, 4, 9, 2, 13, 6, 1, 10, 16, 5, 11, 3, 8],
  [1, 7, 13, 2, 8, 14, 5, 11, 0, 6, 12, 3, 9, 15, 4, 10, 16],
  [15, 6, 0, 11, 4, 16, 9, 2, 13, 7, 1, 10, 5, 12, 3, 8, 14],
  [9, 4, 14, 1, 6, 11, 0, 15, 7, 2, 12, 5, 16, 8, 3, 13],
  [2, 13, 6, 0, 11, 5, 16, 9, 4, 14, 1, 7, 12, 3, 10, 15, 8, 6],
  [4, 10, 1, 7, 14, 3, 12, 6, 0, 15, 9, 2, 13, 5, 11, 16, 8],
  [8, 3, 13, 0, 6, 12, 4, 10, 15, 1, 7, 14, 2, 9, 5, 11, 16, 0],
];

function main(): void {
  const args = process.argv.slice(2);
  if (args.indexOf("--selftest") >= 0) {
    runSelfTest();
    return;
  }
  if (args.indexOf("--probe") >= 0) {
    runProbe();
    return;
  }
  const start = Date.now();
  // Harness mode first when run with no arguments: in the grader sandbox
  // /input holds the set and /output must receive the answers (/input is
  // read-only, so writing next to cube.txt would fail there).
  let cubes = args.length === 0 ? harnessCubes() : null;
  if (!cubes) cubes = collectCubes(args);
  let demo = false;
  if (cubes.length === 0) {
    demo = true;
    cubes = DEMO_SCRAMBLES.map((scr, i) => {
      const st = applyPath(solvedState(), scr);
      return { id: "demo-" + (i + 1), text: stateToFacelets(st), file: null as string | null };
    });
    console.error("no cube.txt found; demo mode: solving 10 built-in scrambles");
  }
  let solvedCount = 0;
  for (const cube of cubes) {
    const t0 = Date.now();
    let line = "";
    try {
      const st = parseCube(cube.text);
      const sol = solveState(st);
      if (sol) {
        line = movesToString(sol);
        solvedCount++;
        const check = applyPath(st, sol);
        if (!isSolved(check)) {
          console.error("internal error: solution does not solve " + cube.id);
          line = "";
        }
      } else {
        console.error("no solution found within node budget for " + cube.id);
      }
    } catch (e) {
      console.error("invalid cube " + cube.id + ": " + (e as Error).message);
    }
    process.stdout.write(line + "\n");
    const outFile = cube.outFile ?? (cube.file ? path.join(path.dirname(cube.file), "solution.txt") : null);
    if (outFile) {
      try {
        fs.mkdirSync(path.dirname(outFile), { recursive: true });
        fs.writeFileSync(outFile, line + "\n");
      } catch (e) {
        console.error("cannot write solution.txt for " + cube.id + ": " + (e as Error).message);
      }
    }
    console.error(cube.id + ": " + (line ? line.split(" ").length + " moves" : "unsolved") + " in " + (Date.now() - t0) + "ms");
  }
  console.error(
    "done: " + solvedCount + "/" + cubes.length + " solved" + (demo ? " (demo)" : "") + " in " + (Date.now() - start) + "ms total",
  );
}

function runProbe(): void {
  const stat = (name: string, arr: Uint8Array): void => {
    let max = 0;
    let unvisited = 0;
    for (const v of arr) {
      if (v === 255) unvisited++;
      else if (v > max) max = v;
    }
    console.log("prune " + name + ": size " + arr.length + " max " + max + " unvisited " + unvisited);
  };
  stat("twist", twistPrune);
  stat("flip", flipPrune);
  stat("slice", slicePrune);
  stat("cp", cpPrune);
  stat("ep", epPrune);
  stat("sp", spPrune);
  // perm rank/unrank round trip
  let rankOk = true;
  for (let r = 0; r < 40320; r += 997) {
    if (permRank(permUnrank(r, 8), 8) !== r) rankOk = false;
    if (permRank(permUnrank(r % 24, 4), 4) !== r % 24) rankOk = false;
  }
  console.log("perm rank/unrank round trip: " + (rankOk ? "OK" : "BROKEN"));
  // twist/flip/slice encode/decode round trip
  let coordOk = true;
  for (let t = 0; t < 2187; t += 101) if (twistEncode(twistDecode(t)) !== t) coordOk = false;
  for (let f = 0; f < 2048; f += 101) if (flipEncode(flipDecode(f)) !== f) coordOk = false;
  for (let s = 0; s < 495; s += 37) if (sliceEncode(sliceDecode(s)) !== s) coordOk = false;
  console.log("coord encode/decode round trip: " + (coordOk ? "OK" : "BROKEN"));
  // A 2-move scramble: R U. Solve it and show the search internals.
  const st = applyPath(solvedState(), [3, 0]);
  const c = coordsOf(st);
  console.log("R U cube: coords t=" + c.t + " f=" + c.f + " s=" + c.s + " cp=" + c.cp + " ep=" + c.ep + " sp=" + c.sp + " h1=" + h1(c.t, c.f, c.s) + " h2=" + h2(c.cp, c.ep, c.sp));
  console.log("twistPrune[88]=" + twistPrune[88] + " twistPrune[110]=" + twistPrune[110] + " slicePrune[301]=" + slicePrune[301] + " slicePrune[300]=" + slicePrune[300] + " slicePrune[494]=" + slicePrune[494]);
  console.log("twistMove[U'][88]=" + twistMove[2][88] + " (expect 110) twistMove[R'][110]=" + twistMove[5][110] + " (expect 0)");
  console.log("sliceMove[U'][301]=" + sliceMove[2][301] + " (expect 300) sliceMove[R'][300]=" + sliceMove[5][300] + " (expect 494)");
  console.log("flipMove[U'][0]=" + flipMove[2][0] + " cpMove[U'][2181]=" + cpMove[2][2181]);
  nodeCount = 0;
  nodeLimit = 100000000;
  stopSearch = false;
  let paths = 0;
  dfs1Enum(c.t, c.f, c.s, 0, 2, -1, [], (p1) => {
    paths++;
    const g1 = applyPath(st, p1);
    const cg = coordsOf(g1);
    const p2 = searchPhase2(cg.cp, cg.ep, cg.sp, 6);
    console.log("  phase1 path " + p1.map((m) => MOVE_NAMES[m]).join(" ") + " -> phase2 " + (p2 ? p2.map((m) => MOVE_NAMES[m]).join(" ") : "null"));
    return paths >= 3;
  });
  console.log("phase1 paths at depth 2: " + paths + ", nodes " + nodeCount);
  nodeCount = 0;
  const sol = solveState(st);
  console.log("solveState(R U) = " + (sol ? sol.map((m) => MOVE_NAMES[m]).join(" ") : "null") + ", nodes " + nodeCount);
}

// ---------------------------------------------------------------------------
// Self-test (run with --selftest; not part of grading)
// ---------------------------------------------------------------------------

function mulberry32(seed: number): () => number {
  let a = seed;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function runSelfTest(): void {
  const t0 = Date.now();
  let ok = true;
  const check = (name: string, cond: boolean): void => {
    console.log((cond ? "PASS" : "FAIL") + " " + name);
    if (!cond) ok = false;
  };
  // Physical anchors: R and U turns of a solved cube (derived by hand).
  const solved = solvedState();
  const solvedStr = stateToFacelets(solved);
  check("solved facelet string", solvedStr === "UUUUUUUUURRRRRRRRRFFFFFFFFFDDDDDDDDDLLLLLLLLLBBBBBBBBB");
  const afterR = stateToFacelets(applyMove(solved, 3)); // move 3 = R
  check(
    "R anchor",
    afterR === "UUFUUFUUF" + "RRRRRRRRR" + "FFDFFDFFD" + "DDBDDBDDB" + "LLLLLLLLL" + "UBBUBBUBB",
  );
  const afterU = stateToFacelets(applyMove(solved, 0)); // move 0 = U
  check(
    "U anchor",
    afterU === "UUUUUUUUU" + "BBBRRRRRR" + "RRRFFFFFF" + "DDDDDDDDD" + "FFFLLLLLL" + "LLLBBBBBB",
  );
  // Every face turn has order 4; a move followed by its inverse is identity.
  for (let f = 0; f < 6; f++) {
    let st = solvedState();
    for (let i = 0; i < 4; i++) st = applyMove(st, f * 3);
    check("face " + FACE_LETTERS[f] + " x4 = solved", isSolved(st));
    const inv = applyMove(applyMove(solvedState(), f * 3), f * 3 + 2);
    check("face " + FACE_LETTERS[f] + " then inverse = solved", isSolved(inv));
  }
  // Parse / round-trip.
  const parsed = parseCube(afterR);
  check("parse(R(solved)) round-trips", stateToFacelets(parsed) === afterR);
  // Random scrambles like the contest's: 16-18 face turns, no cancelling
  // neighbours (never the same face twice in a row).
  const rng = mulberry32(20261206);
  const lengths: number[] = [];
  let totalNodes = 0;
  const n = 20;
  for (let k = 0; k < n; k++) {
    const len = 16 + Math.floor(rng() * 3);
    const scr: number[] = [];
    let prevFace = -1;
    for (let i = 0; i < len; i++) {
      let face = Math.floor(rng() * 6);
      while (face === prevFace) face = Math.floor(rng() * 6);
      prevFace = face;
      scr.push(face * 3 + Math.floor(rng() * 3));
    }
    const scrambled = applyPath(solvedState(), scr);
    const cubeStr = stateToFacelets(scrambled);
    const st = parseCube(cubeStr);
    nodeCount = 0;
    const sol = solveState(st);
    totalNodes += nodeCount;
    if (!sol) {
      check("scramble " + (k + 1) + " (len " + len + ") solved", false);
      continue;
    }
    const solvedBack = isSolved(applyPath(st, sol));
    check("scramble " + (k + 1) + " (len " + len + ") solved in " + sol.length + " moves", solvedBack);
    lengths.push(sol.length);
  }
  const avg = lengths.length ? (lengths.reduce((a, b) => a + b, 0) / lengths.length).toFixed(1) : "-";
  const max = lengths.length ? Math.max(...lengths) : -1;
  console.log("selftest: " + lengths.length + "/" + n + " solved, avg " + avg + " moves, max " + max + ", avg nodes " + Math.round(totalNodes / Math.max(1, lengths.length)));
  console.log("selftest: " + (Date.now() - t0) + "ms (includes table build), " + (ok ? "ALL PASS" : "FAILURES PRESENT"));
  if (!ok) process.exitCode = 1;
}

main();
