// Fast drop-in for makefun-diff 1.0.0.
//
// Returns exactly makefun-diff's patch for every input, but faster. Same rule as
// the reference (vendor/makefun-diff/index.js in the kit): lines cut after every
// "\n", longest common prefix then suffix, Myers's greedy search between them
// with the deletion winning ties, and the same hunk format. Three changes make
// it fast on the large, near-identical texts this bounty draws:
//   1. lines are interned to integer ids once, so every comparison in the search
//      is an integer equality instead of a string memcmp;
//   2. the search keeps a flat V-array trace (one Int32Array per edit distance)
//      instead of jsdiff's persistent linked-list paths, so the inner loop
//      allocates nothing and the edit script is rebuilt by backtracking;
//   3. the patch is built from the runs with a single array join.
// No work is cached from one case to the next; each run(input) is standalone.

/** The patch's first word. */
const FORMAT = 'makefun-diff/1';

/** The kept lines a hunk shows before and after each change run. */
const CONTEXT = 3;

/** Run kinds. */
const KEEP = 0;
const DELETE = 1;
const INSERT = 2;

/**
 * A text's lines as integer ids, interned so equal lines share one id.
 * Lines keep their "\n" except a last line with none, exactly as the
 * reference tokenizes them. `lines` collects each distinct line string once,
 * so an id reads its text back for the patch. Returns the ids as an
 * Int32Array, trimmed to the line count.
 */
function tokenize(text, intern, lines) {
  const parts = text.split('\n');
  const last = parts.length - 1;
  const ids = new Int32Array(parts.length);
  let count = 0;
  for (let i = 0; i < last; i++) {
    const line = parts[i] + '\n';
    let id = intern.get(line);
    if (id === undefined) {
      id = lines.length;
      intern.set(line, id);
      lines.push(line);
    }
    ids[count++] = id;
  }
  if (parts[last] !== '') {
    const line = parts[last];
    let id = intern.get(line);
    if (id === undefined) {
      id = lines.length;
      intern.set(line, id);
      lines.push(line);
    }
    ids[count++] = id;
  }
  return ids.subarray(0, count);
}

/**
 * Myers's greedy search on the integer line ids, with a full trace.
 * Returns { D, Vs } where Vs[d] is the Int32Array of furthest old-line counts
 * reached on each diagonal k (index k + d) after d edits and the snake, and D
 * is the edit distance. Unreachable diagonals hold -1. The move choice and
 * the boundary rules are the reference's exactly: a deletion from diagonal
 * k-1 (x one past the furthest (d-1)-point there) against an insertion from
 * diagonal k+1 (x the furthest (d-1)-point there), the further into the old
 * text winning, the deletion winning a tie; a move past either text's end is
 * no candidate.
 */
function myersTrace(A, B) {
  const N = A.length;
  const M = B.length;
  const Vs = [];
  // d = 0: the snake from (0, 0).
  let v0 = new Int32Array(1);
  let x = 0;
  let y = 0;
  while (x < N && y < M && A[x] === B[y]) {
    x++;
    y++;
  }
  v0[0] = x;
  Vs.push(v0);
  if (x >= N && y >= M) return { D: 0, Vs };
  const max = N + M;
  for (let d = 1; d <= max; d++) {
    const v = new Int32Array(2 * d + 1);
    const prev = Vs[d - 1];
    const pm = d - 1;
    // k = -d: insertion only, from diagonal -d+1 (index 0 in prev).
    {
      const k = -d;
      const pv = prev[0];
      if (pv >= 0 && pv - k - 1 < M) {
        x = pv;
        y = x - k;
        while (x < N && y < M && A[x] === B[y]) {
          x++;
          y++;
        }
        v[k + d] = x;
        if (x >= N && y >= M) {
          Vs.push(v);
          return { D: d, Vs };
        }
      } else {
        v[k + d] = -1;
      }
    }
    // Interior k: both diagonals exist at d-1, so no range checks.
    for (let k = -d + 2; k <= d - 2; k += 2) {
      let xDel = -1;
      let xIns = -1;
      const pvDel = prev[k - 1 + pm];
      if (pvDel >= 0 && pvDel < N) xDel = pvDel + 1;
      const pvIns = prev[k + 1 + pm];
      if (pvIns >= 0 && pvIns - k - 1 < M) xIns = pvIns;
      if (xDel < 0 && xIns < 0) {
        v[k + d] = -1;
        continue;
      }
      // Deletion wins ties, as the reference does.
      x = xDel >= 0 && (xIns < 0 || xDel >= xIns) ? xDel : xIns;
      y = x - k;
      while (x < N && y < M && A[x] === B[y]) {
        x++;
        y++;
      }
      v[k + d] = x;
      if (x >= N && y >= M) {
        Vs.push(v);
        return { D: d, Vs };
      }
    }
    // k = d: deletion only, from diagonal d-1 (last index in prev).
    {
      const k = d;
      const pv = prev[2 * pm];
      if (pv >= 0 && pv < N) {
        x = pv + 1;
        y = x - k;
        while (x < N && y < M && A[x] === B[y]) {
          x++;
          y++;
        }
        v[k + d] = x;
        if (x >= N && y >= M) {
          Vs.push(v);
          return { D: d, Vs };
        }
      } else {
        v[k + d] = -1;
      }
    }
    Vs.push(v);
  }
  throw new Error('makefun-diff: the search ended without reaching both ends');
}

/**
 * The edit script's runs from a trace, [{ kind, count }] in order, by walking
 * the search backwards. At each step the move point comes from the trace
 * (the snake is the gap between the move point and the recorded end), never
 * from re-comparing lines, so the script is the search's own. The move choice
 * is recomputed with the reference's rule, deletion winning ties.
 */
function editRuns(A, B, D, Vs) {
  const N = A.length;
  const M = B.length;
  // Ops in reverse chronological order; reversed at the end.
  const rev = [];
  let x = N;
  let y = M;
  for (let d = D; d >= 1; d--) {
    const k = x - y;
    const prev = Vs[d - 1];
    const pm = d - 1;
    let xDel = -1;
    let xIns = -1;
    if (k - 1 >= -pm && k - 1 <= pm) {
      const pv = prev[k - 1 + pm];
      if (pv >= 0 && pv < N) xDel = pv + 1;
    }
    if (k + 1 >= -pm && k + 1 <= pm) {
      const pv = prev[k + 1 + pm];
      if (pv >= 0 && pv - k - 1 < M) xIns = pv;
    }
    let isDel;
    if (xDel >= 0 && xIns >= 0) isDel = xDel >= xIns;
    else if (xDel >= 0) isDel = true;
    else if (xIns >= 0) isDel = false;
    else throw new Error('makefun-diff: backtrack found no move');
    const xMove = isDel ? xDel : xIns;
    const yMove = xMove - k;
    // The snake from the move point to (x, y): that many keeps.
    for (let i = x - xMove; i > 0; i--) rev.push(KEEP);
    rev.push(isDel ? DELETE : INSERT);
    if (isDel) {
      x = xMove - 1;
      y = yMove;
    } else {
      x = xMove;
      y = yMove - 1;
    }
  }
  // The opening snake from (0, 0).
  for (let i = x; i > 0; i--) rev.push(KEEP);
  // Reverse into forward order and coalesce into runs.
  const runs = [];
  for (let i = rev.length - 1; i >= 0; i--) {
    const kind = rev[i];
    const last = runs[runs.length - 1];
    if (last !== undefined && last.kind === kind) last.count++;
    else runs.push({ kind, count: 1 });
  }
  return runs;
}

/** A line as the patch writes it: its op, the line, a newline, and "%" on a line of its own when it had none. */
function written(op, line) {
  return line.endsWith('\n') ? `${op}${line}` : `${op}${line}\n%\n`;
}

/** make.fun's own patch of input.old into input.new, as the reference writes it. */
function diffPatch(input) {
  if (input === null || typeof input !== 'object' || typeof input.old !== 'string' || typeof input.new !== 'string') {
    throw new TypeError('makefun-diff: the input is { old, new }, two strings');
  }
  const intern = new Map();
  const lines = [];
  const a = tokenize(input.old, intern, lines);
  const b = tokenize(input.new, intern, lines);
  const n = a.length;
  const m = b.length;
  // The common prefix, then the common suffix of what is left.
  let prefix = 0;
  while (prefix < n && prefix < m && a[prefix] === b[prefix]) prefix++;
  let suffix = 0;
  while (suffix < n - prefix && suffix < m - prefix && a[n - 1 - suffix] === b[m - 1 - suffix]) suffix++;
  const runs = [];
  if (prefix > 0) runs.push({ kind: KEEP, count: prefix });
  const midA = a.subarray(prefix, n - suffix);
  const midB = b.subarray(prefix, m - suffix);
  if (midA.length > 0 || midB.length > 0) {
    const { D, Vs } = myersTrace(midA, midB);
    runs.push(...editRuns(midA, midB, D, Vs));
  }
  if (suffix > 0) runs.push({ kind: KEEP, count: suffix });

  // The change runs: each a stretch of deletions and insertions between two kept lines, at old line o and new line p.
  const changes = [];
  let o = 0;
  let p = 0;
  let deleted = 0;
  let inserted = 0;
  for (const r of runs) {
    if (r.kind === KEEP) {
      o += r.count;
      p += r.count;
      continue;
    }
    let c = changes[changes.length - 1];
    if (c === undefined || c.o + c.dels !== o || c.p + c.ins !== p) {
      c = { o, p, dels: 0, ins: 0 };
      changes.push(c);
    }
    if (r.kind === DELETE) {
      c.dels += r.count;
      o += r.count;
      deleted += r.count;
    } else {
      c.ins += r.count;
      p += r.count;
      inserted += r.count;
    }
  }

  // The hunks: change runs at most 2 * CONTEXT kept lines apart share one.
  const hunks = [];
  for (const c of changes) {
    const h = hunks[hunks.length - 1];
    const prev = h !== undefined ? h[h.length - 1] : undefined;
    if (prev !== undefined && c.o - (prev.o + prev.dels) <= 2 * CONTEXT) h.push(c);
    else hunks.push([c]);
  }
  const out = [`${FORMAT} old=${n} new=${m} hunks=${hunks.length} deleted=${deleted} inserted=${inserted}\n`];
  for (const h of hunks) {
    const first = h[0];
    const last = h[h.length - 1];
    const oldStart = Math.max(0, first.o - CONTEXT);
    const newStart = first.p - (first.o - oldStart);
    const after = Math.min(CONTEXT, n - (last.o + last.dels));
    const oldEnd = last.o + last.dels + after;
    const newEnd = last.p + last.ins + after;
    out.push(`@ ${oldStart + 1} ${oldEnd - oldStart} ${newStart + 1} ${newEnd - newStart}\n`);
    let at = oldStart;
    for (const c of h) {
      for (; at < c.o; at++) out.push(written('=', lines[a[at]]));
      for (let i = 0; i < c.dels; i++) out.push(written('-', lines[a[c.o + i]]));
      for (let i = 0; i < c.ins; i++) out.push(written('+', lines[b[c.p + i]]));
      at = c.o + c.dels;
    }
    for (; at < oldEnd; at++) out.push(written('=', lines[a[at]]));
  }
  return out.join('');
}

/** makefun-diff 1.0.0's answer for one case's input. */
export function run(input) {
  return diffPatch(input);
}
