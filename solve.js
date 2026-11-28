// diff-speed-01, variant B — "Full-trace Myers, patch-first".
//
// A fresh, dependency-free implementation of makefun-diff 1.0.0's patch, written
// from the prose specification of its rule (forward greedy Myers, deletion
// preferred on a tie, maximal snakes, no edge pruning; common prefix then
// suffix trimmed; hunks of up to 3 context lines, merged at a gap of at most 6;
// a bare last line is written with a newline added and followed by a "%" line).
//
// Layout choices (this variant's own):
//   * Tokenising scans with indexOf('\n') and slices each line once, instead of
//     splitting the text and rebuilding every line; interning maps each distinct
//     line string (newline presence and '\r' included) to a small integer id in
//     one shared Map, so the whole search compares integers, never strings.
//   * The search keeps its V-trace as one Int32Array row per d (row d holds the
//     furthest-reaching x for each diagonal k = -d..d step 2, at index (k+d)/2),
//     plus two live rows are never needed separately — the previous row is
//     trace[d-1]. Positions are consumed counts: x old lines, y = x - k new
//     lines, so a deletion from diagonal k-1 reaches x+1 and an insertion from
//     diagonal k+1 keeps x; the larger x wins, the deletion on a tie.
//   * Backtracking re-applies the same tie-break to the stored rows and records
//     one (step, snake-length) pair per d, which the patch builder then turns
//     into merged runs. The patch builder is a pure function of the run list
//     and the two token arrays; it groups runs into change runs, merges those
//     into hunks, and renders everything with one array-push pass and one join.
//   * A line's bareness is decided by index (only a text's last line can lack
//     its newline), never by re-testing the line's ending while rendering.
//
// No divide-and-conquer, no borrowed differ, no worker threads, no randomness,
// no clock: the same input always yields the same output bytes.

const FORMAT = 'makefun-diff/1';
const CONTEXT = 3;

const KEEP = '=';
const DELETE = '-';
const INSERT = '+';

// ---------------------------------------------------------------- lines

/** A text cut after every '\n'; a last line with no '\n' is a line too. */
function linesOf(text) {
  const out = [];
  let start = 0;
  for (;;) {
    const nl = text.indexOf('\n', start);
    if (nl === -1) break;
    out.push(text.slice(start, nl + 1));
    start = nl + 1;
  }
  if (start < text.length) out.push(text.slice(start));
  return out;
}

/** Intern every token: the same line string gets the same id in both texts. */
function internAll(tokens, map) {
  const ids = new Int32Array(tokens.length);
  for (let i = 0; i < tokens.length; i++) {
    const s = tokens[i];
    let id = map.get(s);
    if (id === undefined) {
      id = map.size;
      map.set(s, id);
    }
    ids[i] = id;
  }
  return ids;
}

// ---------------------------------------------------------------- search

/**
 * The edit runs of the middle sections a into b (both Int32Array views of line
 * ids), as [{ kind, count }] with kind one of '=', '-', '+', merged so no two
 * neighbours share a kind. Exact forward greedy Myers over the full V-trace.
 */
function middleRuns(a, b) {
  const n = a.length;
  const m = b.length;
  // Row per d; row d is indexed by j = (k + d) / 2 and holds the furthest x
  // reached on that diagonal, or -1 when the diagonal has no path at that d.
  const trace = [];

  // d = 0: the opening snake from (0, 0).
  let x = 0;
  let y = 0;
  while (x < n && y < m && a[x] === b[y]) {
    x++;
    y++;
  }
  const row0 = new Int32Array(1);
  row0[0] = x;
  trace.push(row0);
  let D = 0;
  if (x !== n || y !== m) {
    let done = false;
    for (let d = 1; !done; d++) {
      const cur = new Int32Array(2 * d + 1);
      const prev = trace[d - 1];
      const width = prev.length;
      for (let k = -d, j = 0; k <= d; k += 2, j++) {
        const delX = j - 1 >= 0 ? prev[j - 1] : -1; // furthest x on k-1 at d-1
        const insX = j < width ? prev[j] : -1; // furthest x on k+1 at d-1
        // Deletion reaches delX + 1 old lines, insertion keeps insX; a move
        // past the end of either text is no candidate at all (-1).
        const byDel = delX >= 0 && delX < n ? delX + 1 : -1;
        const byIns = insX >= 0 && insX - k <= m ? insX : -1;
        if (byDel < 0 && byIns < 0) {
          cur[j] = -1;
          continue;
        }
        // Larger x wins; the deletion wins when both reach the same x.
        let sx = byDel >= byIns ? byDel : byIns;
        let sy = sx - k;
        while (sx < n && sy < m && a[sx] === b[sy]) {
          sx++;
          sy++;
        }
        cur[j] = sx;
        if (sx === n && sy === m) {
          D = d;
          done = true;
          break;
        }
      }
      trace.push(cur);
    }
  }

  // Backtrack: re-apply the tie-break to the stored rows, recording one
  // (step, snake) pair per d. segStep: 0 = no step (d = 0), 1 = deletion,
  // 2 = insertion. segSnake[d] is the kept run after that step.
  const segStep = new Int8Array(D + 1);
  const segSnake = new Int32Array(D + 1);
  segSnake[0] = trace[0][0];
  let cx = n;
  let ck = n - m;
  for (let d = D; d >= 1; d--) {
    const endX = cx;
    const prev = trace[d - 1];
    const j = (ck + d) >> 1;
    const delX = j - 1 >= 0 ? prev[j - 1] : -1;
    const insX = j < prev.length ? prev[j] : -1;
    const byDel = delX >= 0 && delX < n ? delX + 1 : -1;
    const byIns = insX >= 0 && insX - ck <= m ? insX : -1;
    if (byDel >= byIns) {
      segStep[d] = 1;
      segSnake[d] = endX - byDel;
      cx = delX;
      ck -= 1;
    } else {
      segStep[d] = 2;
      segSnake[d] = endX - byIns;
      cx = insX;
      ck += 1;
    }
  }

  // Forward order, merging neighbours of the same kind.
  const runs = [];
  const push = (kind, count) => {
    if (count <= 0) return;
    const last = runs[runs.length - 1];
    if (last !== undefined && last.kind === kind) last.count += count;
    else runs.push({ kind, count });
  };
  for (let d = 0; d <= D; d++) {
    const s = segStep[d];
    if (s === 1) push(DELETE, 1);
    else if (s === 2) push(INSERT, 1);
    push(KEEP, segSnake[d]);
  }
  return runs;
}

// ---------------------------------------------------------------- patch

/** One body line: op + line, plus a "%" line of its own when the line was bare. */
function emit(out, op, line, bare) {
  if (bare) {
    out.push(op + line + '\n');
    out.push('%\n');
  } else {
    out.push(op + line);
  }
}

/**
 * The patch for two token arrays and their run list. Pure function of runs +
 * tokens: change runs, then hunks, then one render pass.
 */
function buildPatch(oldTok, newTok, runs, oldBare, newBare) {
  const n = oldTok.length;
  const m = newTok.length;

  // Change runs: maximal stretches of deletions/insertions at one position.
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

  // Hunks: change runs at most 2 * CONTEXT kept lines apart share one.
  const hunks = [];
  for (const c of changes) {
    const h = hunks[hunks.length - 1];
    const prev = h !== undefined ? h[h.length - 1] : undefined;
    if (prev !== undefined && c.o - (prev.o + prev.dels) <= 2 * CONTEXT) h.push(c);
    else hunks.push([c]);
  }

  const out = [`${FORMAT} old=${n} new=${m} hunks=${hunks.length} deleted=${deleted} inserted=${inserted}\n`];
  const lastOld = n - 1;
  const lastNew = m - 1;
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
      for (; at < c.o; at++) emit(out, KEEP, oldTok[at], oldBare && at === lastOld);
      for (let i = 0; i < c.dels; i++) {
        const idx = c.o + i;
        emit(out, DELETE, oldTok[idx], oldBare && idx === lastOld);
      }
      for (let i = 0; i < c.ins; i++) {
        const idx = c.p + i;
        emit(out, INSERT, newTok[idx], newBare && idx === lastNew);
      }
      at = c.o + c.dels;
    }
    for (; at < oldEnd; at++) emit(out, KEEP, oldTok[at], oldBare && at === lastOld);
  }
  return out.join('');
}

// ---------------------------------------------------------------- entry

/** makefun-diff 1.0.0's answer for one case's input: { old, new } -> patch. */
export function run(input) {
  if (input === null || typeof input !== 'object' || typeof input.old !== 'string' || typeof input.new !== 'string') {
    throw new TypeError('makefun-diff: the input is { old, new }, two strings');
  }
  const oldText = input.old;
  const newText = input.new;
  const oldTok = linesOf(oldText);
  const newTok = linesOf(newText);
  const n = oldTok.length;
  const m = newTok.length;

  const map = new Map();
  const aIds = internAll(oldTok, map);
  const bIds = internAll(newTok, map);

  // Longest common prefix, then longest common suffix of what is left.
  let prefix = 0;
  const pn = n < m ? n : m;
  while (prefix < pn && aIds[prefix] === bIds[prefix]) prefix++;
  let suffix = 0;
  const remN = n - prefix;
  const remM = m - prefix;
  const sn = remN < remM ? remN : remM;
  while (suffix < sn && aIds[n - 1 - suffix] === bIds[m - 1 - suffix]) suffix++;

  // Runs: prefix keep, middle search, suffix keep, merged at the joins.
  const runs = [];
  const push = (kind, count) => {
    if (count <= 0) return;
    const last = runs[runs.length - 1];
    if (last !== undefined && last.kind === kind) last.count += count;
    else runs.push({ kind, count });
  };
  if (prefix > 0) push(KEEP, prefix);
  if (remN > 0 || remM > 0) {
    const mid = middleRuns(aIds.subarray(prefix, n - suffix), bIds.subarray(prefix, m - suffix));
    for (const r of mid) push(r.kind, r.count);
  }
  if (suffix > 0) push(KEEP, suffix);

  const oldBare = n > 0 && !oldText.endsWith('\n');
  const newBare = m > 0 && !newText.endsWith('\n');
  return buildPatch(oldTok, newTok, runs, oldBare, newBare);
}
