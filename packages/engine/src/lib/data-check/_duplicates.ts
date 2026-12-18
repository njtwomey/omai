/**
 * Repeated rows. Exact copies, set against how often rows would coincide by chance when the columns take few values;
 * and near copies (a row re-entered, or jittered), found by how much closer the nearest row is than the next one: for
 * points scattered at random in `m` dimensions, `(r1 / r2)^m` is uniform on (0, 1), so a row whose nearest
 * neighbour is improbably close is a copy, whatever the scale or density there. In one or two dimensions only a very
 * close copy can be told from an ordinary neighbour.
 */

import { meanOf, varianceOf } from '../base/index.ts'
import { cdist } from '../numerics/geometry/index.ts'
import { gammaincc } from '../numerics/special/index.ts'
import { arange, div, isnan, item, sliceAxis, stack, sub, type Tensor, toFlat, where, zeros } from '../tensor/index.ts'
import { type DataFinding, finding, percent } from './_finding.ts'
import { cellsOf, distinctOf, type Frame, type FrameColumn } from './_frame.ts'

/** Between the cells of a row's key: a control character that a CSV cell does not hold. */
const SEPARATOR = String.fromCharCode(31)

/** The columns two rows are compared on: features (and the target apart), without identifiers, groups and times. */
function compared(frame: Frame, skip: ReadonlySet<string>): FrameColumn[] {
  const kept = frame.columns.filter((c) => c.name !== frame.target && !skip.has(c.name))
  const coded = kept.filter((c) => c.type !== 'text')
  // Text is compared only when there is nothing else: a name on every row would hide a copied row.
  return coded.length > 0 ? coded : kept
}

const cell = (c: FrameColumn, i: number): string => (c.type === 'text' ? String(c.text[i]) : String(cellsOf(c)[i]))
const rowKey = (columns: readonly FrameColumn[], i: number): string => columns.map((c) => cell(c, i)).join(SEPARATOR)

/** Whether some column has so many values that two rows are not expected to agree on it. */
const fine = (columns: readonly FrameColumn[], n: number): boolean => columns.some((c) => distinctOf(c) > n / 2)

/** The number of identical pairs expected if the columns were independent. */
function chancePairs(columns: readonly FrameColumn[], n: number): number {
  let expected = (n * (n - 1)) / 2
  for (const c of columns) {
    const counts = new Map<string, number>()
    for (let i = 0; i < n; i++) counts.set(cell(c, i), (counts.get(cell(c, i)) ?? 0) + 1)
    let same = 0
    for (const m of counts.values()) same += m * (m - 1)
    expected *= same / Math.max(1, n * (n - 1))
  }
  return expected
}

/** `P(Poisson(rate) >= k)`. */
const poissonTail = (k: number, rate: number): number =>
  k <= 0 ? 1 : rate <= 0 ? 0 : 1 - (item(gammaincc(k, rate)) as number)

/** The groups of identical rows, and what they amount to. */
export function exactDuplicates(frame: Frame, skip: ReadonlySet<string>, alpha: number): DataFinding[] {
  const columns = compared(frame, skip)
  if (columns.length === 0) return []
  const y = frame.columns.find((c) => c.name === frame.target)
  const groups = new Map<string, number[]>()
  for (let i = 0; i < frame.n; i++) {
    const k = rowKey(columns, i)
    const rows = groups.get(k)
    if (rows === undefined) groups.set(k, [i])
    else rows.push(i)
  }
  const copies: number[] = []
  let pairs = 0
  let conflicting = 0
  for (const rows of groups.values()) {
    if (rows.length < 2) continue
    copies.push(...rows.slice(1))
    pairs += (rows.length * (rows.length - 1)) / 2
    if (y !== undefined && new Set(rows.map((i) => cell(y, i))).size > 1) conflicting += 1
  }
  if (pairs === 0) return []
  copies.sort((a, b) => a - b)
  const p = poissonTail(pairs, chancePairs(columns, frame.n))
  const share = copies.length / frame.n
  const clash = conflicting > 0 ? `; ${conflicting} group(s) of identical rows disagree on ${frame.target}` : ''
  return p < alpha && fine(columns, frame.n)
    ? [
        finding(
          'duplicates',
          'duplicate-rows',
          'warning',
          `${copies.length} rows (${percent(share)}) repeat another row exactly${clash}`,
          { rows: copies, value: share, pValue: p },
        ),
      ]
    : [
        finding(
          'duplicates',
          'repeated-rows',
          'info',
          `${copies.length} rows equal another row, as rows with few distinct values do by chance${clash}`,
          { rows: copies, value: share, pValue: p },
        ),
      ]
}

/** Rows as points: numeric columns standardised by the reference, and a signature for everything else. */
interface Points {
  readonly n: number
  /** The standardised numbers `[n, d]`, a gap at 0. */
  readonly data: Tensor
  readonly signature: readonly string[]
}

type Scales = ReadonlyMap<string, { readonly mean: number; readonly sd: number }>

function points(columns: readonly FrameColumn[], frame: Frame, scale: Scales): Points {
  const same = (c: FrameColumn): FrameColumn => frame.columns.find((o) => o.name === c.name) ?? c
  const own = columns.filter((c) => scale.has(c.name)).map(same)
  const rest = columns.filter((c) => !scale.has(c.name)).map(same)
  const standardised = own.map((c) => {
    const s = scale.get(c.name) as { mean: number; sd: number }
    return where(isnan(c.values), 0, div(sub(c.values, s.mean), s.sd))
  })
  const data = standardised.length === 0 ? zeros([frame.n, 0]) : (stack(standardised, 1) as Tensor)
  // Which of the numbers are gaps, then the cells that are compared for equality.
  const gaps = (i: number): string => own.map((c) => (Number.isNaN(cellsOf(c)[i] as number) ? '1' : '0')).join('')
  const signature = toFlat(arange(frame.n)).map((i) => gaps(i) + SEPARATOR + rowKey(rest, i))
  return { n: frame.n, data, signature }
}

/**
 * The columns that can carry a distance, and their scales: numbers with more distinct values than half the rows. Counts,
 * ages and other coarse numbers have to agree exactly, as categories do, or ties would pass for copies.
 */
function scales(columns: readonly FrameColumn[], n: number): Scales {
  const out = new Map<string, { mean: number; sd: number }>()
  for (const c of columns) {
    if (c.type !== 'numeric' || distinctOf(c) <= n / 2) continue
    const present = cellsOf(c).filter(Number.isFinite)
    const mean = meanOf(present)
    const sd = Math.sqrt(varianceOf(present))
    if (sd > 0) out.set(c.name, { mean, sd })
  }
  return out
}

const NEIGHBOURS = 10
const CANDIDATES = 64
const BLOCK = 256

/** For each query row, the squared distances to every row of the reference, a block of queries at a time. */
function eachRow(queries: Points, reference: Points, visit: (row: number, distances: ArrayLike<number>) => void): void {
  for (let start = 0; start < queries.n; start += BLOCK) {
    const n = Math.min(BLOCK, queries.n - start)
    const rows = sliceAxis(queries.data, 0, start, start + n)
    const distances = toFlat(cdist(rows, reference.data, 'sqeuclidean') as Tensor)
    for (let i = 0; i < n; i++) visit(start + i, distances.slice(i * reference.n, (i + 1) * reference.n))
  }
}

/** The `k` nearest rows of a row of squared distances, skipping one row and exact matches. */
function smallest(distances: ArrayLike<number>, k: number, skip: number): { at: number[]; r: number[] } {
  const at: number[] = []
  const r: number[] = []
  for (let j = 0; j < distances.length; j++) {
    const v = distances[j] as number
    if (j === skip || v <= 1e-20 || (r.length === k && v >= (r[k - 1] as number))) continue
    let p = r.length
    while (p > 0 && (r[p - 1] as number) > v) p--
    r.splice(p, 0, v)
    at.splice(p, 0, j)
    if (r.length > k) {
      r.pop()
      at.pop()
    }
  }
  return { at, r: r.map(Math.sqrt) }
}

/**
 * Rows improbably close to another row of `reference` (the frame itself for near copies, the training frame for a test
 * split). Returns the suspect rows of `frame`, the smallest corrected p-value, and the exact matches of a test split.
 */
export function nearRows(
  frame: Frame,
  reference: Frame,
  skip: ReadonlySet<string>,
  alpha: number,
): { rows: number[]; p: number; exact: number[] } {
  const self = frame === reference
  // A column the other split lacks says nothing about its rows.
  const features = compared(reference, skip).filter((c) => self || frame.columns.some((o) => o.name === c.name))
  // A numeric target is a coordinate too: a copy has its target copied with it. A test row need not share it.
  const target = self ? reference.columns.find((c) => c.name === reference.target) : undefined
  const columns = [...features, ...(target === undefined ? [] : [target])]
  const scale = scales(columns, reference.n)
  const rows = new Set<number>()
  const exact: number[] = []
  let smallestP = 1
  if (!self && features.length > 0) {
    const known = new Set<string>()
    for (let i = 0; i < reference.n; i++) known.add(rowKey(features, i))
    const theirs = features.map((c) => frame.columns.find((o) => o.name === c.name) ?? c)
    for (let i = 0; i < frame.n; i++) if (known.has(rowKey(theirs, i))) exact.push(i)
  }
  if (scale.size === 0 || reference.n < 20) return { rows: [], p: smallestP, exact }
  const base = points(columns, reference, scale)
  const query = self ? base : points(columns, frame, scale)
  const k = Math.min(NEIGHBOURS, base.n - 1)
  // The dimension the rows really fill (Levina-Bickel), from the second neighbour on so that a copy does not bias it.
  let logs = 0
  let expected = 0
  eachRow(base, base, (i, distances) => {
    const { r } = smallest(distances, k, i)
    const last = r[r.length - 1]
    if (last === undefined || r.length < 3) return
    for (let j = 1; j < r.length - 1; j++) {
      logs += Math.log(last / (r[j] as number))
      for (let l = j + 1; l < r.length; l++) expected += 1 / l
    }
  })
  const dimension = Math.min(scale.size, logs > 0 ? expected / logs : scale.size)
  const copied = new Set(exact)
  eachRow(query, base, (i, distances) => {
    if (copied.has(i)) return
    const { at, r } = smallest(distances, Math.min(CANDIDATES, base.n), self ? i : -1)
    // The nearest row must agree on everything that is not a number.
    if (r.length < 2 || base.signature[at[0] as number] !== query.signature[i]) return
    const p = Math.min(1, ((r[0] as number) / (r[1] as number)) ** dimension * frame.n)
    if (p >= alpha) return
    rows.add(self ? Math.max(i, at[0] as number) : i)
    smallestP = Math.min(smallestP, p)
  })
  return { rows: [...rows].sort((a, b) => a - b), p: smallestP, exact }
}

/** Near copies within one frame. */
export function nearDuplicates(frame: Frame, skip: ReadonlySet<string>, alpha: number): DataFinding[] {
  const found = nearRows(frame, frame, skip, alpha)
  if (found.rows.length === 0) return []
  return [
    finding(
      'duplicates',
      'near-duplicate-rows',
      'warning',
      `${found.rows.length} rows are far closer to one other row than chance allows: near copies`,
      { rows: found.rows, value: found.rows.length / frame.n, pValue: found.p },
    ),
  ]
}

/** Rows of the test split that are, or nearly are, rows of the training split: the score on them is not honest. */
export function splitOverlap(train: Frame, test: Frame, skip: ReadonlySet<string>, alpha: number): DataFinding[] {
  const found = nearRows(test, train, skip, alpha)
  const rows = [...new Set([...found.exact, ...found.rows])].sort((a, b) => a - b)
  if (rows.length === 0) return []
  const share = rows.length / test.n
  const honest = fine(compared(train, skip), train.n)
  return [
    finding(
      'duplicates',
      'split-overlap',
      honest ? 'problem' : 'info',
      honest
        ? `${rows.length} test rows (${percent(share)}) are copies or near copies of training rows`
        : `${rows.length} test rows equal a training row, as rows with few distinct values do`,
      { rows, value: share },
    ),
  ]
}
