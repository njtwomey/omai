import type { CompareKernel } from '../backend.ts'
import type { DType, Storage } from '../dtype.ts'
import type { Shape } from '../shape.ts'

// Broadcast fast paths of the elementwise CPU kernels: a plan that describes how the operands of a broadcast map onto the
// output without an index map (the general path, `broadcastIndex`, writes two output-sized `Int32Array`s and calls the
// operation as a closure per element), and the row loops that run a plan. The common layouts are all covered by one plan:
// an outer product `[n,1] + [1,m]`, a row or a column against a matrix, a trailing-axis operand `[..., k]` against `[k]`, a
// leading-axis operand `[a, 1, 1]` against the full shape, and the rank-2 and rank-3 grids. A plan exists when the
// output, with its axes of extent 1 dropped and adjacent axes that every operand treats alike merged, has at most four axes;
// otherwise the caller keeps the general path. The loops evaluate the same IEEE operation per element in the same order, so
// results are bit-identical to the general path (the property tests compare them with `Object.is`).

/** How the operands of a broadcast walk the output: four extents (outermost first) and, per operand, the stride on each. */
export interface BroadcastPlan {
  readonly extents: readonly [number, number, number, number]
  /** Per operand and axis: 0 where the operand repeats along the axis, otherwise the (contiguous) step in its data. */
  readonly strides: readonly (readonly [number, number, number, number])[]
}

type Axes4 = [a0: number, a1: number, a2: number, a3: number]

/**
 * Plan a broadcast of `operands` to `shape` (the broadcast shape of them), or `null` when it needs more than four axes.
 * Axes of extent 1 are dropped; adjacent axes that every operand either reads in full or repeats are merged. The
 * innermost axis of a plan is read with stride 1 (in full) or 0 (repeated) by every operand, and at least one operand reads it in full.
 */
export function planBroadcast(shape: Shape, operands: readonly Shape[]): BroadcastPlan | null {
  const rank = shape.length
  const count = operands.length
  // The retained axes with a bit mask of the operands that read each in full (bit k: operand k); equal masks next to each other merge.
  const extents: number[] = []
  const masks: number[] = []
  for (let d = 0; d < rank; d++) {
    const n = shape[d] as number
    if (n === 1) continue
    let mask = 0
    for (let k = 0; k < count; k++) {
      const s = operands[k] as Shape
      if ((s[d - (rank - s.length)] ?? 1) === n) mask |= 1 << k
    }
    const last = extents.length - 1
    if (last >= 0 && masks[last] === mask) extents[last] = (extents[last] as number) * n
    else {
      extents.push(n)
      masks.push(mask)
    }
  }
  if (extents.length === 0) {
    extents.push(1)
    masks.push((1 << count) - 1)
  }
  if (extents.length > 4) return null
  const pad = 4 - extents.length
  const ext: Axes4 = [1, 1, 1, 1]
  for (let i = 0; i < extents.length; i++) ext[pad + i] = extents[i] as number
  const strides: Axes4[] = []
  for (let k = 0; k < count; k++) {
    const stride: Axes4 = [0, 0, 0, 0]
    let step = 1
    for (let d = 3; d >= pad; d--) {
      if (((masks[d - pad] as number) >> k) & 1) {
        stride[d] = step
        step *= ext[d] as number
      }
    }
    strides.push(stride)
  }
  return { extents: ext, strides }
}

type Data = Storage<DType>

/**
 * A loop over `rows` contiguous output rows of `n` elements, the first starting at `o`. Within a row each operand advances
 * by its stride `sa`, `sb` (0 or 1); from one row to the next its start moves by `ra`, `rb`. One call runs a whole block
 * of rows, so the call into an operation's loop (a call site every operation shares, and so megamorphic) is made once per
 * block, not once per row: a narrow row such as `[10000, 3] + [3]` no longer pays a call for every three elements.
 */
export type Rows2<O extends Data = Data, I extends Data = Data> = (
  out: O,
  o: number,
  ad: I,
  ia: number,
  sa: number,
  ra: number,
  bd: I,
  ib: number,
  sb: number,
  rb: number,
  n: number,
  rows: number,
) => void

/** The row loop of a ternary operation (`where`): each operand has its own stride in a row (0 or 1) and from row to row. */
export type Rows3<O extends Data = Data> = (
  out: O,
  o: number,
  cd: Data,
  ic: number,
  sc: number,
  rc: number,
  ad: O,
  ia: number,
  sa: number,
  ra: number,
  bd: O,
  ib: number,
  sb: number,
  rb: number,
  n: number,
  rows: number,
) => void

/** Run a row loop over the plan of two operands: one call per block of rows along the plan's third axis. */
export function runRows2<O extends Data, I extends Data>(
  rows: Rows2<O, I>,
  out: O,
  a: I,
  b: I,
  plan: BroadcastPlan,
): void {
  const [e0, e1, e2, n] = plan.extents
  const [a0, a1, a2, a3] = plan.strides[0] as Axes4
  const [b0, b1, b2, b3] = plan.strides[1] as Axes4
  const block = e2 * n
  let o = 0
  for (let i0 = 0; i0 < e0; i0++)
    for (let i1 = 0; i1 < e1; i1++) {
      rows(out, o, a, i0 * a0 + i1 * a1, a3, a2, b, i0 * b0 + i1 * b1, b3, b2, n, e2)
      o += block
    }
}

/** Run a row loop over the plan of three operands. */
export function runRows3<O extends Data>(rows: Rows3<O>, out: O, c: Data, a: O, b: O, plan: BroadcastPlan): void {
  const [e0, e1, e2, n] = plan.extents
  const [c0, c1, c2, c3] = plan.strides[0] as Axes4
  const [a0, a1, a2, a3] = plan.strides[1] as Axes4
  const [b0, b1, b2, b3] = plan.strides[2] as Axes4
  const block = e2 * n
  let o = 0
  for (let i0 = 0; i0 < e0; i0++)
    for (let i1 = 0; i1 < e1; i1++) {
      rows(out, o, c, i0 * c0 + i1 * c1, c3, c2, a, i0 * a0 + i1 * a1, a3, a2, b, i0 * b0 + i1 * b1, b3, b2, n, e2)
      o += block
    }
}

/** Copy one operand to the output through its plan: rows that repeat an element are filled, the others copied. */
export function runCopy(out: Data, x: Data, plan: BroadcastPlan): void {
  const [e0, e1, e2, n] = plan.extents
  const [s0, s1, s2, sn] = plan.strides[0] as Axes4
  let o = 0
  for (let i0 = 0; i0 < e0; i0++)
    for (let i1 = 0; i1 < e1; i1++)
      for (let i2 = 0; i2 < e2; i2++) {
        const from = i0 * s0 + i1 * s1 + i2 * s2
        if (sn === 0) out.fill(x[from] as number, o, o + n)
        else for (let j = 0; j < n; j++) out[o + j] = x[from + j] as number
        o += n
      }
}

/** Run an arbitrary function over the plan of two operands (no index maps, but one call per element). */
export function runFn2(fn: (x: number, y: number) => number, out: Data, a: Data, b: Data, plan: BroadcastPlan): void {
  const [e0, e1, e2, n] = plan.extents
  const [a0, a1, a2, sa] = plan.strides[0] as Axes4
  const [b0, b1, b2, sb] = plan.strides[1] as Axes4
  let o = 0
  for (let i0 = 0; i0 < e0; i0++)
    for (let i1 = 0; i1 < e1; i1++)
      for (let i2 = 0; i2 < e2; i2++) {
        const ia = i0 * a0 + i1 * a1 + i2 * a2
        const ib = i0 * b0 + i1 * b1 + i2 * b2
        for (let j = 0; j < n; j++) out[o + j] = fn(a[ia + j * sa] as number, b[ib + j * sb] as number)
        o += n
      }
}

/** C99 and numpy: `1 ** y` and `x ** 0` are 1 even for NaN and Infinity (JavaScript's `**` gives NaN there). */
export function powKernel(a: number, b: number): number {
  return a === 1 || b === 0 || (a === -1 && Math.abs(b) === Infinity) ? 1 : a ** b
}

// One loop per operation, written out (a closure per element would be megamorphic and keep the loops from being compiled
// to straight-line code). Each takes the three layouts of an inner row: both operands advance, only the second, only the
// first. A row where neither advances never occurs (the output extent would be 1 and is dropped by the plan). Rows of at
// most `NARROW` elements are run a column at a time instead (every row's element j, then every row's element j + 1): the
// per-row cost of a loop over three elements is larger than the three elements (`[10000, 3] + [3]`: 110 against 73 µs),
// and a column is one long strided loop. Each output element is the same operation on the same operands either way.
//
// The float64 operations have a second copy of their loops (the tables ending in `64`), run only on float64 storage. V8 keeps
// the type feedback of an element access per place in the source, so one loop that serves float64, float32, int32 and bool
// storage becomes polymorphic as soon as a program uses two of them (labels, masks), and its float64 runs get 1.3 to 2 times
// slower; a copy that only ever sees `Float64Array` stays monomorphic. The copies compute the same IEEE operations.
//
// Comparisons store `Number(a < b)`, which compiles without a branch, rather than `a < b ? 1 : 0`, whose branch mispredicts on
// data with no pattern (three to four times slower on random values); the stored values are the same 0 and 1.

/** Rows of at most this many elements are run a column at a time (measured: the column loop wins up to 8, ties at 12). */
const NARROW = 8

export const arithmeticRows: Record<'add' | 'sub' | 'mul' | 'div' | 'max' | 'min' | 'pow' | 'maxShare', Rows2> = {
  add: (out, o, ad, ia, sa, ra, bd, ib, sb, rb, n, rows) => {
    if (n <= NARROW)
      for (let j = 0; j < n; j++)
        for (let r = 0, p = o + j, i = ia + j * sa, k = ib + j * sb; r < rows; r++, p += n, i += ra, k += rb)
          out[p] = (ad[i] as number) + (bd[k] as number)
    else
      for (let r = 0; r < rows; r++, o += n, ia += ra, ib += rb)
        if (sa === 1 && sb === 1)
          for (let j = 0; j < n; j++) out[o + j] = (ad[ia + j] as number) + (bd[ib + j] as number)
        else if (sa === 0) for (let j = 0, x = ad[ia] as number; j < n; j++) out[o + j] = x + (bd[ib + j] as number)
        else for (let j = 0, y = bd[ib] as number; j < n; j++) out[o + j] = (ad[ia + j] as number) + y
  },
  sub: (out, o, ad, ia, sa, ra, bd, ib, sb, rb, n, rows) => {
    if (n <= NARROW)
      for (let j = 0; j < n; j++)
        for (let r = 0, p = o + j, i = ia + j * sa, k = ib + j * sb; r < rows; r++, p += n, i += ra, k += rb)
          out[p] = (ad[i] as number) - (bd[k] as number)
    else
      for (let r = 0; r < rows; r++, o += n, ia += ra, ib += rb)
        if (sa === 1 && sb === 1)
          for (let j = 0; j < n; j++) out[o + j] = (ad[ia + j] as number) - (bd[ib + j] as number)
        else if (sa === 0) for (let j = 0, x = ad[ia] as number; j < n; j++) out[o + j] = x - (bd[ib + j] as number)
        else for (let j = 0, y = bd[ib] as number; j < n; j++) out[o + j] = (ad[ia + j] as number) - y
  },
  mul: (out, o, ad, ia, sa, ra, bd, ib, sb, rb, n, rows) => {
    if (n <= NARROW)
      for (let j = 0; j < n; j++)
        for (let r = 0, p = o + j, i = ia + j * sa, k = ib + j * sb; r < rows; r++, p += n, i += ra, k += rb)
          out[p] = (ad[i] as number) * (bd[k] as number)
    else
      for (let r = 0; r < rows; r++, o += n, ia += ra, ib += rb)
        if (sa === 1 && sb === 1)
          for (let j = 0; j < n; j++) out[o + j] = (ad[ia + j] as number) * (bd[ib + j] as number)
        else if (sa === 0) for (let j = 0, x = ad[ia] as number; j < n; j++) out[o + j] = x * (bd[ib + j] as number)
        else for (let j = 0, y = bd[ib] as number; j < n; j++) out[o + j] = (ad[ia + j] as number) * y
  },
  div: (out, o, ad, ia, sa, ra, bd, ib, sb, rb, n, rows) => {
    if (n <= NARROW)
      for (let j = 0; j < n; j++)
        for (let r = 0, p = o + j, i = ia + j * sa, k = ib + j * sb; r < rows; r++, p += n, i += ra, k += rb)
          out[p] = (ad[i] as number) / (bd[k] as number)
    else
      for (let r = 0; r < rows; r++, o += n, ia += ra, ib += rb)
        if (sa === 1 && sb === 1)
          for (let j = 0; j < n; j++) out[o + j] = (ad[ia + j] as number) / (bd[ib + j] as number)
        else if (sa === 0) for (let j = 0, x = ad[ia] as number; j < n; j++) out[o + j] = x / (bd[ib + j] as number)
        else for (let j = 0, y = bd[ib] as number; j < n; j++) out[o + j] = (ad[ia + j] as number) / y
  },
  // Math.max and Math.min propagate NaN and order the zeros, which is what the general path's guarded call computes.
  max: (out, o, ad, ia, sa, ra, bd, ib, sb, rb, n, rows) => {
    if (n <= NARROW)
      for (let j = 0; j < n; j++)
        for (let r = 0, p = o + j, i = ia + j * sa, k = ib + j * sb; r < rows; r++, p += n, i += ra, k += rb)
          out[p] = Math.max(ad[i] as number, bd[k] as number)
    else
      for (let r = 0; r < rows; r++, o += n, ia += ra, ib += rb)
        if (sa === 1 && sb === 1)
          for (let j = 0; j < n; j++) out[o + j] = Math.max(ad[ia + j] as number, bd[ib + j] as number)
        else if (sa === 0)
          for (let j = 0, x = ad[ia] as number; j < n; j++) out[o + j] = Math.max(x, bd[ib + j] as number)
        else for (let j = 0, y = bd[ib] as number; j < n; j++) out[o + j] = Math.max(ad[ia + j] as number, y)
  },
  min: (out, o, ad, ia, sa, ra, bd, ib, sb, rb, n, rows) => {
    if (n <= NARROW)
      for (let j = 0; j < n; j++)
        for (let r = 0, p = o + j, i = ia + j * sa, k = ib + j * sb; r < rows; r++, p += n, i += ra, k += rb)
          out[p] = Math.min(ad[i] as number, bd[k] as number)
    else
      for (let r = 0; r < rows; r++, o += n, ia += ra, ib += rb)
        if (sa === 1 && sb === 1)
          for (let j = 0; j < n; j++) out[o + j] = Math.min(ad[ia + j] as number, bd[ib + j] as number)
        else if (sa === 0)
          for (let j = 0, x = ad[ia] as number; j < n; j++) out[o + j] = Math.min(x, bd[ib + j] as number)
        else for (let j = 0, y = bd[ib] as number; j < n; j++) out[o + j] = Math.min(ad[ia + j] as number, y)
  },
  pow: (out, o, ad, ia, sa, ra, bd, ib, sb, rb, n, rows) => {
    if (n <= NARROW)
      for (let j = 0; j < n; j++)
        for (let r = 0, p = o + j, i = ia + j * sa, k = ib + j * sb; r < rows; r++, p += n, i += ra, k += rb)
          out[p] = powKernel(ad[i] as number, bd[k] as number)
    else
      for (let r = 0; r < rows; r++, o += n, ia += ra, ib += rb)
        if (sa === 1 && sb === 1)
          for (let j = 0; j < n; j++) out[o + j] = powKernel(ad[ia + j] as number, bd[ib + j] as number)
        else if (sa === 0)
          for (let j = 0, x = ad[ia] as number; j < n; j++) out[o + j] = powKernel(x, bd[ib + j] as number)
        else for (let j = 0, y = bd[ib] as number; j < n; j++) out[o + j] = powKernel(ad[ia + j] as number, y)
  },
  // The share of the derivative of max(a, b) that goes to a (1, 1/2 or 0; 0 for NaN), without a branch.
  maxShare: (out, o, ad, ia, sa, ra, bd, ib, sb, rb, n, rows) => {
    if (n <= NARROW)
      for (let j = 0; j < n; j++)
        for (let r = 0, p = o + j, i = ia + j * sa, k = ib + j * sb; r < rows; r++, p += n, i += ra, k += rb) {
          const x = ad[i] as number
          const y = bd[k] as number
          out[p] = Number(x > y) + 0.5 * Number(x === y)
        }
    else
      for (let r = 0; r < rows; r++, o += n, ia += ra, ib += rb)
        if (sa === 1 && sb === 1)
          for (let j = 0; j < n; j++) {
            const x = ad[ia + j] as number
            const y = bd[ib + j] as number
            out[o + j] = Number(x > y) + 0.5 * Number(x === y)
          }
        else if (sa === 0)
          for (let j = 0, x = ad[ia] as number; j < n; j++) {
            const y = bd[ib + j] as number
            out[o + j] = Number(x > y) + 0.5 * Number(x === y)
          }
        else
          for (let j = 0, y = bd[ib] as number; j < n; j++) {
            const x = ad[ia + j] as number
            out[o + j] = Number(x > y) + 0.5 * Number(x === y)
          }
  },
}

/** The arithmetic row loops again, for float64 storage only (see above); `pow` is dominated by its call and has none. */
export const arithmeticRows64: Record<
  'add' | 'sub' | 'mul' | 'div' | 'max' | 'min' | 'maxShare',
  Rows2<Float64Array, Float64Array>
> = {
  add: (out, o, ad, ia, sa, ra, bd, ib, sb, rb, n, rows) => {
    if (n <= NARROW)
      for (let j = 0; j < n; j++)
        for (let r = 0, p = o + j, i = ia + j * sa, k = ib + j * sb; r < rows; r++, p += n, i += ra, k += rb)
          out[p] = (ad[i] as number) + (bd[k] as number)
    else
      for (let r = 0; r < rows; r++, o += n, ia += ra, ib += rb)
        if (sa === 1 && sb === 1)
          for (let j = 0; j < n; j++) out[o + j] = (ad[ia + j] as number) + (bd[ib + j] as number)
        else if (sa === 0) for (let j = 0, x = ad[ia] as number; j < n; j++) out[o + j] = x + (bd[ib + j] as number)
        else for (let j = 0, y = bd[ib] as number; j < n; j++) out[o + j] = (ad[ia + j] as number) + y
  },
  sub: (out, o, ad, ia, sa, ra, bd, ib, sb, rb, n, rows) => {
    if (n <= NARROW)
      for (let j = 0; j < n; j++)
        for (let r = 0, p = o + j, i = ia + j * sa, k = ib + j * sb; r < rows; r++, p += n, i += ra, k += rb)
          out[p] = (ad[i] as number) - (bd[k] as number)
    else
      for (let r = 0; r < rows; r++, o += n, ia += ra, ib += rb)
        if (sa === 1 && sb === 1)
          for (let j = 0; j < n; j++) out[o + j] = (ad[ia + j] as number) - (bd[ib + j] as number)
        else if (sa === 0) for (let j = 0, x = ad[ia] as number; j < n; j++) out[o + j] = x - (bd[ib + j] as number)
        else for (let j = 0, y = bd[ib] as number; j < n; j++) out[o + j] = (ad[ia + j] as number) - y
  },
  mul: (out, o, ad, ia, sa, ra, bd, ib, sb, rb, n, rows) => {
    if (n <= NARROW)
      for (let j = 0; j < n; j++)
        for (let r = 0, p = o + j, i = ia + j * sa, k = ib + j * sb; r < rows; r++, p += n, i += ra, k += rb)
          out[p] = (ad[i] as number) * (bd[k] as number)
    else
      for (let r = 0; r < rows; r++, o += n, ia += ra, ib += rb)
        if (sa === 1 && sb === 1)
          for (let j = 0; j < n; j++) out[o + j] = (ad[ia + j] as number) * (bd[ib + j] as number)
        else if (sa === 0) for (let j = 0, x = ad[ia] as number; j < n; j++) out[o + j] = x * (bd[ib + j] as number)
        else for (let j = 0, y = bd[ib] as number; j < n; j++) out[o + j] = (ad[ia + j] as number) * y
  },
  div: (out, o, ad, ia, sa, ra, bd, ib, sb, rb, n, rows) => {
    if (n <= NARROW)
      for (let j = 0; j < n; j++)
        for (let r = 0, p = o + j, i = ia + j * sa, k = ib + j * sb; r < rows; r++, p += n, i += ra, k += rb)
          out[p] = (ad[i] as number) / (bd[k] as number)
    else
      for (let r = 0; r < rows; r++, o += n, ia += ra, ib += rb)
        if (sa === 1 && sb === 1)
          for (let j = 0; j < n; j++) out[o + j] = (ad[ia + j] as number) / (bd[ib + j] as number)
        else if (sa === 0) for (let j = 0, x = ad[ia] as number; j < n; j++) out[o + j] = x / (bd[ib + j] as number)
        else for (let j = 0, y = bd[ib] as number; j < n; j++) out[o + j] = (ad[ia + j] as number) / y
  },
  max: (out, o, ad, ia, sa, ra, bd, ib, sb, rb, n, rows) => {
    if (n <= NARROW)
      for (let j = 0; j < n; j++)
        for (let r = 0, p = o + j, i = ia + j * sa, k = ib + j * sb; r < rows; r++, p += n, i += ra, k += rb)
          out[p] = Math.max(ad[i] as number, bd[k] as number)
    else
      for (let r = 0; r < rows; r++, o += n, ia += ra, ib += rb)
        if (sa === 1 && sb === 1)
          for (let j = 0; j < n; j++) out[o + j] = Math.max(ad[ia + j] as number, bd[ib + j] as number)
        else if (sa === 0)
          for (let j = 0, x = ad[ia] as number; j < n; j++) out[o + j] = Math.max(x, bd[ib + j] as number)
        else for (let j = 0, y = bd[ib] as number; j < n; j++) out[o + j] = Math.max(ad[ia + j] as number, y)
  },
  min: (out, o, ad, ia, sa, ra, bd, ib, sb, rb, n, rows) => {
    if (n <= NARROW)
      for (let j = 0; j < n; j++)
        for (let r = 0, p = o + j, i = ia + j * sa, k = ib + j * sb; r < rows; r++, p += n, i += ra, k += rb)
          out[p] = Math.min(ad[i] as number, bd[k] as number)
    else
      for (let r = 0; r < rows; r++, o += n, ia += ra, ib += rb)
        if (sa === 1 && sb === 1)
          for (let j = 0; j < n; j++) out[o + j] = Math.min(ad[ia + j] as number, bd[ib + j] as number)
        else if (sa === 0)
          for (let j = 0, x = ad[ia] as number; j < n; j++) out[o + j] = Math.min(x, bd[ib + j] as number)
        else for (let j = 0, y = bd[ib] as number; j < n; j++) out[o + j] = Math.min(ad[ia + j] as number, y)
  },
  // The share of the derivative of max(a, b) that goes to a (1, 1/2 or 0; 0 for NaN), without a branch.
  maxShare: (out, o, ad, ia, sa, ra, bd, ib, sb, rb, n, rows) => {
    if (n <= NARROW)
      for (let j = 0; j < n; j++)
        for (let r = 0, p = o + j, i = ia + j * sa, k = ib + j * sb; r < rows; r++, p += n, i += ra, k += rb) {
          const x = ad[i] as number
          const y = bd[k] as number
          out[p] = Number(x > y) + 0.5 * Number(x === y)
        }
    else
      for (let r = 0; r < rows; r++, o += n, ia += ra, ib += rb)
        if (sa === 1 && sb === 1)
          for (let j = 0; j < n; j++) {
            const x = ad[ia + j] as number
            const y = bd[ib + j] as number
            out[o + j] = Number(x > y) + 0.5 * Number(x === y)
          }
        else if (sa === 0)
          for (let j = 0, x = ad[ia] as number; j < n; j++) {
            const y = bd[ib + j] as number
            out[o + j] = Number(x > y) + 0.5 * Number(x === y)
          }
        else
          for (let j = 0, y = bd[ib] as number; j < n; j++) {
            const x = ad[ia + j] as number
            out[o + j] = Number(x > y) + 0.5 * Number(x === y)
          }
  },
}

export const compareRows: Record<CompareKernel, Rows2> = {
  eq: (out, o, ad, ia, sa, ra, bd, ib, sb, rb, n, rows) => {
    if (n <= NARROW)
      for (let j = 0; j < n; j++)
        for (let r = 0, p = o + j, i = ia + j * sa, k = ib + j * sb; r < rows; r++, p += n, i += ra, k += rb)
          out[p] = Number(ad[i] === bd[k])
    else
      for (let r = 0; r < rows; r++, o += n, ia += ra, ib += rb)
        if (sa === 1 && sb === 1) for (let j = 0; j < n; j++) out[o + j] = Number(ad[ia + j] === bd[ib + j])
        else if (sa === 0) for (let j = 0, x = ad[ia]; j < n; j++) out[o + j] = Number(x === bd[ib + j])
        else for (let j = 0, y = bd[ib]; j < n; j++) out[o + j] = Number(ad[ia + j] === y)
  },
  ne: (out, o, ad, ia, sa, ra, bd, ib, sb, rb, n, rows) => {
    if (n <= NARROW)
      for (let j = 0; j < n; j++)
        for (let r = 0, p = o + j, i = ia + j * sa, k = ib + j * sb; r < rows; r++, p += n, i += ra, k += rb)
          out[p] = Number(ad[i] !== bd[k])
    else
      for (let r = 0; r < rows; r++, o += n, ia += ra, ib += rb)
        if (sa === 1 && sb === 1) for (let j = 0; j < n; j++) out[o + j] = Number(ad[ia + j] !== bd[ib + j])
        else if (sa === 0) for (let j = 0, x = ad[ia]; j < n; j++) out[o + j] = Number(x !== bd[ib + j])
        else for (let j = 0, y = bd[ib]; j < n; j++) out[o + j] = Number(ad[ia + j] !== y)
  },
  lt: (out, o, ad, ia, sa, ra, bd, ib, sb, rb, n, rows) => {
    if (n <= NARROW)
      for (let j = 0; j < n; j++)
        for (let r = 0, p = o + j, i = ia + j * sa, k = ib + j * sb; r < rows; r++, p += n, i += ra, k += rb)
          out[p] = Number((ad[i] as number) < (bd[k] as number))
    else
      for (let r = 0; r < rows; r++, o += n, ia += ra, ib += rb)
        if (sa === 1 && sb === 1)
          for (let j = 0; j < n; j++) out[o + j] = Number((ad[ia + j] as number) < (bd[ib + j] as number))
        else if (sa === 0)
          for (let j = 0, x = ad[ia] as number; j < n; j++) out[o + j] = Number(x < (bd[ib + j] as number))
        else for (let j = 0, y = bd[ib] as number; j < n; j++) out[o + j] = Number((ad[ia + j] as number) < y)
  },
  le: (out, o, ad, ia, sa, ra, bd, ib, sb, rb, n, rows) => {
    if (n <= NARROW)
      for (let j = 0; j < n; j++)
        for (let r = 0, p = o + j, i = ia + j * sa, k = ib + j * sb; r < rows; r++, p += n, i += ra, k += rb)
          out[p] = Number((ad[i] as number) <= (bd[k] as number))
    else
      for (let r = 0; r < rows; r++, o += n, ia += ra, ib += rb)
        if (sa === 1 && sb === 1)
          for (let j = 0; j < n; j++) out[o + j] = Number((ad[ia + j] as number) <= (bd[ib + j] as number))
        else if (sa === 0)
          for (let j = 0, x = ad[ia] as number; j < n; j++) out[o + j] = Number(x <= (bd[ib + j] as number))
        else for (let j = 0, y = bd[ib] as number; j < n; j++) out[o + j] = Number((ad[ia + j] as number) <= y)
  },
  gt: (out, o, ad, ia, sa, ra, bd, ib, sb, rb, n, rows) => {
    if (n <= NARROW)
      for (let j = 0; j < n; j++)
        for (let r = 0, p = o + j, i = ia + j * sa, k = ib + j * sb; r < rows; r++, p += n, i += ra, k += rb)
          out[p] = Number((ad[i] as number) > (bd[k] as number))
    else
      for (let r = 0; r < rows; r++, o += n, ia += ra, ib += rb)
        if (sa === 1 && sb === 1)
          for (let j = 0; j < n; j++) out[o + j] = Number((ad[ia + j] as number) > (bd[ib + j] as number))
        else if (sa === 0)
          for (let j = 0, x = ad[ia] as number; j < n; j++) out[o + j] = Number(x > (bd[ib + j] as number))
        else for (let j = 0, y = bd[ib] as number; j < n; j++) out[o + j] = Number((ad[ia + j] as number) > y)
  },
  ge: (out, o, ad, ia, sa, ra, bd, ib, sb, rb, n, rows) => {
    if (n <= NARROW)
      for (let j = 0; j < n; j++)
        for (let r = 0, p = o + j, i = ia + j * sa, k = ib + j * sb; r < rows; r++, p += n, i += ra, k += rb)
          out[p] = Number((ad[i] as number) >= (bd[k] as number))
    else
      for (let r = 0; r < rows; r++, o += n, ia += ra, ib += rb)
        if (sa === 1 && sb === 1)
          for (let j = 0; j < n; j++) out[o + j] = Number((ad[ia + j] as number) >= (bd[ib + j] as number))
        else if (sa === 0)
          for (let j = 0, x = ad[ia] as number; j < n; j++) out[o + j] = Number(x >= (bd[ib + j] as number))
        else for (let j = 0, y = bd[ib] as number; j < n; j++) out[o + j] = Number((ad[ia + j] as number) >= y)
  },
}

/** The comparison row loops again, for two float64 operands only (see above). */
export const compareRows64: Record<CompareKernel, Rows2<Uint8Array, Float64Array>> = {
  eq: (out, o, ad, ia, sa, ra, bd, ib, sb, rb, n, rows) => {
    if (n <= NARROW)
      for (let j = 0; j < n; j++)
        for (let r = 0, p = o + j, i = ia + j * sa, k = ib + j * sb; r < rows; r++, p += n, i += ra, k += rb)
          out[p] = Number(ad[i] === bd[k])
    else
      for (let r = 0; r < rows; r++, o += n, ia += ra, ib += rb)
        if (sa === 1 && sb === 1) for (let j = 0; j < n; j++) out[o + j] = Number(ad[ia + j] === bd[ib + j])
        else if (sa === 0) for (let j = 0, x = ad[ia]; j < n; j++) out[o + j] = Number(x === bd[ib + j])
        else for (let j = 0, y = bd[ib]; j < n; j++) out[o + j] = Number(ad[ia + j] === y)
  },
  ne: (out, o, ad, ia, sa, ra, bd, ib, sb, rb, n, rows) => {
    if (n <= NARROW)
      for (let j = 0; j < n; j++)
        for (let r = 0, p = o + j, i = ia + j * sa, k = ib + j * sb; r < rows; r++, p += n, i += ra, k += rb)
          out[p] = Number(ad[i] !== bd[k])
    else
      for (let r = 0; r < rows; r++, o += n, ia += ra, ib += rb)
        if (sa === 1 && sb === 1) for (let j = 0; j < n; j++) out[o + j] = Number(ad[ia + j] !== bd[ib + j])
        else if (sa === 0) for (let j = 0, x = ad[ia]; j < n; j++) out[o + j] = Number(x !== bd[ib + j])
        else for (let j = 0, y = bd[ib]; j < n; j++) out[o + j] = Number(ad[ia + j] !== y)
  },
  lt: (out, o, ad, ia, sa, ra, bd, ib, sb, rb, n, rows) => {
    if (n <= NARROW)
      for (let j = 0; j < n; j++)
        for (let r = 0, p = o + j, i = ia + j * sa, k = ib + j * sb; r < rows; r++, p += n, i += ra, k += rb)
          out[p] = Number((ad[i] as number) < (bd[k] as number))
    else
      for (let r = 0; r < rows; r++, o += n, ia += ra, ib += rb)
        if (sa === 1 && sb === 1)
          for (let j = 0; j < n; j++) out[o + j] = Number((ad[ia + j] as number) < (bd[ib + j] as number))
        else if (sa === 0)
          for (let j = 0, x = ad[ia] as number; j < n; j++) out[o + j] = Number(x < (bd[ib + j] as number))
        else for (let j = 0, y = bd[ib] as number; j < n; j++) out[o + j] = Number((ad[ia + j] as number) < y)
  },
  le: (out, o, ad, ia, sa, ra, bd, ib, sb, rb, n, rows) => {
    if (n <= NARROW)
      for (let j = 0; j < n; j++)
        for (let r = 0, p = o + j, i = ia + j * sa, k = ib + j * sb; r < rows; r++, p += n, i += ra, k += rb)
          out[p] = Number((ad[i] as number) <= (bd[k] as number))
    else
      for (let r = 0; r < rows; r++, o += n, ia += ra, ib += rb)
        if (sa === 1 && sb === 1)
          for (let j = 0; j < n; j++) out[o + j] = Number((ad[ia + j] as number) <= (bd[ib + j] as number))
        else if (sa === 0)
          for (let j = 0, x = ad[ia] as number; j < n; j++) out[o + j] = Number(x <= (bd[ib + j] as number))
        else for (let j = 0, y = bd[ib] as number; j < n; j++) out[o + j] = Number((ad[ia + j] as number) <= y)
  },
  gt: (out, o, ad, ia, sa, ra, bd, ib, sb, rb, n, rows) => {
    if (n <= NARROW)
      for (let j = 0; j < n; j++)
        for (let r = 0, p = o + j, i = ia + j * sa, k = ib + j * sb; r < rows; r++, p += n, i += ra, k += rb)
          out[p] = Number((ad[i] as number) > (bd[k] as number))
    else
      for (let r = 0; r < rows; r++, o += n, ia += ra, ib += rb)
        if (sa === 1 && sb === 1)
          for (let j = 0; j < n; j++) out[o + j] = Number((ad[ia + j] as number) > (bd[ib + j] as number))
        else if (sa === 0)
          for (let j = 0, x = ad[ia] as number; j < n; j++) out[o + j] = Number(x > (bd[ib + j] as number))
        else for (let j = 0, y = bd[ib] as number; j < n; j++) out[o + j] = Number((ad[ia + j] as number) > y)
  },
  ge: (out, o, ad, ia, sa, ra, bd, ib, sb, rb, n, rows) => {
    if (n <= NARROW)
      for (let j = 0; j < n; j++)
        for (let r = 0, p = o + j, i = ia + j * sa, k = ib + j * sb; r < rows; r++, p += n, i += ra, k += rb)
          out[p] = Number((ad[i] as number) >= (bd[k] as number))
    else
      for (let r = 0; r < rows; r++, o += n, ia += ra, ib += rb)
        if (sa === 1 && sb === 1)
          for (let j = 0; j < n; j++) out[o + j] = Number((ad[ia + j] as number) >= (bd[ib + j] as number))
        else if (sa === 0)
          for (let j = 0, x = ad[ia] as number; j < n; j++) out[o + j] = Number(x >= (bd[ib + j] as number))
        else for (let j = 0, y = bd[ib] as number; j < n; j++) out[o + j] = Number((ad[ia + j] as number) >= y)
  },
}

/**
 * `where`: the layouts of a condition in full (the usual case) get a loop each, with a repeated operand read once; the rest
 * (a repeated condition) take the strided loop.
 */
export const whereRows: Rows3 = (out, o, cd, ic, sc, rc, ad, ia, sa, ra, bd, ib, sb, rb, n, rows) => {
  if (n <= NARROW)
    for (let j = 0; j < n; j++)
      for (
        let r = 0, p = o + j, c = ic + j * sc, i = ia + j * sa, k = ib + j * sb;
        r < rows;
        r++, p += n, c += rc, i += ra, k += rb
      )
        out[p] = cd[c] ? (ad[i] as number) : (bd[k] as number)
  else
    for (let r = 0; r < rows; r++, o += n, ic += rc, ia += ra, ib += rb)
      if (sc === 1) {
        if (sa === 1 && sb === 1)
          for (let j = 0; j < n; j++) out[o + j] = cd[ic + j] ? (ad[ia + j] as number) : (bd[ib + j] as number)
        else if (sa === 0 && sb === 1)
          for (let j = 0, x = ad[ia] as number; j < n; j++) out[o + j] = cd[ic + j] ? x : (bd[ib + j] as number)
        else if (sa === 1)
          for (let j = 0, y = bd[ib] as number; j < n; j++) out[o + j] = cd[ic + j] ? (ad[ia + j] as number) : y
        else for (let j = 0, x = ad[ia] as number, y = bd[ib] as number; j < n; j++) out[o + j] = cd[ic + j] ? x : y
      } else for (let j = 0; j < n; j++) out[o + j] = cd[ic] ? (ad[ia + j * sa] as number) : (bd[ib + j * sb] as number)
}

/** The `where` row loop again, for float64 operands only (see above). */
export const whereRows64: Rows3<Float64Array> = (out, o, cd, ic, sc, rc, ad, ia, sa, ra, bd, ib, sb, rb, n, rows) => {
  if (n <= NARROW)
    for (let j = 0; j < n; j++)
      for (
        let r = 0, p = o + j, c = ic + j * sc, i = ia + j * sa, k = ib + j * sb;
        r < rows;
        r++, p += n, c += rc, i += ra, k += rb
      )
        out[p] = cd[c] ? (ad[i] as number) : (bd[k] as number)
  else
    for (let r = 0; r < rows; r++, o += n, ic += rc, ia += ra, ib += rb)
      if (sc === 1) {
        if (sa === 1 && sb === 1)
          for (let j = 0; j < n; j++) out[o + j] = cd[ic + j] ? (ad[ia + j] as number) : (bd[ib + j] as number)
        else if (sa === 0 && sb === 1)
          for (let j = 0, x = ad[ia] as number; j < n; j++) out[o + j] = cd[ic + j] ? x : (bd[ib + j] as number)
        else if (sa === 1)
          for (let j = 0, y = bd[ib] as number; j < n; j++) out[o + j] = cd[ic + j] ? (ad[ia + j] as number) : y
        else for (let j = 0, x = ad[ia] as number, y = bd[ib] as number; j < n; j++) out[o + j] = cd[ic + j] ? x : y
      } else for (let j = 0; j < n; j++) out[o + j] = cd[ic] ? (ad[ia + j * sa] as number) : (bd[ib + j * sb] as number)
}
