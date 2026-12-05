/**
 * Window sums by running sums, for the window costs of stereo matching and the patch distances of non-local means. The sum of a
 * `win x win` window of an array of non-negative terms is taken by sliding: along each row the window's sum changes by the term that
 * enters and the one that leaves, then down each column by the row sums that enter and leave. A window then costs a few operations
 * whatever its size, where adding its terms costs `win^2` (the separable form of an integral image, whose rounding grows with the
 * sum of the whole image instead of with the window's). The sums differ from adding the terms in the window's order in the last bits;
 * `windowSumsBound` is a bound on the difference that does not depend on the data but for its largest term. Private to vision.
 */

/** The unit roundoff of a double: the relative error of one addition or subtraction. */
const UNIT_ROUNDOFF = 2 ** -53

/**
 * How the sums of a window's terms are taken: 'running' slides the sum from one window to the next (a few operations a window whatever
 * its size, the last bits of the sums differing from the direct ones), 'direct' adds each window's terms in the window's order.
 */
export type WindowSums = 'running' | 'direct'

/**
 * The sums of every `win x win` window of an array.
 *
 * @param terms - The `rows x cols` terms, row-major (no NaN or infinity: a non-finite term would stay in every sum after it).
 * @param rows - Rows of `terms`, at least `win`.
 * @param cols - Columns of `terms`, at least `win`.
 * @param win - The window's side.
 * @param scratch - Room for `(rows + 1) * (cols - win + 1)` values (the sums along each row, and one sum for each column).
 * @param out - Receives the sums: the window with its corner at (y, x) goes to `out[offset + y * rowStride + x * colStride]`.
 * @param offset - Where the first sum goes (default 0).
 * @param rowStride - The distance between rows of sums (default: a row of sums).
 * @param colStride - The distance between the sums of a row (default 1).
 */
export function windowSums(
  terms: Float64Array,
  rows: number,
  cols: number,
  win: number,
  scratch: Float64Array,
  out: Float64Array,
  offset = 0,
  rowStride: number = cols - win + 1,
  colStride = 1,
): void {
  const ow = cols - win + 1
  const oh = rows - win + 1
  // One term: each window is a term.
  if (win === 1) {
    for (let y = 0; y < rows; y++)
      for (let x = 0; x < cols; x++) out[offset + y * rowStride + x * colStride] = terms[y * cols + x] ?? 0
    return
  }
  const column = rows * ow
  for (let u = 0; u < rows; u++) {
    const r = u * cols
    let s = 0
    for (let v = 0; v < win; v++) s += terms[r + v] ?? 0
    const o = u * ow
    scratch[o] = s
    for (let x = 1; x < ow; x++) {
      s = s + (terms[r + x + win - 1] ?? 0) - (terms[r + x - 1] ?? 0)
      scratch[o + x] = s
    }
  }
  for (let x = 0; x < ow; x++) {
    let s = 0
    for (let u = 0; u < win; u++) s += scratch[u * ow + x] ?? 0
    scratch[column + x] = s
    out[offset + x * colStride] = s
  }
  for (let y = 1; y < oh; y++) {
    const enter = (y + win - 1) * ow
    const leave = (y - 1) * ow
    const o = offset + y * rowStride
    for (let x = 0; x < ow; x++) {
      const s = (scratch[column + x] ?? 0) + (scratch[enter + x] ?? 0) - (scratch[leave + x] ?? 0)
      scratch[column + x] = s
      out[o + x * colStride] = s
    }
  }
}

/**
 * A bound on how far a sum of `windowSums` is from the sum of the same terms added in the window's order, whatever the terms
 * (non-negative, none above `largest`): the rounding of the sums along a row (each step at most three times the unit roundoff of the
 * largest row sum, `win` rows in a window), of the sums down a column, and of adding the window's own terms.
 *
 * @param rows - Rows of the terms.
 * @param cols - Columns of the terms.
 * @param win - The window's side.
 * @param largest - The largest term.
 * @returns The bound.
 */
export function windowSumsBound(rows: number, cols: number, win: number, largest: number): number {
  if (win === 1) return 0
  const along = win * win * (win + 3 * cols) * largest
  const down = (win + 4 * rows + win * win) * win * win * largest
  return 1.05 * UNIT_ROUNDOFF * (along + down)
}
