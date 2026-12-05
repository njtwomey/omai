// Box means by a running sum, for `uniformFilter1d` and the filters built on it. The mean of a window of k values is the window's sum over k, and
// the sum of the next window is this one's with a value added and a value taken away, so a line of n means costs n steps whatever k is
// (where adding each window's values costs n k). A running sum differs from adding each window's values in the last bits, and keeps the
// rounding of every step: each sum carries a running bound on its rounding error, as the sums of the message-passing engine do, and is
// added up again from its window's values (the refresh) when the bound passes `DRIFT_BOUND` of the sum, which also settles a window of
// zeros at exactly zero after larger values have left it. Private to the image files.

/** The unit roundoff of a double: the relative error of one addition or subtraction. */
const UNIT_ROUNDOFF = 2 ** -53

/**
 * How large the bound on the rounding error of a running sum may grow, as a share of the sum, before it is added up again. The bound
 * counts every step's error in one direction, so the error itself is smaller by about the square root of the number of steps: on values
 * of one sign the sum is added up again every 300 to 450 steps and its error stays under 3e-14 of the sum on the lines tried (5e-15 on
 * random values in [0, 1], 4e5 values of a line). A sum that is small beside the values that passed through it (a mean near zero of values
 * of both signs, or a window of zeros after larger values) is added up again at once, every 40 to 60 steps on values of both signs, so
 * its error is the one of adding the window's values.
 */
export const DRIFT_BOUND = 1e-13

/**
 * The means of every window of k values along the middle axis of an extended array: output `[o][i][c]` is the mean of `ext[o][i..i+k-1][c]`.
 *
 * @param ext - The array extended along the axis, `outer x (n + k - 1) x inner`, row-major.
 * @param outer - The product of the axes before the axis.
 * @param n - The length of the axis (the number of windows of a line).
 * @param inner - The product of the axes after the axis.
 * @param k - The window's length.
 * @returns The means, `outer x n x inner`, or `undefined` when an entry is not finite or is so large that a sum of k of them could overflow.
 */
export function runningMeans(
  ext: Float64Array,
  outer: number,
  n: number,
  inner: number,
  k: number,
): Float64Array | undefined {
  for (let i = 0; i < ext.length; i++) if (!(Math.abs(ext[i] ?? 0) < 1e150)) return undefined
  const m = n + k - 1
  const out = new Float64Array(outer * n * inner)
  if (inner === 1) {
    // The last axis: one line after another, its sum and bound in registers.
    for (let o = 0; o < outer; o++) {
      const base = o * m
      let s = 0
      for (let j = 0; j < k; j++) s += ext[base + j] ?? 0
      let b = 0
      out[o * n] = s / k
      for (let i = 1; i < n; i++) {
        const added = s + (ext[base + i + k - 1] ?? 0)
        s = added - (ext[base + i - 1] ?? 0)
        b += UNIT_ROUNDOFF * (Math.abs(added) + Math.abs(s))
        if (!(b <= DRIFT_BOUND * Math.abs(s))) {
          s = 0
          for (let j = 0; j < k; j++) s += ext[base + i + j] ?? 0
          b = 0
        }
        out[o * n + i] = s / k
      }
    }
    return out
  }
  const sum = new Float64Array(inner)
  const bound = new Float64Array(inner)
  for (let o = 0; o < outer; o++) {
    const base = o * m * inner
    const ob = o * n * inner
    for (let c = 0; c < inner; c++) {
      let s = 0
      for (let j = 0; j < k; j++) s += ext[base + j * inner + c] ?? 0
      sum[c] = s
      bound[c] = 0
      out[ob + c] = s / k
    }
    for (let i = 1; i < n; i++) {
      const enter = base + (i + k - 1) * inner
      const leave = base + (i - 1) * inner
      const row = base + i * inner
      for (let c = 0; c < inner; c++) {
        const added = (sum[c] ?? 0) + (ext[enter + c] ?? 0)
        let s = added - (ext[leave + c] ?? 0)
        let b = (bound[c] ?? 0) + UNIT_ROUNDOFF * (Math.abs(added) + Math.abs(s))
        if (!(b <= DRIFT_BOUND * Math.abs(s))) {
          s = 0
          for (let j = 0; j < k; j++) s += ext[row + j * inner + c] ?? 0
          b = 0
        }
        sum[c] = s
        bound[c] = b
        out[ob + i * inner + c] = s / k
      }
    }
  }
  return out
}
