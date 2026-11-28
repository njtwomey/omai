// The Philox4x32-10 rounds (Salmon et al., 2011) on plain numbers, writing the words of a block straight into an output
// array: the one implementation behind `philox4x32` and the bulk bit stream, which then allocates nothing per block.

const M0 = 0xd2511f53
const M1 = 0xcd9e8d57
const W0 = 0x9e3779b9
const W1 = 0xbb67ae85
/**
 * The high 32 bits of the 64-bit product of two unsigned 32-bit integers, exact, from four products of 16-bit halves
 * (each below 2^32). A form with two products of a 16-bit half and a whole word (below 2^48) and `Math.floor` is exact
 * as well, but measured a third slower in V8, which keeps this one in integer arithmetic.
 */
function mulhi(a: number, b: number): number {
  const aLo = a & 0xffff
  const aHi = a >>> 16
  const bLo = b & 0xffff
  const bHi = b >>> 16
  const ll = aLo * bLo
  const lh = aLo * bHi
  const hl = aHi * bLo
  const hh = aHi * bHi
  const mid = (ll >>> 16) + (lh & 0xffff) + (hl & 0xffff)
  return (hh + (lh >>> 16) + (hl >>> 16) + (mid >>> 16)) >>> 0
}

/**
 * Philox4x32-10 of the counter (c0, c1, c2, c3) under the key (k0, k1), all read as unsigned 32-bit words: the first
 * `count` (1 to 4) words of the block go to out[at], out[at + 1], ...
 */
export function philoxInto(
  c0: number,
  c1: number,
  c2: number,
  c3: number,
  k0: number,
  k1: number,
  out: Uint32Array,
  at: number,
  count: number,
): void {
  let x0 = c0 >>> 0
  let x1 = c1 >>> 0
  let x2 = c2 >>> 0
  let x3 = c3 >>> 0
  let y0 = k0 >>> 0
  let y1 = k1 >>> 0
  for (let round = 0; round < 10; round++) {
    const hi0 = mulhi(M0, x0)
    const lo0 = Math.imul(M0, x0) >>> 0
    const hi1 = mulhi(M1, x2)
    const lo1 = Math.imul(M1, x2) >>> 0
    x0 = (hi1 ^ x1 ^ y0) >>> 0
    x1 = lo1
    x2 = (hi0 ^ x3 ^ y1) >>> 0
    x3 = lo0
    y0 = (y0 + W0) >>> 0
    y1 = (y1 + W1) >>> 0
  }
  out[at] = x0
  if (count > 1) out[at + 1] = x1
  if (count > 2) out[at + 2] = x2
  if (count > 3) out[at + 3] = x3
}
