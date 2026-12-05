import { describe, expect, it } from 'vitest'
import { OmaiError, pairwiseSum } from '../base/index.ts'
import * as I from './index.ts'
import type { FrequencyModel } from './stream-coding.ts'

describe('stream coders', () => {
  it('compresses a skewed source close to its entropy', () => {
    const p = [0.9, 0.05, 0.05]
    const f = I.frequencyTable(p, 1000)
    const symbols: number[] = []
    for (let i = 0; i < 2000; i++) symbols.push(i % 20 === 0 ? 1 : i % 20 === 10 ? 2 : 0)
    const spec = { kind: 'static', frequencies: f } as const
    const bits = I.arithmeticEncode(symbols, spec)
    const h = -p.reduce((s, v) => s + v * Math.log2(v), 0)
    expect(bits.length / symbols.length).toBeLessThan(h + 0.01)
    expect(I.arithmeticDecode(bits, symbols.length, spec)).toEqual(symbols)
    const bytes = I.rangeEncode(symbols, spec)
    expect((8 * bytes.length) / symbols.length).toBeLessThan(h + 0.03)
    expect(I.rangeDecode(bytes, symbols.length, spec)).toEqual(symbols)
  })

  it('an adaptive model learns the source without being told', () => {
    const symbols = Array.from({ length: 3000 }, (_, i) => (i % 7 === 0 ? 1 : 0))
    const spec = { kind: 'adaptive', alphabetSize: 4 } as const
    const bits = I.arithmeticEncode(symbols, spec)
    const h = -(1 / 7) * Math.log2(1 / 7) - (6 / 7) * Math.log2(6 / 7)
    expect(bits.length / symbols.length).toBeLessThan(h + 0.02)
    expect(I.arithmeticDecode(bits, symbols.length, spec)).toEqual(symbols)
    expect(I.rangeDecode(I.rangeEncode(symbols, spec), symbols.length, spec)).toEqual(symbols)
  })

  it('encodes the empty sequence and rejects impossible symbols', () => {
    const spec = { kind: 'static', frequencies: [1, 0, 1] } as const
    expect(I.arithmeticDecode(I.arithmeticEncode([], spec), 0, spec)).toEqual([])
    expect(() => I.arithmeticEncode([1], spec)).toThrow()
    expect(() => I.rangeEncode([3], spec)).toThrow()
    expect(() => I.arithmeticEncode([0], { kind: 'static', frequencies: [] })).toThrow()
    expect(() => I.arithmeticEncode([0], { kind: 'static', frequencies: [0.5, 1] })).toThrow()
    expect(() => I.arithmeticEncode([0], { kind: 'static', frequencies: [70000, 1] })).toThrow()
    expect(() => I.frequencyTable([1, 1, 1], 2)).toThrow()
    expect(() => I.frequencyTable([0, 0])).toThrow()
  })
})

// The adaptive coders before the Fenwick tree (the cumulative array rebuilt after every symbol), kept as the reference:
// the coded bytes and bits of the new coders must be the same.
const REFERENCE_MAX_TOTAL = 1 << 16

interface ReferenceModel {
  readonly size: number
  total(): number
  low(s: number): number
  freq(s: number): number
  find(count: number): number
  update(s: number): void
}

function referenceModel(spec: FrequencyModel, name: string): ReferenceModel {
  const adaptive = spec.kind === 'adaptive'
  const counts = adaptive
    ? new Array<number>(spec.alphabetSize).fill(1)
    : spec.frequencies.map((f) => {
        if (!Number.isInteger(f) || f < 0) throw new OmaiError('value', `${name}: frequencies must be integers >= 0`)
        return f
      })
  if (counts.length === 0) throw new OmaiError('value', `${name}: empty alphabet`)
  const increment = adaptive ? (spec.increment ?? 1) : 0
  let cumulative: number[] = []
  const rebuild = (): void => {
    cumulative = [0]
    for (const c of counts) cumulative.push((cumulative[cumulative.length - 1] ?? 0) + c)
  }
  rebuild()
  const total = (): number => cumulative[counts.length] ?? 0
  if (total() > REFERENCE_MAX_TOTAL || total() === 0)
    throw new OmaiError('value', `${name}: the frequencies must total between 1 and ${REFERENCE_MAX_TOTAL}`)
  return {
    size: counts.length,
    total,
    low: (s) => cumulative[s] ?? 0,
    freq: (s) => counts[s] ?? 0,
    find: (count) => {
      let lo = 0
      let hi = counts.length - 1
      while (lo < hi) {
        const mid = (lo + hi + 1) >> 1
        if ((cumulative[mid] ?? 0) <= count) lo = mid
        else hi = mid - 1
      }
      return lo
    },
    update: (s) => {
      if (!adaptive) return
      const next = referenceBump(counts, s, increment)
      for (let i = 0; i < counts.length; i++) counts[i] = next[i] ?? 0
      rebuild()
    },
  }
}

function referenceBump(counts: readonly number[], s: number, increment: number): number[] {
  const next = counts.slice()
  next[s] = (next[s] ?? 0) + increment
  if (pairwiseSum(next) > REFERENCE_MAX_TOTAL)
    for (let i = 0; i < next.length; i++) next[i] = Math.max(1, (next[i] ?? 0) >> 1)
  return next
}

interface ReferenceSymbolRange {
  readonly low: number
  readonly freq: number
  readonly total: number
}

function referenceCheckSymbol(m: ReferenceModel, s: number, name: string): void {
  if (!Number.isInteger(s) || s < 0 || s >= m.size || m.freq(s) === 0)
    throw new OmaiError('value', `${name}: symbol ${s} has zero probability or is out of range`)
}

const REFERENCE_FULL = 2 ** 32
const REFERENCE_HALF = 2 ** 31
const REFERENCE_QUARTER = 2 ** 30

function referenceArithmeticEncode(symbols: readonly number[], spec: FrequencyModel): number[] {
  const m = referenceModel(spec, 'referenceArithmeticEncode')
  const out: number[] = []
  let state: ReferenceArithmeticCore = { low: 0, high: REFERENCE_FULL - 1, pending: 0 }
  for (const s of symbols) {
    referenceCheckSymbol(m, s, 'referenceArithmeticEncode')
    state = referenceArithmeticStep(state, { low: m.low(s), freq: m.freq(s), total: m.total() }, out)
    m.update(s)
  }
  referenceArithmeticFinish(state, out)
  return out
}

interface ReferenceArithmeticCore {
  readonly low: number
  readonly high: number
  readonly pending: number
}

function referenceArithmeticStep(
  state: ReferenceArithmeticCore,
  r: ReferenceSymbolRange,
  out: number[],
): ReferenceArithmeticCore {
  let { low, high, pending } = state
  const emit = (bit: number): void => {
    out.push(bit)
    for (; pending > 0; pending--) out.push(1 - bit)
  }
  const range = high - low + 1
  high = low + Math.floor((range * (r.low + r.freq)) / r.total) - 1
  low = low + Math.floor((range * r.low) / r.total)
  for (;;) {
    if (high < REFERENCE_HALF) emit(0)
    else if (low >= REFERENCE_HALF) {
      emit(1)
      low -= REFERENCE_HALF
      high -= REFERENCE_HALF
    } else if (low >= REFERENCE_QUARTER && high < REFERENCE_HALF + REFERENCE_QUARTER) {
      pending++
      low -= REFERENCE_QUARTER
      high -= REFERENCE_QUARTER
    } else break
    low = 2 * low
    high = 2 * high + 1
  }
  return { low, high, pending }
}

function referenceArithmeticFinish(state: ReferenceArithmeticCore, out: number[]): void {
  const bit = state.low < REFERENCE_QUARTER ? 0 : 1
  out.push(bit)
  for (let p = 0; p < state.pending + 1; p++) out.push(1 - bit)
}

function referenceArithmeticDecode(bits: readonly number[], length: number, spec: FrequencyModel): number[] {
  const m = referenceModel(spec, 'referenceArithmeticDecode')
  let position = 0
  const next = (): number => (bits[position++] ?? 0) & 1
  let low = 0
  let high = REFERENCE_FULL - 1
  let value = 0
  for (let i = 0; i < 32; i++) value = 2 * value + next()
  const out: number[] = []
  for (let i = 0; i < length; i++) {
    const range = high - low + 1
    const total = m.total()
    const count = Math.floor(((value - low + 1) * total - 1) / range)
    const s = m.find(count)
    out.push(s)
    high = low + Math.floor((range * (m.low(s) + m.freq(s))) / total) - 1
    low = low + Math.floor((range * m.low(s)) / total)
    for (;;) {
      // Below one half nothing is removed; above it the top bit goes; straddling the middle the second bit goes.
      const offset =
        high < REFERENCE_HALF
          ? 0
          : low >= REFERENCE_HALF
            ? REFERENCE_HALF
            : low >= REFERENCE_QUARTER && high < REFERENCE_HALF + REFERENCE_QUARTER
              ? REFERENCE_QUARTER
              : -1
      if (offset < 0) break
      low -= offset
      high -= offset
      value -= offset
      low = 2 * low
      high = 2 * high + 1
      value = 2 * value + next()
    }
    m.update(s)
  }
  return out
}

const REFERENCE_TOP = 2 ** 24
const REFERENCE_BOTTOM = 2 ** 16
const referenceU32 = (x: number): number => x >>> 0

function referenceRangeEncode(symbols: readonly number[], spec: FrequencyModel): Uint8Array {
  const m = referenceModel(spec, 'referenceRangeEncode')
  const out: number[] = []
  let state: ReferenceRangeCore = { low: 0, range: REFERENCE_FULL - 1 }
  for (const s of symbols) {
    referenceCheckSymbol(m, s, 'referenceRangeEncode')
    state = referenceRangeStep(state, { low: m.low(s), freq: m.freq(s), total: m.total() }, out)
    m.update(s)
  }
  referenceRangeFinish(state, out)
  return Uint8Array.from(out)
}

interface ReferenceRangeCore {
  readonly low: number
  readonly range: number
}

function referenceRangeStep(state: ReferenceRangeCore, r: ReferenceSymbolRange, out: number[]): ReferenceRangeCore {
  let range = Math.floor(state.range / r.total)
  let low = referenceU32(state.low + r.low * range)
  range = range * r.freq
  for (;;) {
    if (referenceU32(low ^ referenceU32(low + range)) >= REFERENCE_TOP) {
      if (range >= REFERENCE_BOTTOM) break
      range = referenceU32(-low) & (REFERENCE_BOTTOM - 1)
    }
    out.push(low >>> 24)
    low = referenceU32(low * 256)
    range = referenceU32(range * 256)
  }
  return { low, range }
}

function referenceRangeFinish(state: ReferenceRangeCore, out: number[]): void {
  let low = state.low
  for (let i = 0; i < 4; i++) {
    out.push(low >>> 24)
    low = referenceU32(low * 256)
  }
}

function referenceRangeDecode(bytes: ArrayLike<number>, length: number, spec: FrequencyModel): number[] {
  const m = referenceModel(spec, 'referenceRangeDecode')
  let position = 0
  const next = (): number => (bytes[position++] ?? 0) & 0xff
  let low = 0
  let range = REFERENCE_FULL - 1
  let code = 0
  for (let i = 0; i < 4; i++) code = referenceU32(code * 256 + next())
  const out: number[] = []
  for (let i = 0; i < length; i++) {
    const total = m.total()
    range = Math.floor(range / total)
    const s = m.find(Math.min(total - 1, Math.floor(referenceU32(code - low) / range)))
    out.push(s)
    low = referenceU32(low + m.low(s) * range)
    range = range * m.freq(s)
    for (;;) {
      if (referenceU32(low ^ referenceU32(low + range)) >= REFERENCE_TOP) {
        if (range >= REFERENCE_BOTTOM) break
        range = referenceU32(-low) & (REFERENCE_BOTTOM - 1)
      }
      code = referenceU32(code * 256 + next())
      low = referenceU32(low * 256)
      range = referenceU32(range * 256)
    }
    m.update(s)
  }
  return out
}

/** A small deterministic generator of uniform numbers in [0, 1). */
function uniforms(seed: number): () => number {
  let a = seed >>> 0
  return () => {
    a = (a + 0x6d2b79f5) >>> 0
    let t = a
    t = Math.imul(t ^ (t >>> 15), t | 1)
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61)
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

/** The result of a coder, or 'throws', so that refusals are compared too. */
function result<T>(f: () => T): T | 'throws' {
  try {
    return f()
  } catch {
    return 'throws'
  }
}

describe('adaptive stream coders against the cumulative array of the code before the Fenwick tree', () => {
  it('code to the same bits and bytes, and decode to the same symbols, for many alphabets, increments and sources', () => {
    const rand = uniforms(3)
    const sources = {
      uniform: (k: number) => Math.floor(rand() * k),
      // Mostly the first symbol, some of the last: counts that grow unevenly.
      skewed: (k: number) => (rand() < 0.8 ? 0 : rand() < 0.5 ? k - 1 : Math.floor(rand() * k)),
      constant: (k: number) => k - 1,
    }
    // Increments that pass the limit of 2^16 in a few hundred symbols, so the counts are halved several times.
    for (const [k, increment, length] of [
      [1, 1, 40],
      [2, 1, 300],
      [2, 400, 600],
      [3, 64, 2500],
      [4, 1, 2000],
      [7, 33, 2500],
      [16, 9, 1500],
      [64, 5, 1500],
      [64, 700, 1200],
      [255, 1, 800],
      [256, 3, 1500],
      [300, 100, 700],
    ] as const) {
      const spec: FrequencyModel = { kind: 'adaptive', alphabetSize: k, increment }
      for (const [name, draw] of Object.entries(sources)) {
        const symbols = Array.from({ length }, () => draw(k))
        const label = `K=${k} increment=${increment} ${name}`
        const bits = I.arithmeticEncode(symbols, spec)
        const bytes = I.rangeEncode(symbols, spec)
        expect(bits, label).toEqual(referenceArithmeticEncode(symbols, spec))
        expect(Array.from(bytes), label).toEqual(Array.from(referenceRangeEncode(symbols, spec)))
        expect(I.arithmeticDecode(bits, length, spec), label).toEqual(symbols)
        expect(I.rangeDecode(bytes, length, spec), label).toEqual(symbols)
      }
    }
  })

  it('uses a default increment of one, and the static models are unchanged', () => {
    const rand = uniforms(8)
    const symbols = Array.from({ length: 900 }, () => Math.floor(rand() * rand() * 20))
    const adaptive: FrequencyModel = { kind: 'adaptive', alphabetSize: 20 }
    const fixed: FrequencyModel = {
      kind: 'static',
      frequencies: I.frequencyTable(
        Array.from({ length: 20 }, (_, i) => 20 - i),
        4000,
      ),
    }
    for (const spec of [adaptive, fixed]) {
      expect(I.arithmeticEncode(symbols, spec)).toEqual(referenceArithmeticEncode(symbols, spec))
      expect(Array.from(I.rangeEncode(symbols, spec))).toEqual(Array.from(referenceRangeEncode(symbols, spec)))
    }
  })

  it('decodes garbage the same way: past-the-total code values, runs of zero bytes and of 0xff', () => {
    const rand = uniforms(12)
    for (const [k, increment] of [
      [3, 1],
      [10, 50],
      [64, 7],
    ] as const) {
      const spec: FrequencyModel = { kind: 'adaptive', alphabetSize: k, increment }
      for (const bytes of [
        Uint8Array.from({ length: 400 }, () => Math.floor(rand() * 256)),
        new Uint8Array(200),
        Uint8Array.from({ length: 200 }, () => 255),
      ]) {
        expect(result(() => I.rangeDecode(bytes, 300, spec))).toEqual(
          result(() => referenceRangeDecode(bytes, 300, spec)),
        )
        const bits = Array.from(bytes, (b) => b & 1)
        expect(result(() => I.arithmeticDecode(bits, 300, spec))).toEqual(
          result(() => referenceArithmeticDecode(bits, 300, spec)),
        )
      }
    }
  })

  it('keeps the results for increments that are not whole numbers or not positive, and for bad alphabets', () => {
    const rand = uniforms(21)
    const symbols = Array.from({ length: 400 }, () => Math.floor(rand() * 5))
    for (const increment of [0.5, 2.5, 0, -1, 70000]) {
      const spec: FrequencyModel = { kind: 'adaptive', alphabetSize: 5, increment }
      expect(
        result(() => I.arithmeticEncode(symbols, spec)),
        `increment ${increment}`,
      ).toEqual(result(() => referenceArithmeticEncode(symbols, spec)))
      const bytes = result(() => I.rangeEncode(symbols, spec))
      const want = result(() => referenceRangeEncode(symbols, spec))
      expect(bytes === 'throws' ? bytes : Array.from(bytes), `increment ${increment}`).toEqual(
        want === 'throws' ? want : Array.from(want),
      )
    }
    for (const alphabetSize of [0, -3, 2.5, 65537, 70000]) {
      const spec: FrequencyModel = { kind: 'adaptive', alphabetSize }
      expect(
        result(() => I.rangeEncode([0], spec)),
        `alphabet ${alphabetSize}`,
      ).toBe('throws')
      expect(result(() => referenceRangeEncode([0], spec))).toBe('throws')
    }
  })

  it('rejects an increment that is not a finite number, in every coder (a NaN one made the range decoder loop for ever)', () => {
    const symbols = [0, 1, 2, 1, 0, 0, 2]
    const bytes = I.rangeEncode(symbols, { kind: 'adaptive', alphabetSize: 3 })
    const bits = I.arithmeticEncode(symbols, { kind: 'adaptive', alphabetSize: 3 })
    for (const increment of [Number.NaN, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY]) {
      const spec: FrequencyModel = { kind: 'adaptive', alphabetSize: 3, increment }
      const label = `increment ${increment}`
      const refused = /adaptive increment must be a finite number/
      expect(() => I.arithmeticEncode(symbols, spec), label).toThrow(refused)
      expect(() => I.arithmeticDecode(bits, 7, spec), label).toThrow(refused)
      expect(() => I.rangeEncode(symbols, spec), label).toThrow(refused)
      expect(() => I.rangeDecode(bytes, 7, spec), label).toThrow(refused)
      expect(() => I.arithmeticEncoderAlgorithm(symbols, spec), label).toThrow(refused)
      expect(() => I.arithmeticDecoderAlgorithm(bits, 7, spec), label).toThrow(refused)
      expect(() => I.rangeEncoderAlgorithm(symbols, spec), label).toThrow(refused)
      expect(() => I.rangeDecoderAlgorithm(bytes, 7, spec), label).toThrow(refused)
    }
    try {
      I.rangeDecode(bytes, 7, { kind: 'adaptive', alphabetSize: 3, increment: Number.NaN })
    } catch (e) {
      expect(e).toBeInstanceOf(OmaiError)
      expect((e as OmaiError).code).toBe('value')
    }
    // Every finite increment, of either sign, and the default still code and decode as before.
    for (const increment of [undefined, 1, 0, 0.5, -1, 70000]) {
      const spec: FrequencyModel =
        increment === undefined
          ? { kind: 'adaptive', alphabetSize: 3 }
          : { kind: 'adaptive', alphabetSize: 3, increment }
      const now = result(() => I.rangeEncode(symbols, spec))
      const before = result(() => referenceRangeEncode(symbols, spec))
      expect(now === 'throws' ? now : Array.from(now), `increment ${increment}`).toEqual(
        before === 'throws' ? before : Array.from(before),
      )
    }
  })
})
