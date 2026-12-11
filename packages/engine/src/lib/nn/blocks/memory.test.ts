import { describe, expect, it } from 'vitest'
import { grad } from '../../autodiff/index.ts'
import {
  mean,
  ones,
  reshape,
  square,
  sub,
  sum,
  tensor,
  toArray,
  toFlat,
  type Value,
  zeros,
} from '../../tensor/index.ts'
import { ntmAddress, ntmContentWeights, ntmInterpolate, ntmRead, ntmSharpen, ntmShift, ntmWrite } from './memory.ts'

const close = (got: Value, want: readonly number[], digits = 12): void => {
  const flat = toFlat(got)
  expect(flat).toHaveLength(want.length)
  for (const [i, v] of flat.entries()) expect(v).toBeCloseTo(want[i] as number, digits)
}

describe('ntmContentWeights', () => {
  const memory = [
    [1, 0],
    [0, 1],
    [1, 1],
  ]

  it('is a softmax of beta times the cosine similarity of the key to each slot', () => {
    const cos = [1, 0, Math.SQRT1_2]
    const beta = 3
    const e = cos.map((c) => Math.exp(beta * c))
    const total = e.reduce((s, v) => s + v, 0)
    close(
      ntmContentWeights(memory, [1, 0], beta),
      e.map((v) => v / total),
    )
  })

  it('is uniform at beta 0, one-hot on the best match as beta grows, and sums to 1', () => {
    close(ntmContentWeights(memory, [1, 0], 0), [1 / 3, 1 / 3, 1 / 3])
    const sharp = toFlat(ntmContentWeights(memory, [1, 0], 200))
    expect(sharp[0]).toBeCloseTo(1, 12)
    expect(toFlat(sum(ntmContentWeights(memory, [0.3, 0.9], 5)))[0]).toBeCloseTo(1, 14)
  })

  it('does not depend on the scale of the key or of a slot, and scores an all-zero slot 0', () => {
    const base = ntmContentWeights(memory, [1, 0], 4)
    close(ntmContentWeights(memory, [10, 0], 4), toFlat(base), 12)
    close(
      ntmContentWeights(
        [
          [5, 0],
          [0, 0.1],
          [2, 2],
        ],
        [1, 0],
        4,
      ),
      toFlat(base),
      12,
    )
    const withZero = toFlat(
      ntmContentWeights(
        [
          [0, 0],
          [1, 0],
        ],
        [1, 0],
        1,
      ),
    )
    expect(withZero[0]).toBeCloseTo(1 / (1 + Math.E), 12)
  })

  it('refuses a memory that is not a matrix and a key of the wrong width', () => {
    expect(() => ntmContentWeights([1, 2, 3], [1], 1)).toThrow(/memory/)
    expect(() => ntmContentWeights(memory, [1, 0, 0], 1)).toThrow(/key/)
  })
})

describe('ntmInterpolate', () => {
  it('mixes content and previous by the gate: g = 1 content, g = 0 previous', () => {
    close(ntmInterpolate([1, 0], [0, 1], 1), [1, 0])
    close(ntmInterpolate([1, 0], [0, 1], 0), [0, 1])
    close(ntmInterpolate([1, 0], [0, 1], 0.25), [0.25, 0.75])
  })

  it('refuses weightings of different lengths', () => {
    expect(() => ntmInterpolate([1, 0], [0, 0, 1], 0.5)).toThrow(/weighting/)
  })
})

describe('ntmShift', () => {
  const w = [0.1, 0.2, 0.7]

  it('moves the weighting by the offset whose weight is 1: +1 on, -1 back, 0 stays, circularly', () => {
    close(ntmShift(w, [0, 0, 1]), [0.7, 0.1, 0.2])
    close(ntmShift(w, [1, 0, 0]), [0.2, 0.7, 0.1])
    close(ntmShift(w, [0, 1, 0]), w)
  })

  it('convolves with a blurred shift: 0.25, 0.5, 0.25 of the offsets -1, 0, +1 as in the definition', () => {
    // w~_i = 0.25 w_{i+1} + 0.5 w_i + 0.25 w_{i-1}, indices circular.
    const want = [0, 1, 2].map(
      (i) => 0.25 * (w[(i + 1) % 3] as number) + 0.5 * (w[i] as number) + 0.25 * (w[(i + 2) % 3] as number),
    )
    close(ntmShift(w, [0.25, 0.5, 0.25]), want)
  })

  it('keeps the total weight for a normalised shift, and takes five or an even number of offsets', () => {
    const shifted = ntmShift([0.1, 0.2, 0.3, 0.4], [0.1, 0.2, 0.4, 0.2, 0.1])
    expect(toFlat(sum(shifted))[0]).toBeCloseTo(1, 14)
    // Five offsets -2 to +2: a one-hot on the last moves everything two slots on.
    close(ntmShift([0.1, 0.2, 0.3, 0.4], [0, 0, 0, 0, 1]), [0.3, 0.4, 0.1, 0.2])
    // Two offsets -1 and 0: the last entry is the offset 0.
    close(ntmShift([0.1, 0.2, 0.3, 0.4], [1, 0]), [0.2, 0.3, 0.4, 0.1])
  })

  it('refuses a weighting or shift that is not a vector', () => {
    expect(() => ntmShift([[1, 0]], [1])).toThrow(/vectors/)
    expect(() => ntmShift([1, 0], [])).toThrow(/vectors/)
  })
})

describe('ntmSharpen', () => {
  it('renormalises at gamma 1, squares and renormalises at gamma 2, and concentrates on the maximum as gamma grows', () => {
    close(ntmSharpen([0.25, 0.75], 1), [0.25, 0.75])
    close(ntmSharpen([0.25, 0.75], 2), [0.0625 / 0.625, 0.5625 / 0.625])
    expect(toFlat(ntmSharpen([0.3, 0.4, 0.3], 60))[1]).toBeCloseTo(1, 4)
  })

  it('leaves a uniform weighting uniform and an unnormalised one normalised', () => {
    close(ntmSharpen([0.2, 0.2, 0.2, 0.2, 0.2], 5), [0.2, 0.2, 0.2, 0.2, 0.2])
    close(ntmSharpen([2, 6], 1), [0.25, 0.75])
  })
})

describe('ntmAddress', () => {
  const memory = [
    [1, 0],
    [0, 1],
    [1, 1],
    [0.5, -1],
  ]
  const previous = [0.1, 0.6, 0.2, 0.1]

  it('is content, interpolation, shift and sharpening in turn', () => {
    const head = { key: [0.4, 0.9], beta: 2.5, gate: 0.7, shift: [0.2, 0.5, 0.3], gamma: 1.8 }
    const want = ntmSharpen(
      ntmShift(ntmInterpolate(ntmContentWeights(memory, head.key, head.beta), previous, head.gate), head.shift),
      head.gamma,
    )
    close(ntmAddress(memory, previous, head), toFlat(want), 14)
  })

  it('with the gate 0, no shift and gamma 1 returns the previous weighting, and with the gate 1 the content weighting', () => {
    const base = { key: [0.4, 0.9], beta: 2.5, shift: [0, 1, 0], gamma: 1 }
    close(ntmAddress(memory, previous, { ...base, gate: 0 }), previous, 12)
    close(
      ntmAddress(memory, previous, { ...base, gate: 1 }),
      toFlat(ntmContentWeights(memory, base.key, base.beta)),
      12,
    )
  })

  it('sums to 1 and is positive for a normalised previous weighting', () => {
    const w = ntmAddress(memory, previous, { key: [1, 1], beta: 1, gate: 0.5, shift: [0.3, 0.4, 0.3], gamma: 2 })
    expect(toFlat(sum(w))[0]).toBeCloseTo(1, 14)
    for (const v of toFlat(w)) expect(v).toBeGreaterThan(0)
  })

  it('has gradients that match finite differences in the key, strength, gate, shift, gamma and memory', () => {
    const target = tensor([0.2, -0.4])
    const head = {
      key: tensor([0.4, 0.9]),
      beta: tensor(2.5),
      gate: tensor(0.7),
      shift: tensor([0.2, 0.5, 0.3]),
      gamma: tensor(1.8),
    }
    type Inputs = typeof head & { memory: Value }
    const start: Inputs = { ...head, memory: tensor(memory) }
    const loss = (p: Inputs): Value => {
      const w = ntmAddress(p.memory, previous, p)
      return sum(square(sub(ntmRead(p.memory, w), target)))
    }
    const g = grad(loss)(start) as Inputs
    for (const name of ['key', 'beta', 'gate', 'shift', 'gamma', 'memory'] as const) {
      const base = toFlat(start[name])
      const analytic = toFlat(g[name])
      for (let i = 0; i < base.length; i++) {
        const nudged = (delta: number): number => {
          const flat = [...base]
          flat[i] = (flat[i] as number) + delta
          return toFlat(loss({ ...start, [name]: reshape(tensor(flat), start[name].shape) }))[0] as number
        }
        const numeric = (nudged(1e-6) - nudged(-1e-6)) / 2e-6
        expect(analytic[i]).toBeCloseTo(numeric, 5)
      }
    }
  })

  it('refuses a previous weighting of the wrong length', () => {
    expect(() => ntmAddress(memory, [1, 0], { key: [1, 0], beta: 1, gate: 1, shift: [0, 1, 0], gamma: 1 })).toThrow(
      /weighting/,
    )
  })
})

describe('ntmRead and ntmWrite', () => {
  const memory = [
    [1, 2],
    [3, 4],
    [5, 6],
  ]

  it('reads the weighted sum of the slots: a one-hot reads a row, a uniform weighting the column means', () => {
    close(ntmRead(memory, [0, 1, 0]), [3, 4])
    close(ntmRead(memory, [1 / 3, 1 / 3, 1 / 3]), toFlat(mean(tensor(memory), 0)))
  })

  it('writes with erase then add: a full erase replaces the row, no erase adds to it, a zero weighting changes nothing', () => {
    expect(toArray(ntmWrite(memory, [0, 1, 0], [1, 1], [9, 8]))).toEqual([
      [1, 2],
      [9, 8],
      [5, 6],
    ])
    expect(toArray(ntmWrite(memory, [0, 1, 0], [0, 0], [9, 8]))).toEqual([
      [1, 2],
      [12, 12],
      [5, 6],
    ])
    expect(toArray(ntmWrite(memory, [0, 0, 0], [1, 1], [9, 8]))).toEqual(memory)
  })

  it('scales erase and add by the weight: M_i (1 - w_i e) + w_i a for fractional weights', () => {
    const out = ntmWrite(memory, [0.5, 0, 0.25], [1, 0.5], [2, 4])
    close(out, [
      1 * (1 - 0.5) + 0.5 * 2,
      2 * (1 - 0.25) + 0.5 * 4,
      3,
      4,
      5 * (1 - 0.25) + 0.25 * 2,
      6 * (1 - 0.125) + 0.25 * 4,
    ])
  })

  it('reads back what was written under the same one-hot weighting', () => {
    const written = ntmWrite(memory, [0, 0, 1], [1, 1], [7, -3])
    close(ntmRead(written, [0, 0, 1]), [7, -3])
  })

  it('refuses an erase or add vector of the wrong width', () => {
    expect(() => ntmWrite(memory, [1, 0, 0], [1], [1, 1])).toThrow(/erase/)
    expect(() => ntmWrite(memory, [1, 0, 0], [1, 1], [1, 1, 1])).toThrow(/add/)
  })
})

describe('the copy task by hand-set heads', () => {
  it('writes three vectors by shifting the write head one slot each time, then reads them back by content then shift', () => {
    const inputs = [
      [1, 0, 1, 0],
      [0, 1, 1, 0],
      [1, 1, 0, 1],
    ]
    const location = (key: readonly number[]) => ({ key, beta: 1, gate: 0, shift: [0, 0, 1], gamma: 1 })
    let memory: Value = zeros([6, 4])
    let w: Value = tensor([1, 0, 0, 0, 0, 0])
    for (const [t, x] of inputs.entries()) {
      if (t > 0) w = ntmAddress(memory, w, location(x))
      memory = ntmWrite(memory, w, ones([4]), x)
    }
    // The first read finds the first vector by content; each later read shifts one slot on.
    let r = ntmAddress(memory, w, { key: inputs[0] as number[], beta: 60, gate: 1, shift: [0, 1, 0], gamma: 1 })
    for (const [t, x] of inputs.entries()) {
      if (t > 0) r = ntmAddress(memory, r, location(x))
      close(ntmRead(memory, r), x, 9)
    }
    // The memory holds the inputs in slots 0 to 2 and nothing elsewhere.
    expect(toArray(memory)).toEqual([...inputs, [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]])
  })
})
