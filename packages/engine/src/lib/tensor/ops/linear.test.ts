// The forward kernels of the matrix-vector product and of `diagonal` and `trace` (numerics review F32 and F34): the vector product
// takes a row-dot loop with the summation order of the general loop, so its result is the same to the last bit; the diagonal is
// read with a stride instead of two axis moves.
import { describe, expect, it } from 'vitest'
import { checkPrimitive, grad, hessian, jacrev, taylorCoefficients, vjp } from '../../autodiff/index.ts'
import { dgemv } from '../../numerics/linalg/index.ts'
import {
  bind1,
  cast,
  type DType,
  diagonal,
  fromStorage,
  matmul,
  matmulPrimitive,
  reshape,
  sin,
  sum,
  swapaxes,
  type Tensor,
  tanh,
  tensor,
  toArray,
  toFlat,
  trace,
  type Value,
  zeros,
} from '../index.ts'

/** A deterministic sequence with entries of mixed size, so that the order of summation shows in the last bits. */
function sequence(seed: number, count: number): number[] {
  let state = seed
  const out: number[] = []
  for (let i = 0; i < count; i++) {
    state = (state * 1103515245 + 12345) % 2147483648
    out.push((state / 2147483648 - 0.5) * 10 ** ((i % 7) - 3))
  }
  return out
}

describe('matmul of a matrix and a vector', () => {
  it.each([
    [1, 1],
    [1, 5],
    [5, 1],
    [3, 4],
    [17, 33],
    [100, 100],
  ])('[%i, %i] @ a vector: the dgemv kernel, bit for bit', (m, k) => {
    const a = sequence(m * 31 + k, m * k)
    const v = sequence(k + 7, k)
    const rows = Array.from({ length: m }, (_, i) => a.slice(i * k, (i + 1) * k))
    const want = Array.from(dgemv(a, m, k, v))
    expect(Array.from(toFlat(matmul(tensor(rows), tensor(v)) as Value))).toEqual(want)
    // A column right-hand side takes the same route.
    expect(Array.from(toFlat(matmul(tensor(rows), tensor(v.map((x) => [x]))) as Value))).toEqual(want)
  })

  it('batches of matrices against one vector, and a vector against a batch', () => {
    const a = tensor([
      [
        [1, 2],
        [3, 4],
      ],
      [
        [5, 6],
        [7, 8],
      ],
    ])
    expect(toArray(matmul(a, tensor([1, -1])))).toEqual([
      [-1, -1],
      [-1, -1],
    ])
    expect(toArray(matmul(tensor([1, -1]), a))).toEqual([
      [-2, -2],
      [-2, -2],
    ])
  })

  it('keeps IEEE: 0 * Infinity and 0 * NaN are NaN, and an empty inner dimension is zeros', () => {
    expect(toArray(matmul(tensor([[0, 1]]), tensor([Number.POSITIVE_INFINITY, 1])))).toEqual([Number.NaN])
    expect(toArray(matmul(zeros([3, 0]), zeros([0])))).toEqual([0, 0, 0])
  })

  it('accumulates a float32 product in float64 and rounds once (it used to round the running sum at every step)', () => {
    // 1 + 4 * 2^-24 = 1.00000024 is representable in float32. A float32 running sum rounds back to 1 after every added 2^-24 (this test
    // used to pin that result); the exact sum (math.fsum) is 1.000000238418579 and numpy's blocked float32 dot gives 1.0000001192092896,
    // so the old answer matched neither reference (the review of 2026-11-14, finding F04).
    const tiny = 2 ** -24
    const a = cast(tensor([[1, tiny, tiny, tiny, tiny]]), 'float32')
    const v = cast(tensor([1, 1, 1, 1, 1]), 'float32')
    expect(toArray(matmul(a, v))).toEqual([1.000000238418579])
  })
})

describe('diagonal and trace', () => {
  const m = tensor([
    [1, 2, 3, 4],
    [5, 6, 7, 8],
    [9, 10, 11, 12],
  ])
  it('read the diagonal of a rectangular matrix at any offset', () => {
    expect(toArray(diagonal(m))).toEqual([1, 6, 11])
    expect(toArray(diagonal(m, 1))).toEqual([2, 7, 12])
    expect(toArray(diagonal(m, -1))).toEqual([5, 10])
    expect(toArray(diagonal(m, 3))).toEqual([4])
    expect(toArray(diagonal(m, 4))).toEqual([])
    expect(toArray(trace(m))).toBe(18)
    expect(toArray(trace(m, 1))).toBe(21)
  })
  it('read the last two axes of a batch, and any pair of axes in either order', () => {
    const b = tensor([
      [
        [1, 2],
        [3, 4],
      ],
      [
        [5, 6],
        [7, 8],
      ],
    ])
    expect(toArray(diagonal(b, 0, -2, -1))).toEqual([
      [1, 4],
      [5, 8],
    ])
    expect(toArray(diagonal(b, 0, 1, 2))).toEqual([
      [1, 4],
      [5, 8],
    ])
    // Axes 0 and 1 of a [2, 2, 2] tensor, the diagonal last: [b[i, i, 0], ...] = [[1, 7], [2, 8]] (numpy.diagonal).
    expect(toArray(diagonal(b))).toEqual([
      [1, 7],
      [2, 8],
    ])
    expect(toArray(diagonal(b, 0, 2, 1))).toEqual([
      [1, 4],
      [5, 8],
    ])
    expect(toArray(diagonal(b, 1, -2, -1))).toEqual([[2], [6]])
  })
  it('stay linear: the empty matrix has an empty diagonal', () => {
    expect(toArray(diagonal(zeros([0, 0])))).toEqual([])
  })
})

// Printed from the engine before the products read their operands transposed (see the last tests below).
const PINNED = {
  grad: [-740.8640642484781, -79.37542708619313, -25.254626877441087],
  hessian: [
    -60105.027267552025, -439.36514839697935, -2.2928904079189967, -439.3651483969794, -12045.541231445195,
    1897.9477016863295, -2.2928904079189976, 1897.9477016863298, -1551.7419548842447,
  ],
  // The tanh layer has pre-activations from 0.03 to 375 in magnitude: its slope is now chosen for each element (tensor review
  // TB-5; before, one entry beyond 8 sent every entry to the saturated formula), so these Hessian entries moved in their last
  // bits, closer to the closed form -2 tanh(z) sech^2(z) (largest relative error 2.2e-15 before, 4.1e-16 now).
  layer: [
    3892.738062274438, 0, -0.002799892038304378, 0, -0.03389027894806377, 0, 0, 41341.94082878911, 0,
    -0.02973451385987982, 0, -0.35995366230465264, -0.0027998920383043775, 0, -3.358313528976636e-7, 0,
    0.00000904164855380901, 0, 0, -0.02973451385987982, 0, 8.882158215619221e-7, 0, -0.000022884336445087827,
    -0.03389027894806376, 0, 0.000009041648553809012, 0, -0.00024240346837609898, 0, 0, -0.35995366230465264, 0,
    -0.000022884336445087827, 0, 0.0006210280919856699,
  ],
  jacrev: [
    0.0002911566690080855, 0.0008748638625729852, 0.0011058449739890224, -0.08122914391070431, 1.335331251802703,
    25.96893161759702, -424.8522927057557, 0.000406275219246325, 0.0018656420544753112, 0.00016258951036002506,
    0.20257244135617128, 2.522536272208651, -21.78099184897143, -21.626409377741204, -0.00019697818032270373,
    0.0009336022004312219, 0.04068097011591363, -0.1720606654018561, 0.08804043582599193, 29.44467826091222,
    -33.082217563682654, -0.000009700770927118779, -0.002624567797649086, 0.04029463267081516, -0.12443497852823579,
    -1.0644225774123286, -23.064109912333336, -293.63150045062713, -0.00019199188482428564, 0.004856065428340333,
    -0.04032937320325401, 0.05318427971287087, -0.7556082490515479, -2.703889814424812, -90.28817468951446,
    -0.00029614043246869217,
  ],
  // The third-order coefficient moved in its last bit (-0.0452532699731303 to -0.045253269973130325, 7e-16 relative) when the
  // sum over the 12 rows became numpy's blocked pairwise sum (tensor review TB-22: eight running sums over the first eight terms).
  taylor: [1.0180409820829852, -1.1541031454691182, -0.6312194665521891, -0.045253269973130325],
}

// The vjp of a product reads the other operand transposed instead of copying its transpose (autodiff review AT-1). Every entry
// takes its terms in the order of the contracted axis from 0, as the product of a copied transpose does, so the kernel, the
// cotangents and everything built on them are the same to the last bit; these tests pin that.
describe('matmul with an operand read transposed', () => {
  // Mixed magnitudes (so a different order of summation shows), with NaN, infinities and a negative zero among them.
  function operand(dtype: DType, shape: readonly number[], seed: number): Tensor {
    const n = shape.reduce((p, d) => p * d, 1)
    const xs = sequence(seed, n)
    if (dtype === 'float64' && n > 6) {
      xs[1] = Number.NaN
      xs[3] = Number.POSITIVE_INFINITY
      xs[5] = -0
    }
    const data =
      dtype === 'float64'
        ? Float64Array.from(xs)
        : dtype === 'float32'
          ? Float32Array.from(xs)
          : dtype === 'int32'
            ? Int32Array.from(xs, (x) => Math.round(x * 1e3))
            : Uint8Array.from(xs, (x) => (x > 0 ? 1 : 0))
    return fromStorage(data as never, shape, dtype)
  }
  const filled = (shape: readonly number[], seed: number): Value => {
    const count = shape.reduce((p, d) => p * d, 1)
    return fromStorage(Float64Array.from(sequence(seed, count)), shape, 'float64')
  }
  const swap = (s: readonly number[]): number[] => [...s.slice(0, -2), s[s.length - 1] ?? 1, s[s.length - 2] ?? 1]
  const bitsEqual = (got: Value, want: Value): void => {
    expect(got.shape).toEqual(want.shape)
    const g = Array.from(toFlat(got))
    const w = Array.from(toFlat(want))
    expect(g.every((v, i) => Object.is(v, w[i]))).toBe(true)
  }
  // op(A) is [.., m, k] and op(B) [.., k, n]: the stored shapes are swapped where the flag is set.
  const products: readonly (readonly [number[], number[]])[] = [
    [
      [1, 1],
      [1, 1],
    ],
    [
      [5, 3],
      [3, 1],
    ],
    [
      [1, 4],
      [4, 6],
    ],
    [
      [7, 4],
      [4, 9],
    ],
    [
      [2, 3, 5],
      [5, 4],
    ],
    [
      [3, 1],
      [1, 5],
    ],
    [
      [2, 1, 3, 5],
      [4, 5, 2],
    ],
    [
      [3, 0],
      [0, 2],
    ],
  ]
  it.each(['float64', 'float32', 'int32', 'bool'] as const)(
    '%s: the product of a transposed copy, bit for bit',
    (dtype) => {
      for (const [sa, sb] of products) {
        for (const [transA, transB] of [
          [true, false],
          [false, true],
          [true, true],
        ] as const) {
          const a = operand(dtype, transA ? swap(sa) : sa, sa.length * 7 + 1)
          const b = operand(dtype, transB ? swap(sb) : sb, sb.length * 11 + 2)
          const want = a.backend.matmul(
            transA ? (swapaxes(a, -1, -2) as Tensor) : a,
            transB ? (swapaxes(b, -1, -2) as Tensor) : b,
          )
          bitsEqual(a.backend.matmul(a, b, transA, transB), want)
          bitsEqual(bind1(matmulPrimitive, [a, b], { transA, transB }), want)
        }
      }
    },
  )

  it('refuses operands whose transposed shapes do not align', () => {
    expect(() => bind1(matmulPrimitive, [zeros([3, 4]), zeros([3, 4])], { transA: false, transB: false })).toThrow(
      /do not align/,
    )
    expect(() => zeros([3, 4]).backend.matmul(zeros([3, 4]), zeros([5, 4]), true, false)).toThrow(/\[3, 4\]\^T/)
  })

  it('gives the cotangents of the products with copied transposes, bit for bit', () => {
    const cases: readonly (readonly [number[], number[]])[] = [
      [[50, 7], [7]],
      [[7], [7, 5]],
      [
        [6, 4],
        [4, 3],
      ],
      [
        [2, 6, 4],
        [4, 3],
      ],
      [
        [6, 4],
        [2, 4, 3],
      ],
    ]
    for (const [sa, sb] of cases) {
      const a = filled(sa, sa.length + 3)
      const b = filled(sb, sb.length + 5)
      const { out, pullback } = vjp((xs: Value[]) => matmul(xs[0] as Value, xs[1] as Value), [a, b])
      const g = filled(out.shape, 9)
      const [ga, gb] = pullback(g) as [Value, Value]
      // The rule as it was: products with copied transposes (a vector as a row or a column), batch axes summed out.
      const a2 = sa.length === 1 ? reshape(a, [1, ...sa]) : a
      const b2 = sb.length === 1 ? reshape(b, [...sb, 1]) : b
      const g2 = reshape(g, matmul(a2, b2).shape)
      const wantA = matmul(g2, swapaxes(b2, -1, -2))
      const wantB = matmul(swapaxes(a2, -1, -2), g2)
      bitsEqual(ga, reshape(wantA.shape.length > a2.shape.length ? sum(wantA, 0) : wantA, sa))
      bitsEqual(gb, reshape(wantB.shape.length > b2.shape.length ? sum(wantB, 0) : wantB, sb))
    }
  })

  // Values of the rule as it was (copied transposes), printed from the engine before the change: a logistic-style loss and a
  // tanh layer, to first, second and third order through the rules of the transposed products.
  it('keeps the gradients, Hessians, Jacobians and Taylor coefficients of products', () => {
    const x = filled([12, 3], 21)
    const w = filled([3], 22)
    const h = filled([4, 3], 23)
    const v = filled([3, 2], 24)
    const loss = (u: Value): Value => sum(sin(tanh(matmul(x, u))))
    const layer = (u: Value): Value => sum(tanh(matmul(h, reshape(u, [3, 2]))))
    expect(Array.from(toFlat(grad(loss)(w)))).toEqual(PINNED.grad)
    expect(Array.from(toFlat(hessian(loss)(w)))).toEqual(PINNED.hessian)
    expect(Array.from(toFlat(hessian(layer)(reshape(v, [6]))))).toEqual(PINNED.layer)
    expect(Array.from(toFlat(jacrev((u: Value) => tanh(matmul(x, u)))(w)))).toEqual(PINNED.jacrev)
    expect(taylorCoefficients(loss, w, filled([3], 25), 3).map((c) => toFlat(c)[0])).toEqual(PINNED.taylor)
  })

  it.each([
    [true, false],
    [false, true],
    [true, true],
  ])('has derivative rules for transA %s, transB %s (to second order)', (transA, transB) => {
    const a = tensor(Array.from({ length: transA ? 4 : 3 }, (_, i) => sequence(i + 2, transA ? 3 : 4)))
    const b = tensor(Array.from({ length: transB ? 2 : 4 }, (_, i) => sequence(i + 9, transB ? 4 : 2)))
    const f = (p: Value, q: Value): Value => bind1(matmulPrimitive, [p, q], { transA, transB })
    const report = checkPrimitive(f, [a, b], { order: 2 })
    expect(report.failures).toEqual([])
  })
})
