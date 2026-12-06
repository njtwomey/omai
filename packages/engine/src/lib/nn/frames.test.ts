import fc from 'fast-check'
import { describe, expect, it } from 'vitest'
import { rotationFromRotvec } from '../numerics/geometry/index.ts'
import { det } from '../numerics/linalg/index.ts'
import { key, normal } from '../random/index.ts'
import {
  add,
  matmul,
  mul,
  reshape,
  sliceAxis,
  sub,
  sum,
  swapaxes,
  tanh,
  tensor,
  toFlat,
  type Value,
} from '../tensor/index.ts'
import { canonicalPose, frameAverage, pcaFrames, toFrame } from './frames.ts'

const flat = (v: unknown): number[] => toFlat(v as Value)
const rotation3 = (seed: number): Value =>
  rotationFromRotvec(flat(mul(normal(key(seed), [3]), 1.2))).asMatrix() as Value
const reflect3 = (seed: number): Value =>
  matmul(
    rotation3(seed),
    tensor([
      [-1, 0, 0],
      [0, 1, 0],
      [0, 0, 1],
    ]),
  )
const scales = tensor([3, 1.5, 0.6])
/** A cloud with distinct axis variances, so the frames are well defined. */
const cloud = (seed: number, n = 9): Value => mul(normal(key(seed), [n, 3]), scales)
/** A cloud with distinct variances and a skew along every axis, so its canonical pose is well defined. */
const skewed = (seed: number, n = 9): Value => {
  const z = normal(key(seed), [n, 3])
  return mul(add(mul(z, z), mul(normal(key(seed + 1), [n, 3]), 0.3)), scales)
}
/** A transformation of points (rows, or one row): x Q^T + b. */
const act = (x: Value, q: Value, b: Value): Value => add(matmul(x, swapaxes(q, -1, -2)), b)
const gap = (a: Value, b: Value): number => Math.max(...flat(sub(a, b)).map(Math.abs))
const frameAt = (rs: Value, k: number, d = 3): Value => reshape(sliceAxis(rs, -3, k, k + 1), [d, d])
/** Whether every frame of a is, to tolerance, some frame of b. */
function sameSet(a: Value, b: Value, count: number): boolean {
  return Array.from({ length: count }, (_, j) => j).every((j) =>
    Array.from({ length: count }, (_, i) => i).some((i) => gap(frameAt(a, j), frameAt(b, i)) < 1e-8),
  )
}

describe('pcaFrames', () => {
  it('has the principal axes and variances of a cloud with known covariance', () => {
    const frames = pcaFrames([
      [2, 0],
      [-2, 0],
      [0, 1],
      [0, -1],
    ])
    // The covariance is diag(2, 0.5): the long axis first.
    expect(flat(frames.eigenvalues)[0]).toBeCloseTo(2, 12)
    expect(flat(frames.eigenvalues)[1]).toBeCloseTo(0.5, 12)
    expect(flat(frames.origins)).toEqual([0, 0])
    const rotations = flat(frames.rotations)
    for (let k = 0; k < 4; k++) {
      expect(Math.abs(rotations[k * 4] as number)).toBeCloseTo(1, 12)
      expect(Math.abs(rotations[k * 4 + 1] as number)).toBeCloseTo(0, 12)
      expect(Math.abs(rotations[k * 4 + 3] as number)).toBeCloseTo(1, 12)
    }
  })

  it('has 2^d frames for O(d) and 2^(d-1) for SO(d), all orthogonal, the SO ones with determinant +1', () => {
    const x = cloud(3, 8)
    const all = pcaFrames(x)
    const proper = pcaFrames(x, { group: 'SO' })
    expect(all.rotations.shape).toEqual([8, 3, 3])
    expect(proper.rotations.shape).toEqual([4, 3, 3])
    const gram = flat(matmul(all.rotations, swapaxes(all.rotations, -1, -2)))
    for (let k = 0; k < 8; k++)
      for (let i = 0; i < 3; i++)
        for (let j = 0; j < 3; j++) expect(gram[k * 9 + i * 3 + j]).toBeCloseTo(i === j ? 1 : 0, 10)
    for (const v of flat(det(proper.rotations))) expect(v).toBeCloseTo(1, 10)
    expect(flat(det(all.rotations)).filter((v) => v > 0).length).toBe(4)
    expect(
      pcaFrames(
        [
          [1, 0],
          [-1, 0],
          [0, 2],
          [0, -2],
        ],
        { group: 'SO' },
      ).rotations.shape,
    ).toEqual([2, 2, 2])
  })

  it('transforms with the cloud: the frames of x Q^T + b are Q times the frames of x, and the origin moves (property)', () => {
    fc.assert(
      fc.property(fc.integer({ min: 0, max: 200 }), fc.boolean(), (seed, mirror) => {
        const x = cloud(seed)
        const q = mirror ? reflect3(seed + 1) : rotation3(seed + 1)
        const b = normal(key(seed + 2), [3])
        const before = pcaFrames(x)
        const after = pcaFrames(act(x, q, b))
        expect(gap(after.origins, act(before.origins, q, b))).toBeLessThan(1e-9)
        expect(sameSet(after.rotations, matmul(q, before.rotations), 8)).toBe(true)
      }),
      { numRuns: 20 },
    )
  })

  it('gives the same coordinates in the carried frame: toFrame(x Q^T + b, Q R, Q t + b) = toFrame(x, R, t)', () => {
    const x = cloud(7)
    const q = rotation3(8)
    const b = normal(key(9), [3])
    const frames = pcaFrames(x)
    const r = frameAt(frames.rotations, 3)
    const here = toFrame(x, r, frames.origins)
    const carried = toFrame(act(x, q, b), matmul(q, r), act(frames.origins, q, b))
    expect(gap(here, carried)).toBeLessThan(1e-9)
  })

  it('works on a batch of clouds like on each cloud alone, and without centring keeps the origin at zero', () => {
    const batch = normal(key(5), [2, 8, 3])
    const together = pcaFrames(batch)
    expect(together.rotations.shape).toEqual([2, 8, 3, 3])
    const alone = pcaFrames(reshape(sliceAxis(batch, 0, 1, 2), [8, 3]))
    expect(gap(reshape(sliceAxis(together.rotations, 0, 1, 2), [8, 3, 3]), alone.rotations)).toBeLessThan(1e-9)
    expect(flat(pcaFrames(batch, { translate: false }).origins).every((v) => v === 0)).toBe(true)
  })

  it('refuses a cloud of one point and a vector', () => {
    expect(() => pcaFrames([[1, 2]])).toThrow(/two points/)
    expect(() => pcaFrames([1, 2, 3])).toThrow(/n, d/)
  })
})

describe('canonicalPose', () => {
  it('puts the skewed tail of a known cloud on the negative side of the long axis', () => {
    const points = [
      [3, 0],
      [-1, 1],
      [-1, -1],
      [0, 0.5],
    ]
    const pose = canonicalPose(points)
    const inFrame = flat(toFrame(points, pose.rotation, pose.origin))
    // The third moment along each coordinate of the frame is positive.
    const thirdMoments = [0, 1].map((axis) =>
      [0, 1, 2, 3].reduce((acc, i) => acc + (inFrame[i * 2 + axis] as number) ** 3, 0),
    )
    for (const m of thirdMoments) expect(m).toBeGreaterThan(0)
  })

  it('is equivariant: the pose of a transformed cloud is Q times the pose, so the coordinates agree (property)', () => {
    fc.assert(
      fc.property(fc.integer({ min: 0, max: 200 }), fc.boolean(), (seed, mirror) => {
        const x = skewed(seed)
        const q = mirror ? reflect3(seed + 1) : rotation3(seed + 1)
        const b = normal(key(seed + 2), [3])
        const pose = canonicalPose(x)
        const moved = canonicalPose(act(x, q, b))
        expect(gap(moved.rotation, matmul(q, pose.rotation))).toBeLessThan(1e-8)
        expect(
          gap(toFrame(act(x, q, b), moved.rotation, moved.origin), toFrame(x, pose.rotation, pose.origin)),
        ).toBeLessThan(1e-8)
      }),
      { numRuns: 20 },
    )
  })

  it('for SO is a proper rotation that follows rotations', () => {
    fc.assert(
      fc.property(fc.integer({ min: 0, max: 200 }), (seed) => {
        const x = skewed(seed)
        const q = rotation3(seed + 1)
        const pose = canonicalPose(x, { group: 'SO' })
        expect(flat(det(pose.rotation))[0]).toBeCloseTo(1, 10)
        const moved = canonicalPose(act(x, q, normal(key(seed + 3), [3])), { group: 'SO' })
        expect(gap(moved.rotation, matmul(q, pose.rotation))).toBeLessThan(1e-8)
      }),
      { numRuns: 20 },
    )
  })

  it('refuses a cloud of one point', () => {
    expect(() => canonicalPose([[1, 2]])).toThrow(/two points/)
  })
})

describe('frameAverage', () => {
  // A network that knows nothing of symmetry: two tanh layers over the flattened coordinates of a cloud.
  const w1 = normal(key(31), [3, 5])
  const w2 = normal(key(32), [5, 1])
  const score = (c: Value): Value => sum(matmul(tanh(matmul(c, w1)), w2), [-2, -1])
  const vectors = (c: Value): Value => tanh(matmul(c, normal(key(33), [3, 3])))

  it('makes a function with no symmetry invariant to rotations, reflections and translations (property)', () => {
    fc.assert(
      fc.property(fc.integer({ min: 0, max: 200 }), fc.boolean(), (seed, mirror) => {
        const x = cloud(seed)
        const q = mirror ? reflect3(seed + 1) : rotation3(seed + 1)
        const b = normal(key(seed + 2), [3])
        const moved = act(x, q, b)
        const a = frameAverage(score, x, pcaFrames(x))
        const c = frameAverage(score, moved, pcaFrames(moved))
        expect(Math.abs((flat(a)[0] as number) - (flat(c)[0] as number))).toBeLessThan(1e-9)
        // And the function alone is not invariant, so the averaging did something.
        expect(
          Math.abs(
            (flat(score(reshape(x, [1, 9, 3])))[0] as number) - (flat(score(reshape(moved, [1, 9, 3])))[0] as number),
          ),
        ).toBeGreaterThan(1e-6)
      }),
      { numRuns: 15 },
    )
  })

  it('averages over the SO frames only for a function invariant to rotations', () => {
    const x = cloud(11)
    const q = rotation3(12)
    const moved = act(x, q, normal(key(13), [3]))
    const a = frameAverage(score, x, pcaFrames(x, { group: 'SO' }))
    const c = frameAverage(score, moved, pcaFrames(moved, { group: 'SO' }))
    expect(Math.abs((flat(a)[0] as number) - (flat(c)[0] as number))).toBeLessThan(1e-9)
  })

  it('makes vector outputs equivariant: out(x Q^T) = out(x) Q^T, and point outputs move with the translation too', () => {
    const x = cloud(21)
    const q = reflect3(22)
    const b = normal(key(23), [3])
    const moved = act(x, q, b)
    const out = frameAverage(vectors, x, pcaFrames(x), { output: 'equivariant' })
    const outMoved = frameAverage(vectors, moved, pcaFrames(moved), { output: 'equivariant' })
    expect(gap(outMoved, act(out, q, mul(b, 0)))).toBeLessThan(1e-9)
    const points = frameAverage(vectors, x, pcaFrames(x), { output: 'positions' })
    const pointsMoved = frameAverage(vectors, moved, pcaFrames(moved), { output: 'positions' })
    expect(gap(pointsMoved, act(points, q, b))).toBeLessThan(1e-9)
  })

  it('returns the centred cloud for the identity function as an equivariant output and the cloud itself as positions', () => {
    const x = cloud(41)
    const frames = pcaFrames(x)
    const identity = (c: Value): Value => c
    const centred = sub(x, mul(frames.origins, 1))
    expect(gap(frameAverage(identity, x, frames, { output: 'equivariant' }), centred)).toBeLessThan(1e-10)
    expect(gap(frameAverage(identity, x, frames, { output: 'positions' }), x)).toBeLessThan(1e-10)
  })

  it('batches over clouds and refuses an equivariant output of the wrong shape', () => {
    const batch = normal(key(51), [2, 8, 3])
    const frames = pcaFrames(batch)
    expect(frameAverage(score, batch, frames).shape).toEqual([2])
    expect(frameAverage(vectors, batch, frames, { output: 'equivariant' }).shape).toEqual([2, 8, 3])
    expect(() => frameAverage(score, cloud(1), pcaFrames(cloud(1)), { output: 'equivariant' })).toThrow(/k, n, d/)
  })
})

describe('toFrame', () => {
  it('writes R^T (x - t) for rows, and refuses a rotation of the wrong size', () => {
    expect(
      flat(
        toFrame(
          [[1, 0]],
          [
            [0, -1],
            [1, 0],
          ],
        ),
      ),
    ).toEqual([0, -1])
    expect(
      flat(
        toFrame(
          [[2, 3]],
          [
            [1, 0],
            [0, 1],
          ],
          [1, 1],
        ),
      ),
    ).toEqual([1, 2])
    expect(() =>
      toFrame(
        [[1, 0]],
        [
          [1, 0, 0],
          [0, 1, 0],
          [0, 0, 1],
        ],
      ),
    ).toThrow(/d, d/)
  })
})
