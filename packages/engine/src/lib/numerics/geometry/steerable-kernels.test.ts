import { describe, expect, it } from 'vitest'
import { einsum, flip, sub, swapaxes, toFlat, type Value } from '../../tensor/index.ts'
import {
  directSum,
  e2KernelBasis,
  type PlaneGroup,
  type PlaneRepresentation,
  regularRepresentation,
  rotationRepresentation,
  signRepresentation,
  steerableKernel,
  trivialRepresentation,
} from './steerable-kernels.ts'

const triv = trivialRepresentation()
const sign = signRepresentation()
const psi = (j: number): PlaneRepresentation => rotationRepresentation(j)
const count = (group: PlaneGroup, a: PlaneRepresentation, b: PlaneRepresentation): number =>
  e2KernelBasis(group, a, b, 5, { rings: [1] }).basis.shape[0] ?? 0
const worst = (x: Value): number => Math.max(...toFlat(x).map(Math.abs))

/** The largest violation of K(g x) = rho_out(g) K(x) rho_in(g)^-1 over a basis, for the grid action that `turn` gives on the arrays. */
function violation(basis: Value, turn: (k: Value) => Value, rhoOut: Value, rhoIn: Value): number {
  const want = einsum('ab,kbcxy,dc->kadxy', rhoOut, basis, rhoIn)
  return worst(sub(turn(basis), want))
}
// A rotation by a quarter turn takes the pixel at (row, col) of the result from (col, size - 1 - row) of the kernel.
const quarter = (k: Value): Value => flip(swapaxes(k, -1, -2), -2)
// The reflection across the x axis flips the rows.
const mirror = (k: Value): Value => flip(k, -2)
const half = (k: Value): Value => flip(k, [-2, -1])

describe('the number of steerable kernels per ring', () => {
  it('matches the theory for SO(2): 1 between scalars, 2 from a scalar to an irrep, 4 between irreps', () => {
    const so2 = { kind: 'so2' } as const
    expect(count(so2, triv, triv)).toBe(1)
    expect(count(so2, triv, psi(2))).toBe(2)
    expect(count(so2, psi(3), triv)).toBe(2)
    expect(count(so2, psi(1), psi(2))).toBe(4)
    expect(count(so2, psi(1), psi(1))).toBe(4)
    expect(count(so2, psi(2), psi(3))).toBe(4)
  })

  it('matches the theory for O(2): the reflection halves them and separates the sign type', () => {
    const o2 = { kind: 'o2' } as const
    expect(count(o2, triv, triv)).toBe(1)
    expect(count(o2, sign, sign)).toBe(1)
    expect(count(o2, triv, sign)).toBe(0)
    expect(count(o2, triv, psi(2))).toBe(1)
    expect(count(o2, sign, psi(2))).toBe(1)
    expect(count(o2, psi(1), psi(2))).toBe(2)
    expect(count(o2, psi(1), psi(1))).toBe(2)
  })

  it('counts the aliased frequencies of a cyclic group and gives the trivial group every harmonic', () => {
    // C4 identifies frequency f with f - 4. Vectors to vectors keep the frequencies 0 and 2 up to 2: two at 0, and four at 2
    // (where the sum frequency 2 and minus it agree modulo 4), and none at 1.
    expect(count({ kind: 'cyclic', order: 4 }, psi(1), psi(1))).toBe(6)
    expect(count({ kind: 'cyclic', order: 4 }, triv, triv)).toBe(1)
    // Scalars to scalars under C2 with frequencies up to 2: the even ones, 0 (one) and 2 (cosine and sine).
    expect(
      e2KernelBasis({ kind: 'cyclic', order: 2 }, triv, triv, 5, { rings: [1], maxFrequency: 2 }).frequency,
    ).toEqual([0, 2, 2])
    // With no symmetry every entry of every harmonic is free: 4 for frequency 0 and 8 each (A and B) for 1 and 2.
    expect(count({ kind: 'cyclic', order: 1 }, psi(1), psi(1))).toBe(20)
  })

  it('keeps only frequency 0 on the centre ring, and names the frequency and ring of every kernel', () => {
    const k = e2KernelBasis({ kind: 'so2' }, triv, psi(1), 5)
    expect(k.basis.shape).toEqual([k.frequency.length, 2, 1, 5, 5])
    expect(k.ring.length).toBe(k.frequency.length)
    expect(new Set(k.ring)).toEqual(new Set([1, 2]))
    const centre = e2KernelBasis({ kind: 'so2' }, triv, triv, 5)
    expect(centre.ring.filter((r) => r === 0).length).toBe(1)
  })
})

describe('exact equivariance of the sampled kernels on the pixel grid', () => {
  const types: [string, PlaneRepresentation, PlaneRepresentation][] = [
    ['scalar to vector', triv, psi(1)],
    ['vector to vector', psi(1), psi(1)],
    ['mixed to mixed', directSum([triv, psi(1)]), directSum([psi(2), triv])],
  ]
  for (const [name, a, b] of types) {
    it(`${name}: C4 kernels commute with quarter turns of the grid`, () => {
      const { basis } = e2KernelBasis({ kind: 'cyclic', order: 4 }, a, b, 5)
      expect(basis.shape[0]).toBeGreaterThan(0)
      expect(violation(basis, quarter, b.rotation(Math.PI / 2), a.rotation(Math.PI / 2))).toBeLessThan(1e-12)
    })
    it(`${name}: D4 kernels also commute with the mirror`, () => {
      const { basis } = e2KernelBasis({ kind: 'dihedral', order: 4 }, a, b, 5)
      expect(basis.shape[0]).toBeGreaterThan(0)
      expect(violation(basis, quarter, b.rotation(Math.PI / 2), a.rotation(Math.PI / 2))).toBeLessThan(1e-12)
      expect(violation(basis, mirror, b.reflection as Value, a.reflection as Value)).toBeLessThan(1e-12)
    })
  }

  it('SO(2) kernels are equivariant under the quarter turn they contain, and C2 kernels under the half turn', () => {
    const so2 = e2KernelBasis({ kind: 'so2' }, psi(1), psi(2), 7).basis
    expect(violation(so2, quarter, psi(2).rotation(Math.PI / 2), psi(1).rotation(Math.PI / 2))).toBeLessThan(1e-12)
    const c2 = e2KernelBasis({ kind: 'cyclic', order: 2 }, psi(1), triv, 5).basis
    expect(violation(c2, half, triv.rotation(Math.PI), psi(1).rotation(Math.PI))).toBeLessThan(1e-12)
  })

  it('a kernel without the symmetry is not equivariant: the check can fail', () => {
    // The trivial group's vector-to-vector kernels are not turned into themselves by a quarter turn.
    const free = e2KernelBasis({ kind: 'cyclic', order: 1 }, psi(1), psi(1), 5).basis
    expect(violation(free, quarter, psi(1).rotation(Math.PI / 2), psi(1).rotation(Math.PI / 2))).toBeGreaterThan(0.1)
  })

  it('a weighted combination is equivariant too, and has the shape of a convolution kernel', () => {
    const basis = e2KernelBasis({ kind: 'cyclic', order: 4 }, psi(1), psi(1), 5)
    const weights = Array.from(toFlat(basis.basis).slice(0, basis.frequency.length), (v) => v + 0.3)
    const kernel = steerableKernel(basis, weights)
    expect(kernel.shape).toEqual([2, 2, 5, 5])
    const want = einsum('ab,bcxy,dc->adxy', psi(1).rotation(Math.PI / 2), kernel, psi(1).rotation(Math.PI / 2))
    expect(worst(sub(quarter(kernel), want))).toBeLessThan(1e-12)
  })
})

describe('refusals', () => {
  it('needs a reflection for the dihedral groups and a sensible order, size and angle', () => {
    expect(() => e2KernelBasis({ kind: 'dihedral', order: 4 }, regularRepresentation(4), triv, 5)).toThrow(/reflection/)
    expect(() => e2KernelBasis({ kind: 'cyclic', order: 0 }, triv, triv, 5)).toThrow(/order/)
    expect(() => e2KernelBasis({ kind: 'so2' }, triv, triv, 0)).toThrow(/size/)
    expect(() => regularRepresentation(4).rotation(1)).toThrow(/multiple/)
    expect(() => rotationRepresentation(0)).toThrow(/frequency/)
  })

  it('works with the regular representation of C4, the type of a p4 feature map', () => {
    const reg = regularRepresentation(4)
    const { basis } = e2KernelBasis({ kind: 'cyclic', order: 4 }, reg, reg, 5, { maxFrequency: 0 })
    expect(basis.shape[0]).toBeGreaterThan(0)
    expect(violation(basis, quarter, reg.rotation(Math.PI / 2), reg.rotation(Math.PI / 2))).toBeLessThan(1e-12)
  })
})
