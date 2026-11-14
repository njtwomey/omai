import { describe, expect, it } from 'vitest'
import { OmaiError } from '../../base/index.ts'
import { cpu, tensor } from '../index.ts'

// The backend interface is public: the scatter kernels check their indices themselves (the ops do too, but a direct call
// with an index equal to `size` or -1 used to write into the neighbouring row).
describe('takeScatter and putAlongAxisAdd reject out-of-range indices', () => {
  const updates = tensor([
    [1, 2],
    [3, 4],
  ])
  it('takeScatter along the last axis (the fast loop) and along the first', () => {
    for (const bad of [
      [3, 0],
      [-1, 5],
      [0, 3],
    ]) {
      expect(() => cpu.takeScatter(updates, Int32Array.from(bad), 1, 3)).toThrow(OmaiError)
    }
    expect(() => cpu.takeScatter(updates, Int32Array.from([2, 0]), 0, 2)).toThrow(
      /takeScatter: index 2 out of range for size 2/,
    )
    expect(() => cpu.takeScatter(updates, Int32Array.from([-1, 0]), 0, 2)).toThrow(/index -1 out of range/)
  })
  it('valid indices still scatter', () => {
    expect(Array.from(cpu.takeScatter(updates, Int32Array.from([2, 0]), 1, 3).data)).toEqual([2, 0, 1, 4, 0, 3])
  })
  it('putAlongAxisAdd', () => {
    const idx = (xs: number[][]): ReturnType<typeof tensor<'int32'>> => tensor(xs, { dtype: 'int32' })
    expect(() =>
      cpu.putAlongAxisAdd(
        updates,
        idx([
          [3, 0],
          [0, 0],
        ]),
        1,
        [2, 3],
      ),
    ).toThrow(/putAlongAxisAdd: index 3 out of range for length 3/)
    expect(() =>
      cpu.putAlongAxisAdd(
        updates,
        idx([
          [-1, 0],
          [0, 0],
        ]),
        1,
        [2, 3],
      ),
    ).toThrow(OmaiError)
    expect(() =>
      cpu.putAlongAxisAdd(
        updates,
        idx([
          [3, 0],
          [0, 0],
        ]),
        0,
        [3, 2],
      ),
    ).toThrow(OmaiError)
    expect(
      Array.from(
        cpu.putAlongAxisAdd(
          updates,
          idx([
            [2, 0],
            [1, 1],
          ]),
          1,
          [2, 3],
        ).data,
      ),
    ).toEqual([2, 0, 1, 0, 7, 0])
  })
})
