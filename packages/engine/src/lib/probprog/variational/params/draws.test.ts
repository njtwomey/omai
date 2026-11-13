// The rank check at the boundary of the ELBO: a draw's event shape and plate sizes against the model site that takes it, as a helper
// and inside `particle`.
import { describe, expect, it } from 'vitest'
import { OmaiError } from '../../../base/index.ts'
import { compose, dirichlet, normal } from '../../../dists/index.ts'
import { key } from '../../../random/index.ts'
import { tensor, zeros } from '../../../tensor/index.ts'
import { type Model, observe, plate, sample } from '../../primitives.ts'
import { particle } from '../estimators/elbo.ts'
import { autoNormal } from '../guides/guides.ts'
import { checkDraw } from './draws.ts'

const plates = [{ name: 'n', size: 4, subsampleSize: 4, dim: -1 }]
const message = (f: () => unknown): string => {
  try {
    f()
  } catch (e) {
    expect(e).toBeInstanceOf(OmaiError)
    expect((e as OmaiError).code).toBe('shape')
    return (e as OmaiError).message
  }
  throw new Error('did not throw')
}

describe('checkDraw', () => {
  it('accepts a draw with the event shape last and the plate size on the plate axis', () => {
    expect(() => checkDraw('x', zeros([4]), { eventShape: [], plates })).not.toThrow()
    expect(() => checkDraw('x', zeros([4, 3]), { eventShape: [3], plates })).not.toThrow()
    expect(() => checkDraw('x', zeros([2, 4, 3]), { eventShape: [3], plates })).not.toThrow()
    expect(() => checkDraw('x', zeros([1, 3]), { eventShape: [3], plates })).not.toThrow()
    expect(() => checkDraw('x', zeros([3]), { eventShape: [3], plates: [] })).not.toThrow()
  })

  it('names the site and the sizes when the event shape is wrong', () => {
    expect(message(() => checkDraw('w', zeros([4, 2]), { eventShape: [3], plates }))).toMatch(
      /site w: the guide's draw has shape \[4, 2\], whose event axes do not match the event shape \[3\]/,
    )
    expect(message(() => checkDraw('w', zeros([]), { eventShape: [3], plates }))).toMatch(
      /fewer axes than the event shape \[3\]/,
    )
  })

  it('names the plate when its axis has the wrong size, and respects a subsample', () => {
    expect(message(() => checkDraw('z', zeros([3]), { eventShape: [], plates }))).toMatch(
      /site z: the guide's draw has shape \[3\], with 3 along the axis of plate 'n' \(dim -1\), which holds 4 elements/,
    )
    const sub = [{ name: 'n', size: 6, subsampleSize: 2, dim: -1 }]
    expect(() => checkDraw('z', zeros([2]), { eventShape: [], plates: sub })).not.toThrow()
    expect(() => checkDraw('z', zeros([6]), { eventShape: [], plates: sub })).toThrow(/holds 2 elements/)
  })
})

describe('the check inside particle', () => {
  const model: Model = () => {
    plate('n', 4, () => {
      const z = sample('z', normal(0, 1))
      observe('y', normal(z, 0.5), tensor([0.1, 0.4, -0.2, 0.9]))
    })
  }

  it('lets an automatic guide through', () => {
    const guide = autoNormal(model)
    const params = { z_auto_loc: zeros([4]), z_auto_scale: tensor([1, 1, 1, 1]) }
    expect(() => particle(key(0), model, guide, undefined, params)).not.toThrow()
  })

  it('refuses a guide that draws the wrong number of elements for the plate, naming the site', () => {
    const wrong: Model = () => {
      sample('z', normal(zeros([3]), 1))
    }
    expect(message(() => particle(key(0), model, wrong, undefined, {}))).toMatch(
      /site z: .*with 3 along the axis of plate 'n'/,
    )
  })

  it('refuses a guide that draws a vector for a scalar-event site only through the event shape', () => {
    const simplex: Model = () => {
      sample('w', dirichlet(tensor([2, 3, 4])))
    }
    const wrong: Model = () => {
      sample('w', compose.independent(normal(zeros([2]), 1), 1))
    }
    expect(message(() => particle(key(0), simplex, wrong, undefined, {}))).toMatch(
      /site w: .*event axes do not match the event shape \[3\]/,
    )
  })
})
