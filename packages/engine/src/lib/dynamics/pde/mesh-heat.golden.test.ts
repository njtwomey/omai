import { learnGolden, num } from '../../../testing/learn.ts'
import type { Tensor } from '../../tensor/index.ts'
import { type MessageWeights, meshHeatRollout, messageWeights } from './mesh-heat.ts'

learnGolden('The heat equation on an irregular mesh against numpy', 'dynamics/pde/mesh_heat', {
  weights: ([x], p) => {
    const w = messageWeights(x as Tensor, p['kind'] as MessageWeights)
    return { left: w.left, right: w.right }
  },
  rollout: ([x, u0], p) => {
    const run = meshHeatRollout(x as Tensor, u0 as Tensor, {
      diffusivity: num(p, 'diffusivity'),
      time: num(p, 'time'),
      frames: num(p, 'frames'),
      weights: p['kind'] as MessageWeights,
    })
    return { states: run.states, steps: [run.steps] }
  },
})
