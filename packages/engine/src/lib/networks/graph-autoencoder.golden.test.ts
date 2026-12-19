import { describe, expect, it } from 'vitest'
import { decode, loadFixture } from '../../testing/golden.ts'
import { key } from '../random/index.ts'
import type { Tensor } from '../tensor/index.ts'
import { graphAutoencoder, variationalGraphAutoencoder } from './graph-autoencoder.ts'

type Decoded = Record<string, unknown>

describe('the losses of the graph autoencoders against torch', () => {
  for (const c of loadFixture('networks/graph_autoencoder').cases) {
    it(c.name, () => {
      const p = c.params as Decoded
      const x = decode(c.inputs[0] as never) as Tensor
      const hyper = { hidden: p['hidden'] as number, latent: p['latent'] as number }
      const model = p['variational'] ? variationalGraphAutoencoder(hyper) : graphAutoencoder(hyper)
      const session = model.session({ x }, { key: key(0) })
      // One step from the weights of the reference, keeping what the step records before its update.
      const weights = (p['weights'] as unknown[][]).map(([w, b]) => ({
        lin: { weight: decode(w as never) as Tensor },
        bias: decode(b as never) as Tensor,
      }))
      const state = { ...session.state, params: Object.fromEntries(weights.map((w, i) => [String(i), w])) }
      const logged: Decoded = {}
      const ctx = {
        key: key(1),
        emit: () => {},
        wants: () => true,
        log: (path: string, value: unknown) => {
          logged[path] = value
        },
      }
      session.algorithm.step(state as never, ctx as never)
      const out = c.output as Decoded
      if (p['variational']) expect(logged['gae/kl']).toBeCloseTo(out['kl'] as number, 10)
      else {
        expect(logged['gae/reconstruction']).toBeCloseTo(out['reconstruction'] as number, 10)
        // With no KL term the loss is the reconstruction.
        expect(logged['gae/loss']).toBeCloseTo(out['reconstruction'] as number, 10)
      }
    })
  }
})
