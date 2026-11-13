import { toFlat } from 'omai-engine/tensor'
import { serveStory } from './kit/protocol.ts'
import { columns } from './stories/gaussian-mixtures/data.ts'
import { fit, type Result as MixtureFit } from './stories/gaussian-mixtures/compute.ts'

export interface FaithfulFrame { readonly seen: number; readonly fit: MixtureFit }
export interface FaithfulResult { readonly eruption: readonly number[]; readonly wait: readonly number[]; readonly frames: readonly FaithfulFrame[] }

serveStory(self, (seed, say): FaithfulResult => {
  const data = columns()
  const eruption = toFlat(data.length)
  const wait = toFlat(data.wait)
  const frames = [30, 60, 120, 180, 272].map((seen, i) => {
    say(`Run ${i + 1}/5 · EP mixture on ${seen} Old Faithful eruptions`)
    const result = fit(seed, () => {}, { shape: 'round', groups: 'two' }, { rows: seen, warmup: 0, draws: 0, ellipse: 80 }, 'ep')
    if (result.engine !== 'ep') throw new Error('Old Faithful used a non-EP route')
    return { seen, fit: result }
  })
  return { eruption, wait, frames }
})
