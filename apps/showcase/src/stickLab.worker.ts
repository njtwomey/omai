import { serveStory } from './kit/protocol.ts'
import { fit, type Result as StickFit } from './stories/stick-breaking/compute.ts'
import { drawNumbers } from './stories/stick-breaking/data.ts'

export interface StickFrame { readonly seen: number; readonly fit: StickFit }
export interface StickResult { readonly numbers: readonly number[]; readonly frames: readonly StickFrame[] }

serveStory(self, (seed, say): StickResult => ({ numbers: drawNumbers(80), frames: [40, 50, 70, 75, 80].map((seen, i) => { say(`Run ${i + 1}/5 · stick-breaking EP with ${seen} observations`); return { seen, fit: fit(seed, () => {}, { rows: seen, priorDraws: 5, grid: 180 }) } }) }))
