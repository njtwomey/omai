import { serveStory } from './kit/protocol.ts'
import { run as zeroInflated } from './stories/too-many-zeros/compute.ts'
import { fit as survival } from './stories/how-long-until-it-fails/compute.ts'

export type AdvancedResult =
  | { readonly kind: 29; readonly result: ReturnType<typeof zeroInflated> }
  | { readonly kind: 30; readonly result: ReturnType<typeof survival> }

serveStory(self, (seed, say): AdvancedResult => seed === 29
  ? { kind: 29, result: zeroInflated(1, say, { rows: 40, checkpoints: [10, 20, 30, 40] }) }
  : { kind: 30, result: survival(1, say) })
