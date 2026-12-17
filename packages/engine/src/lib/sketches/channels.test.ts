import { algorithmRow, describeAlgorithmChannels } from '../../testing/algorithm-channels.ts'
import { key } from '../random/index.ts'
import { arange, mod, mul, toFlat } from '../tensor/index.ts'
import { hyperLogLogChannels } from './cardinality.ts'
import { countMinChannels, spaceSavingChannels } from './frequency.ts'
import * as sketches from './index.ts'
import { bloomFilterChannels, cuckooFilterChannels } from './membership.ts'
import { gkChannels } from './quantiles.ts'
import { reservoirChannels } from './reservoir.ts'
import { skipListChannels } from './skiplist.ts'

const stream = toFlat(mod(mul(arange(60), 37), 23))

describeAlgorithmChannels([
  algorithmRow(() => sketches.hyperLogLogAlgorithm({ items: stream, precision: 4 }), hyperLogLogChannels, 60),
  algorithmRow(() => sketches.countMinAlgorithm({ items: stream, width: 16, depth: 3 }), countMinChannels, 60),
  algorithmRow(() => sketches.spaceSavingAlgorithm({ items: stream, k: 4 }), spaceSavingChannels, 60),
  algorithmRow(() => sketches.bloomFilterAlgorithm({ items: stream, bits: 64, hashes: 3 }), bloomFilterChannels, 60),
  algorithmRow(() => sketches.cuckooFilterAlgorithm({ items: stream, capacity: 64 }), cuckooFilterChannels, 60),
  algorithmRow(() => sketches.gkSummaryAlgorithm({ epsilon: 0.1, items: stream }), gkChannels, 60),
  algorithmRow(() => sketches.kllSketchAlgorithm({ k: 8, key: key(0), items: stream }), gkChannels, 60),
  algorithmRow(() => sketches.p2Algorithm({ p: 0.5, items: stream }), gkChannels, 60),
  algorithmRow(() => sketches.reservoirAlgorithm({ length: 60, k: 5 }), reservoirChannels, 60),
  algorithmRow(() => sketches.skipListAlgorithm({ keys: stream }), skipListChannels, 60),
])
