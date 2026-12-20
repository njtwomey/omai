import { factorValues, textbookNetworks, variableElimination } from 'omai-engine/pgm'
import { barChart } from 'omai-render/charts'
import type { ColourMode } from 'omai-render/theme'
import type { GuidePage } from '../../page.ts' // hide

export const recipe: GuidePage = {
  title: 'Bayesian networks and message passing',
  lede: 'Joint distributions written as graphs, and inference by passing messages along them.',
  body: [
    'A Bayesian network writes a joint distribution as a product of small tables, one per variable given its parents. `omai-engine/pgm` has Bayesian and Markov networks, factor graphs, chains and state-space models, and the inference that goes with them: variable elimination and the junction tree (exact), belief propagation, mean field and expectation propagation (approximate), sampling, and MAP by graph cuts or LP relaxations. Structure and parameter learning are there too.',
    '`omai-engine/message-passing` is the general engine underneath the probabilistic programs: a model compiled to a factor graph, with expectation propagation and variational message passing over continuous variables.',
    'Below, the sprinkler network (cloudy, sprinkler, rain, wet grass) is queried by variable elimination: the probability of each cause before and after we see that the grass is wet.',
  ],
  reading: [
    'Seeing wet grass raises the probability of rain and of the sprinkler, since either could cause it, and of clouds, which make rain likely. The two causes then compete: given wet grass, learning that it rained would lower the probability of the sprinkler (explaining away).',
  ],
  api: ['pgm', 'message-passing'],
  examples: ['pgm/likelihood-weighting'],
  next: [
    "Add `rain: 'yes'` to the evidence and see the sprinkler's probability fall.",
    'Run `beliefPropagation` on the same network and compare.',
    'Query the `asia` network from `textbookNetworks` the same way.',
  ],
}

// region
export function figure(mode: ColourMode) {
  const network = textbookNetworks.make({ kind: 'sprinkler' })
  const causes = ['cloudy', 'sprinkler', 'rain']
  // P(cause is on) from the network alone, then given wet grass.
  const probabilityOf = (cause: string, evidence: Record<string, string>) => {
    const { posterior } = variableElimination(network, [cause], { evidence })
    return factorValues(posterior)[1] ?? 0
  }
  const groups = [
    { name: 'before any evidence', values: causes.map((c) => probabilityOf(c, {})) },
    { name: 'given wet grass', values: causes.map((c) => probabilityOf(c, { wet: 'yes' })) },
  ]
  return barChart(causes, groups, { mode, y: { label: 'probability', limits: [0, 1] } })
}
// endregion
