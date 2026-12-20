import { generate } from 'omai-engine/data'
import { dishonestCasino } from 'omai-engine/datasets'
import { forwardBackward, type HiddenMarkovModel, hmmChain } from 'omai-engine/pgm'
import { key } from 'omai-engine/random'
import { arange, toFlat } from 'omai-engine/tensor'
import { cartesian, lines } from 'omai-render/charts'
import type { ColourMode } from 'omai-render/theme'
import type { GuidePage } from '../../page.ts' // hide

export const recipe: GuidePage = {
  title: 'Text and sequences',
  lede: 'Tokens, documents and sequences, and the models that read a hidden state from what is seen.',
  body: [
    '`omai-engine/text` holds the parts of a text pipeline: tokenizers (BPE, WordPiece, unigram), vocabularies, count and TF-IDF vectorisers, BM25 ranking, string similarities, parsers (CYK, Earley) and word alignment. Its outputs are tensors, so any model of the library can take them.',
    'Sequence models live in `omai-engine/pgm`: hidden Markov models, conditional random fields and taggers, with forward-backward, Viterbi and Baum-Welch. A hidden Markov model has states that are not seen and observations that depend on them; forward-backward gives the probability of each state at each step from the whole sequence.',
    'Below, the occasionally dishonest casino rolls a fair die and sometimes a loaded one, which shows six half the time. From the 300 faces alone, forward-backward under the generating model gives the probability that the loaded die was in use.',
  ],
  reading: [
    'The filled area is the true die (raised where it was loaded); the line is the posterior probability of the loaded die. It rises during each loaded spell, a few rolls late because a run of sixes takes a few rolls to tell apart from chance.',
  ],
  api: ['pgm', 'text'],
  examples: ['timeseries/changepoints'],
  next: [
    'Fit the model to the faces with Baum-Welch (`learning.baumWelchAlgorithm`) instead of using the true one.',
    'Use `viterbiKBest` for the single most probable sequence of dice.',
    'Tokenize a paragraph with a tokenizer pipeline from `omai-engine/text` and count its tokens.',
  ],
}

// region
export function figure(mode: ColourMode) {
  const { data, truth } = generate(dishonestCasino, { knobs: { length: 300 }, key: key(0) })
  // The faces rolled, as indices 0 to 5, and the model that generated them.
  const faces = toFlat(data.x)
  const model = truth.extra?.['model'] as HiddenMarkovModel
  // The posterior of each die at each roll, from the whole sequence.
  const { posteriors } = forwardBackward(hmmChain(model, faces), { pairwise: false })
  const loaded = posteriors.map((p) => p[1] ?? 0)
  const t = arange(faces.length)
  const curves = [
    { x: t, y: data.y, name: 'loaded die (truth)', step: 'middle' as const, area: true, colour: 'muted' },
    { x: t, y: loaded, name: 'P(loaded) from the faces' },
  ]
  return cartesian([lines(curves, { mode })], {
    mode,
    x: { label: 'roll' },
    y: { label: 'probability' },
  })
}
// endregion
