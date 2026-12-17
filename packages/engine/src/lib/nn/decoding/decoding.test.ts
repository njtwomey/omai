import { describe, expect, it } from 'vitest'
import { key, normal } from '../../random/index.ts'
import { type Tensor, toArray, toFlat } from '../../tensor/index.ts'
import { messages, metricSeries, recorder, runAlgorithm, tracePolicy } from '../../trace/index.ts'
import { bigramLanguageModel, characterTokenizer, sequenceLogProb } from '../language-model.ts'
import { beamSearch, beamSearchAlgorithm } from './beam.ts'
import { automatonConstraint, maskProcessor, trieConstraint } from './constraints.ts'
import { generate } from './generate.ts'
import {
  entropyOfLogits,
  frequencyPresenceProcessor,
  logProbs,
  minPProcessor,
  repetitionPenaltyProcessor,
  topKProcessor,
  topPProcessor,
} from './processors.ts'
import { type SpeculativeRound, speculativeDecode } from './speculative.ts'

const L = Math.log
// a -> b -> c -> a, clear margins; token 3 is EOS.
const cycle = bigramLanguageModel(
  [
    [0, 3, 1, -2],
    [1, 0, 3, -2],
    [3, 1, 0, -2],
    [0, 0, 0, 0],
  ],
  characterTokenizer('abc', { eos: true }),
)
const randomLm = bigramLanguageModel(toArray(normal(key(11), [5, 5])) as number[][])

describe('logit processors', () => {
  it('top-p keeps the smallest set reaching p, min-p a relative threshold, top-k the k largest', () => {
    const z = [L(0.2), L(0.5), L(0.3)]
    const kept = (y: number[]): number[] => y.flatMap((v, i) => (v > Number.NEGATIVE_INFINITY ? [i] : []))
    expect(kept(topPProcessor(0.5)(z, []))).toEqual([1])
    expect(kept(topPProcessor(0.6)(z, []))).toEqual([1, 2])
    expect(kept(topPProcessor(0.81)(z, []))).toEqual([0, 1, 2])
    expect(kept(minPProcessor(0.5)(z, []))).toEqual([1, 2])
    expect(kept(topKProcessor(1)(z, []))).toEqual([1])
    expect(kept(topKProcessor(9)(z, []))).toEqual([0, 1, 2])
  })
  it('penalties and masks', () => {
    expect(repetitionPenaltyProcessor(2)([2, -2, 1], [0, 1, 1])).toEqual([1, -4, 1])
    expect(frequencyPresenceProcessor({ frequency: 1 })([0, 0], [1, 1])).toEqual([0, -2])
    expect(maskProcessor(() => [false, true], 1)([3, 4], [0])).toEqual([Number.NEGATIVE_INFINITY, 4])
    expect(logProbs([Number.NEGATIVE_INFINITY, Number.NEGATIVE_INFINITY])).toEqual([
      Number.NEGATIVE_INFINITY,
      Number.NEGATIVE_INFINITY,
    ])
    expect(entropyOfLogits([0, Number.NEGATIVE_INFINITY])).toBe(0)
  })
})

describe('generation', () => {
  it('greedy decoding follows the argmax chain and stops at EOS', () => {
    const r = generate(cycle, 'a', { maxNewTokens: 5 })
    expect(r.text).toBe('bcabc')
    expect(r.finished).toBe('length')
    expect(r.logprob).toBeCloseTo(sequenceLogProb(cycle, r.tokens), 12)
    const toEos = bigramLanguageModel(
      [
        [0, 0, 5],
        [0, 0, 0],
        [0, 0, 0],
      ],
      characterTokenizer('ab', { eos: true }),
    )
    const e = generate(toEos, [0], { maxNewTokens: 5 })
    expect(e.generated).toEqual([2])
    expect(e.finished).toBe('eos')
    expect(generate(toEos, [0], { maxNewTokens: 3, eosId: null }).generated.length).toBe(3)
  })

  it('near-zero temperature and top-k 1 sample the greedy path', () => {
    const greedy = generate(randomLm, [0], { maxNewTokens: 6 }).generated
    expect(generate(randomLm, [0], { maxNewTokens: 6, sample: true, temperature: 0 }).generated).toEqual(greedy)
    expect(generate(cycle, [0], { maxNewTokens: 6, sample: true, temperature: 0.01, key: key(1) }).generated).toEqual(
      generate(cycle, [0], { maxNewTokens: 6 }).generated,
    )
    expect(generate(randomLm, [0], { maxNewTokens: 6, sample: true, topK: 1, key: key(2) }).generated).toEqual(greedy)
    // Sampling is reproducible for a key and differs across keys.
    const s = (k: number): readonly number[] =>
      generate(randomLm, [0], { maxNewTokens: 8, sample: true, key: key(k) }).generated
    expect(s(3)).toEqual(s(3))
    expect([4, 5, 6, 7].map((k) => s(k).join(',')).some((x) => x !== s(3).join(','))).toBe(true)
  })

  it('a repetition penalty changes the choice', () => {
    const lm = bigramLanguageModel([
      [0, 2, 1.5],
      [0, 0, 0],
      [0, 0, 0],
    ])
    expect(generate(lm, [1, 0], { maxNewTokens: 1 }).generated).toEqual([1])
    expect(generate(lm, [1, 0], { maxNewTokens: 1, repetitionPenalty: 2 }).generated).toEqual([2])
    expect(generate(lm, [1, 0], { maxNewTokens: 1, presencePenalty: 1 }).generated).toEqual([2])
  })

  it('records one token per step', () => {
    const rec = recorder()
    const r = generate(cycle, 'a', { maxNewTokens: 4, tracer: rec, policy: tracePolicy({ messages: true }) })
    expect(messages(rec.run(), 'token').map((m) => (m.payload as { text: string }).text)).toEqual([...r.text])
    expect(metricSeries(rec.run(), 'entropy').values.length).toBe(4)
  })
})

describe('constrained decoding', () => {
  it('never leaves a trie of allowed sequences', () => {
    const tok = characterTokenizer('abcd', { eos: true })
    const lm = bigramLanguageModel(toArray(normal(key(5), [5, 5])) as number[][], tok)
    const allowed = [[0, 1, 2], [2, 2], [3]]
    const constraint = trieConstraint(allowed, 5, 4)
    for (let k = 0; k < 20; k++) {
      const r = generate(lm, [1], { maxNewTokens: 6, sample: true, key: key(k), constraint })
      expect(r.finished).toBe('eos')
      expect(allowed.map((a) => a.join(','))).toContain(r.generated.slice(0, -1).join(','))
    }
  })
  it('follows an automaton and stops when nothing is allowed', () => {
    const alternate = automatonConstraint(
      { start: 0, next: (s: number, t: number) => (t === s ? 1 - s : undefined) },
      3,
    )
    const r = generate(randomLm, [4], { maxNewTokens: 5, constraint: alternate })
    expect(r.generated).toEqual([0, 1, 0, 1, 0])
    const dead = generate(randomLm, [4], { maxNewTokens: 5, constraint: () => new Set<number>() })
    expect(dead.finished).toBe('constraint')
    expect(dead.generated).toEqual([])
  })
})

describe('beam search', () => {
  it('width 1 is greedy', () => {
    const greedy = generate(randomLm, [2], { maxNewTokens: 5, eosId: null }).generated
    expect(beamSearch(randomLm, [2], { beamWidth: 1, maxNewTokens: 5, eosId: null })[0]?.generated).toEqual(greedy)
  })
  it('finds a sequence more likely than greedy', () => {
    const tiny = 1e-9
    const lm = bigramLanguageModel([
      [L(tiny), L(0.55), L(0.45)],
      [0, 0, 0],
      [L(tiny), L(tiny), 0],
    ])
    const greedy = generate(lm, [0], { maxNewTokens: 2 })
    const best = beamSearch(lm, [0], { beamWidth: 2, maxNewTokens: 2, numReturn: 2 })
    expect(greedy.generated[0]).toBe(1)
    expect(best[0]?.generated).toEqual([2, 2])
    expect(best[0]?.logprob ?? Number.NEGATIVE_INFINITY).toBeGreaterThan(greedy.logprob)
    expect(best.length).toBe(2)
  })
  it('retires hypotheses at EOS and normalises by length', () => {
    const r = beamSearch(cycle, [0], { beamWidth: 3, maxNewTokens: 4, numReturn: 3, lengthPenalty: 0.6 })
    expect(r.length).toBe(3)
    for (const b of r) if (b.finished) expect(b.generated.at(-1)).toBe(3)
    expect(r[0]?.score ?? 0).toBeGreaterThanOrEqual(r[1]?.score ?? 0)
  })
})

describe('speculative decoding', () => {
  it('a draft equal to the target is always accepted; greedy speculative decoding is greedy', () => {
    const r = speculativeDecode(randomLm, randomLm, [0], { maxNewTokens: 8, gamma: 3, key: key(1) })
    expect(r.acceptanceRate).toBe(1)
    expect(r.targetCalls).toBeLessThan(8)
    const other = bigramLanguageModel(toArray(normal(key(12), [5, 5])) as number[][])
    expect(speculativeDecode(randomLm, other, [0], { maxNewTokens: 6, temperature: 0 }).generated).toEqual(
      generate(randomLm, [0], { maxNewTokens: 6 }).generated,
    )
  })

  it("samples the target's distribution whatever the draft", () => {
    const target = bigramLanguageModel([
      [L(0.6), L(0.3), L(0.1)],
      [L(0.2), L(0.2), L(0.6)],
      [L(0.5), L(0.25), L(0.25)],
    ])
    const draft = bigramLanguageModel([
      [L(0.1), L(0.2), L(0.7)],
      [L(0.6), L(0.2), L(0.2)],
      [L(0.3), L(0.3), L(0.4)],
    ])
    const n = 1500
    const first = [0, 0, 0]
    const second = [0, 0, 0]
    for (let i = 0; i < n; i++) {
      const g = speculativeDecode(target, draft, [0], { maxNewTokens: 2, gamma: 2, key: key(1000 + i) }).generated
      first[g[0] ?? 0] = (first[g[0] ?? 0] ?? 0) + 1 / n
      second[g[1] ?? 0] = (second[g[1] ?? 0] ?? 0) + 1 / n
    }
    const p1 = [0.6, 0.3, 0.1]
    const rows = [
      [0.6, 0.3, 0.1],
      [0.2, 0.2, 0.6],
      [0.5, 0.25, 0.25],
    ]
    const p2 = [0, 1, 2].map((j) => p1.reduce((s, p, i) => s + p * (rows[i]?.[j] ?? 0), 0))
    for (let j = 0; j < 3; j++) {
      expect(Math.abs((first[j] ?? 0) - (p1[j] ?? 0))).toBeLessThan(0.04)
      expect(Math.abs((second[j] ?? 0) - (p2[j] ?? 0))).toBeLessThan(0.04)
    }
  })
})

describe('decoding records', () => {
  const softmax = (row: readonly number[]): number[] => {
    const m = Math.max(...row)
    const e = row.map((z) => Math.exp(z - m))
    const total = e.reduce((a, b) => a + b, 0)
    return e.map((v) => v / total)
  }
  const table = [
    [0, 3, 1, -2],
    [1, 0, 3, -2],
    [3, 1, 0, -2],
    [0, 0, 0, 0],
  ]

  it('beam search keeps its tree: kept candidates outrank the pruned ones and paths give the hypotheses', () => {
    const plain = beamSearchAlgorithm(randomLm, [0], { beamWidth: 2, maxNewTokens: 3 })
    const traced = beamSearchAlgorithm(randomLm, [0], { beamWidth: 2, maxNewTokens: 3, recordTree: true })
    const a = runAlgorithm(plain, { maxSteps: 3 }).state
    const b = runAlgorithm(traced, { maxSteps: 3 }).state
    expect(b.live.map((h) => h.generated)).toEqual(a.live.map((h) => h.generated))
    const tree = b.tree ?? []
    expect(tree[0]).toMatchObject({ id: 0, parent: -1, step: 0, kept: true })
    // Every step considers width x vocabulary candidates (one live beam at the first step).
    expect(tree.filter((n) => n.step === 1)).toHaveLength(5)
    expect(tree.filter((n) => n.step === 2)).toHaveLength(10)
    for (const step of [1, 2, 3]) {
      const nodes = tree.filter((n) => n.step === step)
      const kept = nodes.filter((n) => n.kept)
      const pruned = nodes.filter((n) => !n.kept)
      expect(kept).toHaveLength(2)
      expect(Math.min(...kept.map((n) => n.logprob))).toBeGreaterThanOrEqual(Math.max(...pruned.map((n) => n.logprob)))
      for (const n of nodes) expect(tree[n.parent]?.kept).toBe(true)
    }
    // The path of a live beam through its parents is its generated tokens, and its log-probability the model's.
    for (const h of b.live) {
      const path: number[] = []
      for (let n = tree[h.node ?? 0]; n !== undefined && n.parent >= 0; n = tree[n.parent]) path.unshift(n.token)
      expect(path).toEqual(h.generated)
      expect(tree[h.node ?? 0]?.logprob).toBeCloseTo(sequenceLogProb(randomLm, h.tokens), 12)
    }
    expect(b.best?.generated).toEqual(beamSearch(randomLm, [0], { beamWidth: 2, maxNewTokens: 3 })[0]?.generated)
  })

  it('beam search caps its tree: the kept candidates and the best pruned ones of each step, the same hypotheses', () => {
    const full = runAlgorithm(beamSearchAlgorithm(randomLm, [0], { beamWidth: 2, maxNewTokens: 3, recordTree: true }), {
      maxSteps: 3,
    }).state
    const capped = runAlgorithm(beamSearchAlgorithm(randomLm, [0], { beamWidth: 2, maxNewTokens: 3, recordTree: 3 }), {
      maxSteps: 3,
    }).state
    const object = runAlgorithm(
      beamSearchAlgorithm(randomLm, [0], { beamWidth: 2, maxNewTokens: 3, recordTree: { max: 3 } }),
      { maxSteps: 3 },
    ).state
    expect(object.tree).toEqual(capped.tree)
    expect(capped.live.map((h) => h.generated)).toEqual(full.live.map((h) => h.generated))
    const all = full.tree ?? []
    const tree = capped.tree ?? []
    for (const step of [1, 2, 3]) {
      const mine = tree.filter((n) => n.step === step)
      const theirs = all.filter((n) => n.step === step)
      // The kept ones all, then pruned ones best first up to three in all.
      expect(mine.filter((n) => n.kept).map((n) => n.logprob)).toEqual(
        theirs.filter((n) => n.kept).map((n) => n.logprob),
      )
      expect(mine).toHaveLength(Math.min(3, theirs.length))
      const pruned = theirs.filter((n) => !n.kept).map((n) => n.logprob)
      const best = pruned.slice(0, mine.filter((n) => !n.kept).length)
      expect(mine.filter((n) => !n.kept).map((n) => n.logprob)).toEqual(best)
      for (const n of mine) expect(tree[n.parent]?.kept).toBe(true)
    }
    for (const h of capped.live) {
      const path: number[] = []
      for (let n = tree[h.node ?? 0]; n !== undefined && n.parent >= 0; n = tree[n.parent]) path.unshift(n.token)
      expect(path).toEqual(h.generated)
    }
    const kept = runAlgorithm(beamSearchAlgorithm(randomLm, [0], { beamWidth: 2, maxNewTokens: 3, recordTree: 0 }), {
      maxSteps: 3,
    }).state.tree
    expect(kept?.every((n) => n.kept)).toBe(true)
    expect(kept).toHaveLength(all.filter((n) => n.kept).length)
    expect(() => beamSearchAlgorithm(randomLm, [0], { recordTree: 1.5 })).toThrow(/whole number/)
    expect(() => beamSearchAlgorithm(randomLm, [0], { recordTree: { max: -1 } })).toThrow(/whole number/)
  })

  it('greedy and sampled decoding record the model and processed distributions and the kept tokens', () => {
    const r = generate(cycle, 'a', {
      maxNewTokens: 3,
      sample: true,
      topK: 2,
      temperature: 0.5,
      recordDistributions: true,
    })
    expect(r.steps).toHaveLength(3)
    let previous = 0
    for (const step of r.steps ?? []) {
      const row = table[previous] as number[]
      const probs = toFlat(step.probs as Tensor)
      for (const [j, p] of softmax(row).entries()) expect(probs[j]).toBeCloseTo(p, 12)
      // Top-2 of the row at temperature 0.5: the two largest logits keep their tempered softmax, the others are 0.
      const top = [...row.keys()].sort((x, y) => (row[y] ?? 0) - (row[x] ?? 0)).slice(0, 2)
      const tempered = softmax(top.map((j) => (row[j] ?? 0) / 0.5))
      const processed = toFlat(step.processed as Tensor)
      for (let j = 0; j < row.length; j++) {
        const at = top.indexOf(j)
        expect(processed[j]).toBeCloseTo(at < 0 ? 0 : (tempered[at] ?? 0), 12)
      }
      expect(toFlat(step.kept as Tensor).flatMap((k, j) => (k === 1 ? [j] : []))).toEqual([...top].sort())
      expect(top).toContain(step.token)
      previous = step.token
    }
    const greedy = generate(cycle, 'a', { maxNewTokens: 2, recordDistributions: true })
    expect(toFlat(greedy.steps?.[0]?.kept as Tensor)).toEqual([1, 1, 1, 1])
    expect(generate(cycle, 'a', { maxNewTokens: 2 }).steps).toBeUndefined()
  })

  it('speculative decoding records each round: drafts, acceptance min(1, p / q), the rejection and the correction', () => {
    const draftTable = [
      [1, 1, 1, -2],
      [1, 1, 1, -2],
      [1, 1, 1, -2],
      [0, 0, 0, 0],
    ]
    const draft = bigramLanguageModel(draftTable, characterTokenizer('abc', { eos: true }))
    const rec = recorder()
    const r = speculativeDecode(cycle, draft, 'a', {
      gamma: 3,
      maxNewTokens: 12,
      eosId: null,
      key: key(5),
      tracer: rec,
      policy: tracePolicy({ messages: true }),
    })
    const rounds = messages(rec.run(), 'round').map((m) => m.payload as unknown as SpeculativeRound)
    expect(rounds.length).toBe(r.targetCalls)
    let context = 0
    const emitted: number[] = []
    for (const round of rounds) {
      expect(round.drafted.length).toBeLessThanOrEqual(3)
      expect(round.acceptance).toHaveLength(round.accepted + (round.rejected === undefined ? 0 : 1))
      let previous = context
      for (const [i, a] of round.acceptance.entries()) {
        const x = round.drafted[i] as number
        const p = softmax(table[previous] as number[])[x] ?? 0
        const q = softmax(draftTable[previous] as number[])[x] ?? 1
        expect(a).toBeCloseTo(Math.min(1, p / q), 12)
        previous = x
      }
      if (round.rejected !== undefined) expect(round.bonus).toBe(false)
      const out = [
        ...round.drafted.slice(0, round.accepted),
        ...(round.correction === undefined ? [] : [round.correction]),
      ]
      emitted.push(...out)
      context = out.at(-1) ?? context
    }
    expect(emitted.slice(0, r.generated.length)).toEqual([...r.generated])
  })
})

describe('a token with no log-probability', () => {
  // Token 1 is followed by a row with no number in it, token 2 by an ordinary one.
  const lm = bigramLanguageModel([
    [-9, 0, 0],
    [Number.NaN, 0, 0],
    [-9, 1, 0],
  ])

  it('is no candidate of a beam search, which carries on with the others and counts them', () => {
    const rec = recorder()
    const run = runAlgorithm(beamSearchAlgorithm(lm, [0], { beamWidth: 2, maxNewTokens: 3, eosId: null }), {
      maxSteps: 3,
      tracer: rec,
    })
    expect(run.status).toBe('completed')
    expect(run.state.live[0]?.generated[0]).toBe(2)
    expect(run.state.tally.nan).toBeGreaterThan(0)
    expect(run.state.tally.succeeded).toBeGreaterThan(0)
    const end = rec.run().events.find((e) => e.type === 'end')
    expect(end?.type === 'end' ? end.reason : '').toContain('gave a value that is not a number')
  })

  it('ends the run diverged only when no token had one', () => {
    const none = bigramLanguageModel([
      [Number.NaN, 0],
      [0, Number.NaN],
    ])
    const run = runAlgorithm(beamSearchAlgorithm(none, [0], { maxNewTokens: 3, eosId: null }), { maxSteps: 3 })
    expect([run.status, run.state.tally.succeeded]).toEqual(['diverged', 0])
  })
})
