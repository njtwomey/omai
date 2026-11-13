import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { ResponsiveChart, useColourMode } from 'omai-render/react'
import { useCallback, useEffect, useRef, useState } from 'react'
import { Link } from './kit/LessonLink.tsx'
import { highlight } from '../../site/src/shell/highlight.ts'
import { Button } from './components/ui/button.tsx'
import { Card } from './components/ui/card.tsx'
import { Dialog, DialogClose, DialogContent, DialogDescription, DialogTitle } from './components/ui/dialog.tsx'
import { Progress } from './components/ui/progress.tsx'
import { Tex } from './kit/Maths.tsx'
import { useStoryRun } from './kit/useStoryRun.ts'
import type { EvidenceResult } from './evidence.worker.ts'
import source from './evidence.worker.ts?raw'

type Kind = 21 | 22 | 23
type Step = { title: string; body: string; formula: string; note: string }
const stories: Record<Kind, { title: string; intro: string; question: string; steps: readonly Step[] }> = {
  21: {
    title: 'Is this coin fair?', question: 'How much evidence does “fair enough” need?',
    intro: 'Thirty observed flips update one uncertain coin bias. The question is about a region of plausible biases, so a posterior mean alone cannot answer it.',
    steps: [
      { title: 'Define a useful question', body: 'We call a coin fair enough when its chance of heads lies between 0.45 and 0.55. The prior is Beta(2, 2): it favours moderate biases but leaves substantial room elsewhere.', formula: String.raw`p\sim\operatorname{Beta}(2,2),\quad F=[0.45,0.55]`, note: 'The marked fair-enough band is a range of possible biases, not one point.' },
      { title: 'See a first head', body: 'A head multiplies the prior by p. One flip shifts the distribution, but it barely settles whether the coin is fair. The first update is visible as the new curve.', formula: String.raw`p(p\mid y_1=1)\propto p\,p(p)`, note: 'One observation has weak evidential weight.' },
      { title: 'Accumulate five flips', body: 'Both heads and tails now contribute. Their counts update the two Beta shapes. The posterior curve reflects the balance of outcomes and their total number.', formula: String.raw`p\mid y_{1:n}\sim\operatorname{Beta}(2+h,2+t)`, note: 'The observed flips are shown below in their original order.' },
      { title: 'Read fifteen flips', body: 'The posterior narrows with more data. The 90% credible interval describes the bias values compatible with the model and observations; it is not a statement that the fixed bias moves around.', formula: String.raw`P(p\in[\ell,u]\mid y)=0.90`, note: 'Compare width and centre with the five-flip curve.' },
      { title: 'Answer with posterior mass', body: 'After thirty flips, integrate the posterior over the fair-enough band. A mean near one half is not enough: the probability inside the band tells us how much uncertainty remains.', formula: String.raw`P(F\mid y)=\int_{0.45}^{0.55}p(p\mid y)\,dp`, note: 'The fair-enough probability is integrated from the EP Beta marginal.' },
    ],
  },
  22: {
    title: 'Learning as evidence arrives', question: 'Why can a strong early impression reverse?',
    intro: 'The first eight flips are heads. Twelve tails follow. The line shows the posterior mean and 90% interval after every observed flip, with each point inferred from the corresponding data prefix.',
    steps: [
      { title: 'Begin before the streak', body: 'The same Beta–Bernoulli model starts with a modest prior. We will not change that model while evidence arrives; only the number of observed flips changes.', formula: String.raw`p\sim\operatorname{Beta}(2,2)`, note: 'The trajectory begins at the prior mean of one half.' },
      { title: 'Eight heads feel decisive', body: 'After eight heads, the posterior mean rises sharply. Yet the interval remains wide enough to remind us that eight trials are a small sample, however striking the order feels.', formula: String.raw`p\mid 8\text{ heads}\sim\operatorname{Beta}(10,2)`, note: 'The selected point marks the end of the head streak.' },
      { title: 'Tails challenge the story', body: 'Four tails arrive next. Their likelihood favours lower values of p. The posterior changes continuously, rather than treating the first streak as a settled classification.', formula: String.raw`p\mid 8H,4T\sim\operatorname{Beta}(10,6)`, note: 'The interval and mean both respond to contradictory evidence.' },
      { title: 'Use all twenty flips', body: 'By twenty flips there are eight heads and twelve tails. The mean has crossed below one half, and the interval is narrower because the sample is larger.', formula: String.raw`p\mid 8H,12T\sim\operatorname{Beta}(10,14)`, note: 'The final point contains every observed flip.' },
      { title: 'Separate order from information', body: 'The path depends on the order in which evidence was revealed. The final Beta posterior depends only on the total heads and tails: reversing the order would change the journey, not the final answer.', formula: String.raw`p(p\mid y_{1:20})=p(p\mid h=8,t=12)`, note: 'Order matters for learning over time; it does not enter this exchangeable likelihood.' },
    ],
  },
  23: {
    title: 'Which alternative is better?', question: 'How likely is B to beat A?',
    intro: 'Forty visitors saw each button. A received twelve clicks and B received eighteen. We infer two uncertain click rates, then integrate over both posteriors to compare them.',
    steps: [
      { title: 'Give each rate a prior', body: 'Button A and button B have separate unknown click probabilities. Independent uniform Beta priors encode the absence of a preference before seeing visitor outcomes.', formula: String.raw`p_A,p_B\overset{\mathrm{ind}}\sim\operatorname{Beta}(1,1)`, note: 'Both prior curves are flat before the counts arrive.' },
      { title: 'Turn visitors into likelihoods', body: 'Each button was seen forty times. The binomial likelihood uses both the click count and the number of opportunities to click. Twelve clicks alone would be incomplete evidence without exposure.', formula: String.raw`c_j\mid p_j,n_j\sim\operatorname{Binomial}(n_j,p_j)`, note: 'A: 12 of 40; B: 18 of 40.' },
      { title: 'Keep both uncertain', body: 'B has a higher observed rate, but the posterior curves overlap. That overlap records the possibility that sampling noise made the weaker button look stronger.', formula: String.raw`p_A\mid y\sim\operatorname{Beta}(13,29),\quad p_B\mid y\sim\operatorname{Beta}(19,23)`, note: 'Both curves come from the EP Beta marginals; their overlap expresses uncertainty in the comparison.' },
      { title: 'Ask a joint comparison', body: 'The probability that B is better requires both posterior distributions. Integrate over every pair of plausible rates for which B exceeds A.', formula: String.raw`P(p_B>p_A\mid y)=\int f_B(b)F_A(b)\,db`, note: 'The comparison is calculated by numerical integration, without thresholding posterior means.' },
      { title: 'Read the strength of evidence', body: 'A positive observed gap does not imply certainty. The probability below quantifies support for B under the chosen priors and binomial model; a decision would also need costs and expected outcomes.', formula: String.raw`\Delta=p_B-p_A,\qquad P(\Delta>0\mid y)`, note: 'The model reports a probability, not a command to deploy B.' },
    ],
  },
}
const shown: Record<Kind, readonly number[]> = { 21: [0, 1, 2, 3, 4], 22: [0, 8, 12, 20, 20], 23: [0, 0, 0, 0, 0] }
const fmt = (x: number | undefined) => x === undefined || !Number.isFinite(x) ? '—' : x.toFixed(3)

function EvidenceFigure({ result, kind, step }: { result: EvidenceResult | undefined; kind: Kind; step: number }) {
  const mode = useColourMode()
  const frame = result?.frames[shown[kind][step] ?? 0]
  const build = useCallback((figure: Figure) => {
    if (result === undefined || frame === undefined) return cartesian([], { mode, figure })
    if (kind === 22) {
      const xs = result.frames.map(f => f.seen)
      const selected = result.frames[shown[22][step] ?? 0] ?? result.frames[0]!
      return cartesian([lines([{ x: xs, y: result.frames.map(f => f.mean), name: 'posterior mean', colour: 'tab1', width: 3 }, { x: xs, y: result.frames.map(f => f.lo), name: '90% lower', colour: 'tab2', width: 1.5 }, { x: xs, y: result.frames.map(f => f.hi), name: '90% upper', colour: 'tab2', width: 1.5 }], { mode }), points([{ x: [selected.seen], y: [selected.mean], name: 'current step', colour: 'tab3', size: 11 }], { mode })], { mode, figure, x: { label: 'flips observed', limits: [0, 20] }, y: { label: 'chance of heads', limits: [0, 1] }, legend: true, tooltip: false })
    }
    const prior = { x: [...result.grid], y: result.grid.map(() => 1), name: 'prior', colour: 'fgSecondary', width: 1.8 }
    const aCurve = { x: [...result.grid], y: [...frame.density], name: 'button A', colour: 'tab1', width: 2.8 }
    const bCurve = { x: [...result.grid], y: [...(result.second?.density ?? [])], name: 'button B', colour: 'tab2', width: 2.8 }
    const comparison = { x: [...result.grid], y: [...(result.second?.comparisonDensity ?? [])], name: 'f_B(b) F_A(b)', colour: 'tab3', width: 3 }
    const curves = kind === 23 && result.second !== undefined ? step === 0 ? [prior] : step === 1 ? [prior, aCurve] : step === 2 ? [aCurve, bCurve] : step === 3 ? [comparison] : [aCurve, bCurve] : [{ x: [...result.grid], y: [...(result.frames[0]?.density ?? [])], name: 'prior', colour: 'fgSecondary', width: 1.8 }, { x: [...result.grid], y: [...frame.density], name: `${frame.seen} flips`, colour: 'tab1', width: 3 }]
    const top = Math.max(...curves.flatMap(c => c.y))
    const fairBounds = kind === 21 ? [{ x: [.45, .45], y: [0, top * 1.05], name: 'fair-enough bounds', colour: 'tab3', width: 1.2 }, { x: [.55, .55], y: [0, top * 1.05], name: ' ', colour: 'tab3', width: 1.2 }] : []
    return cartesian([lines([...curves, ...fairBounds], { mode })], { mode, figure, x: { label: kind === 23 ? 'click probability' : 'chance of heads', limits: [0, 1] }, y: { show: false, limits: [0, top * 1.12] }, legend: true, tooltip: false })
  }, [result, frame, kind, step, mode])
  return <>{result === undefined || frame === undefined ? <div className="journey-chart-empty"><span>p</span><p>Computing the posterior.</p></div> : <ResponsiveChart aspect={1.6} narrowAspect={1.25} build={build}/>}<p className="foundation-observation">{stories[kind].steps[step]?.note}</p>{result !== undefined && frame !== undefined ? <><div className="evidence-readout"><span>{kind === 23 ? 'A clicks' : 'heads seen'} <strong>{frame.successes} / {frame.seen}</strong></span>{kind === 23 ? <span>B clicks <strong>{result.second?.clicks} / {result.second?.visitors}</strong></span> : <span>90% interval <strong>{fmt(frame.lo)}–{fmt(frame.hi)}</strong></span>}{kind === 21 ? <span>P(fair enough) <strong>{fmt(frame.fair)}</strong></span> : kind === 22 ? <span>posterior mean <strong>{fmt(frame.mean)}</strong></span> : <span>P(B &gt; A) <strong>{fmt(result.second?.chanceBetter)}</strong></span>}</div><div className="conjugate-data control-data"><span>{kind === 23 ? 'Observed outcomes' : `Flip sequence · ${frame.seen} observed`}</span><div>{kind === 23 ? <><span>A: 12 clicks / 40</span><span>B: 18 clicks / 40</span></> : result.values.map((v, i) => <span className={i < frame.seen ? 'seen' : ''} key={i}>{v ? 'H' : 'T'}</span>)}</div></div></> : null}</>
}

const coinCode = source.slice(source.indexOf('const coinModel'), source.indexOf('const buttonModel')).trimEnd()
const buttonCode = source.slice(source.indexOf('const buttonModel'), source.indexOf('const coin21')).trimEnd()
function ModelSource({ kind }: { kind: Kind }) {
  const code = kind === 23 ? buttonCode : coinCode
  return <div className="model-code"><div className="model-code-title"><span>evidence.worker.ts · actual model declaration</span><strong>{kind === 23 ? 'Two binomial observations' : 'Beta prior and Bernoulli observations'}</strong></div><pre><code>{code.split('\n').map((line, i) => <span className="model-code-line" key={i}><span className="model-code-number">{String(i + 1).padStart(2, '0')}</span>{highlight(line).map((token, j) => <span key={j} className={token.kind === undefined ? undefined : `tok-${token.kind}`}>{token.text}</span>)}{'\n'}</span>)}</code></pre></div>
}

export function EvidenceLab({ kind }: { kind: Kind }) {
  const story = stories[kind]
  const run = useStoryRun<EvidenceResult>(() => new Worker(new URL('./evidence.worker.ts', import.meta.url), { type: 'module' }), kind)
  const [step, setStep] = useState(0)
  const [expanded, setExpanded] = useState(false)
  const sections = useRef<(HTMLElement | null)[]>([])
  useEffect(() => { run.start() }, [run.start])
  useEffect(() => {
    const observer = new IntersectionObserver(entries => {
      const visible = entries.filter(e => e.isIntersecting).sort((a, b) => Math.abs(a.boundingClientRect.top - innerHeight * .38) - Math.abs(b.boundingClientRect.top - innerHeight * .38))[0]
      const index = visible === undefined ? -1 : sections.current.indexOf(visible.target as HTMLElement)
      if (index >= 0) setStep(index)
    }, { rootMargin: '-22% 0px -55% 0px' })
    sections.current.forEach(s => { if (s !== null) observer.observe(s) })
    return () => observer.disconnect()
  }, [])
  const go = (index: number) => { const next = Math.max(0, Math.min(4, index)); setStep(next); sections.current[next]?.scrollIntoView({ behavior: 'smooth', block: 'start' }) }
  const current = story.steps[step] ?? story.steps[0]!
  const visual = <EvidenceFigure result={run.result} kind={kind} step={step}/>
  const progressMatch = /Run (\d+)\/(\d+)/.exec(run.status)
  const progress = run.phase === 'done' ? 100 : progressMatch === null ? 4 : Math.round(5 + 90 * (Number(progressMatch[1]) - 1) / Number(progressMatch[2]))
  return <main className="lab-page evidence-page"><div className="lab-intro"><Link to="/" className="back-link">← Curriculum</Link><p className="eyebrow">Chapter III · Lesson {kind} of 100</p><h1>{story.title}</h1><p>{story.intro}</p><div className="lab-preparation"><span role="status">{run.phase === 'done' ? `Ready · inference ${run.result?.converged ? 'converged' : 'stopped'}` : run.phase === 'error' ? run.error : run.status || 'Preparing the observations'}</span><Progress value={progress} aria-label="Computation preparation"/><small>{run.phase === 'done' ? 'Choose any step to inspect the relevant posterior.' : 'Updating the posterior in the worker.'}</small></div></div><div className="foundation-question"><p className="eyebrow">The question</p><h2>{story.question}</h2><p>All five explanations are available before the computation finishes.</p></div><div className="journey-layout"><div className="journey-text"><p className="eyebrow">Five connected steps · select or scroll</p>{story.steps.map((item, i) => <section key={item.title} ref={el => { sections.current[i] = el }} className={`journey-step ${step === i ? 'active' : ''}`} role="button" tabIndex={0} aria-current={step === i ? 'step' : undefined} onClick={() => go(i)} onKeyDown={e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); go(i) } }}><div className="journey-step-number">{String(i + 1).padStart(2, '0')}</div><div><h2>{item.title}</h2><p>{item.body}</p><div className="journey-formula" role="math"><Tex>{item.formula}</Tex></div></div></section>)}</div><aside className="journey-figure"><Card><div className="journey-figure-head"><span>{kind === 22 ? 'Learning trajectory' : 'Posterior belief'} · step {step + 1} of 5</span><strong>{current.title}</strong></div>{visual}<div className="journey-controls"><Button variant="outline" onClick={() => go(step - 1)} disabled={step === 0}>← Previous</Button><Button variant="outline" onClick={() => go(step + 1)} disabled={step === 4}>Next →</Button><Button onClick={() => setExpanded(true)}>⛶ Expand figure</Button></div></Card></aside></div><Dialog open={expanded} onOpenChange={setExpanded}><DialogContent className="foundation-dialog"><div className="model-dialog-head"><div><DialogTitle>{story.title}</DialogTitle><DialogDescription>Step {step + 1} of 5 · {current.title}</DialogDescription></div><DialogClose/></div><div className="model-dialog-body"><div className="model-dialog-copy"><p className="eyebrow">0{step + 1} · evidence</p><h2>{current.title}</h2><p>{current.body}</p><div className="journey-formula" role="math"><Tex>{current.formula}</Tex></div><div className="journey-controls"><Button variant="outline" onClick={() => setStep(n => Math.max(0, n - 1))} disabled={step === 0}>← Previous</Button><Button onClick={() => setStep(n => Math.min(4, n + 1))} disabled={step === 4}>Next →</Button></div></div><Card className="foundation-dialog-figure">{visual}</Card></div></DialogContent></Dialog><section className="factor-source"><div><p className="eyebrow">The model in omai</p><h2>Define the unknowns and observations</h2><p>This source declares the probabilities and how each outcome is generated. The worker binds the observed flips or counts and computes the posterior; the page displays the resulting distributions.</p></div><ModelSource kind={kind}/></section><nav className="journey-next" aria-label="Adjacent lessons"><Link to={kind === 21 ? '/lab/control/20' : `/lab/evidence/${kind - 1}`}>← Previous lesson</Link><Link to={kind === 23 ? '/lab/die/24' : `/lab/evidence/${kind + 1}`}>Next lesson →</Link></nav></main>
}
