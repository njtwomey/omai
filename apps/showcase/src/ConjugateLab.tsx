import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { ResponsiveChart, useColourMode } from 'omai-render/react'
import { useCallback, useEffect, useRef, useState } from 'react'
import { Link } from './kit/LessonLink.tsx'
import { Button } from './components/ui/button.tsx'
import { Card } from './components/ui/card.tsx'
import { Progress } from './components/ui/progress.tsx'
import { Tex } from './kit/Maths.tsx'
import { useStoryRun } from './kit/useStoryRun.ts'
import type { ConjugateFrame, ConjugateResult } from './conjugate.worker.ts'

type Kind = 8 | 9 | 10
const lessons = {
  8: {
    title: 'What does one coin flip teach us?', eyebrow: '08 · Exact Beta–Bernoulli updating',
    intro: 'The chance of heads is unknown. A prior describes our uncertainty before any flips; each observed flip changes that distribution. Because the prior and likelihood are conjugate, the posterior has a closed form. Omai’s EP route should recover that same answer.',
    evidence: ['Heads', 'Heads', 'Tails', 'Heads', 'Heads', 'Tails', 'Heads'], axis: 'chance of heads',
    steps: [
      { title: 'Begin with uncertainty', body: 'A Beta(2, 2) prior is centred on one half, but leaves room for an unfair coin. Its two shape parameters act like balanced prior counts. The first curve shows what we believed before seeing data.', formula: String.raw`p \sim \operatorname{Beta}(2,2)` },
      { title: 'One flip contributes a factor', body: 'A head is more likely when p is high, so multiplying by its likelihood moves mass to the right. A tail would multiply by one minus p and move it left. The observation is evidence about p, not a new value of p.', formula: String.raw`f_{\mathrm{head}}(p)=p\qquad f_{\mathrm{tail}}(p)=1-p` },
      { title: 'Evidence accumulates', body: 'Each head adds one to the first Beta shape; each tail adds one to the second. The curve becomes narrower as evidence arrives. The displayed curves and moments are read from separate EP runs on successive prefixes of the same data.', formula: String.raw`p\mid y_{1:n}\sim\operatorname{Beta}(2+h,2+t)` },
      { title: 'Read the posterior', body: 'Five heads and two tails have shifted the belief above one half. The result is still a distribution, not a single estimate: its width says how much these seven flips leave unresolved.', formula: String.raw`\mathbb E[p\mid y]=\frac{2+h}{4+h+t}` },
    ],
  },
  9: {
    title: 'How often does an event happen?', eyebrow: '09 · Exact Gamma–Poisson updating',
    intro: 'We count events in equal time intervals, but do not know the underlying rate. A Gamma prior and Poisson likelihood form a conjugate pair. Each count changes both the expected rate and how certain we are about it.',
    evidence: ['3 events', '5 events', '2 events', '4 events'], axis: 'events per interval',
    steps: [
      { title: 'Put a distribution on the rate', body: 'The rate must be positive. A Gamma(2, 1) prior gives more weight to modest rates but allows larger ones. Its shape and rate parameters determine both the centre and the spread.', formula: String.raw`\lambda\sim\operatorname{Gamma}(2,1)` },
      { title: 'A count changes the shape', body: 'The first interval contains three events. Under a Poisson model, larger rates make that count more likely than very small rates. The likelihood reweights the prior over possible rates.', formula: String.raw`p(y\mid\lambda)=\frac{e^{-\lambda}\lambda^y}{y!}` },
      { title: 'Exposure changes the rate parameter', body: 'Every observed interval adds one unit of exposure, while its count adds to the Gamma shape. The distinction matters: ten events in one interval and ten events across many intervals imply different rates.', formula: String.raw`\lambda\mid y_{1:n}\sim\operatorname{Gamma}\!\left(2+\sum_i y_i,1+n\right)` },
      { title: 'Read the posterior', body: 'Four intervals yielded 3, 5, 2 and 4 events. The posterior is concentrated around the rate compatible with all four intervals, while preserving uncertainty for the next one.', formula: String.raw`\mathbb E[\lambda\mid y]=\frac{2+\sum_i y_i}{1+n}` },
    ],
  },
  10: {
    title: 'How do several probabilities learn together?', eyebrow: '10 · Dirichlet–categorical updating',
    intro: 'A three-outcome die has three unknown probabilities that must add to one. A Dirichlet prior describes them jointly. Every observed face increases its own concentration while changing the relative share of the others.',
    evidence: ['A', 'C', 'B', 'A', 'C', 'A', 'B'], axis: 'probability of a face',
    steps: [
      { title: 'Start on a simplex', body: 'The three probabilities cannot vary independently: if one rises, at least one other must fall. A symmetric Dirichlet(1, 1, 1) prior begins with no preferred face.', formula: String.raw`(p_A,p_B,p_C)\sim\operatorname{Dirichlet}(1,1,1)` },
      { title: 'One category receives evidence', body: 'Observing face A multiplies the joint density by p_A. The first updated marginal curve for A changes, and the other two change because all three shares must still sum to one.', formula: String.raw`f_A(\mathbf p)=p_A\qquad p_A+p_B+p_C=1` },
      { title: 'Counts become concentrations', body: 'After several throws, the posterior concentration for each face is its prior concentration plus its observed count. These are joint probabilities even though the chart shows their one-dimensional marginals.', formula: String.raw`\mathbf p\mid y\sim\operatorname{Dirichlet}(1+n_A,1+n_B,1+n_C)` },
      { title: 'Read all three beliefs', body: 'The sequence contains three A outcomes and two each of B and C. The three posterior means therefore differ, and their uncertainty is linked through the shared total.', formula: String.raw`\mathbb E[p_k\mid y]=\frac{1+n_k}{3+n_A+n_B+n_C}` },
    ],
  },
} as const

const frameIndex = (section: number, length: number): number => [0, 1, Math.max(2, Math.floor(length / 2)), length][section] ?? 0
const fmt = (n: number | undefined): string => n === undefined || !Number.isFinite(n) ? '—' : n.toFixed(3)

function PosteriorFigure({ result, frame, kind }: { result: ConjugateResult; frame: ConjugateFrame; kind: Kind }) {
  const mode = useColourMode()
  const lesson = lessons[kind]
  const build = useCallback((figure: Figure) => {
    const grid = [...result.grid]
    const top = Math.max(...frame.curves.flat())
    const curves = frame.curves.map((curve, i) => ({ x: grid, y: [...curve], name: result.labels[i] ?? 'posterior', colour: `tab${i}`, width: 2.7 }))
    const markers = kind === 9 ? [{ x: result.values.slice(0, frame.seen), y: result.values.slice(0, frame.seen).map(() => top * 0.04), name: 'observed counts', colour: 'fgSecondary', size: 8 }] : []
    return cartesian([lines(curves, { mode }), ...(markers.length ? [points(markers, { mode })] : [])], { mode, figure, x: { label: lesson.axis, limits: [grid[0] ?? 0, grid.at(-1) ?? 1] }, y: { show: false, limits: [0, top * 1.12] }, legend: true, tooltip: false })
  }, [result, frame, kind, lesson.axis, mode])
  return <ResponsiveChart aspect={1.7} narrowAspect={1.15} build={build} />
}

export function ConjugateLab({ kind }: { kind: Kind }) {
  const lesson = lessons[kind]
  const run = useStoryRun<ConjugateResult>(() => new Worker(new URL('./conjugate.worker.ts', import.meta.url), { type: 'module' }), kind)
  const [section, setSection] = useState(0)
  const sections = useRef<(HTMLElement | null)[]>([])
  useEffect(() => { run.start() }, [run.start])
  useEffect(() => {
    const observer = new IntersectionObserver(entries => {
      const visible = entries.filter(entry => entry.isIntersecting).sort((a,b) => Math.abs(a.boundingClientRect.top - innerHeight*.35) - Math.abs(b.boundingClientRect.top - innerHeight*.35))[0]
      const index = visible === undefined ? -1 : sections.current.indexOf(visible.target as HTMLElement)
      if (index >= 0) setSection(index)
    }, { rootMargin: '-24% 0px -55% 0px' })
    sections.current.forEach(item => { if (item !== null) observer.observe(item) })
    return () => observer.disconnect()
  }, [])
  const go = (index: number) => { const next = Math.max(0, Math.min(3, index)); setSection(next); sections.current[next]?.scrollIntoView({ behavior: 'smooth', block: 'start' }) }
  const result = run.result
  const frame = result?.frames[frameIndex(section, result.values.length)]
  const match = /observation (\d+) of (\d+)/.exec(run.status)
  const progress = run.phase === 'done' ? 100 : match === null ? 5 : Math.round(5 + 90 * Number(match[1]) / Number(match[2]))
  const next = kind < 10 ? `/lab/conjugate/${kind + 1}` : '/lab/factor/11'
  const previous = kind === 8 ? '/lab/ep/7' : `/lab/conjugate/${kind - 1}`
  return <main className="lab-page conjugate-page"><div className="lab-intro"><Link to="/" className="back-link">← Curriculum</Link><p className="eyebrow">Chapter I · {lesson.eyebrow}</p><h1>{lesson.title}</h1><p>{lesson.intro}</p><div className="lab-preparation"><div><span role="status">{run.phase === 'done' ? 'Ready · each observation inferred' : run.phase === 'error' ? run.error : run.status || 'Preparing the model'}</span></div><Progress value={progress} aria-label="Inference preparation"/><small>{run.phase === 'done' ? `EP ${result?.converged ? 'converged' : 'stopped'} · largest mean difference from exact update ${fmt(result?.maxError)}` : 'Running the EP model on successive observations'}</small></div></div>
    <div className="conjugate-data"><span>Observations, in order</span><div>{lesson.evidence.map((value,i)=><span key={i} className={i < (frame?.seen ?? 0) ? 'seen' : ''}>{value}</span>)}</div></div>
    <div className="journey-layout"><div className="journey-text">{lesson.steps.map((step,i)=><section key={step.title} ref={el => { sections.current[i]=el }} className={`journey-step ${section===i?'active':''}`} role="button" tabIndex={0} aria-current={section===i?'step':undefined} onClick={()=>go(i)} onKeyDown={e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();go(i)}}}><div className="journey-step-number">{String(i+1).padStart(2,'0')}</div><div><h2>{step.title}</h2><p>{step.body}</p><div className="journey-formula" role="math"><Tex>{step.formula}</Tex></div></div></section>)}</div>
      <aside className="journey-figure"><Card><div className="journey-figure-head"><span>Posterior view · {frame?.seen ?? 0} of {lesson.evidence.length} observations</span><strong>{lesson.steps[section]?.title}</strong></div>{result !== undefined && frame !== undefined ? <PosteriorFigure result={result} frame={frame} kind={kind}/> : <div className="journey-chart-empty"><span>p</span><p>Inference is preparing the posterior curves.</p></div>}<div className="conjugate-readouts">{lesson.evidence.length > 0 && result?.labels.map((label,i)=><div key={label}><span>{label}</span><strong>{fmt(frame?.means[i])} ± {fmt(frame?.sds[i])}</strong></div>)}</div><div className="journey-controls"><Button type="button" variant="outline" onClick={()=>go(section-1)} disabled={section===0}>← Previous</Button><Button type="button" variant="outline" onClick={()=>go(section+1)} disabled={section===3}>Next →</Button></div><p className="journey-caption">Curves and moments come from omai’s EP posterior. The closed-form conjugate answer independently checks their means.</p></Card></aside></div>
    <nav className="journey-next" aria-label="Adjacent lessons"><Link to={previous}>← Previous lesson</Link><Link to={next}>{kind < 10 ? 'Next lesson →' : 'Chapter II · affine factors →'}</Link></nav>
  </main>
}
