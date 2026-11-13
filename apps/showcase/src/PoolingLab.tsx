import { cartesian, lines } from 'omai-render/charts'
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
import type { GaussianBelief, PoolingFrame, PoolingResult } from './pooling.worker.ts'
import source from './pooling.worker.ts?raw'

const stages = [
  { title: 'Ask what can be shared', body: 'Group A has only two measurements, near one. Group B has eight, near three. Before seeing data, both means have the same broad prior.', formula: String.raw`\mu_A,\mu_B\sim\mathcal N(0,3^2)`, note: 'At the start, all three curves coincide at the prior.' },
  { title: 'Fit groups separately', body: 'No pooling gives each group its own mean. One reading from A updates only A, and one from B updates only B.', formula: String.raw`p(\mu_A,\mu_B\mid D)=p(\mu_A\mid D_A)p(\mu_B\mid D_B)`, note: 'The blue and orange curves are separate EP marginals.' },
  { title: 'Force one common mean', body: 'Complete pooling asserts that both groups have exactly the same mean. New B readings pull that one mean toward B even though A receives no new data.', formula: String.raw`\mu_A=\mu_B=\mu,\quad y_i\mid\mu\sim\mathcal N(\mu,0.6^2)`, note: 'The third curve is the EP belief for one shared mean.' },
  { title: 'See the imbalance', body: 'B now has six readings while A still has one. Under complete pooling, B dominates the shared answer; under no pooling, A remains wide and separate.', formula: String.raw`p(\mu\mid D_A,D_B)\propto p(\mu)p(D_A\mid\mu)p(D_B\mid\mu)`, note: 'Compare the width of A’s separate belief with the narrow pooled curve.' },
  { title: 'Locate the missing middle', body: 'With all observations, the two extremes answer different questions. The next lesson introduces partial pooling: related group means can move together without being forced equal.', formula: String.raw`\text{no pooling}\longrightarrow\text{partial pooling}\longrightarrow\text{complete pooling}`, note: 'Both plotted fits come from EP; this comparison motivates a hierarchical prior.' },
] as const
const fmt = (v: number | undefined) => v === undefined || !Number.isFinite(v) ? '—' : v.toFixed(3)
const density = (x: number, b: GaussianBelief) => Math.exp(-.5 * ((x - b.mean) / b.sd) ** 2) / (b.sd * Math.sqrt(2 * Math.PI))

function PoolingFigure({ result, frame, note }: { result: PoolingResult | undefined; frame: PoolingFrame | undefined; note: string }) {
  const mode = useColourMode()
  const build = useCallback((figure: Figure) => {
    if (result === undefined || frame === undefined) return cartesian([], { mode, figure })
    const xs = Array.from({ length: 201 }, (_, i) => -3 + 9 * i / 200)
    const curves = [
      { x: xs, y: xs.map(x => density(x, frame.separateA)), name: 'A · no pooling', colour: 'tab1', width: 3 },
      { x: xs, y: xs.map(x => density(x, frame.separateB)), name: 'B · no pooling', colour: 'tab2', width: 3 },
      { x: xs, y: xs.map(x => density(x, frame.pooled)), name: 'one shared mean', colour: 'tab3', width: 3 },
    ]
    return cartesian([lines(curves, { mode })], { mode, figure, x: { label: 'possible group mean', limits: [-3, 6] }, y: { label: 'posterior density' }, legend: true, tooltip: false })
  }, [result, frame, mode])
  return <>{result === undefined || frame === undefined ? <div className="journey-chart-empty"><span>A · B</span><p>Comparing the EP models.</p></div> : <ResponsiveChart aspect={1.45} narrowAspect={1.2} build={build}/>}<p className="foundation-observation">{note}</p>{frame !== undefined && result !== undefined ? <><div className="regression-coefficients"><div><span>A separate</span><strong>{fmt(frame.separateA.mean)}</strong><small>sd {fmt(frame.separateA.sd)}</small></div><div><span>B separate</span><strong>{fmt(frame.separateB.mean)}</strong><small>sd {fmt(frame.separateB.sd)}</small></div><div><span>one shared</span><strong>{fmt(frame.pooled.mean)}</strong><small>sd {fmt(frame.pooled.sd)}</small></div></div><div className="evidence-readout"><span>A observations <strong>{frame.seenA}</strong></span><span>B observations <strong>{frame.seenB}</strong></span><span>both EP runs converged <strong>{frame.converged ? 'yes' : 'no'}</strong></span></div><div className="conjugate-data control-data"><span>Observed group values</span><div>{result.a.map((value, i) => <span className={i < frame.seenA ? 'seen' : ''} key={`a${i}`}>A: {fmt(value)}</span>)}{result.b.map((value, i) => <span className={i < frame.seenB ? 'seen' : ''} key={`b${i}`}>B: {fmt(value)}</span>)}</div></div></> : null}</>
}
const modelSource = source.slice(source.indexOf('function separateModel'), source.indexOf('function read')).trimEnd()
export function PoolingLab() {
  const run = useStoryRun<PoolingResult>(() => new Worker(new URL('./pooling.worker.ts', import.meta.url), { type: 'module' }), 41)
  const [step, setStep] = useState(0)
  const [expanded, setExpanded] = useState(false)
  const sections = useRef<(HTMLElement | null)[]>([])
  useEffect(() => { run.start() }, [run.start])
  useEffect(() => { const observer = new IntersectionObserver(entries => { const visible = entries.filter(e => e.isIntersecting).sort((a, b) => Math.abs(a.boundingClientRect.top - innerHeight * .38) - Math.abs(b.boundingClientRect.top - innerHeight * .38))[0]; const index = visible === undefined ? -1 : sections.current.indexOf(visible.target as HTMLElement); if (index >= 0) setStep(index) }, { rootMargin: '-22% 0px -55% 0px' }); sections.current.forEach(s => { if (s !== null) observer.observe(s) }); return () => observer.disconnect() }, [])
  const go = (index: number) => { const next = Math.max(0, Math.min(4, index)); setStep(next); sections.current[next]?.scrollIntoView({ behavior: 'smooth', block: 'start' }) }
  const frame = run.result?.frames[step]
  const current = stages[step]!
  const visual = <PoolingFigure result={run.result} frame={frame} note={current.note}/>
  const match = /Run (\d+)\/(\d+)/.exec(run.status)
  const progress = run.phase === 'done' ? 100 : match === null ? 4 : Math.round(5 + 90 * (Number(match[1]) - 1) / Number(match[2]))
  return <main className="lab-page regression-page"><div className="lab-intro"><Link to="/" className="back-link">← Curriculum</Link><p className="eyebrow">Chapter V · Hierarchies</p><h1>Complete pooling versus no pooling</h1><p>Compare two EP models on the same groups. One shares a single mean across all observations; the other keeps the group means independent. The difference sets up partial pooling.</p><div className="lab-preparation"><span role="status">{run.phase === 'done' ? `Ready · EP ${run.result?.frames.every(f => f.converged) ? 'converged' : 'stopped without convergence'}` : run.phase === 'error' ? run.error : run.status || 'Preparing both models'}</span><Progress value={progress} aria-label="Computation preparation"/><small>Two models run at each evidence checkpoint.</small></div></div><div className="foundation-question"><p className="eyebrow">The question</p><h2>When should evidence in one group change another?</h2><p>Watch B receive many observations while A receives almost none.</p></div><div className="journey-layout"><div className="journey-text"><p className="eyebrow">Five connected steps · select or scroll</p>{stages.map((item, i) => <section key={item.title} ref={el => { sections.current[i] = el }} className={`journey-step ${step === i ? 'active' : ''}`} role="button" tabIndex={0} aria-current={step === i ? 'step' : undefined} onClick={() => go(i)} onKeyDown={e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); go(i) } }}><div className="journey-step-number">{String(i + 1).padStart(2, '0')}</div><div><h2>{item.title}</h2><p>{item.body}</p><div className="journey-formula" role="math"><Tex>{item.formula}</Tex></div></div></section>)}</div><aside className="journey-figure"><Card><div className="journey-figure-head"><span>Pooling comparison · step {step + 1} of 5</span><strong>{current.title}</strong></div>{visual}<div className="journey-controls"><Button variant="outline" onClick={() => go(step - 1)} disabled={step === 0}>← Previous</Button><Button variant="outline" onClick={() => go(step + 1)} disabled={step === 4}>Next →</Button><Button onClick={() => setExpanded(true)}>⛶ Expand figure</Button></div></Card></aside></div><Dialog open={expanded} onOpenChange={setExpanded}><DialogContent className="foundation-dialog"><div className="model-dialog-head"><div><DialogTitle>Complete pooling versus no pooling</DialogTitle><DialogDescription>Step {step + 1} of 5 · {current.title}</DialogDescription></div><DialogClose/></div><div className="model-dialog-body"><div className="model-dialog-copy"><h2>{current.title}</h2><p>{current.body}</p><div className="journey-formula" role="math"><Tex>{current.formula}</Tex></div><div className="journey-controls"><Button variant="outline" onClick={() => setStep(n => Math.max(0, n - 1))} disabled={step === 0}>← Previous</Button><Button onClick={() => setStep(n => Math.min(4, n + 1))} disabled={step === 4}>Next →</Button></div></div><Card className="foundation-dialog-figure">{visual}</Card></div></DialogContent></Dialog><section className="factor-source"><div><p className="eyebrow">Two models in omai</p><h2>Independent means or one shared mean</h2><p>The source declares both alternatives directly. Each uses the same readings and Gaussian error scale; the only change is whether the group observations connect to separate latent means or one common mean.</p></div><div className="model-code"><div className="model-code-title"><span>pooling.worker.ts · actual model declarations</span><strong>Two EP routes</strong></div><pre><code>{modelSource.split('\n').map((line, i) => <span className="model-code-line" key={i}><span className="model-code-number">{String(i + 1).padStart(2, '0')}</span>{highlight(line).map((token, j) => <span key={j} className={token.kind === undefined ? undefined : `tok-${token.kind}`}>{token.text}</span>)}{'\n'}</span>)}</code></pre></div></section><nav className="journey-next" aria-label="Adjacent lessons"><Link to="/lab/classification/40">← Detection limits</Link><Link to="/lab/schools/42">Next: eight schools →</Link></nav></main>
}
