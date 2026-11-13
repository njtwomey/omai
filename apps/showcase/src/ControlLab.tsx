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
import type { ControlResult } from './control.worker.ts'
import graphSource from '../../../packages/engine/src/lib/message-passing/algorithms/clutter.ts?raw'
import workerSource from './control.worker.ts?raw'

type Kind = 18 | 19 | 20
type Stage = { title: string; body: string; formula: string; note: string }
const stories: Record<Kind, { title: string; question: string; intro: string; stages: readonly Stage[] }> = {
  18: {
    title: 'Fractional and power EP',
    question: 'How much of an ambiguous likelihood should one update cover?',
    intro: 'Four readings might be signal or clutter. Change the alpha divergence used by a genuine EP run and watch its Gaussian approximation respond to the same posterior.',
    stages: [
      { title: 'Start with ambiguous data', body: 'One unknown location generates signal readings, but each reading might instead be broad clutter. The four observed numbers are listed beside the figure. The model never sees their hidden labels.', formula: String.raw`f_i(x)=(1-w)\mathcal N(y_i;x,1)+w\mathcal N(y_i;0,a)`, note: 'The exact posterior from quadrature is the reference shape.' },
      { title: 'Define the target', body: 'All four likelihood factors multiply the broad prior. The resulting posterior can have shoulders or modes that a single Gaussian cannot keep. The grey reference curve integrates the actual model on a fine grid.', formula: String.raw`p(x\mid y_{1:4})\propto p(x)\prod_{i=1}^4 f_i(x)`, note: 'All three EP runs approximate this same posterior target.' },
      { title: 'Match mass with EP', body: 'With alpha equal to one, the local projection follows the usual moment-matching direction. It tends to cover separated probability mass, which can leave a broad approximation.', formula: String.raw`\alpha=1\quad\Longrightarrow\quad D_{\alpha}\to\mathrm{KL}(p\|q)`, note: 'The solid curve is the Gaussian belief returned by alpha-EP at alpha one.' },
      { title: 'Balance the directions', body: 'At alpha one half, the local update balances mass covering against concentrating on a high-density region. This is a different objective, so the mean and width can both move.', formula: String.raw`\alpha=\tfrac12\quad\Longrightarrow\quad D_{\alpha}=\text{Hellinger direction}`, note: 'Compare the active curve with the exact posterior and alpha one.' },
      { title: 'Concentrate near a mode', body: 'A smaller alpha moves toward the variational direction. On these data the fitted Gaussian narrows and shifts. This is a choice about approximation, not new evidence.', formula: String.raw`\alpha\downarrow 0\quad\Longrightarrow\quad D_{\alpha}\to\mathrm{KL}(q\|p)`, note: 'The exact target stays fixed while the approximation changes.' },
    ],
  },
  19: {
    title: 'Damping, schedules and convergence',
    question: 'Does update order change the path to a belief?',
    intro: 'Run the same four-factor graph with three engine settings. The chart reads the change metric recorded at each completed sweep, so the path is an algorithm trace.',
    stages: [
      { title: 'Hold the model fixed', body: 'The prior, four readings and likelihoods are identical for every run. Only the order and strength of site updates vary. This isolates inference behaviour from the statistical question.', formula: String.raw`q(x)\propto t_0(x)\prod_{i=1}^4t_i(x)`, note: 'The observed values below are shared across all three runs.' },
      { title: 'Update serially', body: 'A serial sweep immediately uses each newly updated site when visiting the next factor. The recorded change can rise before it falls; convergence need not be monotone.', formula: String.raw`t_1\to t_2\to t_3\to t_4`, note: 'The teal trace is the engine’s serial schedule.' },
      { title: 'Update together', body: 'Flooding computes a sweep’s messages from the previous state before applying them together. On these ambiguous readings it has a different, less stable path within the 60-sweep cap.', formula: String.raw`(t_1,t_2,t_3,t_4)^{(k+1)}\leftarrow q^{(k)}`, note: 'The orange trace shows the flooding schedule; its cap is shown below.' },
      { title: 'Damp each replacement', body: 'Damping keeps part of the old message rather than taking the full replacement. Half of each update is retained here. That usually needs more sweeps, but can suppress a large jump.', formula: String.raw`\eta_{\mathrm{applied}}=0.5\eta_{\mathrm{old}}+0.5\eta_{\mathrm{new}}`, note: 'The violet trace is serial EP with 50% old-message retention.' },
      { title: 'Read a stopping claim', body: 'The engine stops when its largest recorded belief change falls below the tolerance, or when it reaches the cap. A low change is a convergence diagnostic; it does not prove the Gaussian is exact.', formula: String.raw`\max_x\Delta q^{(k)}<10^{-6}`, note: 'Read the run status and final mean beside each trace.' },
    ],
  },
  20: {
    title: 'Multiple EP fixed points',
    question: 'Can different starting messages lead to different answers?',
    intro: 'Use one deliberately ambiguous data set and start the site messages near several different centres. Compare the converged Gaussian beliefs with the exact posterior on the same axis.',
    stages: [
      { title: 'Make the ambiguity visible', body: 'Four readings contain competing explanations: a group near a negative location, one strong positive reading, and broad clutter. The exact posterior is the same for every run.', formula: String.raw`p(x\mid y)\propto\mathcal N(x;0,100)\prod_i f_i(x)`, note: 'The reference curve comes from independent quadrature.' },
      { title: 'Set different initial sites', body: 'Each run begins with the same factors but Gaussian site messages whose centre is nudged to a different region. This is an inference initialisation, not a change to the data or prior.', formula: String.raw`t_i^{(0)}(x)\propto\exp(\eta_{1i}x-\tfrac12\eta_{2i}x^2)`, note: 'The starting centres are listed in the results below.' },
      { title: 'Let each run settle', body: 'The engine updates messages until its stopping rule says converged, or until it reaches the cap. The final approximations can land in different regions because the EP equations are nonlinear.', formula: String.raw`t_i^{(k+1)}\leftarrow\operatorname{Proj}(q_{\setminus i}f_i)/q_{\setminus i}`, note: 'Each coloured curve is an actual final EP Gaussian.' },
      { title: 'Compare with the full target', body: 'A converged site configuration need not capture every mode of the true posterior. Compare the candidate means, widths and exact target before trusting any one result.', formula: String.raw`q_1(x)\neq q_2(x),\qquad p(x\mid y)\text{ fixed}`, note: 'The exact posterior never changes with initialisation.' },
      { title: 'Report the limitation', body: 'Multistart inference is a diagnostic: run from several plausible messages and inspect both the variation and evidence estimates where available. A single convergence flag is too weak for a multimodal target.', formula: String.raw`\text{convergence}\not\Rightarrow\text{global accuracy}`, note: 'The spread of final beliefs is itself information about the approximation.' },
    ],
  },
}

const gaussian = (x: number, mean: number, sd: number) => Math.exp(-.5 * ((x - mean) / sd) ** 2) / (sd * Math.sqrt(2 * Math.PI))
const fmt = (x: number | undefined) => x === undefined || !Number.isFinite(x) ? '—' : x.toFixed(3)
const colours = ['tab1', 'tab2', 'tab3', 'tab4', 'tab5'] as const

function ControlFigure({ result, kind, step }: { result: ControlResult | undefined; kind: Kind; step: number }) {
  const mode = useColourMode()
  const build = useCallback((figure: Figure) => {
    if (result === undefined) return cartesian([], { mode, figure })
    if (kind === 19) {
      const series = result.approximations.map((a, i) => ({ x: a.change.map((_, j) => j + 1), y: a.change.map(v => Math.log10(Math.max(v, 1e-8))), name: a.label, colour: colours[i] ?? 'tab1', width: step === i + 1 ? 3.5 : 2 }))
      return cartesian([lines(series, { mode })], { mode, figure, x: { label: 'completed sweep', limits: [1, 60] }, y: { label: 'log₁₀ belief change', limits: [-8, 0] }, legend: true, tooltip: false })
    }
    const exact = { x: [...result.grid], y: [...result.exact], name: 'exact posterior', colour: 'fgSecondary', width: 2.5 }
    const series = result.approximations.map((a, i) => ({ x: [...result.grid], y: result.grid.map(x => gaussian(x, a.mean, a.sd)), name: a.label, colour: colours[i] ?? 'tab1', width: kind === 18 && step >= 2 && i === step - 2 ? 3.7 : kind === 20 && step === 2 ? 2.7 : 1.8 }))
    const top = Math.max(...result.exact, ...series.flatMap(s => s.y))
    return cartesian([lines([exact, ...series], { mode })], { mode, figure, x: { label: 'possible location x', limits: [result.grid[0] ?? -10, result.grid.at(-1) ?? 10] }, y: { show: false, limits: [0, top * 1.12] }, legend: true, tooltip: false })
  }, [result, kind, step, mode])
  return <>{result === undefined ? <div className="journey-chart-empty"><span>q(x)</span><p>Preparing recorded inference runs.</p></div> : <ResponsiveChart aspect={1.48} narrowAspect={1.25} build={build}/>}<p className="foundation-observation">{stories[kind].stages[step]?.note}</p>{result !== undefined ? <><div className="conjugate-data control-data"><span>Four observed readings</span><div>{result.readings.map((v, i) => <span key={i}>{fmt(v)}</span>)}</div></div><div className="control-results"><div className="control-result exact"><span>quadrature</span><strong>μ {fmt(result.exactMean)} · σ {fmt(result.exactSd)}</strong></div>{result.approximations.map((a, i) => <div className="control-result" key={a.label}><span style={{ color: `var(--wb-tab${i + 1}, var(--showcase-teal))` }}>{a.label}</span><strong>μ {fmt(a.mean)} · σ {fmt(a.sd)}</strong><small>{a.converged ? `converged · ${a.steps} sweeps` : `stopped · ${a.steps} sweeps`}</small></div>)}</div></> : null}</>
}

const graphCode = graphSource.slice(graphSource.indexOf('export function clutterGraph'), graphSource.indexOf('/** The exact posterior')).trimEnd()
const controlCode: Record<Kind, string> = {
  18: workerSource.slice(workerSource.indexOf('  if (kind === 18)'), workerSource.indexOf('  } else if (kind === 19)')).trimEnd() + '\n  }',
  19: workerSource.slice(workerSource.indexOf('    const variants ='), workerSource.indexOf('  } else {')).trimEnd(),
  20: workerSource.slice(workerSource.indexOf('    for (const [index, start]'), workerSource.indexOf('  if (approximations.some')).trimEnd(),
}
function SourceCode({ kind }: { kind: Kind }) {
  const lines = `${graphCode}\n\n// inference settings for this lesson\n${controlCode[kind]}`.split('\n')
  return <div className="model-code"><div className="model-code-title"><span>omai-engine model + showcase worker</span><strong>Actual graph and inference calls · lesson {kind}</strong></div><pre><code>{lines.map((line, i) => <span className="model-code-line" key={i}><span className="model-code-number">{String(i + 1).padStart(2, '0')}</span>{highlight(line).map((token, j) => <span key={j} className={token.kind === undefined ? undefined : `tok-${token.kind}`}>{token.text}</span>)}{'\n'}</span>)}</code></pre></div>
}

export function ControlLab({ kind }: { kind: Kind }) {
  const story = stories[kind]
  const run = useStoryRun<ControlResult>(() => new Worker(new URL('./control.worker.ts', import.meta.url), { type: 'module' }), kind)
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
  const go = (index: number) => {
    const next = Math.max(0, Math.min(4, index))
    setStep(next)
    sections.current[next]?.scrollIntoView({ behavior: 'smooth', block: 'start' })
  }
  const current = story.stages[step] ?? story.stages[0]!
  const visual = <ControlFigure result={run.result} kind={kind} step={step}/>
  const progressMatch = /Run (\d+)\/(\d+)/.exec(run.status)
  const preparation = run.phase === 'done' ? 100 : progressMatch === null ? 4 : Math.round(5 + 90 * (Number(progressMatch[1]) - 1) / Number(progressMatch[2]))
  return <main className="lab-page control-page"><div className="lab-intro"><Link to="/" className="back-link">← Curriculum</Link><p className="eyebrow">Chapter II · Lesson {kind} of 100</p><h1>{story.title}</h1><p>{story.intro}</p><div className="lab-preparation"><span role="status">{run.phase === 'done' ? 'Ready · engine runs recorded' : run.phase === 'error' ? run.error : run.status || 'Preparing the factor graph'}</span><Progress value={preparation} aria-label="Computation preparation"/><small>{run.phase === 'done' ? 'Select or scroll through the five explanations.' : 'Running omai inference in the worker.'}</small></div></div><div className="foundation-question"><p className="eyebrow">The question</p><h2>{story.question}</h2><p>One hidden location, four ambiguous readings and a broad prior.</p></div><div className="journey-layout"><div className="journey-text"><p className="eyebrow">Five connected steps · select or scroll</p>{story.stages.map((item, i) => <section key={item.title} ref={el => { sections.current[i] = el }} className={`journey-step ${step === i ? 'active' : ''}`} role="button" tabIndex={0} aria-current={step === i ? 'step' : undefined} onClick={() => go(i)} onKeyDown={e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); go(i) } }}><div className="journey-step-number">{String(i + 1).padStart(2, '0')}</div><div><h2>{item.title}</h2><p>{item.body}</p><div className="journey-formula" role="math"><Tex>{item.formula}</Tex></div></div></section>)}</div><aside className="journey-figure"><Card><div className="journey-figure-head"><span>{kind === 19 ? 'Recorded convergence' : 'Posterior and EP beliefs'} · step {step + 1} of 5</span><strong>{current.title}</strong></div>{visual}<div className="journey-controls"><Button variant="outline" onClick={() => go(step - 1)} disabled={step === 0}>← Previous</Button><Button variant="outline" onClick={() => go(step + 1)} disabled={step === 4}>Next →</Button><Button onClick={() => setExpanded(true)}>⛶ Expand figure</Button></div></Card></aside></div><Dialog open={expanded} onOpenChange={setExpanded}><DialogContent className="foundation-dialog"><div className="model-dialog-head"><div><DialogTitle>{story.title}</DialogTitle><DialogDescription>Step {step + 1} of 5 · {current.title}</DialogDescription></div><DialogClose/></div><div className="model-dialog-body"><div className="model-dialog-copy"><p className="eyebrow">0{step + 1} · inference control</p><h2>{current.title}</h2><p>{current.body}</p><div className="journey-formula" role="math"><Tex>{current.formula}</Tex></div><div className="journey-controls"><Button variant="outline" onClick={() => setStep(n => Math.max(0, n - 1))} disabled={step === 0}>← Previous</Button><Button onClick={() => setStep(n => Math.min(4, n + 1))} disabled={step === 4}>Next →</Button></div></div><Card className="foundation-dialog-figure">{visual}</Card></div></DialogContent></Dialog><section className="factor-source"><div><p className="eyebrow">The model in omai</p><h2>One graph, different inference paths</h2><p>The graph source defines the prior and mixture likelihood once. The worker then runs the engine with the settings shown below. The readings and target posterior remain fixed within a lesson.</p></div><SourceCode kind={kind}/></section><nav className="journey-next" aria-label="Adjacent lessons"><Link to={kind === 18 ? '/lab/pair/17' : `/lab/control/${kind - 1}`}>← Previous lesson</Link><Link to={kind === 20 ? '/lab/evidence/21' : `/lab/control/${kind + 1}`}>{kind === 20 ? 'Chapter III · Is this coin fair? →' : 'Next lesson →'}</Link></nav></main>
}
