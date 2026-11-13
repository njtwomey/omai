import { cartesian, contours, lines } from 'omai-render/charts'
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
import type { JointResult } from './joint.worker.ts'
import source from './joint.worker.ts?raw'

const steps=[
  {title:'Keep the pair together',body:'The two unknowns begin in one vector-valued Gaussian. Their prior covariance is positive: if the first is high, the second is likely high too. Two unrelated scalar messages would discard this relationship.',formula:String.raw`\boldsymbol\theta=(\theta_1,\theta_2)\sim\mathcal N(\mathbf 0,\Sigma_0)`,note:'The slanted contours reveal positive correlation before the observation.'},
  {title:'Observe their sum',body:'The instrument reports 1.5 for θ₁ + θ₂, with Gaussian noise of standard deviation 0.5. This reading constrains a diagonal band in the two-dimensional plane, not either coordinate separately.',formula:String.raw`y\mid\boldsymbol\theta\sim\mathcal N(\theta_1+\theta_2,0.5^2)`,note:'The diagonal line marks pairs whose sum equals the observed value.'},
  {title:'Condition the joint belief',body:'The observation pulls both coordinates upward. It also changes which pairs of values remain plausible: once their sum is constrained, a higher first coordinate can be offset by a lower second coordinate.',formula:String.raw`p(\boldsymbol\theta\mid y=1.5)\propto p(\boldsymbol\theta)p(y=1.5\mid\boldsymbol\theta)`,note:'The posterior contours tilt in the opposite direction from the prior.'},
  {title:'Read the covariance change',body:'The prior correlation is positive, but the posterior correlation becomes negative. Marginal means and standard deviations alone would miss this change. Omai’s vector Gaussian message retains the off-diagonal covariance.',formula:String.raw`\operatorname{Cov}(\theta_1,\theta_2\mid y)<0`,note:'Both prior and posterior contours are drawn on the same coordinate axes.'},
  {title:'Compare with independent marginals',body:'If we copied only each posterior marginal and set covariance to zero, the means and individual spreads would remain correct, but the joint shape would be wrong. This matters for predictions that combine the coordinates.',formula:String.raw`\operatorname{Var}(\theta_1+\theta_2)=v_1+v_2+2c_{12}`,note:'The grey contours show the false independent approximation; the coloured contours keep the inferred correlation.'},
] as const
const modelSource=source.slice(source.indexOf("const model=defineModel"),source.indexOf('  const bound='))
const fmt=(n:number)=>n.toFixed(3)
type Pair=readonly [number,number]
type Matrix=readonly [Pair,Pair]
const corr=(m:Matrix)=>m[0][1]/Math.sqrt(m[0][0]*m[1][1])

function density(x:number,y:number,mean:Pair,cov:Matrix):number {
  const a=cov[0][0],b=cov[0][1],c=cov[1][1],det=a*c-b*b
  const dx=x-mean[0],dy=y-mean[1]
  return Math.exp(-.5*(c*dx*dx-2*b*dx*dy+a*dy*dy)/det)/(2*Math.PI*Math.sqrt(det))
}
function JointFigure({result,step}:{result:JointResult;step:number}) {
  const mode=useColourMode()
  const build=useCallback((figure:Figure)=>{
    const axis=Array.from({length:71},(_,i)=>-3.5+i*.1)
    const field=(mean:Pair,cov:Matrix)=>axis.map(y=>axis.map(x=>density(x,y,mean,cov)))
    const prior=field(result.priorMean,result.priorCovariance)
    const posterior=field(result.epMean,result.epCovariance)
    const independent:Matrix=[[result.epCovariance[0][0],0],[0,result.epCovariance[1][1]]]
    const ignored=field(result.epMean,independent)
    const levels=(m:Matrix)=>{const peak=density(0,0,[0,0],m);return [.15,.3,.5,.7].map(x=>x*peak)}
    const layers=[]
    if(step===0||step===1||step===3) layers.push(contours(prior,{x:axis,y:axis,levels:levels(result.priorCovariance),colour:'tab0',width:2,labels:false,mode,name:'prior joint belief'}))
    if(step>=2) layers.push(contours(posterior,{x:axis,y:axis,levels:levels(result.epCovariance),colour:'tab1',width:2.4,labels:false,mode,name:'EP joint belief'}))
    if(step===4) layers.push(contours(ignored,{x:axis,y:axis,levels:levels(independent),colour:'fgSecondary',width:1.8,dash:'dashed',labels:false,mode,name:'independent marginals'}))
    if(step===1) layers.push(lines([{x:[-2,3.5],y:[3.5,-2],name:'sum = 1.5',colour:'fg',width:1.8}],{mode}))
    return cartesian(layers,{mode,figure,x:{label:'first coordinate θ₁',limits:[-3.5,3.5]},y:{label:'second coordinate θ₂',limits:[-3.5,3.5]},legend:false,tooltip:false})
  },[result,step,mode])
  return <ResponsiveChart aspect={1.35} narrowAspect={1} build={build}/>
}

export function JointLab(){
  const run=useStoryRun<JointResult>(()=>new Worker(new URL('./joint.worker.ts',import.meta.url),{type:'module'}),16)
  const [step,setStep]=useState(0)
  const [expanded,setExpanded]=useState(false)
  const sections=useRef<(HTMLElement|null)[]>([])
  useEffect(()=>{run.start()},[run.start])
  useEffect(()=>{const observer=new IntersectionObserver(entries=>{const visible=entries.filter(e=>e.isIntersecting).sort((a,b)=>Math.abs(a.boundingClientRect.top-innerHeight*.38)-Math.abs(b.boundingClientRect.top-innerHeight*.38))[0];const i=visible===undefined?-1:sections.current.indexOf(visible.target as HTMLElement);if(i>=0)setStep(i)},{rootMargin:'-22% 0px -55% 0px'});sections.current.forEach(s=>{if(s!==null)observer.observe(s)});return()=>observer.disconnect()},[])
  const go=(i:number)=>{const n=Math.max(0,Math.min(4,i));setStep(n);sections.current[n]?.scrollIntoView({behavior:'smooth',block:'start'})}
  const current=steps[step]??steps[0]
  const result=run.result
  const progress=run.phase==='done'?100:run.phase==='running'?run.status==='Defining a joint Gaussian variable'?20:run.status==='Passing vector-valued EP messages'?60:run.status==='Checking the exact Gaussian conditioning'?85:5:0
  const visual=<>{result===undefined?<div className="journey-chart-empty"><span>Σ</span><p>Preparing the joint Gaussian belief.</p></div>:<JointFigure result={result} step={step}/>}<p className="foundation-observation">{current.note}</p>{result!==undefined?<div className="foundation-metrics"><div><span>prior correlation</span><strong>{fmt(corr(result.priorCovariance))}</strong></div><div><span>EP correlation</span><strong>{fmt(corr(result.epCovariance))}</strong></div><div><span>mean θ₁</span><strong>{fmt(result.epMean[0])}</strong></div><div><span>mean θ₂</span><strong>{fmt(result.epMean[1])}</strong></div></div>:null}</>
  return <main className="lab-page joint-page"><div className="lab-intro"><Link to="/" className="back-link">← Curriculum</Link><p className="eyebrow">Chapter II · Lesson 16 of 100</p><h1>Joint multivariate messages</h1><p>Two uncertain quantities can move together. This lesson follows a single observed sum and shows why their covariance is part of the belief, not an optional decoration.</p><div className="lab-preparation"><div><span role="status">{run.phase==='done'?`Ready · EP ${result?.converged?'converged':'stopped'}`:run.phase==='error'?run.error:run.status||'Preparing the vector model'}</span></div><Progress value={progress} aria-label="Computation preparation"/><small>{run.phase==='done'?`Largest EP mean difference ${fmt(Math.max(...(result?.epMean.map((m,i)=>Math.abs(m-(result.exactMean[i]??0)))??[0])))} · ${result?.sweeps} sweeps`:'Computing joint Gaussian messages'}</small></div></div><div className="foundation-question"><p className="eyebrow">The question</p><h2>What does observing a sum teach us about each part?</h2><p>Prior covariance has correlation 0.8. The noisy observed sum is 1.5.</p></div><div className="journey-layout"><div className="journey-text"><p className="eyebrow">Five connected steps · select or scroll</p>{steps.map((item,i)=><section key={item.title} ref={el=>{sections.current[i]=el}} className={`journey-step ${step===i?'active':''}`} role="button" tabIndex={0} aria-current={step===i?'step':undefined} onClick={()=>go(i)} onKeyDown={e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();go(i)}}}><div className="journey-step-number">{String(i+1).padStart(2,'0')}</div><div><h2>{item.title}</h2><p>{item.body}</p><div className="journey-formula" role="math"><Tex>{item.formula}</Tex></div></div></section>)}</div><aside className="journey-figure"><Card><div className="journey-figure-head"><span>Joint belief · step {step+1} of 5</span><strong>{current.title}</strong></div>{visual}<div className="journey-controls"><Button variant="outline" onClick={()=>go(step-1)} disabled={step===0}>← Previous</Button><Button variant="outline" onClick={()=>go(step+1)} disabled={step===4}>Next →</Button><Button onClick={()=>setExpanded(true)}>⛶ Expand figure</Button></div></Card></aside></div><Dialog open={expanded} onOpenChange={setExpanded}><DialogContent className="foundation-dialog"><div className="model-dialog-head"><div><DialogTitle>Joint multivariate messages</DialogTitle><DialogDescription>Step {step+1} of 5 · {current.title}</DialogDescription></div><DialogClose/></div><div className="model-dialog-body"><div className="model-dialog-copy"><p className="eyebrow">0{step+1} · joint belief</p><h2>{current.title}</h2><p>{current.body}</p><div className="journey-formula" role="math"><Tex>{current.formula}</Tex></div><div className="journey-controls"><Button variant="outline" onClick={()=>setStep(n=>Math.max(0,n-1))} disabled={step===0}>← Previous</Button><Button onClick={()=>setStep(n=>Math.min(4,n+1))} disabled={step===4}>Next →</Button></div></div><Card className="foundation-dialog-figure">{visual}</Card></div></DialogContent></Dialog><section className="factor-source"><div><p className="eyebrow">The model in omai</p><h2>One vector, one observed sum</h2><p>The vector is a single multivariate Gaussian latent. Its covariance survives the observation update because the model does not split it into independent scalar variables.</p></div><div className="model-code"><div className="model-code-title"><span>joint.worker.ts · actual model declaration</span><strong>Correlated pair</strong></div><pre><code>{modelSource.split('\n').map((line,i)=><span className="model-code-line" key={i}><span className="model-code-number">{String(i+1).padStart(2,'0')}</span>{highlight(line).map((token,j)=><span key={j} className={token.kind===undefined?undefined:`tok-${token.kind}`}>{token.text}</span>)}{'\n'}</span>)}</code></pre></div></section><nav className="journey-next" aria-label="Adjacent lessons"><Link to="/lab/gate/15">← Discrete gates</Link><Link to="/lab/pair/17">Next: conjugate pair →</Link></nav></main>
}
