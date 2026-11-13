import { inverseGamma, studentT } from 'omai-engine/dists'
import { defineModel, ops } from 'omai-engine/probprog/model'
import * as d from 'omai-engine/probprog/model/dists'
import { toFlat } from 'omai-engine/tensor'
import { serveStory } from './kit/protocol.ts'
import { epMarginals } from './kit/epMarginals.ts'

export interface PairFrame {
  readonly seen:number
  readonly m:number
  readonly kappa:number
  readonly a:number
  readonly b:number
  readonly meanSd:number
  readonly varianceMean:number
  readonly epMean:number|undefined
  readonly epVariance:number|undefined
  readonly referenceMean?:number
  readonly referenceVariance?:number
  readonly meanCurve:readonly number[]
  readonly varianceCurve:readonly number[]
}
export interface PairResult {
  readonly values:readonly number[]
  readonly meanGrid:readonly number[]
  readonly varianceGrid:readonly number[]
  readonly frames:readonly PairFrame[]
  readonly converged:boolean
  readonly maxDifference:number
}
const values=[1.2,0.4,1.9,1.1,0.7,1.5]
const meanGrid=Array.from({length:241},(_,i)=>-1+i*.02)
const varianceGrid=Array.from({length:241},(_,i)=>.025+i*.025)
const [m0,k0,a0,b0]=[0.2,0.5,3,2]

function exact(seen:number,epMean:number|undefined,epVariance:number|undefined):PairFrame {
  const ys=values.slice(0,seen)
  const n=ys.length
  const bar=n===0?0:ys.reduce((a,b)=>a+b,0)/n
  const scatter=ys.reduce((a,y)=>a+(y-bar)**2,0)
  const kappa=k0+n
  const m=(k0*m0+n*bar)/kappa
  const a=a0+n/2
  const b=b0+scatter/2+k0*n*(bar-m0)**2/(2*kappa)
  const meanSd=Math.sqrt(b/((a-1)*kappa))
  const varianceMean=b/(a-1)
  return {seen,m,kappa,a,b,meanSd,varianceMean,epMean,epVariance,
    meanCurve:toFlat(studentT(2*a,m,Math.sqrt(b/(a*kappa))).prob(meanGrid)),
    varianceCurve:toFlat(inverseGamma(a,b).prob(varianceGrid))}
}

function compute(_seed:number,say:(status:string)=>void):PairResult {
  const model=defineModel('coupled mean and variance',m=>{
    const sigma2=m.latent('sigma2',d.inverseGamma(a0,b0))
    const mu=m.latent('mu',d.normal(m0,ops.sqrt(ops.div(sigma2,k0))))
    m.observe('y',d.normal(mu,ops.sqrt(sigma2)),m.data('y',{dims:['i'],role:'response'}))
  })
  const frames:PairFrame[]=[exact(0,undefined,undefined)]
  let converged=true
  let maxDifference=0
  for(let i=1;i<=values.length;i++){
    say(`Updating the pair after reading ${i} of ${values.length}`)
    const fit=epMarginals(model.bind({y:values.slice(0,i)}))
    const mu=fit.posterior.marginal('mu')
    const sigma2=fit.posterior.marginal('sigma2')
    const epMean=Number(toFlat(mu.mean())[0])
    const epVariance=Number(toFlat(sigma2.mean())[0])
    const reference=exact(i,epMean,epVariance)
    const frame:PairFrame={...reference,m:epMean,meanSd:Math.sqrt(Number(toFlat(mu.variance())[0])),varianceMean:epVariance,meanCurve:toFlat(mu.prob(meanGrid)),varianceCurve:toFlat(sigma2.prob(varianceGrid)),referenceMean:reference.m,referenceVariance:reference.varianceMean}
    maxDifference=Math.max(maxDifference,Math.abs(epMean-reference.m),Math.abs(epVariance-reference.varianceMean))
    converged &&= fit.converged
    frames.push(frame)
  }
  return {values,meanGrid,varianceGrid,frames,converged,maxDifference}
}

serveStory(self,compute)
