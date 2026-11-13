import * as React from 'react'
import { clsx } from 'clsx'
export function Card({ className, ...props }: React.ComponentProps<'div'>) { return <div data-slot="card" className={clsx('shadcn-card rounded-xl', className)} {...props} /> }
export function CardHeader({ className, ...props }: React.ComponentProps<'div'>) { return <div data-slot="card-header" className={clsx('shadcn-card-header', className)} {...props} /> }
export function CardContent({ className, ...props }: React.ComponentProps<'div'>) { return <div data-slot="card-content" className={clsx('shadcn-card-content', className)} {...props} /> }
