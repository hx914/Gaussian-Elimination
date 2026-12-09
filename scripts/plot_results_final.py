import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent.parent
CPU=[('Sequential',1)]+[(m,w) for m in ['OpenMP','MPI'] for w in [1,2,4,8]]
CUDA=[('Sequential',1),('CUDA',256)]

def load(path, configs, ids):
    d=pd.read_csv(path,dtype={'dataset_id':str})
    keys=['dataset_id','implementation','workers']
    expected={(i,m,w) for i in ids for m,w in configs}
    if d.duplicated(keys).any() or set(d[keys].itertuples(index=False,name=None))!=expected:
        raise ValueError(f'Incomplete or duplicate configurations: {path}')
    if not d.status.isin(['SUCCESS','FAILED','TIMEOUT']).all(): raise ValueError('Invalid status')
    for c in ['execution_time_seconds','speedup','efficiency_percent']:
        if c in d: d[c]=pd.to_numeric(d[c],errors='coerce')
    s=d[d.status.eq('SUCCESS')].copy()
    if not (s.correctness.eq('PASSED') & np.isfinite(s.execution_time_seconds) & s.execution_time_seconds.gt(0)).all(): raise ValueError('Invalid successful result')
    b=s[s.implementation.eq('Sequential')].set_index('dataset_id').execution_time_seconds
    calc=s.dataset_id.map(b)/s.execution_time_seconds
    if not np.allclose(calc,s.speedup,rtol=1e-6,atol=1e-10,equal_nan=True): raise ValueError('Speedup mismatch')
    if 'efficiency_percent' in s and not np.allclose(calc/s.workers*100,s.efficiency_percent,rtol=1e-6,equal_nan=True): raise ValueError('Efficiency mismatch')
    return d,s

def main():
    p=argparse.ArgumentParser(); p.add_argument('--check',action='store_true'); p.add_argument('--cpu',default='results/benchmark_results.csv'); p.add_argument('--cuda',default='results/cuda_benchmark_results_merged.csv'); p.add_argument('--output',default='results/final_analysis'); a=p.parse_args()
    if a.check:
        for f in [a.cpu,a.cuda,'datasets/rhs_preparation_all.csv']:
            if not (ROOT/f).is_file(): raise FileNotFoundError(f)
        print('PREFLIGHT PASSED: input files exist; no graphs or solver executed.'); return
    manifest=pd.read_csv(ROOT/'datasets/rhs_preparation_all.csv',dtype={'dataset_id':str}); ids=set(manifest.dataset_id)
    if len(manifest)!=100 or len(ids)!=100 or not manifest.status.eq('READY').all(): raise ValueError('Expected 100 unique READY datasets')
    cr,c=load(ROOT/a.cpu,CPU,ids); gr,g=load(ROOT/a.cuda,CUDA,ids)
    for raw in [cr,gr]:
        for col in ['dataset_name','matrix_size','rhs_source']:
            if not raw[col].eq(raw.dataset_id.map(manifest.set_index('dataset_id')[col])).all(): raise ValueError(f'Metadata mismatch: {col}')
    if 'session_id' in gr and gr.groupby('dataset_id').session_id.nunique().ne(1).any(): raise ValueError('CUDA baseline session mismatch')
    out=ROOT/a.output; out.mkdir(parents=True,exist_ok=False)
    graphs=out/'graphs'; graphs.mkdir(); tables=out/'tables'; tables.mkdir()
    def subset(d,m,w): return d[(d.implementation==m)&(d.workers==w)]
    def paired(series,metric):
        common=set.intersection(*(set(d.loc[np.isfinite(d[metric]) & d[metric].gt(0),'dataset_id']) for _,d in series))
        if not common: raise ValueError('No common successful datasets')
        return [(label,d[d.dataset_id.isin(common)]) for label,d in series],common
    def chart(series,metric,title,name):
        series,common=paired(series,metric); plt.figure(figsize=(9,5))
        for label,d in series:
            v=d.groupby('matrix_size')[metric].median().sort_index(); plt.plot(v.index,v.values,'o-',markersize=3,label=label)
        plt.xscale('log'); plt.yscale('log'); plt.xlabel('Matrix size (n)'); plt.ylabel({'execution_time_seconds':'Execution time (s)','speedup':'Speedup'}[metric]); plt.title(f'{title} (matched n={len(common)} datasets)'); finish(name)
        pd.concat([d.assign(series=label) for label,d in series]).to_csv(tables/f'{name}.csv',index=False)
    def finish(name):
        plt.grid(alpha=.25); plt.legend(); plt.tight_layout(); plt.savefig(graphs/f'{name}.png',dpi=300); plt.close()
    cs=[('Sequential (Windows)',subset(c,'Sequential',1)),('OpenMP (4 threads)',subset(c,'OpenMP',4)),('MPI (4 processes)',subset(c,'MPI',4))]
    gs=[('Sequential (Colab)',subset(g,'Sequential',1)),('CUDA (256 threads/block)',subset(g,'CUDA',256))]
    chart(cs,'execution_time_seconds','Windows CPU execution time','cpu_execution_time_comparison'); chart(gs,'execution_time_seconds','Colab execution time','cuda_execution_time_comparison'); chart(cs+gs,'execution_time_seconds','Execution time across different platforms','overall_execution_time_comparison'); chart(cs[1:]+gs[1:],'speedup','Speedup relative to respective platform baseline','speedup_comparison')
    for m in ['OpenMP','MPI']:
        for metric in ['speedup','efficiency_percent']:
            v=c[c.implementation.eq(m)].pivot(index='dataset_id',columns='workers',values=metric).reindex(columns=[1,2,4,8]).dropna(); v=v[(v>0).all(axis=1)]
            if v.empty: continue
            name=m.lower()+('_scalability' if metric=='speedup' else '_efficiency'); v.to_csv(tables/f'{name}.csv'); plt.figure(figsize=(8,5)); plt.plot(v.columns,v.median(),'o-',label=f'Median ({len(v)} datasets)'); plt.plot(v.columns,v.columns if metric=='speedup' else [100]*4,'--',label='Ideal'); plt.xticks([1,2,4,8]); plt.xlabel('Threads' if m=='OpenMP' else 'Processes'); plt.ylabel('Speedup' if metric=='speedup' else 'Efficiency (%)'); plt.title(m+' '+metric.replace('_',' ')); finish(name)
    for name,raw,s in [('cpu',cr,c),('cuda',gr,g)]:
        raw.groupby(['implementation','workers','status']).size().rename('configurations').to_csv(tables/f'{name}_correctness_summary.csv')
        for metric in ['execution_time_seconds','speedup','efficiency_percent']:
            if metric in s: s.pivot(index=['dataset_id','dataset_name','matrix_size'],columns=['implementation','workers'],values=metric).to_csv(tables/f'{name}_{metric}_table.csv')
    modelpath=ROOT/'results/cpu_optimization/cpu_model_comparison.csv'
    if modelpath.exists():
        d=pd.read_csv(modelpath); expected={(n,m,k,w) for n in ['pivtol','comsol','bayer09'] for m,k,w in [('Sequential','Baseline',1),('OpenMP','Parallel Loop',4),('OpenMP','SPMD',4),('MPI','Cyclic',4),('MPI','Sectioned',4)]}; keys=['dataset_name','implementation','model','workers']
        if len(d)!=15 or set(d[keys].itertuples(index=False,name=None))!=expected: raise ValueError('Incomplete model comparison')
        d=d[d.status.eq('SUCCESS') & d.correctness.eq('PASSED')]
        for m in ['OpenMP','MPI']:
            for metric in ['execution_time_seconds','speedup']:
                v=d[d.implementation.isin(['Sequential',m])].pivot(index='dataset_name',columns='model',values=metric).dropna()
                if v.empty: continue
                name=m.lower()+'_model_'+metric; v.to_csv(tables/f'{name}.csv'); v.plot.bar(figsize=(8,5),rot=0); plt.ylabel(metric.replace('_',' ')); plt.title(m+' model comparison'); finish(name)
    else: print('Model comparison not available; skipped.')
    print('RESULTS ANALYSIS COMPLETED:',out)
if __name__=='__main__': main()
