import argparse
import csv
import math
import os
import re
import shutil
import subprocess
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
NAMES = ['pivtol', 'comsol', 'bayer09']
CONFIGS = [('Sequential','Baseline',1,''), ('OpenMP','Parallel Loop',4,''), ('OpenMP','SPMD',4,'spmd'), ('MPI','Cyclic',4,''), ('MPI','Sectioned',4,'sectioned')]
FIELDS = ['dataset_id','dataset_name','matrix_size','rhs_source','implementation','model','workers','repetitions','execution_time_seconds','scaled_residual_error','correctness','speedup','efficiency_percent','status','details']

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--project', type=Path, default=Path(r'D:\Gaussian Elimination'))
    p.add_argument('--check', action='store_true')
    p.add_argument('--test', action='store_true')
    args = p.parse_args()
    if args.check and args.test:
        p.error('Choose only one of --check and --test')
    exe = {m: args.project / f'gaussian_elimination_{m.lower()}' / 'x64/Release' / f'gaussian_elimination_{m.lower()}.exe' for m in ['Sequential','OpenMP','MPI']}
    for path in exe.values():
        if not path.is_file(): raise FileNotFoundError(path)
    if not shutil.which('mpiexec'): raise RuntimeError('mpiexec not found')
    manifest = pd.read_csv(ROOT/'datasets/rhs_preparation_all.csv', dtype={'dataset_id':str})
    datasets = []
    for name in NAMES:
        rows = manifest[(manifest.dataset_name == name) & (manifest.status == 'READY')]
        if len(rows) != 1: raise RuntimeError(f'Expected one READY dataset: {name}')
        d = rows.iloc[0]
        A, B = [ROOT / str(d[k]).replace('\\','/') for k in ['matrix_path','rhs_path']]
        for path in [A,B]:
            if not path.is_file(): raise FileNotFoundError(path)
        datasets.append((d,A,B))
        print(f'READY: {name} | {d.matrix_size} x {d.matrix_size}')
    if args.check:
        print('PREFLIGHT PASSED: 3 datasets, 15 configurations; no solver executed.')
        return
    if args.test: datasets = datasets[:1]
    repeat = 5
    folder = ROOT/'results'/('cpu_model_test' if args.test else 'cpu_optimization')
    folder.mkdir(parents=True,exist_ok=True)
    output = folder/'cpu_model_comparison.csv'
    records = []
    def number(label, text):
        match = re.search(re.escape(label)+r'\s*([^\s]+)', text)
        try: return float(match.group(1)) if match else None
        except ValueError: return None
    with output.open('x',newline='',encoding='utf-8') as f:
        writer = csv.DictWriter(f,fieldnames=FIELDS); writer.writeheader()
        for d,A,B in datasets:
            baseline = None
            for method,model,workers,flag in CONFIGS:
                cmd = [str(exe[method]),'dataset',str(A),str(B),str(repeat)]
                if flag: cmd.append(flag)
                if method == 'MPI': cmd = ['mpiexec','-n',str(workers)] + cmd
                env = os.environ.copy(); env.update(OMP_NUM_THREADS=str(workers),OMP_DYNAMIC='FALSE')
                row = dict(dataset_id=d.dataset_id,dataset_name=d.dataset_name,matrix_size=d.matrix_size,rhs_source=d.rhs_source,implementation=method,model=model,workers=workers,repetitions=repeat,status='FAILED',correctness='UNKNOWN',details='')
                try:
                    proc = subprocess.run(cmd,cwd=ROOT,env=env,capture_output=True,text=True,errors='replace',timeout=1800)
                    out = proc.stdout+'\n'+proc.stderr
                    t = number('Execution Time:',out); residual = number('Scaled Residual Error:',out)
                    match = re.search(r'Correctness Check:\s*(\w+)',out)
                    correct = match.group(1) if match else 'UNKNOWN'
                    row.update(execution_time_seconds=t,scaled_residual_error=residual,correctness=correct)
                    model_ok = method == 'Sequential' or bool(re.search(r'Execution Model:\s*'+re.escape(model)+r'\s*(?:\n|$)',out))
                    worker_ok = method == 'Sequential' or number('Configured Threads:' if method=='OpenMP' else 'Number of Processes:',out)==workers
                    if proc.returncode==0 and correct=='PASSED' and t is not None and math.isfinite(t) and t>0 and residual is not None and math.isfinite(residual) and model_ok and worker_ok:
                        row['status']='SUCCESS'
                        if method=='Sequential': baseline=t
                        if baseline is not None: row.update(speedup=baseline/t,efficiency_percent=100*baseline/t/workers)
                    else: row['details']=f'Model match: {model_ok}; Worker match: {worker_ok}\n'+out[-1500:]
                except subprocess.TimeoutExpired: row.update(status='TIMEOUT',details='Exceeded 1800 seconds')
                except OSError as e: row['details']=str(e)
                writer.writerow(row); f.flush(); os.fsync(f.fileno()); records.append(row)
                print(f'[{len(records)}/{len(datasets)*5}] {d.dataset_name} | {model} | {row["status"]} | {row.get("execution_time_seconds")} s',flush=True)
    df=pd.DataFrame(records,columns=FIELDS)
    for method in ['OpenMP','MPI']:
        df[df.implementation.isin(['Sequential',method])].to_csv(folder/f'{method.lower()}_model_comparison.csv',index=False)
    print(df.status.value_counts().to_string()); print('Saved:',folder)

if __name__=='__main__': main()
