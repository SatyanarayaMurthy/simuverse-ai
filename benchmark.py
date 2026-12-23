"""Multi-seed paired simulation comparing risk-aware policies to baseline."""
import argparse,json
from pathlib import Path
import numpy as np
from engine import demo,run

def benchmark():
    results=[]
    for shock in (.0,.25,.5):
        for seed in (19,42,71):
            c=dict(demo(),seed=seed,demand_shock=shock,scenarios=100)
            r=run(c);rows=r['tables']['Independent scenarios']
            results.append(dict(seed=seed,shock=shock,baseline_cost=rows[0]['objective'],selected_cost=rows[1]['objective'],improvement_pct=r['metrics']['Risk-adjusted improvement %'],stress_fill_rate=r['metrics']['Stress fill rate %'],status=r['status']))
    return {'dataset':'synthetic demand history and independent simulated worlds','runs':results,'mean_improvement_pct':round(float(np.mean([r['improvement_pct'] for r in results])),4),'wins':sum(r['improvement_pct']>0 for r in results),'limitations':'Not realized operational savings; scenario generator assumptions are shared.'}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=Path('benchmark-results.json'));a=p.parse_args()
    result=benchmark();a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print(json.dumps(result,indent=2,allow_nan=False))
if __name__=='__main__':main()
