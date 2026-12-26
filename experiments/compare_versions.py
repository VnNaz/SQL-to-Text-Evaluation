"""Compare only matching inputs and reference labels across versions."""
import argparse
import json
from pathlib import Path
from experiments.scoring import score
ROOT=Path(__file__).resolve().parents[1]

def compare(old,new):
    def index(rows):
        d={c['id']:c for c in rows}
        if len(d)!=len(rows): raise ValueError('Duplicate case IDs')
        return d
    a,b=index(old),index(new)
    if a.keys()!=b.keys(): raise ValueError('Different case IDs; compare the same dataset only')
    for key in a:
        for field in ('sql','text','language','expected','model'):
            if a[key][field]!=b[key][field]: raise ValueError(f'{key}: changed {field}')
        if [f['fact'] for f in a[key]['facts']] != [f['fact'] for f in b[key]['facts']]:
            raise ValueError(f'{key}: fact representation changed; this is not a like-for-like comparison')
    x,y=score(old),score(new)
    return {'baseline':x,'candidate':y,'accuracy_delta_percentage_points':100*(y['accuracy']-x['accuracy'])}

def main():
    p=argparse.ArgumentParser(); p.add_argument('--old',type=Path,default=ROOT/'results'/'v0.1'/'experiment_results.json'); p.add_argument('--new',type=Path,default=ROOT/'results'/'v0.2'/'test_cases_v01'/'experiment_results.json'); args=p.parse_args()
    result=compare(json.loads(args.old.read_text(encoding='utf-8')),json.loads(args.new.read_text(encoding='utf-8')))
    print(json.dumps(result,ensure_ascii=False,indent=2))
    (args.new.parent/'comparison_v01_v02.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')

if __name__=='__main__': main()
