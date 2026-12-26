import argparse
import csv
import json
from pathlib import Path
from evaluate import evaluate
from fact_extractor import extract_facts
from nli_evaluator import NLIEvaluator
from experiments.scoring import score

ROOT=Path(__file__).resolve().parents[1]

def validate_cases(cases):
    seen=set()
    for c in cases:
        if c['id'] in seen: raise ValueError(f"Duplicate ID: {c['id']}")
        seen.add(c['id'])
        facts=extract_facts(c['sql'])
        if len(c['expected'])!=len(facts): raise ValueError(f"{c['id']}: expected {len(c['expected'])} facts, got {facts}")
        if 'expected_types' in c and c['expected_types']!=[f['type'] for f in facts]:
            raise ValueError(f"{c['id']}: fact order differs from annotation: {facts}")
        if any(x not in ('entailment','neutral','contradiction') for x in c['expected']): raise ValueError(f"{c['id']}: invalid reference label")
    return sum(len(c['expected']) for c in cases)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--device',default='auto',choices=['auto','cpu','cuda'])
    p.add_argument('--data',type=Path,default=ROOT/'data'/'test_cases_v01.json')
    p.add_argument('--out',type=Path,default=None)
    p.add_argument('--validate-only',action='store_true',help='Check SQL and expected fact types without NLI')
    args=p.parse_args()
    cases=json.loads(args.data.read_text(encoding='utf-8'))
    if not cases: raise ValueError('Dataset is empty')
    n=validate_cases(cases)
    print(f'Validated: {len(cases)} cases, {n} fact labels',flush=True)
    if args.validate_only: return
    out=args.out or ROOT/'results'/'v0.2'/args.data.stem
    out=out.resolve()
    if out== (ROOT/'results'/'v0.1').resolve() or (ROOT/'results'/'v0.1').resolve() in out.parents:
        raise ValueError('Baseline results are protected')
    nli=NLIEvaluator(device=args.device)
    rows,details=[],[]
    for c in cases:
        result=evaluate(c['sql'],c['text'],c['lang'],nli)
        actual=[f['label'] for f in result['facts']]; expected=c['expected']
        if len(actual)!=len(expected): raise ValueError(f"{c['id']}: label count mismatch")
        matches=sum(a==b for a,b in zip(actual,expected))
        row={'id':c['id'],'category':c['category'],**result['metrics'],'expected_label_matches':matches,'fact_label_accuracy':matches/len(actual)}
        rows.append(row); details.append({'id':c['id'],'category':c['category'],'expected':expected,**result})
        print(f"{c['id']}: {matches}/{len(actual)} correct",flush=True)
    out.mkdir(parents=True,exist_ok=True)
    (out/'experiment_results.json').write_text(json.dumps(details,ensure_ascii=False,indent=2),encoding='utf-8')
    with (out/'experiment_results.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
    summary=score(details)
    (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2)); print(f'Results: {out}')

if __name__=='__main__': main()
