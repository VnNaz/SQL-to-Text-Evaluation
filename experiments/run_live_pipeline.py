"""Generate fresh descriptions in PostgreSQL and evaluate them with v0.2."""
import argparse
import csv
import hashlib
import json
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from uuid import uuid4

from evaluate import evaluate
from fact_extractor import extract_facts
from fact_verbalizer import verbalize_facts
from nli_evaluator import NLIEvaluator, MODEL_ID
from postgres_connector import generate, GenerationError, FUNCTIONS

ROOT = Path(__file__).resolve().parents[1]
METHODS = ('rule_based', 'llm')
TYPES = {'SELECT','SOURCE','FILTER','LOGIC','DISTINCT','AGGREGATE','JOIN','GROUP_BY','HAVING','ORDER_BY','LIMIT','OFFSET'}


def prepare(cases, extractor=extract_facts):
    if not isinstance(cases, list) or not cases:
        raise ValueError('Expected a nonempty list of cases')
    seen, seen_sql, prepared = set(), set(), []
    for case in cases:
        cid, sql = case['id'], case['sql']
        normalized = ' '.join(sql.split()).casefold()
        if cid in seen or normalized in seen_sql:
            raise ValueError(f'Duplicate case: {cid}')
        seen.add(cid); seen_sql.add(normalized)
        facts = extractor(sql)
        types = {f['type'] for f in facts}
        if case.get('focus') and case['focus'] not in types:
            raise ValueError(f"{cid}: missing focus {case['focus']}")
        prepared.append({**case, 'facts': facts})
    return prepared


def run_one(case, method, lang, nli, generator=generate, checker=evaluate):
    result = {'id':case['id'], 'focus':case.get('focus'), 'sql':case['sql'],
              'method':method, 'language':lang,
              'started_at':datetime.now(timezone.utc).isoformat()}
    t = time.perf_counter()
    try:
        text = generator(case['sql'], method, lang)
    except GenerationError as exc:
        return {**result, 'status':'generation_error', 'error':str(exc),
                'generation_call_ms':round((time.perf_counter()-t)*1000, 3)}
    result.update(text=text, generation_call_ms=round((time.perf_counter()-t)*1000, 3))
    if nli is None:
        return {**result, 'status':'generated_only'}
    t = time.perf_counter()
    try:
        checked = checker(case['sql'], text, lang, nli)
        if [f['fact'] for f in checked['facts']] != case['facts']:
            raise ValueError('Fact extraction changed after validation')
    except Exception as exc:
        return {**result, 'status':'evaluation_error', 'error':f'{type(exc).__name__}: {exc}'}
    return {**result, **checked, 'status':'ok',
            'evaluation_ms':round((time.perf_counter()-t)*1000, 3)}


def summarize(rows, methods):
    successful = [r for r in rows if r['status']=='ok']
    by_id = {}
    for r in successful:
        by_id.setdefault(r['id'], {})[r['method']] = r
    paired = [p for p in by_id.values() if set(p)==set(methods)]
    def stats(subset):
        if not subset:
            return {'documents':0}
        ms = [r['metrics'] for r in subset]
        counts = {k:sum(m[k] for m in ms) for k in ('total_facts','entailment','neutral','contradiction')}
        n = counts['total_facts']
        return {'documents':len(subset), **counts,
                'micro_coverage':counts['entailment']/n,
                'micro_unknown_rate':counts['neutral']/n,
                'micro_contradiction_rate':counts['contradiction']/n,
                **{'macro_'+k:mean(m[k] for m in ms) for k in ('coverage','unknown_rate','contradiction_rate')}}
    comparisons = Counter()
    if len(methods)==2:
        for p in paired:
            delta = p['llm']['metrics']['coverage'] - p['rule_based']['metrics']['coverage']
            comparisons['tie' if abs(delta)<1e-12 else 'llm_higher' if delta>0 else 'rule_based_higher'] += 1
    return {'attempts':len(rows), 'status_counts':dict(Counter(r['status'] for r in rows)),
            'all_successful_by_method':{m:stats([r for r in successful if r['method']==m]) for m in methods},
            'complete_sql_groups':len(paired),
            'complete_groups_by_method':{m:stats([p[m] for p in paired]) for m in methods},
            'paired_coverage':{k:comparisons[k] for k in ('llm_higher','tie','rule_based_higher')} if len(methods)==2 else None}


def write_json(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    tmp.replace(path)


def write_csv(path, rows, fields):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer=csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        writer.writeheader(); writer.writerows(rows)


def export(out, rows, cases, methods, metadata):
    write_json(out/'experiment_results.json', rows)
    write_json(out/'summary.json', {**metadata, **summarize(rows, methods)})
    write_csv(out/'document_scores.csv', [{**r, **r.get('metrics',{})} for r in rows],
              ['id','focus','method','status','language','sql','text','generation_call_ms','evaluation_ms','total_facts','coverage','unknown_rate','contradiction_rate','error'])
    predictions=[]; review=[]
    lookup={c['id']:c for c in cases}
    for r in rows:
        if r['status']!='ok': continue
        for f in r['facts']:
            base={'id':r['id'],'method':r['method'],'sql':r['sql'],'text':r['text'],
                  'fact_id':f['fact']['id'],'fact_type':f['fact']['type'],
                  'fact_json':json.dumps(f['fact'],ensure_ascii=False), 'hypothesis':f['hypothesis']}
            predictions.append({**base,'label':f['label'],'confidence':f['confidence']})
            review.append(base)
    fields=['id','method','sql','text','fact_id','fact_type','fact_json','hypothesis']
    write_csv(out/'fact_predictions.csv', predictions, fields+['label','confidence'])
    write_csv(out/'manual_review.csv', review, fields+['expected_label','notes'])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sql'); p.add_argument('--data',type=Path,default=ROOT/'data'/'benchmark_live_v02.json')
    p.add_argument('--method',choices=(*METHODS,'both'),default='both')
    p.add_argument('--lang',choices=('ru','en'),default='ru')
    p.add_argument('--device',choices=('cpu','cuda','auto'),default='cpu')
    p.add_argument('--validate-only',action='store_true'); p.add_argument('--generate-only',action='store_true')
    p.add_argument('--limit',type=int); p.add_argument('--distro',default='Ubuntu'); p.add_argument('--database',default='sql_to_text')
    args=p.parse_args()
    if args.limit is not None and args.limit<1: p.error('--limit must be positive')
    if args.validate_only and args.generate_only: p.error('Choose one mode')
    raw=args.data.read_bytes() if args.sql is None else None
    dataset=json.loads(raw.decode('utf-8-sig')) if raw is not None else [{'id':'CUSTOM','sql':args.sql}]
    cases=prepare(dataset)
    if args.limit: cases=cases[:args.limit]
    methods=METHODS if args.method=='both' else (args.method,)
    n=sum(len(c['facts']) for c in cases)
    print(f'Validated: {len(cases)} SQL; {len(cases)*len(methods)} planned fresh descriptions; {n*len(methods)} planned fact predictions',flush=True)
    print('Fact types:', ', '.join(sorted({f['type'] for c in cases for f in c['facts']})),flush=True)
    if args.validate_only: return
    nli=None if args.generate_only else NLIEvaluator(device=args.device)
    out=ROOT/'results'/'live_pipeline_v02'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid4().hex[:8])
    out.mkdir(parents=True,exist_ok=False)
    meta={'run_mode':'generate_only' if args.generate_only else 'live_evaluation', 'language':args.lang,
          'evaluation_model':None if args.generate_only else MODEL_ID, 'requested_device':args.device,
          'dataset_sha256':hashlib.sha256(raw).hexdigest() if raw is not None else None,
          'sql_count':len(cases),'planned_attempts':len(cases)*len(methods),'planned_fact_predictions':n*len(methods),
          'generator_functions':{m:FUNCTIONS[m] for m in methods},'distro':args.distro,'database':args.database}
    rows=[]
    def generator(sql, method, lang):
        return generate(sql,method,lang,distro=args.distro,database=args.database)
    for c in cases:
        for m in methods:
            print(f"{c['id']} {m}: generating fresh text...",flush=True)
            r=run_one(c,m,args.lang,nli,generator=generator)
            rows.append(r)
            print(f"  {r['status']}: {r.get('metrics',{}).get('coverage','-')}",flush=True)
            if args.sql is not None: print(json.dumps(r,ensure_ascii=False,indent=2),flush=True)
            # Persist after each attempt; fresh run directory protects previous data.
            export(out,rows,cases,methods,meta)
    print(json.dumps(summarize(rows,methods),ensure_ascii=False,indent=2))
    print(f'Results: {out}')
    if any(r['status'] not in ('ok','generated_only') for r in rows): raise SystemExit(1)

if __name__=='__main__':
    main()
