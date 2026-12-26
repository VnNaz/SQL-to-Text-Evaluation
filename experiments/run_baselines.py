"""Compare document-level ranking on the same SQL, not NLI fact accuracy."""
import argparse
import csv
import hashlib
import importlib.metadata
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean
from experiments.baseline_metrics import lexical_scores

ROOT=Path(__file__).resolve().parents[1]
MODEL='bert-base-multilingual-cased'
LAYERS=9
GOOD={'correct','paraphrase','english'}


def load(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def prepare(cases, refs, results):
    lookup={(r['sql'],r['lang']):r for r in refs}
    if len(lookup)!=len(refs): raise ValueError('Duplicate reference SQL/language')
    observed={r['id']:r for r in results}
    if len(observed)!=len(results) or len({c['id'] for c in cases})!=len(cases) or set(observed)!={c['id'] for c in cases}:
        raise ValueError('NLI results and dataset IDs differ')
    rows=[]
    for c in cases:
        r=observed[c['id']]; ref=lookup[(c['sql'],c['lang'])]
        if (r['sql'],r['text'],r['language'],r['expected'])!=(c['sql'],c['text'],c['lang'],c['expected']):
            raise ValueError(f"NLI results do not match dataset: {c['id']}")
        if c['text']==ref['reference']: raise ValueError(f"Candidate copied as reference: {c['id']}")
        labels=[f['label'] for f in r['facts']]
        if not labels or len(labels)!=len(c['expected']): raise ValueError(f"Invalid NLI facts: {c['id']}")
        rows.append({'id':c['id'],'group':ref['group'],'category':c['category'],'language':c['lang'],
                     'is_correct':c['category'] in GOOD,'sql':c['sql'],'candidate':c['text'],'reference':ref['reference'],
                     'nli_coverage':labels.count('entailment')/len(labels),
                     'nli_warning':any(x!='entailment' for x in labels),
                     **lexical_scores(c['text'],ref['reference'])})
    return rows


def add_bert(rows, device, model=MODEL, batch_size=8):
    from bert_score import BERTScorer
    scorer=BERTScorer(model_type=model,num_layers=LAYERS,device=device,idf=False,rescale_with_baseline=False,
                      use_fast_tokenizer=False)
    p,r,f=scorer.score([x['candidate'] for x in rows],[x['reference'] for x in rows],batch_size=batch_size)
    for row,pp,rr,ff in zip(rows,p.tolist(),r.tolist(),f.tolist()):
        row.update(bertscore_precision=pp,bertscore_recall=rr,bertscore_f1=ff)
    return scorer.hash


def pairwise(rows, keys):
    groups=defaultdict(list)
    for row in rows: groups[(row['sql'],row['language'])].append(row)
    pairs=[]
    for group in groups.values():
        for a in group:
            if not a['is_correct']: continue
            for b in group:
                if b['is_correct']: continue
                pair={'group':a['group'],'language':a['language'],'correct_id':a['id'],'defective_id':b['id'],
                      'defect_category':b['category']}
                for key in keys:
                    delta=a[key]-b[key]
                    pair[key+'_delta']=delta
                    pair[key+'_outcome']='win' if delta>1e-8 else 'loss' if delta < -1e-8 else 'tie'
                pairs.append(pair)
    def aggregate(subset):
        stats={}
        for key in keys:
            n=len(subset); outcomes=[p[key+'_outcome'] for p in subset]
            w,t,l=(outcomes.count(x) for x in ('win','tie','loss'))
            stats[key]={'pairs':n,'wins':w,'ties':t,'losses':l,
                        'ranking_score':(w+0.5*t)/n if n else None,
                        'mean_margin':mean(p[key+'_delta'] for p in subset) if n else None}
        return stats
    return pairs, {'overall':aggregate(pairs),'by_defect':{k:aggregate([p for p in pairs if p['defect_category']==k]) for k in sorted({p['defect_category'] for p in pairs})},
                   'by_language':{k:aggregate([p for p in pairs if p['language']==k]) for k in sorted({p['language'] for p in pairs})},
                   'unpaired_groups':[g[0]['group'] for g in groups.values() if len({r['is_correct'] for r in g})<2]}


def warnings(rows):
    tp=sum(not r['is_correct'] and r['nli_warning'] for r in rows)
    fp=sum(r['is_correct'] and r['nli_warning'] for r in rows)
    tn=sum(r['is_correct'] and not r['nli_warning'] for r in rows)
    fn=sum(not r['is_correct'] and not r['nli_warning'] for r in rows)
    div=lambda a,b:a/b if b else None
    return {'tp':tp,'fp':fp,'tn':tn,'fn':fn,'precision':div(tp,tp+fp),'recall':div(tp,tp+fn),'f1':div(2*tp,2*tp+fp+fn)}


def csv_save(path, rows):
    if not rows: return
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=ROOT/'data'/'benchmark_v02.json')
    p.add_argument('--refs',type=Path)
    p.add_argument('--nli-results',type=Path)
    p.add_argument('--out',type=Path)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--batch-size',type=int,default=8)
    p.add_argument('--lexical-only',action='store_true')
    args=p.parse_args()
    refs=args.refs or args.data.with_name(args.data.stem+'_references.json')
    source=args.nli_results or ROOT/'results'/'v0.2'/args.data.stem/'experiment_results.json'
    out=args.out or ROOT/'results'/'baselines'/args.data.stem/('lexical' if args.lexical_only else 'full')
    rows=prepare(load(args.data),load(refs),load(source))
    keys=['nli_coverage','bleu4','rouge1_f1','rouge2_f1','rougeL_f1']
    hashcode=None
    if not args.lexical_only:
        print(f'Computing BERTScore for {len(rows)} candidates using {MODEL}...',flush=True)
        hashcode=add_bert(rows,args.device,batch_size=args.batch_size); keys.append('bertscore_f1')
    pairs,rank=pairwise(rows,keys)
    summary={'cases':len(rows),'sql_groups':len({(r['sql'],r['language']) for r in rows}),
             'correct_texts':sum(r['is_correct'] for r in rows),'defective_texts':sum(not r['is_correct'] for r in rows),
             'ranking':rank,'nli_warning':warnings(rows),'mean_scores_by_category':{},
             'protocol':{'bleu':'sentence BLEU-4, effective order, exponential smoothing, Unicode words/numbers, casefold, no punctuation',
                         'rouge':'ROUGE-1/2/L F1, same Unicode tokens, no stemming',
                         'bertscore':None if args.lexical_only else {'model':MODEL,'layers':LAYERS,'idf':False,'rescale':False,'hash':hashcode,
                              'package':importlib.metadata.version('bert-score'),'transformers':importlib.metadata.version('transformers'),'torch':importlib.metadata.version('torch')},
                         'ranking':'same SQL/language, correct vs defective; wins=1 ties=0.5 losses=0; abs margin <=1e-8 is a tie',
                         'sha256':{k:hashlib.sha256(v.read_bytes()).hexdigest() for k,v in [('dataset',args.data),('references',refs),('nli_results',source)]}}}
    for cat in sorted({r['category'] for r in rows}):
        group=[r for r in rows if r['category']==cat]
        summary['mean_scores_by_category'][cat]={'n':len(group),**{k:mean(r[k] for r in group) for k in keys}}
    out.mkdir(parents=True,exist_ok=True)
    csv_save(out/'scores.csv',rows); csv_save(out/'ranking_pairs.csv',pairs)
    (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(f'Cases: {len(rows)}; SQL groups: {summary["sql_groups"]}; ranking pairs: {len(pairs)}')
    for key,v in rank['overall'].items():
        s=v['ranking_score']; val=f'{s:.2%}' if s is not None else 'N/A'
        print(f'{key:17s}: {val:>8} | wins={v["wins"]} ties={v["ties"]} losses={v["losses"]}')
    print('NLI warning:',summary['nli_warning']); print(f'Results: {out.resolve()}')


if __name__=='__main__': main()
