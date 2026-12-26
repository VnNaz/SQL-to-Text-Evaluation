"""Balanced target-fact evaluation for the unchanged v0.2 pipeline."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from evaluate import evaluate
from fact_extractor import extract_facts
from metrics import LABELS
from nli_evaluator import NLIEvaluator
from experiments.scoring import score

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / 'data' / 'benchmark_balanced_v02.json'
DEFAULT_OUT = ROOT / 'results' / 'v0.2' / 'benchmark_balanced_v02'


def select_target(facts, target):
    matches = [f for f in facts if {k: v for k, v in f.items() if k != 'id'} == target]
    if len(matches) != 1:
        raise ValueError(f'Expected exactly one target {target}; got {len(matches)} in {facts}')
    return matches[0]


def validate_groups(groups, parser=None):
    if not groups:
        raise ValueError('Dataset is empty')
    group_ids, case_ids, sqls = set(), set(), set()
    balance = Counter()
    for g in groups:
        gid = g['group_id']
        if gid in group_ids or g['sql'] in sqls:
            raise ValueError(f'Duplicate group or SQL: {gid}')
        group_ids.add(gid); sqls.add(g['sql'])
        if g['lang'] not in ('ru', 'en'):
            raise ValueError(f'{gid}: invalid language')
        if 'id' in g['target'] or not g['target'].get('type'):
            raise ValueError(f'{gid}: invalid target')
        if Counter(v['expected'] for v in g['variants']) != Counter(LABELS):
            raise ValueError(f'{gid}: expected one case per label')
        if len({v['text'] for v in g['variants']}) != 3:
            raise ValueError(f'{gid}: repeated variant text')
        for v in g['variants']:
            if v['id'] in case_ids or not v['text'].strip():
                raise ValueError(f'{gid}: duplicate case ID or empty text')
            case_ids.add(v['id'])
            balance[v['expected']] += 1
        if parser is not None:
            try:
                select_target(parser(g['sql']), g['target'])
            except Exception as e:
                raise ValueError(f'{gid}: target validation failed: {e}') from e
    return dict(balance)


def target_details(groups, evaluator, evaluate_fn=evaluate):
    for g in groups:
        for variant in g['variants']:
            result = evaluate_fn(g['sql'], variant['text'], g['lang'], evaluator)
            target = select_target([f['fact'] for f in result['facts']], g['target'])
            entry = next(f for f in result['facts'] if f['fact']['id'] == target['id'])
            yield {'id': variant['id'], 'group_id': g['group_id'], 'expected': variant['expected'],
                   'target': entry, 'evaluation': result}


def safe_div(a, b):
    return a / b if b else 0.0


def summarize(details):
    # Existing v0.2 scoring expects a list of gold labels aligned with all supplied facts.
    # Supply only the designated target; never treat unannotated context facts as gold.
    if not details:
        raise ValueError('No predictions')
    rows = [{'id': d['id'], 'language': d['evaluation']['language'],
             'expected': [d['expected']], 'facts': [d['target']]} for d in details]
    result = score(rows)
    # Use zero for an undefined precision so all three labels have equal macro weight.
    for v in result['per_label'].values():
        for k in ('precision', 'recall', 'f1'):
            if v[k] is None: v[k] = 0.0
    result['macro_average'] = {k: sum(v[k] for v in result['per_label'].values()) / len(LABELS)
                               for k in ('precision', 'recall', 'f1')}
    result['evaluation_scope'] = 'designated_target_facts_only'
    result['sql_groups'] = len({d['group_id'] for d in details})
    result['majority_baseline_accuracy'] = max(Counter(d['expected'] for d in details).values()) / len(details)
    cm = result['confusion_matrix']
    # A target is flagged if not predicted entailment. This is not a document-level warning evaluation.
    tp = sum(cm[g][p] for g in ('neutral','contradiction') for p in ('neutral','contradiction'))
    fp = sum(cm['entailment'][p] for p in ('neutral','contradiction'))
    tn = cm['entailment']['entailment']
    fn = sum(cm[g]['entailment'] for g in ('neutral','contradiction'))
    result['target_warning'] = dict(tp=tp, fp=fp, tn=tn, fn=fn,
                                   precision=safe_div(tp,tp+fp), recall=safe_div(tp,tp+fn),
                                   f1=safe_div(2*tp,2*tp+fp+fn), false_positive_rate=safe_div(fp,fp+tn))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, default=DEFAULT_DATA)
    p.add_argument('--out', type=Path, default=DEFAULT_OUT)
    p.add_argument('--device', choices=['auto','cpu','cuda'], default='cpu')
    p.add_argument('--validate-only', action='store_true')
    args = p.parse_args()
    groups = json.loads(args.data.read_text(encoding='utf-8'))
    balance = validate_groups(groups, parser=extract_facts)
    print(f'Validated: {len(groups)} SQL groups, {sum(balance.values())} target cases', flush=True)
    print('Gold labels:', balance, flush=True)
    if args.validate_only: return
    out = args.out.resolve()
    if any((out / f).exists() for f in ('summary.json','experiment_results.json','target_predictions.csv')):
        raise SystemExit(f'Output already exists: {out}. Choose a new --out folder to preserve previous runs.')
    nli = NLIEvaluator(device=args.device)
    details = []
    for d in target_details(groups, nli):
        details.append(d)
        actual = d['target']['label']
        print(f"{d['id']}: {d['expected']} -> {actual} | {'PASS' if actual == d['expected'] else 'FAIL'}", flush=True)
    summary = summarize(details)
    summary['model'] = nli.model_id
    summary['device'] = str(nli.device)
    summary['dataset'] = args.data.name
    out.mkdir(parents=True, exist_ok=True)
    (out/'experiment_results.json').write_text(json.dumps(details, ensure_ascii=False, indent=2), encoding='utf-8')
    (out/'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    with (out/'target_predictions.csv').open('w', encoding='utf-8-sig', newline='') as f:
        fields = ['id','group_id','language','fact_type','expected','predicted','correct','confidence','sql','text','hypothesis','p_entailment','p_neutral','p_contradiction']
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
        for d in details:
            t = d['target']; e = d['evaluation']
            w.writerow(dict(id=d['id'], group_id=d['group_id'], language=e['language'], fact_type=t['fact']['type'],
                            expected=d['expected'], predicted=t['label'], correct=int(d['expected']==t['label']),
                            confidence=t['confidence'], sql=e['sql'], text=e['text'], hypothesis=t['hypothesis'],
                            **{f'p_{k}':t['probabilities'][k] for k in LABELS}))
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f'Results: {out}')


if __name__ == '__main__':
    main()
