"""Agreement with human-proposed reference labels, not SQL-to-text coverage."""
from collections import Counter, defaultdict
from metrics import LABELS


def score(details):
    matrix = {g:{p:0 for p in LABELS} for g in LABELS}
    by_type = defaultdict(Counter)
    by_language = defaultdict(Counter)
    for case in details:
        gold = case['expected']
        facts = case['facts']
        if len(gold)!=len(facts):
            raise ValueError(f"{case['id']}: reference label count mismatch")
        for g, f in zip(gold,facts):
            p=f['label']
            matrix[g][p]+=1
            for c in (by_type[f['fact']['type']],by_language[case['language']]):
                c['total']+=1
                c['correct']+=int(g==p)
    def div(a,b): return a/b if b else None
    n=sum(sum(r.values()) for r in matrix.values())
    correct=sum(matrix[k][k] for k in LABELS)
    per_label={}
    for k in LABELS:
        tp=matrix[k][k]; support=sum(matrix[k].values()); predicted=sum(r[k] for r in matrix.values())
        per_label[k]={'precision':div(tp,predicted),'recall':div(tp,support),'f1':div(2*tp,support+predicted),'support':support,'predicted':predicted}
    def average(key):
        vals=[v[key] for v in per_label.values() if v[key] is not None]
        return div(sum(vals),len(vals))
    def grouped(data):
        return {k:{'correct':v['correct'],'total':v['total'],'accuracy':div(v['correct'],v['total'])} for k,v in sorted(data.items())}
    return {'cases':len(details),'total_facts':n,'correct':correct,'accuracy':div(correct,n),'confusion_matrix':matrix,'per_label':per_label,'macro_average':{k:average(k) for k in ('precision','recall','f1')},'by_fact_type':grouped(by_type),'by_language':grouped(by_language)}
