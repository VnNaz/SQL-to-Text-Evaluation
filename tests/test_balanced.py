import json
from collections import Counter
import pytest
from experiments.run_balanced import DEFAULT_DATA, select_target, validate_groups, summarize, target_details


def load():
    return json.loads(DEFAULT_DATA.read_text(encoding='utf-8'))


def test_balance():
    groups = load()
    assert len(groups) == 24
    assert validate_groups(groups) == dict(entailment=24, neutral=24, contradiction=24)
    assert set(Counter(g['target']['type'] for g in groups).values()) == {2}
    assert Counter(g['lang'] for g in groups) == {'ru':12, 'en':12}
    assert len({g['target']['type'] for g in groups}) == 12


def test_targets_with_real_parser():
    pytest.importorskip('sqlglot')
    from fact_extractor import extract_facts
    assert sum(validate_groups(load(), parser=extract_facts).values()) == 72


def test_select_target_exact():
    f = {'id':'F1','type':'LIMIT','value':8}
    assert select_target([f], {'type':'LIMIT','value':8}) == f
    with pytest.raises(ValueError): select_target([f], {'type':'LIMIT','value':15})
    with pytest.raises(ValueError): select_target([f,f], {'type':'LIMIT','value':8})


def test_reject_duplicate_and_unbalanced():
    g = load()
    with pytest.raises(ValueError): validate_groups(g+[g[0]])
    g[0]['variants'][0]['expected'] = 'neutral'
    with pytest.raises(ValueError): validate_groups(g)


def test_full_text_and_target_only():
    g = load()[0]
    def fake_eval(sql, text, lang, evaluator):
        assert sql == g['sql']
        assert text in [v['text'] for v in g['variants']]
        return {'language':lang, 'facts':[
            {'fact':{'id':'F1',**g['target']}, 'label':'entailment'},
            {'fact':{'id':'F2','type':'SOURCE','table':'clients'}, 'label':'contradiction'}]}
    d = list(target_details([g], None, fake_eval))
    assert len(d)==3 and len(d[0]['evaluation']['facts'])==2
    s=summarize(d)
    assert s['total_facts']==3
    assert s['accuracy']==pytest.approx(1/3)
    assert s['macro_average']['precision']==pytest.approx(1/9)
    assert s['target_warning']==dict(tp=0,fp=0,tn=1,fn=2,precision=0,recall=0,f1=0,false_positive_rate=0)


def test_warning_collapses_neutral_and_contradiction():
    cases = [('entailment','entailment'),('neutral','contradiction'),('contradiction','neutral')]
    d=[{'id':str(i),'group_id':'G','expected':g,'evaluation':{'language':'ru'},'target':{'fact':{'type':'LIMIT'},'label':p}} for i,(g,p) in enumerate(cases)]
    s=summarize(d)
    assert s['accuracy']==pytest.approx(1/3)
    assert s['target_warning']['f1']==1
