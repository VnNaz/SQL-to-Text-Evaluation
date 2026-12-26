from experiments.scoring import score

def test_score():
    details=[{'id':'x','language':'ru','expected':['entailment','neutral','contradiction'],'facts':[{'fact':{'type':'FILTER'},'label':l} for l in ['entailment','contradiction','contradiction']]}]
    s=score(details)
    assert s['correct']==2 and s['accuracy']==2/3
    assert s['per_label']['neutral']['recall']==0
    assert s['per_label']['neutral']['precision'] is None
    assert s['per_label']['contradiction']['precision']==0.5
    assert s['confusion_matrix']['neutral']['contradiction']==1


def test_compare():
    import pytest
    from experiments.compare_versions import compare
    case={'id':'x','sql':'SELECT name FROM employees','text':'Names','language':'en','expected':['entailment'],'model':'m','facts':[{'fact':{'id':'F1','type':'SELECT','column':'name'},'label':'entailment'}]}
    new={**case,'facts':[{'fact':case['facts'][0]['fact'],'label':'neutral'}]}
    assert compare([case],[new])['accuracy_delta_percentage_points']==-100
    with pytest.raises(ValueError):
        compare([case],[{**new,'text':'Other'}])
