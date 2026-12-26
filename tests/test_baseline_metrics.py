import math
import pytest
from experiments.baseline_metrics import tokens, lexical_scores, bleu4, lcs
from experiments.run_baselines import pairwise, warnings, prepare


def test_unicode():
    assert tokens('СОТРУДНИКИ, 50000!')==['сотрудники','50000']


def test_identical():
    assert lexical_scores('Имена сотрудников отдела','Имена сотрудников отдела')=={'bleu4':1.,'rouge1_f1':1.,'rouge2_f1':1.,'rougeL_f1':1.}


def test_disjoint():
    assert all(v==0 for v in lexical_scores('Москва город','Париж столица').values())


def test_partial():
    s=lexical_scores('имена сотрудников','имена всех сотрудников')
    assert s['rouge1_f1']==pytest.approx(.8)
    assert s['rougeL_f1']==pytest.approx(.8)
    assert s['rouge2_f1']==0
    assert s['bleu4']==pytest.approx(math.exp(-.5)*math.sqrt(.5))


def test_short():
    assert bleu4('имена','имена')==1
    assert bleu4('','имена')==0
    assert lcs(['a','b','a'],['b','a'])==2


def test_clipped_counts():
    assert lexical_scores('a a a','a b')['rouge1_f1']==pytest.approx(.4)


def test_ranking_ties_and_warning():
    base={'group':'g','sql':'s','language':'ru','category':'correct'}
    rows=[dict(base,id='a',is_correct=True,m=1,nli_warning=False),dict(base,id='b',is_correct=False,m=1,nli_warning=False,category='omission'),dict(base,id='c',is_correct=False,m=0,nli_warning=True,category='wrong')]
    p,s=pairwise(rows,['m']); assert len(p)==2
    assert s['overall']['m']['ranking_score']==.75
    assert warnings(rows)=={'tp':1,'fp':0,'tn':1,'fn':1,'precision':1.,'recall':.5,'f1':2/3}


def test_mismatched_results_rejected():
    case={'id':'A','sql':'s','lang':'ru','text':'x','expected':['entailment'],'category':'correct'}
    ref={'sql':'s','lang':'ru','group':'g','reference':'y'}
    result={'id':'A','sql':'s','language':'ru','text':'changed','expected':['entailment']}
    with pytest.raises(ValueError): prepare([case],[ref],[result])
