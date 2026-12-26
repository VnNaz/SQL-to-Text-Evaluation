from fact_verbalizer import verbalize_facts


def test_nested_hypothesis():
    f = [{'id':'F1','type':'FILTER','column':'age','operator':'>','value':'30'}, {'id':'F2','type':'FILTER','column':'salary','operator':'>','value':'50000'}, {'id':'F3','type':'LOGIC','operator':'OR','operands':['F1','F2']}]
    assert verbalize_facts(f,'ru')[-1] == 'Запрос содержит условие: (возраст больше 30 или зарплата больше 50000).'
    assert verbalize_facts(f,'en')[-1] == 'The query contains the condition: (age is greater than 30 or salary is greater than 50000).'


def test_vocab():
    assert 'сотрудниках' in verbalize_facts([{'id':'F1','type':'SOURCE','table':'employees'}])[0]


def test_source_custom():
    assert 'работники' in verbalize_facts([{'id':'F1','type':'SOURCE','table':'employees'}],vocabulary={'employees':'работники'})[0]


def test_english_name():
    assert verbalize_facts([{'id':'F1','type':'SELECT','column':'name'}],'en')==['The query returns names.']


def test_new_fact_templates():
    facts=[{'id':'F1','type':'AGGREGATE','function':'COUNT','column':'*'}, {'id':'F2','type':'GROUP_BY','columns':['department']}, {'id':'F3','type':'HAVING','function':'COUNT','column':'*','operator':'>','value':'5'}, {'id':'F4','type':'DISTINCT'}, {'id':'F5','type':'OFFSET','value':10}, {'id':'F6','type':'JOIN','table':'departments','left_table':'employees','join_type':'LEFT','left':'employees.department_id','right':'departments.id','operator':'='}]
    for lang in ('ru','en'):
        h=verbalize_facts(facts,lang)
        assert len(h)==6 and '5' in h[2] and '10' in h[4]
