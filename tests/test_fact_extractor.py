import pytest
pytest.importorskip('sqlglot')
from fact_extractor import extract_facts, UnsupportedSQL


def test_simple():
    f = extract_facts('SELECT name FROM employees')
    assert f == [{'id':'F1','type':'SELECT','column':'name'}, {'id':'F2','type':'SOURCE','table':'employees'}]

@pytest.mark.parametrize('op', ['=','!=','>','>=','<','<='])
def test_operators(op):
    f = extract_facts(f'SELECT name FROM employees WHERE salary {op} 50000')
    assert f[-1] == {'id':'F3','type':'FILTER','column':'salary','operator':op,'value':'50000','value_type':'number'}

@pytest.mark.parametrize('op', ['AND','OR'])
def test_logic(op):
    f = extract_facts(f'SELECT name FROM employees WHERE salary > 50000 {op} age > 30')
    assert f[-1] == {'id':'F5','type':'LOGIC','operator':op,'operands':['F3','F4']}


def test_nested():
    f = extract_facts('SELECT name FROM employees WHERE (salary > 50000 OR age > 30) AND age < 60')
    assert f[-1]['operator'] == 'AND'
    assert f[-1]['operands'] == ['F5','F6']
    assert f[4]['operator'] == 'OR'


def test_order_limit():
    f = extract_facts('SELECT * FROM employees ORDER BY salary DESC LIMIT 10')
    assert f[-2]['direction'] == 'DESC'
    assert f[-1]['value'] == 10

@pytest.mark.parametrize('sql', [
    'SELECT DISTINCT ON (name) name FROM employees',
    'SELECT count(DISTINCT age) FROM employees',
    'SELECT name FROM employees JOIN clients ON employees.name=clients.name',
    'SELECT name FROM employees WHERE age IN (1,2)',
    'SELECT name FROM employees OFFSET 1+2',
    'SELECT name FROM employees; SELECT age FROM employees',
    'SELECT name FROM employees ORDER BY age NULLS FIRST',
    'SELECT name FROM employees WHERE age > (SELECT avg(age) FROM employees)',
    'SELECT e.name FROM employees e CROSS JOIN departments d',
    'SELECT sum(salary) OVER () FROM employees',
    'SELECT name FROM public.employees',
    'SELECT e.name FROM employees e JOIN employees x ON e.id=x.id',
    'SELECT e.name FROM employees e JOIN departments d ON e.id=d.id AND e.age=d.id',
    'SELECT name AS n FROM employees ORDER BY n',
    'SELECT name FROM employees UNION SELECT name FROM clients',
])
def test_unsupported(sql):
    with pytest.raises(UnsupportedSQL):
        extract_facts(sql)


def test_distinct():
    f=extract_facts('SELECT DISTINCT department FROM employees')
    assert [x['type'] for x in f]==['SELECT','SOURCE','DISTINCT']

@pytest.mark.parametrize('join_type',['INNER','LEFT','RIGHT','FULL'])
def test_join(join_type):
    f=extract_facts(f'SELECT e.name, d.department_name FROM employees e {join_type} JOIN departments d ON e.department_id=d.id')
    assert [x['type'] for x in f]==['SELECT','SELECT','SOURCE','JOIN']
    assert f[-1]=={'id':'F4','type':'JOIN','table':'departments','left_table':'employees','join_type':join_type,'left':'employees.department_id','right':'departments.id','operator':'='}
    assert f[0]['column']=='employees.name'

@pytest.mark.parametrize('func',['COUNT','SUM','AVG','MIN','MAX'])
def test_aggregate(func):
    f=extract_facts(f'SELECT {func}(salary) AS total FROM employees')
    assert f[0]=={'id':'F1','type':'AGGREGATE','function':func,'column':'salary','alias':'total'}


def test_group_having():
    f=extract_facts('SELECT department, COUNT(*) FROM employees GROUP BY department HAVING COUNT(*) > 5')
    assert [x['type'] for x in f]==['SELECT','AGGREGATE','SOURCE','GROUP_BY','HAVING']
    assert f[3]['columns']==['department']
    assert f[4]['function']=='COUNT' and f[4]['column']=='*' and f[4]['value']=='5'


def test_having_logic():
    f=extract_facts('SELECT department, AVG(salary) FROM employees GROUP BY department HAVING AVG(salary)>100 AND COUNT(*)>5')
    assert f[-1]['type']=='LOGIC' and f[-1]['scope']=='HAVING'
    assert f[-1]['operands']==[f[-3]['id'],f[-2]['id']]


def test_multi_order_offset():
    f=extract_facts('SELECT name, age FROM employees ORDER BY age DESC, name ASC LIMIT 10 OFFSET 20')
    assert [(x['column'],x['direction'],x['position']) for x in f if x['type']=='ORDER_BY']==[('age','DESC',1),('name','ASC',2)]
    assert f[-2]['value']==10 and f[-1]=={'id':'F7','type':'OFFSET','value':20}


def test_order_aggregate():
    f=extract_facts('SELECT department, COUNT(*) FROM employees GROUP BY department ORDER BY COUNT(*) DESC')
    assert f[-1]['function']=='COUNT' and f[-1]['column']=='*'
