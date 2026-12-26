import base64
import json
import re
import subprocess
from collections import Counter
from pathlib import Path
import pytest
from postgres_connector import generate, GenerationError
from experiments.run_live_pipeline import prepare, run_one, summarize, TYPES

DATA = Path(__file__).resolve().parents[1]/'data'/'benchmark_live_v02.json'
FACT = {'id':'F1','type':'SELECT','column':'name'}
CASE = {'id':'x','sql':'SELECT name FROM employees','facts':[FACT]}


def test_connector_uses_original_sql_as_data():
    sql = "SELECT name FROM clients WHERE city = 'O''Brien'"
    def runner(cmd, **kwargs):
        assert cmd[:6] == ['wsl.exe','-d','Ubuntu','-u','postgres','--']
        statement=kwargs['input'].decode('ascii')
        assert 'public.sql_to_text_llm(' in statement
        encoded=re.search(r"decode\('([^']+)'",statement).group(1)
        assert base64.b64decode(encoded).decode('utf-8')==sql
        return subprocess.CompletedProcess(cmd,0,json.dumps({'text':'Текст'},ensure_ascii=False).encode(),b'')
    assert generate(sql,runner=runner)=='Текст'


def test_connector_rejects_error_marker():
    with pytest.raises(GenerationError):
        generate('SELECT name FROM employees',runner=lambda cmd,**kw:subprocess.CompletedProcess(cmd,0,b'{"text":"[LLM ERROR: timeout]."}',b''))


def test_connector_rejects_nonzero_exit():
    with pytest.raises(GenerationError,match='psql exit'):
        generate('SELECT name FROM employees',runner=lambda cmd,**kw:subprocess.CompletedProcess(cmd,1,b'',b'error'))


def test_rule_based_function():
    def runner(cmd, **kwargs):
        assert 'public.sql_to_text(' in kwargs['input'].decode()
        return subprocess.CompletedProcess(cmd,0,b'{"text":"fresh"}',b'')
    assert generate(CASE['sql'],'rule_based',runner=runner)=='fresh'


def test_fresh_text_passes_unchanged_to_checker():
    nli=object(); text='Только что сгенерированный текст.'
    def checker(sql, premise, lang, evaluator):
        assert (sql,premise,lang,evaluator)==(CASE['sql'],text,'ru',nli)
        return {'sql':sql,'text':premise,'facts':[{'fact':FACT,'label':'entailment'}]}
    r=run_one(CASE,'llm','ru',nli,generator=lambda *a:text,checker=checker)
    assert r['status']=='ok' and r['text']==text


def test_failed_generation_never_checked():
    def generator(*a): raise GenerationError('timeout')
    def checker(*a): pytest.fail('must not evaluate failed generation')
    r=run_one(CASE,'llm','ru',object(),generator=generator,checker=checker)
    assert r['status']=='generation_error'


def test_pair_summary_excludes_incomplete_pairs():
    m={'total_facts':1,'entailment':1,'neutral':0,'contradiction':0,'coverage':1,'unknown_rate':0,'contradiction_rate':0}
    rows=[{'id':'1','method':'llm','status':'ok','metrics':m}, {'id':'1','method':'rule_based','status':'ok','metrics':m}, {'id':'2','method':'llm','status':'ok','metrics':m},{'id':'2','method':'rule_based','status':'generation_error'}]
    s=summarize(rows,('rule_based','llm'))
    assert s['complete_sql_groups']==1 and s['paired_coverage']['tie']==1
    assert s['all_successful_by_method']['llm']['documents']==2
    assert s['complete_groups_by_method']['llm']['documents']==1


def test_dataset_shape():
    rows=json.loads(DATA.read_text())
    assert len(rows)==24 and Counter(r['focus'] for r in rows)==dict.fromkeys(TYPES,2)
    assert len({r['sql'] for r in rows})==24
    assert all(set(r)=={'id','focus','sql'} for r in rows)


def test_dataset_real_parser():
    pytest.importorskip('sqlglot')
    rows=prepare(json.loads(DATA.read_text()))
    assert len(rows)==24
    assert {f['type'] for c in rows for f in c['facts']}==TYPES
