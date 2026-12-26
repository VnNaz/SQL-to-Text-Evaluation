import json
from pathlib import Path
import pytest
from experiments.run_experiments import validate_cases

ROOT=Path(__file__).resolve().parents[1]
@pytest.mark.parametrize('name,count',[('test_cases_v01.json',8),('benchmark_v02.json',52)])
def test_data_structure(name,count):
    cases=json.loads((ROOT/'data'/name).read_text(encoding='utf-8'))
    assert len(cases)==count
    assert len({c['id'] for c in cases})==count
    assert all(c['expected'] and all(x in ('entailment','neutral','contradiction') for x in c['expected']) for c in cases)

@pytest.mark.parametrize('name',['test_cases_v01.json','benchmark_v02.json'])
def test_data_extraction(name):
    pytest.importorskip('sqlglot')
    cases=json.loads((ROOT/'data'/name).read_text(encoding='utf-8'))
    assert validate_cases(cases)==sum(len(c['expected']) for c in cases)
