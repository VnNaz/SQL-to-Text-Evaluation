import pytest
from evaluate import evaluate

class FakeNLI:
    model_id = 'mock-for-unit-test-only'
    def predict(self, premise, hypotheses):
        return [{'label':'entailment','confidence':1.0} for _ in hypotheses]


def test_pipeline_with_mock(monkeypatch):
    import evaluate as module
    monkeypatch.setattr(module, 'extract_facts', lambda sql: [{'id':'F1','type':'SELECT','column':'name'}])
    result = evaluate('SELECT name FROM employees','Вывести имена сотрудников.',evaluator=FakeNLI())
    assert result['metrics']['coverage'] == 1
    assert result['facts'][0]['label'] == 'entailment'


def test_pipeline_real_parser():
    pytest.importorskip('sqlglot')
    result = evaluate('SELECT name FROM employees','Вывести имена сотрудников.',evaluator=FakeNLI())
    assert result['metrics']['total_facts'] == 2
