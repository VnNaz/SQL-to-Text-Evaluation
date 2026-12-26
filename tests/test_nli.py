import os
import pytest

@pytest.mark.skipif(os.environ.get('RUN_NLI_TESTS') != '1', reason='Opt-in model download and inference')
def test_nli_smoke():
    from nli_evaluator import NLIEvaluator
    evaluator = NLIEvaluator(device='cpu')
    results = evaluator.predict('Зарплата больше 50000.', ['Зарплата больше 50000.','Зарплата меньше 50000.'])
    assert len(results) == 2
    for r in results:
        assert r['label'] in ('entailment','neutral','contradiction')
        assert sum(r['probabilities'].values()) == pytest.approx(1.0)
