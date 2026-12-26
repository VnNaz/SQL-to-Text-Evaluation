import pytest
from metrics import calculate_metrics


def test_counts():
    m = calculate_metrics(['entailment']*4+['neutral','contradiction'])
    assert m['total_facts'] == 6
    assert m['coverage'] == pytest.approx(4/6)
    assert m['contradiction_rate'] == pytest.approx(1/6)
    assert m['unknown_rate'] == pytest.approx(1/6)

@pytest.mark.parametrize('labels', [[], ['fake']])
def test_invalid(labels):
    with pytest.raises(ValueError):
        calculate_metrics(labels)
