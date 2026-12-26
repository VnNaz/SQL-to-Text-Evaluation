from collections import Counter

LABELS = ('entailment', 'neutral', 'contradiction')


def calculate_metrics(labels):
    labels = list(labels)
    if not labels or any(label not in LABELS for label in labels):
        raise ValueError('A non-empty sequence of valid NLI labels is required')
    counts = Counter(labels)
    n = len(labels)
    return {'total_facts': n, **{k: counts[k] for k in LABELS},
            'coverage': counts['entailment']/n,
            'contradiction_rate': counts['contradiction']/n,
            'unknown_rate': counts['neutral']/n}
