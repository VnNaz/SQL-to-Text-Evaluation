from fact_extractor import extract_facts
from fact_verbalizer import verbalize_facts
from metrics import calculate_metrics
from nli_evaluator import NLIEvaluator


def evaluate(sql, text, lang='ru', evaluator=None, vocabulary=None):
    if not text.strip():
        raise ValueError('Description cannot be empty')
    facts = extract_facts(sql)
    hypotheses = verbalize_facts(facts, lang, vocabulary)
    if evaluator is None:
        evaluator = NLIEvaluator()
    predictions = evaluator.predict(text, hypotheses)
    if len(predictions) != len(facts):
        raise ValueError('NLI prediction count mismatch')
    return {'sql':sql, 'text':text, 'language':lang,
            'model':getattr(evaluator,'model_id',None),
            'metrics':calculate_metrics(p['label'] for p in predictions),
            'facts':[{'fact':f,'hypothesis':h,**p} for f,h,p in zip(facts,hypotheses,predictions)]}
