import argparse
import json
from fact_extractor import extract_facts
from fact_verbalizer import verbalize_facts
from evaluate import evaluate
from nli_evaluator import NLIEvaluator


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--sql', default='SELECT name, salary FROM employees WHERE salary > 50000 ORDER BY salary DESC LIMIT 10')
    parser.add_argument('--text', default=None)
    parser.add_argument('--lang', choices=['ru','en'], default='ru')
    parser.add_argument('--device', default='auto', choices=['auto','cpu','cuda'])
    parser.add_argument('--facts-only', action='store_true', help='No model download or inference')
    args = parser.parse_args()
    if args.facts_only:
        facts = extract_facts(args.sql)
        result = [{'fact':f,'hypothesis':h} for f,h in zip(facts,verbalize_facts(facts,args.lang))]
    else:
        text = args.text if args.text is not None else ('Вывести имена и зарплаты сотрудников с зарплатой больше 50000, отсортированные по возрастанию зарплаты.' if args.lang == 'ru' else 'Return employee names and salaries above 50000, sorted by salary ascending.')
        result = evaluate(args.sql,text,args.lang,NLIEvaluator(device=args.device))
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
