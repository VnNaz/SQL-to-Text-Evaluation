
from nli_evaluator import NLIEvaluator

evaluator = NLIEvaluator(device="cpu")

premises = {
    "correct": "Вывести имена сотрудников, ограничив количество результатов до 10.",
    "missing": "Вывести имена сотрудников.",
    "incorrect": "Вывести имена сотрудников, ограничив количество результатов до 20."
}

hypotheses = [
    "Количество результатов ограничено 10.",
    "Запрос возвращает не более 10 строк.",
    "Запрос ограничивает количество возвращаемых строк до 10.",
    "Максимальное количество возвращаемых строк равно 10.",
    "Запрос содержит ограничение LIMIT 10."
]

expected = {
    "correct": "entailment",
    "missing": "neutral",
    "incorrect": "contradiction"
}

for case, premise in premises.items():  
    print(f"\nCASE: {case}")
    print(f"Expected: {expected[case]}")
    print(f"Premise: {premise}\n")

    results = evaluator.predict(premise, hypotheses)

    for i, result in enumerate(results):
        status = "PASS" if result["label"] == expected[case] else "FAIL"

        print(
            f"H{i + 1}: {result['label']:15} "
            f"{result['confidence']:.4f} | {status}"
        )
