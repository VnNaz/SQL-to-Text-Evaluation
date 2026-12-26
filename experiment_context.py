
from nli_evaluator import NLIEvaluator

evaluator = NLIEvaluator(device="cpu")

hypotheses = [
    "Количество результатов ограничено 10.",
    "Запрос ограничивает количество возвращаемых строк до 10.",
    "Максимальное количество возвращаемых строк равно 10.",
    "Запрос содержит ограничение LIMIT 10."
]

premises = {
    "T01_base":
        "Вывести имена сотрудников.",

    "T02_salary":
        "Вывести имена и зарплаты сотрудников.",

    "T03_filter_without_number":
        "Вывести имена и зарплаты сотрудников "
        "с высокой зарплатой.",

    "T04_filter_with_number":
        "Вывести имена и зарплаты сотрудников "
        "с зарплатой больше 50000.",

    "T05_filter_number_as_words":
        "Вывести имена и зарплаты сотрудников "
        "с зарплатой больше пятидесяти тысяч.",

    "T06_order_by":
        "Вывести имена и зарплаты сотрудников, "
        "отсортированные по убыванию зарплаты.",

    "T07_full":
        "Вывести имена и зарплаты сотрудников "
        "с зарплатой больше 50000, "
        "отсортированные по убыванию зарплаты."
}

passed = 0
total = 0

for case, premise in premises.items():
    print(f"\nCASE: {case}")
    print(f"Premise: {premise}")
    print("Expected: neutral")

    results = evaluator.predict(premise, hypotheses)

    for i, result in enumerate(results):
        success = result["label"] == "neutral"

        total += 1
        passed += int(success)

        print(
            f"H{i + 1}: {result['label']:15} "
            f"{result['confidence']:.4f} | "
            f"{'PASS' if success else 'FAIL'}"
        )

print("\n========== SUMMARY ==========")
print(f"Total:    {total}")
print(f"Passed:   {passed}")
print(f"Failed:   {total - passed}")
print(f"Accuracy: {passed / total * 100:.2f}%")
