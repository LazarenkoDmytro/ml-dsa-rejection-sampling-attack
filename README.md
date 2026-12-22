# Прикладна постквантова криптографія: завдання #2, профіль А, сценарій 2.1

Модель підпису Фіата–Шаміра на решітках. Без відбору з відкиданням підписи видають секрет, а з відбором ні.

- `src/pythonproject10/toysign/`: `scheme.py` (схема), `attack.py` (атаки), `theory.py` (теоретичні ймовірності)
- `tests/`: автоматичні тести
- `scripts/`: експерименти, графіки, збірка звіту
- `report/`: звіт і журнал експерименту
- `assignment/`: умова завдання

```bash
uv sync
uv run python -m pytest -q
uv run python scripts/run_experiments.py
uv run python scripts/check_defence.py
uv run --with pypandoc_binary --with typst python scripts/build_report.py
```
