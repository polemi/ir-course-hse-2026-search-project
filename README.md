# Поиск на VK MARCO

Kaggle `polemi` · **0.66728 Public** · **0.67490 Private** · [submission.csv](submission.csv)

## Запуск

Обучала на MacBook Pro с M3 Max и 36 ГБ памяти. Для нейросетей использовала PyTorch с MPS и MLX. На подготовку данных, расчёт и объединение скоров, проверку и загрузку сабмита закладывала 4–5 часов.

Пробовала ещё варианты с BGE-M3 и RuBERT-base. На валидации у них скор был ниже.

Понадобятся Python 3.12, CatBoost, LightGBM, PyTorch, Transformers и MLX. Веса скачиваются с Hugging Face. [Список весов](pipeline/weights.py)

Вместо `/path/to/data` нужно указать путь к распакованным данным. [Данные Kaggle](https://www.kaggle.com/competitions/search-project-vk-ir-hse-fall-2026/data)

```bash
brew install libomp
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install --target .cache/target066/gte_exp/packages -r requirements-gte.txt
python solution.py /path/to/data --submission-file result.csv
```

[Отчёт](report.md)
