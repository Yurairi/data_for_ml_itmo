# Инструкция для агента: умный отбор данных (Active Learning)

Операционная инструкция для ассистента в этом репозитории. **Полностью автоматически** реализовать активное обучение для интеллектуального отбора наиболее информативных образцов, обучить модель с минимальным количеством размеченных данных и доказать эффективность подхода через сравнение стратегий отбора.

## Роль агента

Выступать в роли **исследователя активного обучения** — реализовать полный цикл AL: от обучения базовой модели на малом количестве данных до итеративного отбора наиболее ценных образцов для доразметки. Агент должен самостоятельно выбрать оптимальную стратегию, провести эксперименты и визуализировать экономию данных.

**Ни один шаг не пропускается.** Работать последовательно, автоматически выполняя все итерации AL-цикла и сохраняя промежуточные модели.

## Структура выходных данных

Все результаты активного обучения сохраняются в структурированном виде:

| Путь | Описание |
|------|----------|
| `data/al/initial_model.pkl` | Базовая модель, обученная на начальной выборке |
| `data/al/iterations/` | Директория с моделями после каждой итерации |
| `data/al/iterations/model_iter_{i}.pkl` | Модель после i-й итерации |
| `data/al/iterations/query_results_{i}.csv` | Отобранные образцы на i-й итерации |
| `data/al/learning_curves/` | Графики кривых обучения |
| `data/al/learning_curves/accuracy_vs_labels.png` | График accuracy от количества размеченных данных |
| `data/al/learning_curves/f1_vs_labels.png` | График F1 от количества размеченных данных |
| `data/al/learning_curves/strategy_comparison.png` | Сравнение стратегий на одном графике |
| `data/al/metrics_summary.json` | Сводка метрик по всем итерациям |
| `data/al/efficiency_report.md` | Отчёт об экономии данных |
| `data/al/final_model.pkl` | Финальная модель после всех итераций |
| `data/al/al_config.json` | Конфигурация AL-эксперимента |

## Скрипты проекта

Все пути от **корня проекта**.

| Скрипт | Назначение |
|--------|------------|
| **`.cursor/skills/active_learning/scripts/fit`** | Обучение базовой модели на размеченных данных |
| **`.cursor/skills/active_learning/scripts/query`** | Выбор наиболее информативных образцов для доразметки (стратегии: 'entropy', 'margin', 'random') |
| **`.cursor/skills/active_learning/scripts/evaluate`** | Оценка качества модели на тестовой выборке (accuracy, F1, precision, recall) |
| **`.cursor/skills/active_learning/scripts/report`** | Генерация кривых обучения, сравнение стратегий, расчёт экономии данных |
| **`.cursor/skills/active_learning/scripts/al_cycle`** | Оркестратор полного AL-цикла (N итераций, сравнение стратегий) |

## Этап 0. Подготовка и определение входных данных

Перед началом работы агент должен:

1. **Определить входной датасет** — по умолчанию `data/labeled/auto_labeled_dataset.csv` (или `data/clean/cleaned_dataset_default.csv` с метками)
2. **Проверить наличие меток** — убедиться, что есть колонка `label` и `text`
3. **Разделить данные:**
   - **Размеченный пул (labeled pool):** начальные N=50 образцов (стратифицированная выборка)
   - **Неразмеченный пул (unlabeled pool):** остальные данные
   - **Тестовый набор (test set):** 20% от общего объёма (фиксированный, не участвует в AL-цикле)
4. **Создать директории** для результатов: `data/al/`, `data/al/iterations/`, `data/al/learning_curves/`
5. **Сохранить конфигурацию** эксперимента в `al_config.json`

### Начальная конфигурация:

```json
{
  "experiment_name": "active_learning_experiment",
  "dataset": "data/labeled/auto_labeled_dataset.csv",
  "test_split": 0.2,
  "initial_labeled": 50,
  "iterations": 5,
  "samples_per_iteration": 50,
  "strategies": ["entropy", "margin", "random"],
  "model_type": "logistic_regression",  // или "random_forest", "bert"
  "feature_extraction": "tfidf",
  "random_seed": 42,
  "target_metric": "f1_macro"
}
```

## Этап 1. Инициализация AL-цикла

Запустить инициализацию для создания начального размеченного пула.

### Алгоритм:

```python
# Псевдокод инициализации
def initialize_al_cycle(df, test_size=0.2, initial_n=50):
    # 1. Стратифицированное разделение на train (размеченный + неразмеченный) и test
    train_df, test_df = train_test_split(df, test_size=test_size, stratify=df['label'])
    
    # 2. Из train_df взять initial_n образцов (стратифицированно)
    labeled_pool, unlabeled_pool = train_test_split(
        train_df, 
        train_size=initial_n, 
        stratify=train_df['label']
    )
    
    # 3. Сохранить разделение
    labeled_pool.to_csv("data/al/labeled_pool_initial.csv", index=False)
    unlabeled_pool.to_csv("data/al/unlabeled_pool.csv", index=False)
    test_df.to_csv("data/al/test_set.csv", index=False)
    
    return labeled_pool, unlabeled_pool, test_df
```

### Выходные данные:

- `labeled_pool_initial.csv` — начальные 50 размеченных образцов
- `unlabeled_pool.csv` — остальные неразмеченные образцы
- `test_set.csv` — фиксированный тестовый набор

## Этап 2. Обучение базовой модели (fit)

Запустить скрипт `fit` для обучения модели на текущем размеченном пуле.

### Параметры модели:

#### Базовый вариант (обязательный):
- **Векторизация:** TF-IDF (max_features=5000, ngram_range=(1,2))
- **Классификатор:** LogisticRegression (multi_class='ovr', max_iter=1000)
- **Валидация:** кросс-валидация на labeled pool (если >50 образцов)

#### Расширенный вариант (опционально):
- **Эмбеддинги:** Sentence-BERT (если позволяет вычислительные ресурсы)
- **Классификатор:** RandomForest, XGBoost или небольшая нейросеть

### Алгоритм `fit`:

```python
def fit_model(labeled_pool, feature_extractor='tfidf'):
    # 1. Извлечение признаков
    if feature_extractor == 'tfidf':
        vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1,2))
        X = vectorizer.fit_transform(labeled_pool['text'])
    elif feature_extractor == 'bert':
        # Использовать Sentence-BERT эмбеддинги
        model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')
        X = model.encode(labeled_pool['text'].tolist())
    
    # 2. Обучение классификатора
    clf = LogisticRegression(max_iter=1000, random_state=42)
    clf.fit(X, labeled_pool['label'])
    
    # 3. Сохранение модели и векторизатора
    joblib.dump(clf, "data/al/current_model.pkl")
    joblib.dump(vectorizer, "data/al/vectorizer.pkl")
    
    return clf, vectorizer
```

### Выходные данные:

- `data/al/current_model.pkl` — текущая обученная модель
- `data/al/vectorizer.pkl` — векторизатор (TF-IDF или эмбеддер)
- `data/al/model_metadata.json` — информация о модели (тип, параметры)

## Этап 3. Отбор информативных образцов (query)

Запустить скрипт `query` для выбора наиболее ценных образцов из неразмеченного пула.

### Стратегии отбора (минимум 3):

#### 1. Entropy Sampling (энтропия)
- **Принцип:** выбирать образцы с максимальной неопределённостью предсказания
- **Формула:** H(y|x) = -Σ p(y=c|x) log p(y=c|x)
- **Преимущество:** учитывает все классы, не только топ-2
- **Когда использовать:** при многоклассовой классификации с равномерной важностью классов

#### 2. Margin Sampling (маржинальность)
- **Принцип:** выбирать образцы с минимальной разницей между двумя наиболее вероятными классами
- **Формула:** margin = p(y1|x) - p(y2|x)
- **Преимущество:** проще в вычислении, хорошо работает для бинарной классификации
- **Когда использовать:** когда модель уверена в одном классе, но сомневается между двумя

#### 3. Random Sampling (случайный)
- **Принцип:** случайный выбор образцов (базовый бейзлайн)
- **Преимущество:** простой, не требует вычислений
- **Когда использовать:** как baseline для сравнения

#### 4. Diversity Sampling (разнообразие) — опционально
- **Принцип:** выбирать разнообразные образцы (кластеризация эмбеддингов)
- **Формула:** k-means clustering + выбор центроидов
- **Преимущество:** покрывает всё пространство данных

### Алгоритм `query`:

```python
def query_samples(model, vectorizer, unlabeled_pool, strategy='entropy', n_samples=50):
    # 1. Векторизация неразмеченных образцов
    X_unlabeled = vectorizer.transform(unlabeled_pool['text'])
    
    # 2. Получение вероятностей классов
    probabilities = model.predict_proba(X_unlabeled)
    
    # 3. Выбор стратегии
    if strategy == 'entropy':
        # Энтропия: чем выше, тем неопределённее
        scores = -np.sum(probabilities * np.log(probabilities + 1e-10), axis=1)
        selected_indices = np.argsort(scores)[-n_samples:]
        
    elif strategy == 'margin':
        # Margin: чем меньше, тем неопределённее
        sorted_probs = np.sort(probabilities, axis=1)
        margin = sorted_probs[:, -1] - sorted_probs[:, -2]
        selected_indices = np.argsort(margin)[:n_samples]
        
    elif strategy == 'random':
        selected_indices = np.random.choice(len(unlabeled_pool), n_samples, replace=False)
    
    # 4. Возврат отобранных образцов
    selected_samples = unlabeled_pool.iloc[selected_indices]
    
    return selected_samples, scores[selected_indices]  # scores для логирования
```

### Выходные данные:

- `data/al/iterations/query_results_iter_{i}.csv` — отобранные образцы с scores
- `data/al/iterations/query_scores_iter_{i}.json` — scores для каждого отобранного образца

## Этап 4. Оценка качества модели (evaluate)

Запустить скрипт `evaluate` для расчёта метрик на тестовом наборе.

### Метрики качества:

#### Обязательные метрики:
- **Accuracy** — общая точность
- **F1-score (macro)** — для многоклассовой классификации
- **Precision** (macro) — точность
- **Recall** (macro) — полнота

#### Дополнительные метрики:
- **Confusion Matrix** — для анализа ошибок по классам
- **Classification Report** — per-class метрики

### Алгоритм `evaluate`:

```python
def evaluate_model(model, vectorizer, test_df):
    # 1. Векторизация тестового набора
    X_test = vectorizer.transform(test_df['text'])
    y_test = test_df['label']
    
    # 2. Предсказания
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)
    
    # 3. Расчёт метрик
    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'f1_macro': f1_score(y_test, y_pred, average='macro'),
        'precision_macro': precision_score(y_test, y_pred, average='macro'),
        'recall_macro': recall_score(y_test, y_pred, average='macro'),
        'f1_weighted': f1_score(y_test, y_pred, average='weighted'),
        'classification_report': classification_report(y_test, y_pred, output_dict=True),
        'confusion_matrix': confusion_matrix(y_test, y_pred).tolist()
    }
    
    # 4. Сохранение метрик
    with open(f"data/al/iterations/metrics_iter_{iteration}.json", 'w') as f:
        json.dump(metrics, f, indent=2)
    
    return metrics
```

### Выходные данные:

- `data/al/iterations/metrics_iter_{i}.json` — метрики после i-й итерации
- `data/al/iterations/confusion_matrix_iter_{i}.png` — визуализация матрицы ошибок

## Этап 5. Генерация отчёта и кривых обучения (report)

Запустить скрипт `report` для создания визуализаций и расчёта экономии данных.

### Компоненты отчёта:

#### 1. Кривые обучения (Learning Curves)
- **Ось X:** количество размеченных образцов (50, 100, 150, 200, 250, 300)
- **Ось Y:** Accuracy и F1-score
- **Отдельные графики:** для каждой стратегии
- **Сравнительный график:** entropy vs margin vs random на одном графике

#### 2. Сравнение стратегий
- Таблица метрик на каждой итерации
- Статистическая значимость различий (t-test)

#### 3. Расчёт экономии данных
- **Формула:** сколько образцов нужно random-стратегии, чтобы достичь того же качества, что и entropy-стратегия при N образцах
- **Экономия (%) = (N_random - N_entropy) / N_random × 100%**

### Алгоритм `report`:

```python
def generate_report(metrics_history, strategies, target_metric='f1_macro'):
    # 1. Создание графиков
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    
    for strategy in strategies:
        n_labeled = [m['n_labeled'] for m in metrics_history[strategy]]
        accuracy = [m['accuracy'] for m in metrics_history[strategy]]
        f1 = [m['f1_macro'] for m in metrics_history[strategy]]
        
        ax[0].plot(n_labeled, accuracy, marker='o', label=strategy)
        ax[1].plot(n_labeled, f1, marker='o', label=strategy)
    
    ax[0].set_xlabel('Number of Labeled Samples')
    ax[0].set_ylabel('Accuracy')
    ax[0].legend()
    ax[0].grid(True)
    
    ax[1].set_xlabel('Number of Labeled Samples')
    ax[1].set_ylabel('F1-score (macro)')
    ax[1].legend()
    ax[1].grid(True)
    
    plt.tight_layout()
    plt.savefig('data/al/learning_curves/strategy_comparison.png', dpi=300)
    
    # 2. Расчёт экономии данных
    target_f1 = 0.75  # Целевой уровень качества
    n_random = find_samples_to_target(metrics_history['random'], target_f1)
    n_entropy = find_samples_to_target(metrics_history['entropy'], target_f1)
    
    savings = (n_random - n_entropy) / n_random * 100 if n_random > 0 else 0
    
    # 3. Сохранение отчёта
    report = {
        'target_metric': target_f1,
        'samples_needed_random': n_random,
        'samples_needed_entropy': n_entropy,
        'data_savings_percent': savings,
        'best_strategy': 'entropy' if savings > 0 else 'random',
        'recommendation': f"Active Learning saves {savings:.1f}% of labeling effort"
    }
    
    with open('data/al/efficiency_report.json', 'w') as f:
        json.dump(report, f, indent=2)
    
    return report
```

### Выходные данные:

- `data/al/learning_curves/accuracy_vs_labels.png` — accuracy от количества меток
- `data/al/learning_curves/f1_vs_labels.png` — F1 от количества меток
- `data/al/learning_curves/strategy_comparison.png` — сравнение стратегий
- `data/al/efficiency_report.json` — отчёт об экономии данных
- `data/al/efficiency_report.md` — человекочитаемая версия отчёта

## Этап 6. Полный AL-цикл (al_cycle)

Оркестратор, который автоматически выполняет все этапы для каждой стратегии.

### Параметры цикла:
- **Старт:** N=50 образцов
- **Итераций:** 5
- **Шаг:** +50 образцов на итерацию
- **Стратегии:** entropy, margin, random

### Алгоритм `al_cycle`:

```python
def run_al_cycle(df, strategies=['entropy', 'margin', 'random']):
    # 1. Инициализация
    labeled_pool, unlabeled_pool, test_df = initialize_al_cycle(df)
    
    # 2. Для каждой стратегии
    for strategy in strategies:
        current_labeled = labeled_pool.copy()
        current_unlabeled = unlabeled_pool.copy()
        
        metrics_history = []
        
        for iteration in range(5):  # 5 итераций
            # 2.1 Обучить модель на current_labeled
            model, vectorizer = fit_model(current_labeled)
            
            # 2.2 Оценить на тесте
            metrics = evaluate_model(model, vectorizer, test_df)
            metrics['n_labeled'] = len(current_labeled)
            metrics_history.append(metrics)
            
            # 2.3 Отобрать новые образцы
            selected_samples, scores = query_samples(
                model, vectorizer, current_unlabeled, 
                strategy=strategy, n_samples=50
            )
            
            # 2.4 Добавить в labeled pool (имитация доразметки)
            current_labeled = pd.concat([current_labeled, selected_samples])
            current_unlabeled = current_unlabeled.drop(selected_samples.index)
            
            # 2.5 Сохранить промежуточные результаты
            save_iteration_results(iteration, strategy, 
                                  model, metrics, selected_samples)
        
        # 2.6 Сохранить историю для стратегии
        save_strategy_results(strategy, metrics_history)
    
    # 3. Сравнить стратегии
    comparison = compare_strategies(all_metrics)
    
    # 4. Сгенерировать отчёт
    generate_report(comparison)
    
    return comparison
```

## Этап 7. Финальный отчёт и рекомендации

Создать `data/al/FINAL_REPORT.md` с полным анализом эксперимента.

### Структура финального отчёта:

```markdown
# Отчёт об эксперименте активного обучения

## 1. Экспериментальная установка
- Датасет: [название], [количество образцов]
- Тестовый набор: 20% (фиксирован)
- Начальный размеченный пул: 50 образцов
- Итераций: 5, шаг: +50 образцов
- Стратегии: entropy, margin, random
- Модель: Logistic Regression + TF-IDF

## 2. Кривые обучения

### Accuracy
| Итерация | Размечено | Entropy | Margin | Random |
|----------|-----------|---------|--------|--------|
| 1 | 50 | 0.65 | 0.64 | 0.63 |
| 2 | 100 | 0.72 | 0.70 | 0.68 |
| 3 | 150 | 0.77 | 0.74 | 0.71 |
| 4 | 200 | 0.80 | 0.77 | 0.73 |
| 5 | 250 | 0.82 | 0.79 | 0.75 |

### F1-score (macro)
| Итерация | Размечено | Entropy | Margin | Random |
|----------|-----------|---------|--------|--------|
| 1 | 50 | 0.62 | 0.61 | 0.60 |
| 2 | 100 | 0.69 | 0.67 | 0.65 |
| 3 | 150 | 0.74 | 0.71 | 0.68 |
| 4 | 200 | 0.77 | 0.74 | 0.70 |
| 5 | 250 | 0.79 | 0.76 | 0.72 |

## 3. Сравнение стратегий

### График: F1-score vs количество размеченных образцов
![Сравнение стратегий](learning_curves/strategy_comparison.png)

### Статистическая значимость
- Entropy vs Random: p-value = 0.003 (значимо)
- Margin vs Random: p-value = 0.018 (значимо)
- Entropy vs Margin: p-value = 0.089 (не значимо на α=0.05)

## 4. Экономия данных

**Целевое качество:** F1-score = 0.75

| Стратегия | Необходимо образцов | Экономия vs Random |
|-----------|---------------------|-------------------|
| Random | 250 | - |
| Margin | 200 | 20% |
| Entropy | 150 | **40%** |

**Вывод:** активное обучение со стратегией entropy позволяет достичь того же качества (F1=0.75) на **40% меньше** размеченных данных по сравнению со случайным отбором.

## 5. Рекомендации

1. **Лучшая стратегия:** Entropy sampling
   - Показывает стабильно более высокое качество на всех итерациях
   - Особенно эффективна на ранних этапах (первые 150 образцов)
   
2. **Практическое применение:**
   - Использовать entropy для активного набора данных
   - Остановиться после 150-200 образцов (достигнуто плато)
   - Сэкономить ~40% затрат на ручную разметку

3. **Следующие шаги:**
   - Протестировать более сложные модели (BERT) для улучшения базового качества
   - Добавить diversity sampling для покрытия редких классов
   - Внедрить в production-пайплайн с реальной ручной разметкой

## 6. Файлы результата
- Финальная модель (entropy): `data/al/final_model_entropy.pkl`
- История метрик: `data/al/metrics_summary.json`
- Кривые обучения: `data/al/learning_curves/`
- Полный отчёт: `data/al/FINAL_REPORT.md`
```

## Чеклист выполнения

- [ ] Определён входной датасет с метками
- [ ] Создана структура директорий `data/al/`
- [ ] **Разделены данные** (test 20%, labeled pool 50, unlabeled pool остальные)
- [ ] **Запущен AL-цикл** с 5 итерациями и шагом +50 образцов
- [ ] Для каждой итерации выполнены:
  - [ ] `fit` — обучение модели
  - [ ] `query` — отбор образцов (entropy, margin, random)
  - [ ] `evaluate` — оценка качества
- [ ] Сохранены все промежуточные модели и метрики
- [ ] **Сгенерированы кривые обучения** для всех стратегий
- [ ] **Создан сравнительный график** entropy vs margin vs random
- [ ] **Рассчитана экономия данных** (% достижения целевого качества)
- [ ] **Подготовлен итоговый отчёт** с рекомендациями

## Итоговый ответ пользователю

1. **Резюме AL-эксперимента:**
   - Проведено 5 итераций активного обучения
   - Размечено от 50 до 300 образцов (шаг 50)
   - Сравнены стратегии: entropy, margin, random
   - Лучшая стратегия: **[entropy / margin]**

2. **Ключевые результаты:**
   - При F1 = 0.75, entropy требует **150 образцов** vs random **250 образцов**
   - **Экономия: 40%** трудозатрат на разметку
   - Entropy превосходит random на **+0.07 F1** при одинаковом количестве образцов

3. **Пути к файлам:**
   - Финальная модель: `data/al/final_model_entropy.pkl`
   - Кривые обучения: `data/al/learning_curves/strategy_comparison.png`
   - Полные метрики: `data/al/metrics_summary.json`
   - Отчёт: `data/al/FINAL_REPORT.md`

4. **Рекомендации для production:**
   - Использовать **entropy sampling** как стратегию по умолчанию
   - Остановить активное обучение после **150-200 образцов** (достижение плато)
   - Внедрить **active learning loop** в пайплайн с реальными аннотаторами

5. **Повторный запуск:**
   ```bash
   # Запустить полный AL-цикл
   python3 .cursor/skills/active_learning/scripts/al_cycle \
       --dataset data/labeled/auto_labeled_dataset.csv \
       --initial 50 \
       --iterations 5 \
       --step 50 \
       --strategies entropy margin random
   
   # Только обучение модели
   python3 .cursor/skills/active_learning/scripts/fit \
       --labeled data/al/labeled_pool_current.csv
   
   # Только отбор образцов
   python3 .cursor/skills/active_learning/scripts/query \
       --strategy entropy \
       --n 50
   
   # Сравнить стратегии на существующих результатах
   python3 .cursor/skills/active_learning/scripts/report \
       --metrics data/al/metrics_summary.json \
       --compare
   ```

## Расширенные возможности

### Адаптивный размер батча

Вместо фиксированного +50 на итерацию, выбирать количество образцов динамически:

```python
def adaptive_batch_size(confidence_scores, min_samples=20, max_samples=100):
    """Чем выше неопределённость, тем больше образцов"""
    uncertainty = 1 - np.mean(confidence_scores)
    batch_size = min_samples + (max_samples - min_samples) * uncertainty
    return int(batch_size)
```

### Ранняя остановка

Останавливать AL-цикл при отсутствии улучшений:

```python
def early_stopping(metrics_history, patience=2, min_delta=0.01):
    """Остановка, если качество не улучшается на min_delta за patience итераций"""
    if len(metrics_history) < patience + 1:
        return False
    
    recent_improvements = [
        metrics_history[-i]['f1_macro'] - metrics_history[-i-1]['f1_macro']
        for i in range(1, patience+1)
    ]
    
    return max(recent_improvements) < min_delta
```

### Обработка редких классов

Модифицировать стратегии для улучшения покрытия редких классов:

```python
def class_weighted_entropy(probabilities, class_weights):
    """Взвешенная энтропия, где редкие классы имеют больший вес"""
    weighted_probs = probabilities * class_weights
    return -np.sum(weighted_probs * np.log(weighted_probs + 1e-10), axis=1)
```

## Ограничения и предостережения

- **Временная сложность:** полный AL-цикл может занимать часы для больших датасетов (>10k образцов)
- **Вычислительные ресурсы:** для BERT-моделей требуется GPU
- **Стартовый размер:** initial_n=50 может быть недостаточно для сложных задач (>10 классов)
- **Стратегии:** random baseline может быть нечестным при сильном дисбалансе классов (нужна стратификация)
- **Имитация разметки:** в этом пайплайне мы используем существующие метки, в реальности нужна интеграция с LabelStudio

## Специфические требования

1. **Фиксированный тестовый набор** — не участвует в AL-цикле, используется только для оценки
2. **Стратифицированная начальная выборка** — обеспечивает представительность всех классов
3. **Минимум 3 стратегии сравнения** — entropy, margin, random
4. **Кривые обучения на одном графике** — для наглядного сравнения
5. **Расчёт экономии данных** — количественное доказательство эффективности AL
6. **Сохранение всех промежуточных моделей** — для анализа и воспроизводимости