# 🏗️ Архитектура EVELODON

## Обзор

EVELODON - это полноценная языковая модель на базе Transformer архитектуры, полностью реализованная на JavaScript без использования внешних ML библиотек.

## Структура проекта

```
evelodon-ai/
├── src/
│   ├── math/                 # Математическое ядро
│   │   ├── tensor.js         # Класс Tensor и операции
│   │   ├── activations.js    # Функции активации
│   │   └── initializers.js   # Инициализация весов
│   │
│   ├── tokenizer/            # Токенизация
│   │   ├── tokenizer.js      # Токенизатор (BPE-подобный)
│   │   └── embeddings.js     # Embeddings и Positional Encoding
│   │
│   ├── model/                # Нейронная сеть
│   │   ├── attention.js      # Self-Attention и Multi-Head Attention
│   │   ├── feedforward.js    # Feed-Forward и Layer Norm
│   │   ├── transformer.js    # Transformer Block
│   │   └── evelodon.js       # Основная модель
│   │
│   ├── training/             # Обучение
│   │   ├── optimizer.js      # Оптимизаторы (SGD, Adam, AdamW)
│   │   └── trainer.js        # Система обучения
│   │
│   └── api/                  # API
│       └── evelodon-api.js   # Высокоуровневый интерфейс
│
├── examples/                 # Примеры использования
├── models/                   # Сохранённые модели
├── index.js                  # Точка входа
├── package.json
└── README.md
```

## Компоненты

### 1. Математическое ядро (src/math/)

#### Tensor (tensor.js)
Базовый класс для работы с многомерными массивами (тензорами).

**Основные возможности:**
- Создание тензоров любой размерности
- Операции индексирования (get/set)
- Изменение формы (reshape)
- Преобразование в/из многомерных массивов

**Пример:**
```javascript
const tensor = new Tensor([[1, 2], [3, 4]]);
console.log(tensor.shape); // [2, 2]
console.log(tensor.get(0, 1)); // 2
```

#### TensorOps (tensor.js)
Статический класс с математическими операциями над тензорами.

**Операции:**
- Арифметические: add, subtract, multiply, divide
- Матричные: matmul (умножение), transpose
- Агрегирующие: sum, mean, max, min
- Утилиты: concat, map

**Пример:**
```javascript
const a = new Tensor([[1, 2], [3, 4]]);
const b = new Tensor([[5, 6], [7, 8]]);
const c = TensorOps.matmul(a, b);
```

#### Activations (activations.js)
Функции активации для нейронных сетей.

**Функции:**
- **ReLU** - f(x) = max(0, x)
- **GELU** - используется в GPT
- **Sigmoid** - f(x) = 1/(1 + e^(-x))
- **Tanh** - гиперболический тангенс
- **Softmax** - нормализация в вероятности
- **Layer Norm** - нормализация слоя
- **Dropout** - случайное обнуление (регуляризация)

#### Initializers (initializers.js)
Методы инициализации весов нейронной сети.

**Методы:**
- **Xavier/Glorot** - для tanh/sigmoid
- **He** - для ReLU
- **Random Normal** - нормальное распределение
- **Random Uniform** - равномерное распределение
- **Zeros/Ones** - нули/единицы

### 2. Токенизация (src/tokenizer/)

#### Tokenizer (tokenizer.js)
Преобразование текста в последовательности чисел.

**Возможности:**
- Токенизация по словам и знакам препинания
- Построение словаря из корпуса текстов
- Кодирование текста в ID токенов
- Декодирование ID обратно в текст
- Специальные токены: PAD, UNK, BOS, EOS, MASK
- Паддинг последовательностей

**Пример:**
```javascript
const tokenizer = new Tokenizer();
tokenizer.fit(['Привет мир', 'Как дела']);
const ids = tokenizer.encode('Привет'); // [0, 3, 1]
const text = tokenizer.decode(ids); // 'Привет'
```

#### Embeddings (embeddings.js)
Преобразование токенов в векторы.

**Компоненты:**
- **Embeddings** - матрица [vocabSize × embeddingDim]
- **PositionalEncoding** - кодирование позиции токена в последовательности

**Почему важно:**
Embeddings позволяют представить дискретные токены в непрерывном векторном пространстве, где похожие слова находятся близко друг к другу.

### 3. Модель (src/model/)

#### Self-Attention (attention.js)
Механизм внимания - ключевой компонент Transformer.

**Как работает:**
1. Проецируем входные данные в Query, Key, Value
2. Вычисляем attention scores: Q × K^T / sqrt(d_k)
3. Применяем softmax для получения весов
4. Взвешиваем Value с помощью весов

**Формула:**
```
Attention(Q, K, V) = softmax(Q × K^T / sqrt(d_k)) × V
```

#### Multi-Head Attention (attention.js)
Использует несколько attention heads параллельно.

**Преимущества:**
- Модель может фокусироваться на разных аспектах
- Повышает выразительность модели
- Параллелизуется эффективно

#### Feed-Forward Network (feedforward.js)
Полносвязная сеть в каждом Transformer блоке.

**Структура:**
```
Input → Linear(d_model → d_ff) → GELU → Linear(d_ff → d_model) → Output
```

**Параметры:**
- d_model: размер embeddings (например, 256)
- d_ff: скрытая размерность (обычно 4 × d_model)

#### Layer Normalization (feedforward.js)
Нормализация для стабилизации обучения.

**Формула:**
```
LayerNorm(x) = γ × (x - μ) / sqrt(σ² + ε) + β
```

где μ - среднее, σ² - дисперсия, γ и β - обучаемые параметры.

#### Transformer Block (transformer.js)
Полный блок трансформера.

**Структура:**
```
Input
  ↓
LayerNorm → Multi-Head Attention → Residual
  ↓
LayerNorm → Feed-Forward → Residual
  ↓
Output
```

**Residual connections** помогают избежать проблемы исчезающих градиентов.

#### EvelodonModel (evelodon.js)
Полная языковая модель.

**Архитектура:**
```
Token IDs
  ↓
Embeddings
  ↓
+ Positional Encoding
  ↓
Transformer Block 1
  ↓
Transformer Block 2
  ↓
...
  ↓
Transformer Block N
  ↓
Layer Norm
  ↓
LM Head (Linear)
  ↓
Logits (вероятности следующего токена)
```

**Ключевые методы:**
- `forward()` - прямой проход
- `generate()` - генерация текста
- `computeLoss()` - вычисление loss

### 4. Обучение (src/training/)

#### Оптимизаторы (optimizer.js)

**SGD (Stochastic Gradient Descent)**
```
w = w - lr × ∇w
```
С momentum:
```
v = β × v + lr × ∇w
w = w - v
```

**Adam (Adaptive Moment Estimation)**
Объединяет momentum и RMSprop:
```
m = β₁ × m + (1 - β₁) × ∇w
v = β₂ × v + (1 - β₂) × ∇w²
m̂ = m / (1 - β₁^t)
v̂ = v / (1 - β₂^t)
w = w - lr × m̂ / (sqrt(v̂) + ε)
```

**AdamW**
Adam + weight decay (регуляризация):
```
w = w × (1 - lr × λ) - lr × ∇w
```

#### Trainer (trainer.js)
Управляет процессом обучения.

**Возможности:**
- Обучение на батчах
- Обучение на эпохах
- Отслеживание loss
- Периодическая генерация примеров
- Перемешивание данных

### 5. API (src/api/)

#### EvelodonAPI (evelodon-api.js)
Высокоуровневый интерфейс для работы с моделью.

**Основные методы:**

1. **initialize()** - создание новой модели
2. **train(texts, options)** - обучение
3. **generate(prompt, options)** - генерация текста
4. **chat(message, options)** - чат с моделью
5. **save(path)** - сохранение модели
6. **load(path)** - загрузка модели

## Поток данных

### Обучение
```
Тексты
  ↓
Tokenizer.fit() → Построение словаря
  ↓
Tokenizer.encode() → Преобразование в ID
  ↓
Trainer.train() → Обучение модели
  ↓
  Loop по эпохам:
    ↓
    Loop по батчам:
      ↓
      Model.computeLoss() → Вычисление ошибки
      ↓
      Optimizer.step() → Обновление весов
  ↓
Model.save() → Сохранение
```

### Генерация
```
Промпт (текст)
  ↓
Tokenizer.encode() → [token_ids]
  ↓
Model.generate():
  ↓
  Loop (max_length раз):
    ↓
    Model.forward() → Логиты
    ↓
    Temperature scaling
    ↓
    Top-K filtering
    ↓
    Softmax → Вероятности
    ↓
    Sampling → Выбор токена
    ↓
    Добавление к последовательности
  ↓
Tokenizer.decode() → Текст
```

## Оптимизация производительности

### Текущая реализация
- Чистый JavaScript (нативные массивы)
- Простые циклы для операций
- Подходит для обучения и небольших моделей

### Возможные улучшения
1. **WebAssembly** - ускорение вычислений
2. **Web Workers** - параллелизация
3. **GPU (WebGL/WebGPU)** - матричные операции на GPU
4. **Typed Arrays** - эффективная работа с памятью
5. **Batch операции** - векторизация

## Масштабируемость

### Размеры моделей

**Tiny (для быстрых экспериментов)**
```javascript
{
  vocabSize: 1000,
  embeddingDim: 64,
  numLayers: 2,
  numHeads: 2,
  hiddenDim: 256
}
// ~1M параметров
```

**Small (для обучения на малых данных)**
```javascript
{
  vocabSize: 5000,
  embeddingDim: 128,
  numLayers: 4,
  numHeads: 4,
  hiddenDim: 512
}
// ~5M параметров
```

**Medium (рекомендуется)**
```javascript
{
  vocabSize: 10000,
  embeddingDim: 256,
  numLayers: 6,
  numHeads: 8,
  hiddenDim: 1024
}
// ~25M параметров
```

**Large (требует много ресурсов)**
```javascript
{
  vocabSize: 50000,
  embeddingDim: 512,
  numLayers: 12,
  numHeads: 16,
  hiddenDim: 2048
}
// ~100M+ параметров
```

## Сравнение с другими моделями

| Модель | Параметры | Слои | Attention Heads |
|--------|-----------|------|-----------------|
| GPT-2 Small | 117M | 12 | 12 |
| GPT-2 Medium | 345M | 24 | 16 |
| GPT-3 | 175B | 96 | 96 |
| EVELODON Medium | ~25M | 6 | 8 |

EVELODON - это образовательная реализация, показывающая принципы работы современных LLM моделей.

## Ограничения

1. **Производительность** - JavaScript медленнее чем C++/CUDA
2. **Память** - Node.js имеет ограничения на heap
3. **Backpropagation** - упрощённая реализация
4. **Обучение** - требует много времени для больших моделей

## Будущие улучшения

- [ ] Полный backpropagation через все слои
- [ ] GPU ускорение через WebGPU
- [ ] Распределённое обучение
- [ ] Квантизация модели
- [ ] Дистилляция знаний
- [ ] Fine-tuning на специфических задачах
- [ ] Расширенные токенизаторы (BPE, WordPiece)

## Заключение

EVELODON демонстрирует, что можно создать полноценную языковую модель на JavaScript с нуля. Это отличная база для изучения принципов работы современных LLM и экспериментов с архитектурой.
