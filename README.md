# 🤖 EVELODON - Языковая модель ИИ с нуля

**EVELODON** - это полностью собственная реализация языковой модели (LLM) на JavaScript, созданная с нуля без использования сторонних библиотек машинного обучения.

## 🌟 Особенности

- ✅ **Полностью на JavaScript** - никаких зависимостей от PyTorch, TensorFlow и других ML библиотек
- ✅ **Transformer архитектура** - современная архитектура как в GPT, используя Self-Attention и Multi-Head Attention
- ✅ **Собственная реализация** - все компоненты написаны с нуля: тензоры, матричные операции, backpropagation
- ✅ **Легко интегрируется** - простой API для использования в любых проектах
- ✅ **Обучаемая модель** - возможность обучения на собственных данных
- ✅ **Модульная структура** - легко расширяемая и настраиваемая архитектура

## 🏗️ Архитектура

EVELODON состоит из следующих компонентов:

### 1. Математическое ядро
- **Tensor** - многомерные массивы с операциями (сложение, умножение, транспонирование)
- **TensorOps** - матричное умножение, операции с тензорами
- **Activations** - функции активации (ReLU, GELU, Softmax, Tanh)
- **Initializers** - инициализация весов (Xavier, He, Random Normal)

### 2. Токенизация
- **Tokenizer** - преобразование текста в числовые последовательности
- **Embeddings** - векторные представления токенов
- **Positional Encoding** - кодирование позиций в последовательности

### 3. Transformer модель
- **Self-Attention** - механизм внимания
- **Multi-Head Attention** - множественные головы внимания
- **Feed-Forward** - полносвязные слои
- **Layer Normalization** - нормализация слоев
- **Transformer Block** - полный блок трансформера с residual connections

### 4. Обучение
- **Оптимизаторы** - SGD, Adam, AdamW
- **Trainer** - система обучения с батчами и эпохами
- **Loss функции** - Cross-Entropy Loss

### 5. API
- **EvelodonAPI** - высокоуровневый интерфейс для работы с моделью
- Методы для обучения, генерации, чата
- Сохранение и загрузка моделей

## 📦 Установка

```bash
# Клонируйте репозиторий
git clone https://github.com/your-username/evelodon-ai.git
cd evelodon-ai

# Установите зависимости (только Node.js, без ML библиотек)
npm install
```

## 🚀 Быстрый старт

### Простой пример использования

```javascript
import { EvelodonAPI } from './index.js';

// Создание и инициализация модели
const ai = new EvelodonAPI({
  vocabSize: 5000,
  embeddingDim: 256,
  numLayers: 4,
  numHeads: 8,
  hiddenDim: 1024
});

ai.initialize();

// Обучение на данных
const texts = [
  'Привет, как дела?',
  'Что такое искусственный интеллект?',
  'JavaScript - отличный язык программирования',
  'Машинное обучение это интересно'
];

await ai.train(texts, {
  epochs: 5,
  batchSize: 2
});

// Генерация текста
const response = ai.generate('Привет', {
  maxLength: 30,
  temperature: 0.8
});

console.log('Ответ:', response);

// Сохранение модели
await ai.save('./my-model');
```

### Загрузка обученной модели

```javascript
import { EvelodonAPI } from './index.js';

const ai = new EvelodonAPI();
await ai.load('./my-model');

// Используйте модель
const response = ai.generate('Расскажи мне про', {
  maxLength: 50
});
```

### Интерактивный чат

```javascript
import { EvelodonAPI } from './index.js';

const ai = new EvelodonAPI();
ai.initialize();

// Обучите модель на ваших данных
// ...

// Запустите интерактивный чат
await ai.startInteractiveChat();
```

## 📚 Примеры

### Пример 1: Обучение на диалогах

```javascript
import { EvelodonAPI } from './index.js';

const ai = new EvelodonAPI({
  vocabSize: 10000,
  embeddingDim: 256,
  numLayers: 6,
  numHeads: 8
});

ai.initialize();

const dialogues = [
  'Привет! Как тебя зовут? Меня зовут EVELODON.',
  'Что ты умеешь делать? Я могу общаться и генерировать текст.',
  'Расскажи анекдот! Встречаются программист и баг...'
];

await ai.train(dialogues, {
  epochs: 20,
  batchSize: 4
});

await ai.save('./chat-model');
```

### Пример 2: Генерация с разными параметрами

```javascript
// Более творческая генерация (высокая температура)
const creative = ai.generate('Однажды', {
  maxLength: 50,
  temperature: 1.2,  // Больше случайности
  topK: 50
});

// Более предсказуемая генерация (низкая температура)
const predictable = ai.generate('Однажды', {
  maxLength: 50,
  temperature: 0.5,  // Меньше случайности
  topK: 10
});
```

## 🔧 Конфигурация модели

```javascript
const config = {
  vocabSize: 10000,      // Размер словаря
  embeddingDim: 256,     // Размер векторов embeddings
  numLayers: 6,          // Количество Transformer слоев
  numHeads: 8,           // Количество attention heads
  hiddenDim: 1024,       // Размер скрытого слоя
  maxSeqLen: 512,        // Максимальная длина последовательности
  dropout: 0.1,          // Dropout rate
  modelPath: './models'  // Путь для сохранения
};

const ai = new EvelodonAPI(config);
```

## 🧠 Как это работает

1. **Токенизация** - текст преобразуется в последовательность чисел (токенов)
2. **Embeddings** - каждый токен превращается в вектор
3. **Positional Encoding** - добавляется информация о позиции токена
4. **Transformer Layers** - последовательность проходит через слои с механизмом внимания
5. **Output Head** - преобразование в вероятности следующего токена
6. **Sampling** - выбор следующего токена на основе вероятностей

## 🎯 Применение

- 💬 **Чат-боты** - создание разговорных агентов
- ✍️ **Генерация текста** - написание статей, историй
- 🔄 **Дополнение текста** - автозаполнение
- 🌐 **Переводчики** - машинный перевод (с дообучением)
- 📝 **Ассистенты** - помощники для различных задач

## 📊 Производительность

**Размер модели:**
- Маленькая: ~5M параметров (embeddingDim: 128, numLayers: 3)
- Средняя: ~25M параметров (embeddingDim: 256, numLayers: 6)
- Большая: ~100M параметров (embeddingDim: 512, numLayers: 12)

**Примечание:** Это учебная реализация. Для production использования рекомендуются оптимизированные библиотеки.

## 🔌 Интеграция

### В веб-приложение (Frontend)

```javascript
// В браузере (с бандлером типа Webpack/Vite)
import EvelodonAPI from 'evelodon-ai';

const ai = new EvelodonAPI();
await ai.load('/models/my-model');

document.getElementById('submit').onclick = async () => {
  const input = document.getElementById('input').value;
  const response = ai.generate(input);
  document.getElementById('output').innerText = response;
};
```

### В Node.js приложение (Backend)

```javascript
import express from 'express';
import { EvelodonAPI } from 'evelodon-ai';

const app = express();
const ai = new EvelodonAPI();

await ai.load('./models/chat-model');

app.post('/chat', async (req, res) => {
  const { message } = req.body;
  const response = ai.generate(message);
  res.json({ response });
});

app.listen(3000);
```

### Как пакет npm

```javascript
// В вашем проекте
import { EvelodonAPI, EvelodonModel, Tokenizer } from 'evelodon-ai';

// Используйте компоненты по отдельности
const tokenizer = new Tokenizer();
const model = new EvelodonModel({ vocabSize: 5000 });
```

## 🧪 Тестирование

```bash
# Запуск тестов
npm test

# Запуск примера обучения
npm run train

# Запуск чата
npm run chat
```

## 📖 Документация API

### EvelodonAPI

#### `initialize()`
Инициализирует новую модель с заданной конфигурацией.

#### `train(texts, options)`
Обучает модель на массиве текстов.
- `texts` - массив строк для обучения
- `options.epochs` - количество эпох (default: 10)
- `options.batchSize` - размер батча (default: 8)

#### `generate(prompt, options)`
Генерирует текст на основе промпта.
- `prompt` - начальный текст
- `options.maxLength` - максимальная длина (default: 50)
- `options.temperature` - температура сэмплирования (default: 0.8)
- `options.topK` - top-K фильтрация (default: 40)

#### `chat(message, options)`
Отправляет сообщение модели и получает ответ.

#### `save(path)`
Сохраняет модель в указанную директорию.

#### `load(path)`
Загружает модель из директории.

## 🤝 Вклад в проект

Мы приветствуем вклад в развитие EVELODON! 

## 📝 Лицензия

MIT License - свободно используйте в своих проектах!

## 🔗 Ссылки

- GitHub: https://github.com/your-username/evelodon-ai
- Документация: https://evelodon.ai/docs
- Примеры: https://evelodon.ai/examples

## 💡 Особенности реализации

- **Без зависимостей от ML библиотек** - всё написано на чистом JavaScript
- **Образовательная цель** - код структурирован для понимания принципов работы
- **Расширяемость** - легко добавлять новые функции и улучшения
- **Прозрачность** - весь код открыт и понятен

## 🎓 Обучающие материалы

В проекте представлены:
- Комментарии в коде
- Примеры использования
- Пошаговые туториалы (в папке `/examples`)

---

**Создано с ❤️ командой EVELODON**

*EVELODON - настоящий ИИ, созданный с нуля на JavaScript!*
