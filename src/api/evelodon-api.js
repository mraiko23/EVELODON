import { EvelodonModel } from '../model/evelodon.js';
import { Tokenizer } from '../tokenizer/tokenizer.js';
import { Trainer } from '../training/trainer.js';
import { Adam } from '../training/optimizer.js';
import fs from 'fs';
import path from 'path';

/**
 * EVELODON API
 * Главный интерфейс для взаимодействия с моделью
 */
export class EvelodonAPI {
  constructor(config = {}) {
    this.config = {
      modelPath: config.modelPath || './models/evelodon',
      vocabSize: config.vocabSize || 10000,
      embeddingDim: config.embeddingDim || 256,
      numLayers: config.numLayers || 6,
      numHeads: config.numHeads || 8,
      hiddenDim: config.hiddenDim || 1024,
      maxSeqLen: config.maxSeqLen || 512,
      dropout: config.dropout || 0.1,
      ...config
    };

    this.model = null;
    this.tokenizer = null;
    this.trainer = null;
  }

  /**
   * Инициализация новой модели
   */
  initialize() {
    console.log('Инициализация EVELODON...');
    
    // Создаем токенизатор
    this.tokenizer = new Tokenizer();
    
    // Создаем модель
    this.model = new EvelodonModel({
      vocabSize: this.config.vocabSize,
      embeddingDim: this.config.embeddingDim,
      numLayers: this.config.numLayers,
      numHeads: this.config.numHeads,
      hiddenDim: this.config.hiddenDim,
      maxSeqLen: this.config.maxSeqLen,
      dropout: this.config.dropout
    });

    // Создаем trainer
    const optimizer = new Adam(0.0001);
    this.trainer = new Trainer(this.model, optimizer);

    console.log('EVELODON успешно инициализирован!');
    this.printModelInfo();
    
    return this;
  }

  /**
   * Обучение на текстовых данных
   * @param {Array<string>} texts - Массив текстов для обучения
   * @param {Object} options - Параметры обучения
   */
  train(texts, options = {}) {
    const {
      epochs = 10,
      batchSize = 8,
      maxVocabSize = this.config.vocabSize,
      maxSeqLen = 128
    } = options;

    console.log('\n=== Подготовка данных для обучения ===');
    
    // Обучение токенизатора на корпусе
    this.tokenizer.fit(texts, maxVocabSize);
    
    // Обновляем размер словаря модели, если нужно
    if (this.tokenizer.vocabSize !== this.model.config.vocabSize) {
      console.log(`\nОбновление размера словаря модели: ${this.model.config.vocabSize} -> ${this.tokenizer.vocabSize}`);
      this.model = new EvelodonModel({
        ...this.model.config,
        vocabSize: this.tokenizer.vocabSize
      });
      this.trainer = new Trainer(this.model, new Adam(0.0001));
    }

    // Токенизация текстов
    console.log('Токенизация текстов...');
    const sequences = texts.map(text => {
      const tokens = this.tokenizer.encode(text, true);
      // Ограничиваем длину последовательности
      return tokens.slice(0, maxSeqLen);
    }).filter(seq => seq.length >= 2); // Фильтруем слишком короткие

    console.log(`Подготовлено ${sequences.length} последовательностей`);

    // Обучение модели
    const history = this.trainer.train(sequences, epochs, batchSize);
    
    return history;
  }

  /**
   * Генерация текста
   * @param {string} prompt - Начальный текст
   * @param {Object} options - Параметры генерации
   */
  generate(prompt, options = {}) {
    if (!this.model || !this.tokenizer) {
      throw new Error('Модель не инициализирована. Вызовите initialize() или load()');
    }

    const {
      maxLength = 50,
      temperature = 0.8,
      topK = 40
    } = options;

    // Токенизация промпта
    const promptTokens = this.tokenizer.encode(prompt, false);
    
    if (promptTokens.length === 0) {
      // Если промпт пустой, начинаем с BOS токена
      promptTokens.push(this.tokenizer.vocab.get(this.tokenizer.specialTokens.BOS));
    }

    // Генерация
    const generatedTokens = this.model.generate(
      promptTokens,
      maxLength,
      temperature,
      topK
    );

    // Декодирование обратно в текст
    const generatedText = this.tokenizer.decode(generatedTokens, true);

    return generatedText;
  }

  /**
   * Чат с моделью
   * @param {string} message - Сообщение пользователя
   * @param {Object} options - Параметры генерации
   */
  chat(message, options = {}) {
    console.log(`\n👤 Пользователь: ${message}`);
    
    const response = this.generate(message, {
      maxLength: options.maxLength || 50,
      temperature: options.temperature || 0.8,
      topK: options.topK || 40
    });

    console.log(`🤖 EVELODON: ${response}`);
    
    return response;
  }

  /**
   * Сохранение модели и токенизатора
   * @param {string} path - Путь для сохранения
   */
  async save(savePath = null) {
    if (!this.model || !this.tokenizer) {
      throw new Error('Нечего сохранять. Модель не инициализирована.');
    }

    const finalPath = savePath || this.config.modelPath;
    
    console.log(`\nСохранение модели в ${finalPath}...`);

    // Создаем директорию если не существует
    if (!fs.existsSync(finalPath)) {
      fs.mkdirSync(finalPath, { recursive: true });
    }

    // Сохраняем модель
    const modelData = this.model.toJSON();
    const modelPath = path.join(finalPath, 'model.json');
    fs.writeFileSync(modelPath, JSON.stringify(modelData, null, 2));

    // Сохраняем токенизатор
    const tokenizerData = this.tokenizer.toJSON();
    const tokenizerPath = path.join(finalPath, 'tokenizer.json');
    fs.writeFileSync(tokenizerPath, JSON.stringify(tokenizerData, null, 2));

    // Сохраняем конфигурацию
    const configPath = path.join(finalPath, 'config.json');
    fs.writeFileSync(configPath, JSON.stringify(this.config, null, 2));

    console.log('✓ Модель успешно сохранена!');
    console.log(`  - Модель: ${modelPath}`);
    console.log(`  - Токенизатор: ${tokenizerPath}`);
    console.log(`  - Конфигурация: ${configPath}`);
  }

  /**
   * Загрузка модели и токенизатора
   * @param {string} path - Путь к сохраненной модели
   */
  async load(loadPath = null) {
    const finalPath = loadPath || this.config.modelPath;
    
    console.log(`\nЗагрузка модели из ${finalPath}...`);

    // Проверяем существование директории
    if (!fs.existsSync(finalPath)) {
      throw new Error(`Директория не найдена: ${finalPath}`);
    }

    // Загружаем конфигурацию
    const configPath = path.join(finalPath, 'config.json');
    if (fs.existsSync(configPath)) {
      const configData = JSON.parse(fs.readFileSync(configPath, 'utf-8'));
      this.config = { ...this.config, ...configData };
    }

    // Загружаем токенизатор
    const tokenizerPath = path.join(finalPath, 'tokenizer.json');
    if (!fs.existsSync(tokenizerPath)) {
      throw new Error(`Файл токенизатора не найден: ${tokenizerPath}`);
    }
    const tokenizerData = JSON.parse(fs.readFileSync(tokenizerPath, 'utf-8'));
    this.tokenizer = Tokenizer.fromJSON(tokenizerData);

    // Загружаем модель
    const modelPath = path.join(finalPath, 'model.json');
    if (!fs.existsSync(modelPath)) {
      throw new Error(`Файл модели не найден: ${modelPath}`);
    }
    const modelData = JSON.parse(fs.readFileSync(modelPath, 'utf-8'));
    this.model = EvelodonModel.fromJSON(modelData);

    // Создаем trainer
    this.trainer = new Trainer(this.model, new Adam(0.0001));

    console.log('✓ Модель успешно загружена!');
    this.printModelInfo();
    
    return this;
  }

  /**
   * Вывод информации о модели
   */
  printModelInfo() {
    if (!this.model) {
      console.log('Модель не инициализирована');
      return;
    }

    const info = this.model.summary();
    console.log('\n=== Информация о модели ===');
    console.log(`Название: ${info.name}`);
    console.log(`Версия: ${info.version}`);
    console.log(`Архитектура: ${info.architecture}`);
    console.log(`Параметров: ${info.parameters.formatted} (${info.parameters.total})`);
    console.log(`\nКонфигурация:`);
    console.log(`  - Размер словаря: ${info.config.vocabSize}`);
    console.log(`  - Размер embedding: ${info.config.embeddingDim}`);
    console.log(`  - Количество слоев: ${info.config.numLayers}`);
    console.log(`  - Количество heads: ${info.config.numHeads}`);
    console.log(`  - Скрытая размерность: ${info.config.hiddenDim}`);
    console.log(`  - Максимальная длина: ${info.config.maxSeqLen}`);
    console.log(`  - Шагов обучения: ${info.trainSteps}`);
  }

  /**
   * Интерактивный чат в консоли
   */
  async startInteractiveChat() {
    const readline = await import('readline');
    
    const rl = readline.createInterface({
      input: process.stdin,
      output: process.stdout
    });

    console.log('\n=== Интерактивный чат с EVELODON ===');
    console.log('Введите ваше сообщение (или "exit" для выхода)\n');

    const askQuestion = () => {
      rl.question('👤 Вы: ', (input) => {
        const message = input.trim();
        
        if (message.toLowerCase() === 'exit' || message.toLowerCase() === 'выход') {
          console.log('\nДо свидания! 👋');
          rl.close();
          return;
        }

        if (message) {
          const response = this.chat(message);
        }

        askQuestion();
      });
    };

    askQuestion();
  }
}
