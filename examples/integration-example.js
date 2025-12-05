/**
 * Пример интеграции EVELODON в приложение
 * Показывает как использовать модель в реальном проекте
 */

import { EvelodonAPI } from '../index.js';

// Симуляция приложения чат-бота
class ChatBot {
  constructor(modelPath) {
    this.ai = new EvelodonAPI();
    this.modelPath = modelPath;
    this.conversationHistory = [];
  }

  async initialize() {
    console.log('🤖 Инициализация ChatBot...');
    
    try {
      // Пытаемся загрузить существующую модель
      await this.ai.load(this.modelPath);
      console.log('✅ Модель загружена из', this.modelPath);
    } catch (error) {
      // Если модели нет, создаём новую
      console.log('⚠️  Модель не найдена, создаём новую...');
      
      this.ai.config = {
        vocabSize: 5000,
        embeddingDim: 256,
        numLayers: 4,
        numHeads: 8,
        hiddenDim: 1024
      };
      
      this.ai.initialize();
      
      // Обучаем на базовых диалогах
      await this.trainOnBaseData();
      
      // Сохраняем
      await this.ai.save(this.modelPath);
      console.log('✅ Модель обучена и сохранена');
    }
  }

  async trainOnBaseData() {
    console.log('🎓 Обучение на базовых данных...');
    
    const baseDialogues = [
      'Привет! Как я могу помочь?',
      'Здравствуйте! Чем могу быть полезен?',
      'Добро пожаловать! Я ваш виртуальный ассистент',
      'Спасибо за обращение! Постараюсь помочь',
      'Отличный вопрос! Давайте разберёмся',
      'Я понимаю вашу задачу. Вот что я могу предложить',
      'Это интересная тема! Расскажу подробнее',
      'Рад помочь! Вот информация по вашему запросу'
    ];
    
    await this.ai.train(baseDialogues, {
      epochs: 5,
      batchSize: 4
    });
  }

  async respond(userMessage) {
    // Добавляем сообщение в историю
    this.conversationHistory.push({
      role: 'user',
      message: userMessage,
      timestamp: new Date()
    });

    // Генерируем ответ
    const response = this.ai.generate(userMessage, {
      maxLength: 40,
      temperature: 0.8,
      topK: 35
    });

    // Добавляем ответ в историю
    this.conversationHistory.push({
      role: 'bot',
      message: response,
      timestamp: new Date()
    });

    return response;
  }

  getHistory() {
    return this.conversationHistory;
  }

  clearHistory() {
    this.conversationHistory = [];
  }
}

// REST API симуляция
class ChatBotAPI {
  constructor(bot) {
    this.bot = bot;
  }

  // POST /api/chat
  async handleChatRequest(userMessage) {
    console.log('\n📨 Новый запрос к API:');
    console.log(`  Сообщение: "${userMessage}"`);
    
    const response = await this.bot.respond(userMessage);
    
    console.log(`  Ответ: "${response}"\n`);
    
    return {
      success: true,
      message: response,
      timestamp: new Date().toISOString()
    };
  }

  // GET /api/history
  async handleHistoryRequest() {
    return {
      success: true,
      history: this.bot.getHistory()
    };
  }

  // DELETE /api/history
  async handleClearHistoryRequest() {
    this.bot.clearHistory();
    return {
      success: true,
      message: 'История очищена'
    };
  }
}

// Пример использования
async function demonstrateIntegration() {
  console.log('\n========================================');
  console.log('  EVELODON - Пример интеграции');
  console.log('========================================\n');

  // 1. Создаём и инициализируем бота
  const bot = new ChatBot('./models/chatbot-model');
  await bot.initialize();

  // 2. Создаём API
  const api = new ChatBotAPI(bot);

  // 3. Симулируем запросы к API
  console.log('🌐 Симуляция REST API запросов:\n');

  // Запрос 1
  await api.handleChatRequest('Привет! Как дела?');

  // Запрос 2
  await api.handleChatRequest('Расскажи что-нибудь интересное');

  // Запрос 3
  await api.handleChatRequest('Что ты умеешь?');

  // Получение истории
  console.log('📜 Получение истории диалога:');
  const historyResponse = await api.handleHistoryRequest();
  console.log(JSON.stringify(historyResponse, null, 2));
  console.log();

  // 4. Демонстрация различных вариантов использования
  console.log('💡 Другие варианты использования:\n');

  // Пример: Автодополнение
  console.log('1️⃣  Автодополнение текста:');
  const autoComplete = bot.ai.generate('JavaScript это', {
    maxLength: 20,
    temperature: 0.7
  });
  console.log(`   Результат: "${autoComplete}"\n`);

  // Пример: Творческая генерация
  console.log('2️⃣  Творческая генерация (высокая температура):');
  const creative = bot.ai.generate('Однажды', {
    maxLength: 30,
    temperature: 1.2
  });
  console.log(`   Результат: "${creative}"\n`);

  // Пример: Предсказуемая генерация
  console.log('3️⃣  Предсказуемая генерация (низкая температура):');
  const predictable = bot.ai.generate('Привет', {
    maxLength: 20,
    temperature: 0.3
  });
  console.log(`   Результат: "${predictable}"\n`);

  console.log('========================================');
  console.log('  Демонстрация завершена!');
  console.log('========================================\n');

  console.log('💡 Этот пример показывает как интегрировать EVELODON в:');
  console.log('   ✅ REST API серверы');
  console.log('   ✅ Чат-боты');
  console.log('   ✅ Веб-приложения');
  console.log('   ✅ Мобильные приложения');
  console.log('   ✅ Desktop приложения');
  console.log('   ✅ Микросервисы\n');
}

// Запуск демонстрации
demonstrateIntegration().catch(error => {
  console.error('❌ Ошибка:', error);
  process.exit(1);
});
