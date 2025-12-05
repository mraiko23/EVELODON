/**
 * Интерактивный чат с EVELODON
 * Загружает обученную модель и позволяет общаться с ней
 */

import { EvelodonAPI } from '../index.js';
import readline from 'readline';

async function main() {
  console.log('\n🤖 EVELODON - Интерактивный чат\n');

  const ai = new EvelodonAPI();

  // Попытка загрузить обученную модель
  console.log('📂 Загрузка модели...');
  try {
    await ai.load('./models/evelodon-trained');
    console.log('✅ Модель успешно загружена!\n');
  } catch (error) {
    console.log('⚠️  Обученная модель не найдена. Создаём новую модель...\n');
    
    // Создаём новую модель
    ai.config = {
      vocabSize: 3000,
      embeddingDim: 128,
      numLayers: 3,
      numHeads: 4,
      hiddenDim: 512,
      maxSeqLen: 256
    };
    
    ai.initialize();
    
    // Быстрое обучение на небольшом наборе данных
    console.log('🎓 Быстрое обучение модели...');
    const quickTraining = [
      'Привет! Как дела?',
      'Доброе утро! Хорошего дня!',
      'Что нового?',
      'Я хорошо, спасибо!',
      'Расскажи что-нибудь интересное',
      'JavaScript это круто!',
      'Я умею общаться и генерировать текст',
      'Давай поговорим о программировании',
      'Искусственный интеллект это будущее',
      'Я люблю учиться новому'
    ];
    
    await ai.train(quickTraining, {
      epochs: 3,
      batchSize: 2
    });
    
    console.log('✅ Быстрое обучение завершено!\n');
  }

  // Показываем информацию о модели
  ai.printModelInfo();

  // Создаём интерфейс для чтения
  const rl = readline.createInterface({
    input: process.stdin,
    output: process.stdout
  });

  console.log('\n💬 Начинаем чат! (введите "exit" для выхода)\n');
  console.log('Примеры фраз:');
  console.log('  - Привет');
  console.log('  - Как дела');
  console.log('  - Расскажи');
  console.log('  - Что такое\n');

  const askQuestion = () => {
    rl.question('👤 Вы: ', (input) => {
      const message = input.trim();

      // Проверка на выход
      if (message.toLowerCase() === 'exit' || 
          message.toLowerCase() === 'выход' || 
          message.toLowerCase() === 'quit') {
        console.log('\n👋 До свидания! Спасибо за общение!\n');
        rl.close();
        return;
      }

      // Проверка на команды
      if (message.toLowerCase() === 'help' || message.toLowerCase() === 'помощь') {
        console.log('\n📖 Доступные команды:');
        console.log('  exit / выход - выход из чата');
        console.log('  help / помощь - показать эту справку');
        console.log('  info - информация о модели');
        console.log('  save - сохранить модель\n');
        askQuestion();
        return;
      }

      if (message.toLowerCase() === 'info') {
        ai.printModelInfo();
        console.log();
        askQuestion();
        return;
      }

      if (message.toLowerCase() === 'save') {
        console.log('💾 Сохранение модели...');
        ai.save('./models/evelodon-chat').then(() => {
          console.log('✅ Модель сохранена!\n');
          askQuestion();
        }).catch(err => {
          console.log(`❌ Ошибка сохранения: ${err.message}\n`);
          askQuestion();
        });
        return;
      }

      // Генерация ответа
      if (message) {
        try {
          const response = ai.generate(message, {
            maxLength: 30,
            temperature: 0.9,
            topK: 40
          });
          console.log(`🤖 EVELODON: ${response}\n`);
        } catch (error) {
          console.log(`❌ Ошибка генерации: ${error.message}\n`);
        }
      }

      askQuestion();
    });
  };

  askQuestion();
}

main().catch(error => {
  console.error('❌ Критическая ошибка:', error);
  process.exit(1);
});
