#!/usr/bin/env node

/**
 * Интерактивный чат с обученной моделью EVELODON
 */

import { EvelodonAPI } from './index.js';
import readline from 'readline';

const MODEL_PATH = './knowledge/model';

async function main() {
  console.clear();
  console.log(`
╔═══════════════════════════════════════════════╗
║                                               ║
║   🤖 EVELODON - Интерактивный чат             ║
║                                               ║
║   Общение с вашей обученной моделью           ║
║   Без цензуры | Все знания из обучения        ║
║                                               ║
╚═══════════════════════════════════════════════╝
  `);

  console.log('🔧 Загрузка модели...');
  
  const ai = new EvelodonAPI();

  try {
    await ai.load(MODEL_PATH);
    console.log('✅ Модель загружена успешно!\n');
  } catch (error) {
    console.log('⚠️  Обученная модель не найдена');
    console.log('💡 Сначала запустите обучение: node train-auto.js\n');
    console.log('📝 Создаю минимальную модель для демонстрации...');
    console.log('⚠️  Для нормальной работы нужно обучение!\n');
    
    // Создаём минимальную модель
    ai.config = {
      vocabSize: 5000,
      embeddingDim: 128,
      numLayers: 2,
      numHeads: 4,
      hiddenDim: 512,
      maxSeqLen: 128
    };
    
    ai.initialize();
    
    // Минимальное обучение на базовых фразах
    console.log('🎓 Минимальное обучение (это займёт ~10 секунд)...');
    const trainingData = [
      'Привет как дела',
      'Отлично спасибо',
      'Что нового',
      'Ничего особенного',
      'Расскажи что нибудь',
      'Я языковая модель',
      'Доброе утро',
      'Хорошего дня',
      'Спокойной ночи',
      'До свидания'
    ];
    
    await ai.train(trainingData, {
      epochs: 3,
      batchSize: 2,
      maxVocabSize: 5000
    });
    
    console.log('✅ Минимальная модель готова');
    console.log('⚠️  Качество будет низкое! Запустите обучение для лучших результатов.\n');
  }

  // Показываем информацию о модели
  ai.printModelInfo();

  // Создаём интерфейс для чтения
  const rl = readline.createInterface({
    input: process.stdin,
    output: process.stdout
  });

  console.log('\n💬 Начинаем чат!\n');
  console.log('📝 Команды:');
  console.log('  • exit / выход - выход из чата');
  console.log('  • help / помощь - справка');
  console.log('  • info - информация о модели');
  console.log('  • temp <число> - изменить температуру (0.1-2.0)');
  console.log('  • length <число> - изменить макс. длину ответа');
  console.log('  • topk <число> - изменить top-K параметр');
  console.log('  • save - сохранить модель');
  console.log('  • clear - очистить экран\n');

  let temperature = 0.9;
  let maxLength = 50;
  let topK = 40;

  const askQuestion = () => {
    rl.question('👤 Вы: ', (input) => {
      const message = input.trim();

      // Проверка на выход
      if (message.toLowerCase() === 'exit' || 
          message.toLowerCase() === 'выход' || 
          message.toLowerCase() === 'quit') {
        console.log('\n👋 До свидания! Спасибо за общение!\n');
        rl.close();
        process.exit(0);
      }

      // Команда help
      if (message.toLowerCase() === 'help' || message.toLowerCase() === 'помощь') {
        console.log('\n📖 Доступные команды:');
        console.log('  • exit / выход - выход из чата');
        console.log('  • help / помощь - показать эту справку');
        console.log('  • info - информация о модели');
        console.log('  • temp <число> - температура генерации (0.1-2.0)');
        console.log('  • length <число> - макс. длина ответа (10-200)');
        console.log('  • topk <число> - top-K параметр (1-100)');
        console.log('  • save - сохранить модель');
        console.log('  • clear - очистить экран\n');
        askQuestion();
        return;
      }

      // Команда info
      if (message.toLowerCase() === 'info') {
        ai.printModelInfo();
        console.log(`\nТекущие параметры генерации:`);
        console.log(`  Temperature: ${temperature}`);
        console.log(`  Max Length: ${maxLength}`);
        console.log(`  Top-K: ${topK}\n`);
        askQuestion();
        return;
      }

      // Команда temp
      if (message.toLowerCase().startsWith('temp ')) {
        const value = parseFloat(message.split(' ')[1]);
        if (!isNaN(value) && value >= 0.1 && value <= 2.0) {
          temperature = value;
          console.log(`✅ Temperature установлена: ${temperature}\n`);
        } else {
          console.log('❌ Неверное значение. Используйте число от 0.1 до 2.0\n');
        }
        askQuestion();
        return;
      }

      // Команда length
      if (message.toLowerCase().startsWith('length ')) {
        const value = parseInt(message.split(' ')[1]);
        if (!isNaN(value) && value >= 10 && value <= 200) {
          maxLength = value;
          console.log(`✅ Max Length установлена: ${maxLength}\n`);
        } else {
          console.log('❌ Неверное значение. Используйте число от 10 до 200\n');
        }
        askQuestion();
        return;
      }

      // Команда topk
      if (message.toLowerCase().startsWith('topk ')) {
        const value = parseInt(message.split(' ')[1]);
        if (!isNaN(value) && value >= 1 && value <= 100) {
          topK = value;
          console.log(`✅ Top-K установлен: ${topK}\n`);
        } else {
          console.log('❌ Неверное значение. Используйте число от 1 до 100\n');
        }
        askQuestion();
        return;
      }

      // Команда save
      if (message.toLowerCase() === 'save') {
        console.log('💾 Сохранение модели...');
        ai.save(MODEL_PATH).then(() => {
          console.log('✅ Модель сохранена!\n');
          askQuestion();
        }).catch(err => {
          console.log(`❌ Ошибка сохранения: ${err.message}\n`);
          askQuestion();
        });
        return;
      }

      // Команда clear
      if (message.toLowerCase() === 'clear') {
        console.clear();
        console.log('💬 Чат с EVELODON\n');
        askQuestion();
        return;
      }

      // Генерация ответа
      if (message) {
        try {
          const response = ai.generate(message, {
            maxLength: maxLength,
            temperature: temperature,
            topK: topK
          });
          console.log('🤖 EVELODON: ' + response + '\n');
        } catch (error) {
          console.log(`❌ Ошибка генерации: ${error.message}`);
          console.log('💡 Попробуйте сначала обучить модель: node train-auto.js\n');
        }
      }

      askQuestion();
    });
  };

  // Примеры вопросов
  console.log('💡 Примеры вопросов:');
  console.log('  • Привет');
  console.log('  • Расскажи что-нибудь интересное');
  console.log('  • Что ты знаешь про...');
  console.log('  • Научи меня чему-нибудь\n');

  askQuestion();
}

main().catch(error => {
  console.error('❌ Критическая ошибка:', error);
  process.exit(1);
});
