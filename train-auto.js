#!/usr/bin/env node

/**
 * Автоматическое обучение EVELODON через OpenRouter
 * Запрашивает знания каждые 30 секунд и обучает модель
 */

import { EvelodonAPI } from './index.js';
import { AutoTrainer } from './src/training/auto-trainer.js';
import readline from 'readline';

// Конфигурация
const OPENROUTER_API_KEY = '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';
const KNOWLEDGE_DIR = './knowledge';
const MODEL_PATH = './knowledge/model';

async function main() {
  console.clear();
  console.log(`
╔═══════════════════════════════════════════════╗
║                                               ║
║   🤖 EVELODON - Автоматическое обучение       ║
║                                               ║
║   Система непрерывного обучения через         ║
║   OpenRouter API (Amazon Nova 2 Lite)         ║
║                                               ║
║   🚫 БЕЗ ЦЕНЗУРЫ | 🔄 АВТООБНОВЛЕНИЕ         ║
║                                               ║
╚═══════════════════════════════════════════════╝
  `);

  // Инициализация EVELODON
  console.log('🔧 Инициализация EVELODON...');
  const ai = new EvelodonAPI({
    vocabSize: 50000,
    embeddingDim: 256,
    numLayers: 6,
    numHeads: 8,
    hiddenDim: 1024,
    maxSeqLen: 512,
    dropout: 0.1
  });

  // Пытаемся загрузить существующую модель
  try {
    await ai.load(MODEL_PATH);
    console.log('✅ Модель загружена из сохранения');
  } catch (error) {
    console.log('📝 Создание новой модели...');
    ai.initialize();
    console.log('✅ Новая модель создана');
  }

  // Создаём auto-trainer
  const trainer = new AutoTrainer(ai, OPENROUTER_API_KEY, KNOWLEDGE_DIR);

  // Показываем текущую статистику
  trainer.printStats();

  // Меню
  console.log('\n📋 МЕНЮ:');
  console.log('  1. Запустить автоматическое обучение');
  console.log('  2. Запустить с лимитом запросов');
  console.log('  3. Обучить на существующих знаниях');
  console.log('  4. Показать статистику');
  console.log('  5. Выход\n');

  const rl = readline.createInterface({
    input: process.stdin,
    output: process.stdout
  });

  const askChoice = () => {
    rl.question('Выберите действие (1-5): ', async (choice) => {
      console.log();

      switch (choice.trim()) {
        case '1':
          console.log('🚀 Запуск автоматического обучения...');
          console.log('   Нажмите Ctrl+C для остановки\n');
          
          await trainer.startAutoTraining({
            interval: 30000,        // 30 секунд
            trainEvery: 10          // Обучать каждые 10 текстов
          });
          break;

        case '2':
          rl.question('Сколько запросов сделать? ', async (count) => {
            const maxRequests = parseInt(count);
            if (isNaN(maxRequests) || maxRequests < 1) {
              console.log('❌ Неверное число');
              askChoice();
              return;
            }

            console.log(`🚀 Запуск с лимитом ${maxRequests} запросов...\n`);
            
            await trainer.startAutoTraining({
              interval: 30000,
              trainEvery: 5,
              maxRequests: maxRequests
            });

            // После завершения возвращаемся в меню
            setTimeout(() => {
              console.log('\n✅ Обучение завершено. Возврат в меню...\n');
              askChoice();
            }, 2000);
          });
          break;

        case '3':
          console.log('🎓 Обучение на существующих знаниях...\n');
          await trainer.trainOnKnowledge();
          await ai.save(MODEL_PATH);
          console.log('💾 Модель сохранена\n');
          askChoice();
          break;

        case '4':
          trainer.printStats();
          askChoice();
          break;

        case '5':
          console.log('👋 До свидания!\n');
          rl.close();
          process.exit(0);
          break;

        default:
          console.log('❌ Неверный выбор\n');
          askChoice();
          break;
      }
    });
  };

  askChoice();

  // Обработка Ctrl+C
  process.on('SIGINT', async () => {
    console.log('\n\n🛑 Получен сигнал остановки...');
    trainer.stopAutoTraining();
    
    console.log('💾 Сохранение модели...');
    try {
      await ai.save(MODEL_PATH);
      console.log('✅ Модель сохранена');
    } catch (error) {
      console.error('❌ Ошибка сохранения:', error.message);
    }

    console.log('\n👋 До свидания!\n');
    process.exit(0);
  });
}

main().catch(error => {
  console.error('❌ Критическая ошибка:', error);
  process.exit(1);
});
