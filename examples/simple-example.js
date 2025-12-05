/**
 * Простой пример использования EVELODON
 * Демонстрирует базовые возможности модели
 */

import { EvelodonAPI } from '../index.js';

async function main() {
  console.log('=================================');
  console.log('  Простой пример EVELODON');
  console.log('=================================\n');

  // 1. Создание модели с небольшой конфигурацией для быстрого примера
  console.log('Шаг 1: Инициализация модели...');
  const ai = new EvelodonAPI({
    vocabSize: 1000,        // Небольшой словарь
    embeddingDim: 128,      // Маленькая размерность
    numLayers: 2,           // Всего 2 слоя
    numHeads: 4,            // 4 attention heads
    hiddenDim: 512,         // Скрытый слой
    maxSeqLen: 128          // Короткие последовательности
  });

  ai.initialize();
  console.log('✓ Модель инициализирована!\n');

  // 2. Подготовка обучающих данных
  console.log('Шаг 2: Подготовка данных для обучения...');
  const trainingTexts = [
    'Привет, как дела?',
    'Привет, всё хорошо!',
    'Как твои дела?',
    'У меня всё отлично!',
    'Что нового?',
    'Ничего особенного',
    'Доброе утро!',
    'Доброе утро, друг!',
    'Спокойной ночи',
    'Спокойной ночи, сладких снов!',
    'Как тебя зовут?',
    'Меня зовут EVELODON',
    'Что ты умеешь?',
    'Я умею общаться и генерировать текст',
    'Расскажи что-нибудь интересное',
    'JavaScript это мощный язык программирования'
  ];

  console.log(`✓ Подготовлено ${trainingTexts.length} примеров\n`);

  // 3. Обучение модели
  console.log('Шаг 3: Обучение модели (это может занять некоторое время)...');
  await ai.train(trainingTexts, {
    epochs: 3,              // Всего 3 эпохи для примера
    batchSize: 4,
    maxSeqLen: 64
  });

  console.log('\n✓ Обучение завершено!\n');

  // 4. Генерация текста
  console.log('Шаг 4: Тестирование генерации...\n');

  const prompts = [
    'Привет',
    'Как дела',
    'Доброе'
  ];

  for (const prompt of prompts) {
    console.log(`Промпт: "${prompt}"`);
    try {
      const generated = ai.generate(prompt, {
        maxLength: 15,
        temperature: 0.8,
        topK: 20
      });
      console.log(`Генерация: "${generated}"\n`);
    } catch (error) {
      console.log(`Ошибка: ${error.message}\n`);
    }
  }

  // 5. Сохранение модели
  console.log('Шаг 5: Сохранение модели...');
  await ai.save('./models/simple-example');
  console.log('✓ Модель сохранена в ./models/simple-example\n');

  // 6. Загрузка модели (демонстрация)
  console.log('Шаг 6: Демонстрация загрузки модели...');
  const ai2 = new EvelodonAPI();
  await ai2.load('./models/simple-example');
  console.log('✓ Модель успешно загружена!\n');

  console.log('=================================');
  console.log('  Пример завершён!');
  console.log('=================================');
}

main().catch(error => {
  console.error('Ошибка:', error);
  process.exit(1);
});
