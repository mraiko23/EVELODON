/**
 * QA Trainer - специальный тренер для обучения на парах вопрос-ответ
 * Учит модель генерировать правильные связные ответы на вопросы
 */

import fs from 'fs';
import path from 'path';

export class QATrainer {
  constructor(knowledgeDir = './knowledge') {
    this.knowledgeDir = knowledgeDir;
  }

  /**
   * Извлечение пар вопрос-ответ из сохранённых знаний
   */
  extractQAPairs() {
    console.log('\n📖 === ИЗВЛЕЧЕНИЕ ПАР ВОПРОС-ОТВЕТ ===');
    
    const qaPairs = [];
    
    try {
      const files = fs.readdirSync(this.knowledgeDir)
        .filter(f => f.startsWith('knowledge_') && f.endsWith('.json'));
      
      console.log(`📂 Найдено ${files.length} файлов знаний`);
      
      for (const file of files) {
        try {
          const filepath = path.join(this.knowledgeDir, file);
          const data = JSON.parse(fs.readFileSync(filepath, 'utf-8'));
          
          if (data.prompt && data.response) {
            // Создаём обучающую пару
            qaPairs.push({
              question: data.prompt,
              answer: data.response,
              fullText: `Вопрос: ${data.prompt}\nОтвет: ${data.response}`
            });
          }
        } catch (error) {
          console.warn(`⚠️  Ошибка чтения ${file}`);
        }
      }
      
      console.log(`✅ Извлечено ${qaPairs.length} пар вопрос-ответ`);
      console.log('====================================\n');
      
      return qaPairs;
    } catch (error) {
      console.error('❌ Ошибка извлечения пар:', error.message);
      return [];
    }
  }

  /**
   * Подготовка обучающих данных с фокусом на генерацию ответов
   */
  prepareTrainingData(qaPairs) {
    console.log('\n🎯 === ПОДГОТОВКА ОБУЧАЮЩИХ ДАННЫХ ===');
    
    const trainingTexts = [];
    
    // 1. Полные диалоги (вопрос + ответ)
    for (const pair of qaPairs) {
      trainingTexts.push(pair.fullText);
    }
    console.log(`✅ Добавлено ${qaPairs.length} полных диалогов`);
    
    // 2. Только ответы (чтобы модель училась генерировать связный текст)
    for (const pair of qaPairs) {
      trainingTexts.push(pair.answer);
    }
    console.log(`✅ Добавлено ${qaPairs.length} ответов для обучения генерации`);
    
    // 3. Извлекаем предложения из ответов (для обучения на коротких фрагментах)
    for (const pair of qaPairs) {
      const sentences = this.extractSentences(pair.answer);
      trainingTexts.push(...sentences);
    }
    console.log(`✅ Добавлены предложения из ответов`);
    
    // 4. Создаём вариации вопросов (разные формулировки)
    const questionVariations = this.generateQuestionVariations(qaPairs);
    trainingTexts.push(...questionVariations);
    console.log(`✅ Добавлено ${questionVariations.length} вариаций вопросов`);
    
    console.log(`\n📊 Всего обучающих текстов: ${trainingTexts.length}`);
    console.log('======================================\n');
    
    return trainingTexts;
  }

  /**
   * Извлечение предложений
   */
  extractSentences(text) {
    const sentences = text
      .split(/[.!?]+/)
      .map(s => s.trim())
      .filter(s => s.length > 15); // Только предложения длиннее 15 символов
    
    return sentences;
  }

  /**
   * Генерация вариаций вопросов
   */
  generateQuestionVariations(qaPairs) {
    const variations = [];
    
    const questionPrefixes = [
      'Вопрос: ',
      'Скажи, ',
      'Расскажи ',
      'Объясни ',
      'Как ',
      'Что ',
      'Почему ',
      'Зачем '
    ];
    
    for (const pair of qaPairs) {
      // Берём несколько случайных префиксов
      const numVariations = Math.min(2, questionPrefixes.length);
      const shuffled = questionPrefixes.sort(() => 0.5 - Math.random());
      
      for (let i = 0; i < numVariations; i++) {
        const prefix = shuffled[i];
        const variation = `${prefix}${pair.question}\n${pair.answer}`;
        variations.push(variation);
      }
    }
    
    return variations;
  }

  /**
   * Сохранение подготовленных данных
   */
  saveTrainingData(trainingTexts) {
    try {
      const filepath = path.join(this.knowledgeDir, 'qa_training_data.json');
      fs.writeFileSync(filepath, JSON.stringify({
        version: '1.0',
        timestamp: new Date().toISOString(),
        count: trainingTexts.length,
        data: trainingTexts
      }, null, 2));
      
      console.log(`\n💾 Обучающие данные сохранены: qa_training_data.json`);
      console.log(`📊 Всего текстов: ${trainingTexts.length}\n`);
    } catch (error) {
      console.error('❌ Ошибка сохранения:', error.message);
    }
  }

  /**
   * Загрузка сохранённых данных
   */
  loadTrainingData() {
    try {
      const filepath = path.join(this.knowledgeDir, 'qa_training_data.json');
      if (fs.existsSync(filepath)) {
        const data = JSON.parse(fs.readFileSync(filepath, 'utf-8'));
        console.log(`📖 Загружено ${data.count} обучающих текстов из кеша`);
        return data.data;
      }
    } catch (error) {
      console.warn('⚠️  Ошибка загрузки кеша:', error.message);
    }
    return null;
  }

  /**
   * Основной метод подготовки данных для обучения
   */
  prepareForTraining(useCache = true) {
    console.log('\n🚀 === QA TRAINER: ПОДГОТОВКА ДАННЫХ ===\n');
    
    // Пробуем загрузить из кеша
    if (useCache) {
      const cached = this.loadTrainingData();
      if (cached && cached.length > 0) {
        console.log('✅ Используются кешированные данные\n');
        return cached;
      }
    }
    
    // Извлекаем пары
    const qaPairs = this.extractQAPairs();
    
    if (qaPairs.length === 0) {
      console.log('⚠️  Нет данных для обучения. Сначала соберите знания через auto-trainer!\n');
      return [];
    }
    
    // Подготавливаем обучающие данные
    const trainingTexts = this.prepareTrainingData(qaPairs);
    
    // Сохраняем для будущего использования
    this.saveTrainingData(trainingTexts);
    
    return trainingTexts;
  }

  /**
   * Статистика
   */
  printStatistics() {
    const qaPairs = this.extractQAPairs();
    
    console.log('\n📊 === СТАТИСТИКА QA ДАННЫХ ===');
    console.log(`📝 Всего пар вопрос-ответ: ${qaPairs.length}`);
    
    if (qaPairs.length > 0) {
      const avgQuestionLength = qaPairs.reduce((sum, p) => sum + p.question.length, 0) / qaPairs.length;
      const avgAnswerLength = qaPairs.reduce((sum, p) => sum + p.answer.length, 0) / qaPairs.length;
      
      console.log(`📏 Средняя длина вопроса: ${Math.round(avgQuestionLength)} символов`);
      console.log(`📏 Средняя длина ответа: ${Math.round(avgAnswerLength)} символов`);
      
      // Примеры
      console.log('\n🔍 Примеры пар:');
      const examples = qaPairs.slice(0, 3);
      examples.forEach((pair, i) => {
        console.log(`\n${i + 1}. Вопрос: ${pair.question.substring(0, 100)}...`);
        console.log(`   Ответ: ${pair.answer.substring(0, 150)}...`);
      });
    }
    
    console.log('===============================\n');
  }
}
