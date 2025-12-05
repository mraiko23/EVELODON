/**
 * Процессор знаний для EVELODON
 * Парсит ответы от API и извлекает полезную информацию для обучения
 */

import fs from 'fs';
import path from 'path';

export class KnowledgeProcessor {
  constructor(knowledgeDir = './knowledge') {
    this.knowledgeDir = knowledgeDir;
    this.vocabularyPath = path.join(knowledgeDir, 'vocabulary.json');
    this.patternsPath = path.join(knowledgeDir, 'patterns.json');
    this.statisticsPath = path.join(knowledgeDir, 'word_statistics.json');
    
    // Словарь всех уникальных слов
    this.vocabulary = this.loadVocabulary();
    
    // Паттерны и фразы
    this.patterns = this.loadPatterns();
    
    // Статистика использования слов
    this.wordStats = this.loadStatistics();
  }

  /**
   * Обработка нового ответа от API
   */
  processResponse(prompt, response) {
    console.log('\n🔬 === ОБРАБОТКА И ПАРСИНГ ОТВЕТА ===');
    
    // 1. Извлекаем все слова
    const words = this.extractWords(response);
    console.log(`📝 Найдено слов: ${words.length}`);
    
    // 2. Извлекаем уникальные символы
    const chars = this.extractCharacters(response);
    console.log(`🔤 Найдено уникальных символов: ${chars.length}`);
    
    // 3. Извлекаем N-граммы (биграммы, триграммы)
    const ngrams = this.extractNGrams(response, [2, 3, 4]);
    console.log(`🔗 Найдено паттернов: ${ngrams.length}`);
    
    // 4. Извлекаем предложения
    const sentences = this.extractSentences(response);
    console.log(`💬 Найдено предложений: ${sentences.length}`);
    
    // 5. Обновляем словарь
    this.updateVocabulary(words);
    
    // 6. Обновляем паттерны
    this.updatePatterns(ngrams, sentences);
    
    // 7. Обновляем статистику
    this.updateStatistics(words);
    
    // 8. Создаём структурированные знания
    const structuredKnowledge = {
      prompt,
      response,
      metadata: {
        timestamp: new Date().toISOString(),
        wordCount: words.length,
        uniqueWords: new Set(words).size,
        charCount: response.length,
        sentenceCount: sentences.length,
        language: this.detectLanguage(response)
      },
      parsed: {
        words: words.slice(0, 100), // Первые 100 слов для примера
        sentences: sentences.slice(0, 10), // Первые 10 предложений
        topPatterns: ngrams.slice(0, 20) // Топ-20 паттернов
      }
    };
    
    // 9. Сохраняем всё
    this.saveVocabulary();
    this.savePatterns();
    this.saveStatistics();
    
    console.log(`✅ Обработка завершена. Словарь: ${Object.keys(this.vocabulary).length} слов`);
    console.log('=====================================\n');
    
    return structuredKnowledge;
  }

  /**
   * Извлечение слов из текста
   */
  extractWords(text) {
    // Удаляем пунктуацию и разбиваем на слова
    const words = text
      .toLowerCase()
      .replace(/[^\p{L}\p{N}\s]/gu, ' ') // Сохраняем буквы и цифры
      .split(/\s+/)
      .filter(word => word.length > 0);
    
    return words;
  }

  /**
   * Извлечение уникальных символов
   */
  extractCharacters(text) {
    const chars = new Set(text.split(''));
    return Array.from(chars);
  }

  /**
   * Извлечение N-грамм (последовательностей слов)
   */
  extractNGrams(text, sizes = [2, 3]) {
    const words = this.extractWords(text);
    const ngrams = [];
    
    for (const n of sizes) {
      for (let i = 0; i <= words.length - n; i++) {
        const ngram = words.slice(i, i + n).join(' ');
        ngrams.push({ text: ngram, size: n });
      }
    }
    
    return ngrams;
  }

  /**
   * Извлечение предложений
   */
  extractSentences(text) {
    // Разбиваем по точкам, вопросительным и восклицательным знакам
    const sentences = text
      .split(/[.!?]+/)
      .map(s => s.trim())
      .filter(s => s.length > 10); // Только предложения длиннее 10 символов
    
    return sentences;
  }

  /**
   * Обновление словаря
   */
  updateVocabulary(words) {
    for (const word of words) {
      if (!this.vocabulary[word]) {
        this.vocabulary[word] = {
          count: 0,
          firstSeen: new Date().toISOString(),
          contexts: []
        };
      }
      this.vocabulary[word].count++;
      this.vocabulary[word].lastSeen = new Date().toISOString();
    }
  }

  /**
   * Обновление паттернов
   */
  updatePatterns(ngrams, sentences) {
    // Сохраняем частые N-граммы
    for (const ngram of ngrams) {
      const key = ngram.text;
      if (!this.patterns.ngrams) {
        this.patterns.ngrams = {};
      }
      if (!this.patterns.ngrams[key]) {
        this.patterns.ngrams[key] = { count: 0, size: ngram.size };
      }
      this.patterns.ngrams[key].count++;
    }
    
    // Сохраняем примеры предложений
    if (!this.patterns.sentences) {
      this.patterns.sentences = [];
    }
    
    // Добавляем новые предложения (ограничиваем до 1000)
    const newSentences = sentences.slice(0, 5);
    this.patterns.sentences.push(...newSentences);
    
    if (this.patterns.sentences.length > 1000) {
      this.patterns.sentences = this.patterns.sentences.slice(-1000);
    }
  }

  /**
   * Обновление статистики
   */
  updateStatistics(words) {
    if (!this.wordStats.totalWords) {
      this.wordStats.totalWords = 0;
    }
    if (!this.wordStats.uniqueWords) {
      this.wordStats.uniqueWords = new Set();
    }
    if (!this.wordStats.wordFrequency) {
      this.wordStats.wordFrequency = {};
    }
    
    this.wordStats.totalWords += words.length;
    
    for (const word of words) {
      this.wordStats.uniqueWords.add(word);
      this.wordStats.wordFrequency[word] = (this.wordStats.wordFrequency[word] || 0) + 1;
    }
  }

  /**
   * Определение языка (упрощённая версия)
   */
  detectLanguage(text) {
    // Подсчёт символов разных языков
    const cyrillic = (text.match(/[\u0400-\u04FF]/g) || []).length;
    const latin = (text.match(/[a-zA-Z]/g) || []).length;
    const chinese = (text.match(/[\u4E00-\u9FFF]/g) || []).length;
    const japanese = (text.match(/[\u3040-\u309F\u30A0-\u30FF]/g) || []).length;
    const arabic = (text.match(/[\u0600-\u06FF]/g) || []).length;
    
    const max = Math.max(cyrillic, latin, chinese, japanese, arabic);
    
    if (max === cyrillic) return 'ru';
    if (max === latin) return 'en';
    if (max === chinese) return 'zh';
    if (max === japanese) return 'ja';
    if (max === arabic) return 'ar';
    
    return 'unknown';
  }

  /**
   * Получение обучающих данных для модели
   */
  getTrainingData() {
    console.log('\n📚 === ПОДГОТОВКА ОБУЧАЮЩИХ ДАННЫХ ===');
    
    const trainingTexts = [];
    
    // 1. Добавляем все сохранённые предложения
    if (this.patterns.sentences) {
      trainingTexts.push(...this.patterns.sentences);
      console.log(`✅ Добавлено ${this.patterns.sentences.length} предложений`);
    }
    
    // 2. Добавляем частые N-граммы как контекст
    if (this.patterns.ngrams) {
      const topNgrams = Object.entries(this.patterns.ngrams)
        .sort((a, b) => b[1].count - a[1].count)
        .slice(0, 500)
        .map(([text]) => text);
      
      trainingTexts.push(...topNgrams);
      console.log(`✅ Добавлено ${topNgrams.length} частых паттернов`);
    }
    
    // 3. Загружаем все сохранённые знания
    try {
      const files = fs.readdirSync(this.knowledgeDir)
        .filter(f => f.startsWith('knowledge_') && f.endsWith('.json'));
      
      for (const file of files) {
        try {
          const filepath = path.join(this.knowledgeDir, file);
          const data = JSON.parse(fs.readFileSync(filepath, 'utf-8'));
          
          // Формируем обучающий текст
          const text = `${data.prompt} ${data.response}`;
          trainingTexts.push(text);
        } catch (error) {
          console.warn(`⚠️  Ошибка чтения ${file}`);
        }
      }
      
      console.log(`✅ Загружено ${files.length} файлов знаний`);
    } catch (error) {
      console.error('❌ Ошибка загрузки знаний:', error.message);
    }
    
    console.log(`\n📊 Всего обучающих текстов: ${trainingTexts.length}`);
    console.log(`📊 Словарь: ${Object.keys(this.vocabulary).length} уникальных слов`);
    console.log(`📊 Всего обработано слов: ${this.wordStats.totalWords || 0}`);
    console.log('=====================================\n');
    
    return trainingTexts;
  }

  /**
   * Загрузка словаря
   */
  loadVocabulary() {
    try {
      if (fs.existsSync(this.vocabularyPath)) {
        return JSON.parse(fs.readFileSync(this.vocabularyPath, 'utf-8'));
      }
    } catch (error) {
      console.log('📝 Создаю новый словарь');
    }
    return {};
  }

  /**
   * Загрузка паттернов
   */
  loadPatterns() {
    try {
      if (fs.existsSync(this.patternsPath)) {
        return JSON.parse(fs.readFileSync(this.patternsPath, 'utf-8'));
      }
    } catch (error) {
      console.log('📝 Создаю новый файл паттернов');
    }
    return { ngrams: {}, sentences: [] };
  }

  /**
   * Загрузка статистики
   */
  loadStatistics() {
    try {
      if (fs.existsSync(this.statisticsPath)) {
        const data = JSON.parse(fs.readFileSync(this.statisticsPath, 'utf-8'));
        // Восстанавливаем Set из массива
        if (data.uniqueWords && Array.isArray(data.uniqueWords)) {
          data.uniqueWords = new Set(data.uniqueWords);
        }
        return data;
      }
    } catch (error) {
      console.log('📝 Создаю новую статистику');
    }
    return { totalWords: 0, uniqueWords: new Set(), wordFrequency: {} };
  }

  /**
   * Сохранение словаря
   */
  saveVocabulary() {
    try {
      // Сохраняем только топ-50000 самых частых слов
      const sortedWords = Object.entries(this.vocabulary)
        .sort((a, b) => b[1].count - a[1].count)
        .slice(0, 50000);
      
      const topVocabulary = Object.fromEntries(sortedWords);
      
      fs.writeFileSync(this.vocabularyPath, JSON.stringify(topVocabulary, null, 2));
    } catch (error) {
      console.error('❌ Ошибка сохранения словаря:', error.message);
    }
  }

  /**
   * Сохранение паттернов
   */
  savePatterns() {
    try {
      // Сохраняем только топ-10000 паттернов
      if (this.patterns.ngrams) {
        const sortedNgrams = Object.entries(this.patterns.ngrams)
          .sort((a, b) => b[1].count - a[1].count)
          .slice(0, 10000);
        
        this.patterns.ngrams = Object.fromEntries(sortedNgrams);
      }
      
      fs.writeFileSync(this.patternsPath, JSON.stringify(this.patterns, null, 2));
    } catch (error) {
      console.error('❌ Ошибка сохранения паттернов:', error.message);
    }
  }

  /**
   * Сохранение статистики
   */
  saveStatistics() {
    try {
      // Конвертируем Set в массив для сохранения
      const data = {
        ...this.wordStats,
        uniqueWords: Array.from(this.wordStats.uniqueWords || [])
      };
      
      // Сохраняем только топ-10000 слов по частоте
      if (data.wordFrequency) {
        const sortedFreq = Object.entries(data.wordFrequency)
          .sort((a, b) => b[1] - a[1])
          .slice(0, 10000);
        
        data.wordFrequency = Object.fromEntries(sortedFreq);
      }
      
      fs.writeFileSync(this.statisticsPath, JSON.stringify(data, null, 2));
    } catch (error) {
      console.error('❌ Ошибка сохранения статистики:', error.message);
    }
  }

  /**
   * Вывод статистики
   */
  printStatistics() {
    console.log('\n📊 === СТАТИСТИКА ОБРАБОТКИ ЗНАНИЙ ===');
    console.log(`📚 Словарь: ${Object.keys(this.vocabulary).length} слов`);
    console.log(`🔗 Паттернов (N-граммы): ${Object.keys(this.patterns.ngrams || {}).length}`);
    console.log(`💬 Сохранено предложений: ${(this.patterns.sentences || []).length}`);
    console.log(`📝 Всего обработано слов: ${this.wordStats.totalWords || 0}`);
    console.log(`🎯 Уникальных слов: ${(this.wordStats.uniqueWords || new Set()).size}`);
    
    // Топ-10 самых частых слов
    if (this.wordStats.wordFrequency) {
      const topWords = Object.entries(this.wordStats.wordFrequency)
        .sort((a, b) => b[1] - a[1])
        .slice(0, 10);
      
      console.log('\n🏆 Топ-10 самых частых слов:');
      topWords.forEach(([word, count], i) => {
        console.log(`   ${i + 1}. "${word}" - ${count} раз`);
      });
    }
    
    console.log('=======================================\n');
  }
}
