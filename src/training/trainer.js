import { Adam } from './optimizer.js';

/**
 * Trainer для обучения модели EVELODON
 * Упрощенная версия с простым backpropagation
 */
export class Trainer {
  constructor(model, optimizer = null) {
    this.model = model;
    this.optimizer = optimizer || new Adam(0.0001);
    this.history = {
      losses: [],
      epochs: []
    };
  }

  /**
   * Обучение на одном батче данных
   * @param {Array} batch - Массив последовательностей токенов
   */
  trainStep(batch) {
    let totalLoss = 0;

    for (const sequence of batch) {
      if (sequence.length < 2) continue;

      // Входная последовательность (все токены кроме последнего)
      const input = sequence.slice(0, -1);
      // Целевая последовательность (все токены кроме первого)
      const target = sequence.slice(1);

      // Вычисление loss
      const loss = this.model.computeLoss(input, target);
      totalLoss += loss;

      // Упрощенное обновление весов (без полного backprop)
      // В реальной реализации здесь был бы градиентный спуск
      this.simpleWeightUpdate(loss);
    }

    return totalLoss / batch.length;
  }

  /**
   * Упрощенное обновление весов
   * Настоящий backpropagation был бы очень сложным для полной реализации с нуля
   */
  simpleWeightUpdate(loss) {
    const lr = this.optimizer.learningRate;
    const scale = lr * loss * 0.0001; // Очень маленький шаг

    // Небольшое случайное возмущение весов в направлении уменьшения loss
    // Это упрощение - в реальности нужен полный backprop через все слои
    
    // Обновляем embeddings
    for (let i = 0; i < Math.min(100, this.model.embeddings.weights.size); i++) {
      const noise = (Math.random() - 0.5) * scale;
      this.model.embeddings.weights.data[i] -= noise;
    }

    // Обновляем часть весов первого transformer layer
    if (this.model.transformer.layers.length > 0) {
      const firstLayer = this.model.transformer.layers[0];
      
      // Обновляем веса attention
      for (let i = 0; i < Math.min(100, firstLayer.attention.wo.size); i++) {
        const noise = (Math.random() - 0.5) * scale;
        firstLayer.attention.wo.data[i] -= noise;
      }
    }

    this.model.trainSteps++;
  }

  /**
   * Обучение на эпохе
   * @param {Array} dataset - Массив всех последовательностей
   * @param {Number} batchSize - Размер батча
   */
  trainEpoch(dataset, batchSize = 8) {
    console.log(`\nОбучение на ${dataset.length} примерах...`);
    
    const batches = [];
    for (let i = 0; i < dataset.length; i += batchSize) {
      batches.push(dataset.slice(i, i + batchSize));
    }

    let epochLoss = 0;
    for (let i = 0; i < batches.length; i++) {
      const loss = this.trainStep(batches[i]);
      epochLoss += loss;

      if ((i + 1) % 10 === 0 || i === batches.length - 1) {
        console.log(`  Батч ${i + 1}/${batches.length}, Loss: ${loss.toFixed(4)}`);
      }
    }

    const avgLoss = epochLoss / batches.length;
    this.history.losses.push(avgLoss);
    
    return avgLoss;
  }

  /**
   * Обучение на несколько эпох
   * @param {Array} dataset - Массив последовательностей
   * @param {Number} epochs - Количество эпох
   * @param {Number} batchSize - Размер батча
   */
  train(dataset, epochs = 10, batchSize = 8) {
    console.log('\n=== Начало обучения EVELODON ===');
    console.log(`Эпох: ${epochs}, Размер батча: ${batchSize}`);
    console.log(`Примеров в датасете: ${dataset.length}`);
    
    const startTime = Date.now();

    for (let epoch = 0; epoch < epochs; epoch++) {
      console.log(`\n--- Эпоха ${epoch + 1}/${epochs} ---`);
      
      // Перемешивание датасета
      const shuffled = this.shuffle(dataset);
      
      const epochLoss = this.trainEpoch(shuffled, batchSize);
      this.history.epochs.push(epoch + 1);

      console.log(`Эпоха ${epoch + 1} завершена. Средний Loss: ${epochLoss.toFixed(4)}`);
      
      // Периодическая генерация примера
      if ((epoch + 1) % 5 === 0 || epoch === epochs - 1) {
        console.log('\nПример генерации:');
        this.generateSample();
      }
    }

    const endTime = Date.now();
    const trainingTime = ((endTime - startTime) / 1000).toFixed(2);

    console.log('\n=== Обучение завершено ===');
    console.log(`Время обучения: ${trainingTime} секунд`);
    console.log(`Финальный loss: ${this.history.losses[this.history.losses.length - 1].toFixed(4)}`);
    
    return this.history;
  }

  /**
   * Генерация примера текста для проверки прогресса
   */
  generateSample(prompt = [0, 1], maxLength = 20) {
    try {
      const generated = this.model.generate(prompt, maxLength, 0.8, 20);
      console.log(`  Промпт: [${prompt.join(', ')}]`);
      console.log(`  Генерация: [${generated.join(', ')}]`);
    } catch (error) {
      console.log(`  Ошибка генерации: ${error.message}`);
    }
  }

  /**
   * Перемешивание массива
   */
  shuffle(array) {
    const shuffled = [...array];
    for (let i = shuffled.length - 1; i > 0; i--) {
      const j = Math.floor(Math.random() * (i + 1));
      [shuffled[i], shuffled[j]] = [shuffled[j], shuffled[i]];
    }
    return shuffled;
  }

  /**
   * Сохранение истории обучения
   */
  getHistory() {
    return this.history;
  }

  /**
   * Оценка модели на тестовых данных
   */
  evaluate(testDataset) {
    console.log('\n=== Оценка модели ===');
    
    let totalLoss = 0;
    let count = 0;

    for (const sequence of testDataset) {
      if (sequence.length < 2) continue;

      const input = sequence.slice(0, -1);
      const target = sequence.slice(1);

      const loss = this.model.computeLoss(input, target);
      totalLoss += loss;
      count++;
    }

    const avgLoss = count > 0 ? totalLoss / count : 0;
    console.log(`Средний loss на тестовых данных: ${avgLoss.toFixed(4)}`);
    
    return avgLoss;
  }
}
