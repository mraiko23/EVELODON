import { Tensor, TensorOps } from '../math/tensor.js';
import { Embeddings, PositionalEncoding } from '../tokenizer/embeddings.js';
import { TransformerStack } from './transformer.js';
import { Activations } from '../math/activations.js';
import { Initializers } from '../math/initializers.js';

/**
 * EVELODON - Языковая модель
 * Архитектура основана на Transformer (GPT-стиль)
 */
export class EvelodonModel {
  constructor(config = {}) {
    // Конфигурация модели
    this.config = {
      vocabSize: config.vocabSize || 10000,
      embeddingDim: config.embeddingDim || 256,
      numLayers: config.numLayers || 6,
      numHeads: config.numHeads || 8,
      hiddenDim: config.hiddenDim || 1024,
      maxSeqLen: config.maxSeqLen || 512,
      dropout: config.dropout || 0.1,
      ...config
    };

    // Проверка конфигурации
    if (this.config.embeddingDim % this.config.numHeads !== 0) {
      throw new Error('embeddingDim должен делиться на numHeads нацело');
    }

    // Embedding слой
    this.embeddings = new Embeddings(
      this.config.vocabSize,
      this.config.embeddingDim
    );

    // Positional Encoding
    this.positionalEncoding = new PositionalEncoding(
      this.config.maxSeqLen,
      this.config.embeddingDim
    );

    // Transformer stack
    this.transformer = new TransformerStack(
      this.config.numLayers,
      this.config.embeddingDim,
      this.config.numHeads,
      this.config.hiddenDim,
      this.config.dropout
    );

    // Выходной слой (Language Model Head)
    this.lmHead = Initializers.xavier([
      this.config.embeddingDim,
      this.config.vocabSize
    ]);

    // Статистика
    this.trainSteps = 0;
  }

  /**
   * Прямой проход модели
   * @param {Array} tokenIds - Массив ID токенов
   * @param {Boolean} training - Режим обучения
   * @returns {Tensor} Логиты для каждого токена в словаре
   */
  forward(tokenIds, training = false) {
    const seqLen = tokenIds.length;

    if (seqLen > this.config.maxSeqLen) {
      throw new Error(`Длина последовательности превышает максимум: ${seqLen} > ${this.config.maxSeqLen}`);
    }

    // 1. Embeddings
    let x = this.embeddings.forwardSequence(tokenIds);

    // 2. Positional Encoding
    x = this.positionalEncoding.forward(x);

    // 3. Causal mask (авторегрессивная генерация)
    const mask = this.createCausalMask(seqLen);

    // 4. Transformer layers
    x = this.transformer.forward(x, mask, training);

    // 5. Language Model Head (проекция в словарь)
    const logits = TensorOps.matmul(x, this.lmHead);

    return logits;
  }

  /**
   * Генерация текста
   * @param {Array} prompt - Начальная последовательность токенов
   * @param {Number} maxLength - Максимальная длина генерации
   * @param {Number} temperature - Температура сэмплирования (выше = более случайно)
   * @param {Number} topK - Top-K сэмплирование
   * @returns {Array} Сгенерированная последовательность токенов
   */
  generate(prompt, maxLength = 50, temperature = 1.0, topK = 40) {
    const generated = [...prompt];

    for (let i = 0; i < maxLength; i++) {
      // Используем только последние maxSeqLen токенов
      const context = generated.slice(-this.config.maxSeqLen);

      // Получаем логиты для следующего токена
      const logits = this.forward(context, false);

      // Берем логиты последнего токена
      const lastLogits = this.getLastTokenLogits(logits);

      // Применяем temperature
      const scaledLogits = this.applyTemperature(lastLogits, temperature);

      // Top-K фильтрация
      const filteredLogits = this.topKFiltering(scaledLogits, topK);

      // Softmax для получения вероятностей
      const probs = Activations.softmax(filteredLogits);

      // Сэмплирование следующего токена
      const nextToken = this.sampleFromDistribution(probs);

      generated.push(nextToken);

      // Проверка на EOS токен (можно добавить условие останова)
      // if (nextToken === eosTokenId) break;
    }

    return generated;
  }

  /**
   * Получение логитов для последнего токена в последовательности
   */
  getLastTokenLogits(logits) {
    const [seqLen, vocabSize] = logits.shape;
    const lastLogits = new Tensor(0, [vocabSize]);

    for (let i = 0; i < vocabSize; i++) {
      lastLogits.data[i] = logits.get(seqLen - 1, i);
    }

    return lastLogits;
  }

  /**
   * Применение temperature к логитам
   */
  applyTemperature(logits, temperature) {
    if (temperature === 1.0) return logits;

    return TensorOps.map(logits, x => x / temperature);
  }

  /**
   * Top-K фильтрация логитов
   */
  topKFiltering(logits, k) {
    if (k <= 0 || k >= logits.size) return logits;

    // Создаем массив пар [индекс, значение]
    const indexed = logits.data.map((val, idx) => ({ idx, val }));

    // Сортируем по убыванию
    indexed.sort((a, b) => b.val - a.val);

    // Оставляем только top-k
    const threshold = indexed[k - 1].val;

    const filtered = logits.clone();
    for (let i = 0; i < filtered.size; i++) {
      if (filtered.data[i] < threshold) {
        filtered.data[i] = -Infinity;
      }
    }

    return filtered;
  }

  /**
   * Сэмплирование токена из распределения вероятностей
   */
  sampleFromDistribution(probs) {
    const rand = Math.random();
    let cumulative = 0;

    for (let i = 0; i < probs.size; i++) {
      cumulative += probs.data[i];
      if (rand < cumulative) {
        return i;
      }
    }

    return probs.size - 1;
  }

  /**
   * Создание causal mask
   */
  createCausalMask(seqLen) {
    const mask = [];
    for (let i = 0; i < seqLen; i++) {
      mask[i] = [];
      for (let j = 0; j < seqLen; j++) {
        mask[i][j] = j <= i;
      }
    }
    return mask;
  }

  /**
   * Вычисление loss (Cross-Entropy)
   * @param {Array} tokenIds - Входная последовательность
   * @param {Array} targetIds - Целевая последовательность (сдвинутая на 1)
   */
  computeLoss(tokenIds, targetIds) {
    // Прямой проход
    const logits = this.forward(tokenIds, true);
    const [seqLen, vocabSize] = logits.shape;

    let totalLoss = 0;
    let count = 0;

    // Вычисляем cross-entropy loss для каждой позиции
    for (let i = 0; i < Math.min(seqLen, targetIds.length); i++) {
      const targetToken = targetIds[i];

      // Получаем логиты для текущей позиции
      const posLogits = new Tensor(0, [vocabSize]);
      for (let j = 0; j < vocabSize; j++) {
        posLogits.data[j] = logits.get(i, j);
      }

      // Применяем softmax
      const probs = Activations.softmax(posLogits);

      // Cross-entropy loss: -log(p(target))
      const targetProb = Math.max(probs.data[targetToken], 1e-10);
      totalLoss += -Math.log(targetProb);
      count++;
    }

    return count > 0 ? totalLoss / count : 0;
  }

  /**
   * Сохранение модели
   */
  toJSON() {
    return {
      config: this.config,
      embeddings: this.embeddings.toJSON(),
      transformer: this.transformer.toJSON(),
      lmHead: this.lmHead.toArray(),
      trainSteps: this.trainSteps
    };
  }

  /**
   * Загрузка модели
   */
  static fromJSON(json) {
    const model = new EvelodonModel(json.config);
    model.embeddings = Embeddings.fromJSON(json.embeddings);
    model.transformer = TransformerStack.fromJSON(json.transformer);
    model.lmHead = new Tensor(json.lmHead);
    model.trainSteps = json.trainSteps || 0;
    return model;
  }

  /**
   * Информация о модели
   */
  summary() {
    const params = this.countParameters();
    return {
      name: 'EVELODON',
      version: '1.0.0',
      architecture: 'Transformer (GPT-style)',
      parameters: params,
      config: this.config,
      trainSteps: this.trainSteps
    };
  }

  /**
   * Подсчет количества параметров
   */
  countParameters() {
    let total = 0;

    // Embeddings
    total += this.embeddings.weights.size;

    // Transformer layers
    for (const layer of this.transformer.layers) {
      // Attention weights
      for (const head of layer.attention.heads) {
        total += head.wq.size + head.wk.size + head.wv.size;
      }
      total += layer.attention.wo.size;

      // Feed-forward
      total += layer.feedForward.w1.size + layer.feedForward.b1.size;
      total += layer.feedForward.w2.size + layer.feedForward.b2.size;

      // Layer norms
      total += layer.norm1.gamma.size + layer.norm1.beta.size;
      total += layer.norm2.gamma.size + layer.norm2.beta.size;
    }

    // Final norm
    total += this.transformer.finalNorm.gamma.size;
    total += this.transformer.finalNorm.beta.size;

    // LM head
    total += this.lmHead.size;

    return {
      total,
      formatted: this.formatNumber(total)
    };
  }

  formatNumber(num) {
    if (num >= 1e9) return (num / 1e9).toFixed(2) + 'B';
    if (num >= 1e6) return (num / 1e6).toFixed(2) + 'M';
    if (num >= 1e3) return (num / 1e3).toFixed(2) + 'K';
    return num.toString();
  }
}
