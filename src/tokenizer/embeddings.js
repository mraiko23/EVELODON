import { Tensor } from '../math/tensor.js';
import { Initializers } from '../math/initializers.js';

/**
 * Embedding слой для преобразования токенов в векторы
 */
export class Embeddings {
  constructor(vocabSize, embeddingDim) {
    this.vocabSize = vocabSize;
    this.embeddingDim = embeddingDim;
    
    // Матрица embeddings: [vocabSize, embeddingDim]
    this.weights = Initializers.randomNormal([vocabSize, embeddingDim], 0, 0.02);
  }

  // Получение embedding для токена
  forward(tokenId) {
    if (tokenId < 0 || tokenId >= this.vocabSize) {
      throw new Error(`Token ID вне диапазона: ${tokenId}`);
    }
    
    // Извлечение строки из матрицы
    const embedding = new Tensor(0, [this.embeddingDim]);
    for (let i = 0; i < this.embeddingDim; i++) {
      embedding.data[i] = this.weights.get(tokenId, i);
    }
    
    return embedding;
  }

  // Получение embeddings для последовательности токенов
  forwardSequence(tokenIds) {
    const seqLen = tokenIds.length;
    const result = new Tensor(0, [seqLen, this.embeddingDim]);
    
    for (let i = 0; i < seqLen; i++) {
      const embedding = this.forward(tokenIds[i]);
      for (let j = 0; j < this.embeddingDim; j++) {
        result.set(embedding.data[j], i, j);
      }
    }
    
    return result;
  }

  // Обновление весов (для обучения)
  updateWeights(tokenId, gradient, learningRate = 0.001) {
    for (let i = 0; i < this.embeddingDim; i++) {
      const currentWeight = this.weights.get(tokenId, i);
      this.weights.set(currentWeight - learningRate * gradient.data[i], tokenId, i);
    }
  }

  // Клонирование
  clone() {
    const clone = new Embeddings(this.vocabSize, this.embeddingDim);
    clone.weights = this.weights.clone();
    return clone;
  }

  // Сохранение весов
  toJSON() {
    return {
      vocabSize: this.vocabSize,
      embeddingDim: this.embeddingDim,
      weights: this.weights.toArray()
    };
  }

  // Загрузка весов
  static fromJSON(json) {
    const embeddings = new Embeddings(json.vocabSize, json.embeddingDim);
    embeddings.weights = new Tensor(json.weights);
    return embeddings;
  }
}

/**
 * Positional Encoding для добавления информации о позиции токенов
 */
export class PositionalEncoding {
  constructor(maxSeqLen, embeddingDim) {
    this.maxSeqLen = maxSeqLen;
    this.embeddingDim = embeddingDim;
    
    // Предвычисляем positional encodings
    this.encodings = this.createEncodings();
  }

  createEncodings() {
    const encodings = new Tensor(0, [this.maxSeqLen, this.embeddingDim]);
    
    for (let pos = 0; pos < this.maxSeqLen; pos++) {
      for (let i = 0; i < this.embeddingDim; i++) {
        const angle = pos / Math.pow(10000, (2 * Math.floor(i / 2)) / this.embeddingDim);
        
        if (i % 2 === 0) {
          encodings.set(Math.sin(angle), pos, i);
        } else {
          encodings.set(Math.cos(angle), pos, i);
        }
      }
    }
    
    return encodings;
  }

  // Добавление positional encoding к embeddings
  forward(embeddings) {
    const seqLen = embeddings.shape[0];
    const result = embeddings.clone();
    
    for (let i = 0; i < seqLen; i++) {
      for (let j = 0; j < this.embeddingDim; j++) {
        const embValue = embeddings.get(i, j);
        const posValue = this.encodings.get(i, j);
        result.set(embValue + posValue, i, j);
      }
    }
    
    return result;
  }
}
