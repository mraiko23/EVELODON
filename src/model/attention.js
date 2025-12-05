import { Tensor, TensorOps } from '../math/tensor.js';
import { Initializers } from '../math/initializers.js';
import { Activations } from '../math/activations.js';

/**
 * Self-Attention механизм
 * Основа Transformer архитектуры
 */
export class SelfAttention {
  constructor(embeddingDim, headDim) {
    this.embeddingDim = embeddingDim;
    this.headDim = headDim;
    
    // Матрицы проекций для Query, Key, Value
    this.wq = Initializers.xavier([embeddingDim, headDim]); // Query weights
    this.wk = Initializers.xavier([embeddingDim, headDim]); // Key weights
    this.wv = Initializers.xavier([embeddingDim, headDim]); // Value weights
    
    this.scale = Math.sqrt(headDim);
  }

  // Прямой проход
  forward(x, mask = null) {
    // x shape: [seqLen, embeddingDim]
    const seqLen = x.shape[0];
    
    // Вычисление Q, K, V
    const Q = TensorOps.matmul(x, this.wq); // [seqLen, headDim]
    const K = TensorOps.matmul(x, this.wk); // [seqLen, headDim]
    const V = TensorOps.matmul(x, this.wv); // [seqLen, headDim]
    
    // Вычисление attention scores: Q * K^T / sqrt(d_k)
    const KT = TensorOps.transpose(K);
    const scores = TensorOps.matmul(Q, KT); // [seqLen, seqLen]
    const scaledScores = TensorOps.divide(scores, this.scale);
    
    // Применение маски (для causal attention)
    let maskedScores = scaledScores;
    if (mask) {
      maskedScores = this.applyMask(scaledScores, mask);
    }
    
    // Softmax для получения attention weights
    const attentionWeights = this.softmaxRows(maskedScores);
    
    // Применение attention к значениям
    const output = TensorOps.matmul(attentionWeights, V); // [seqLen, headDim]
    
    return {
      output,
      attentionWeights
    };
  }

  // Применение маски к scores
  applyMask(scores, mask) {
    const masked = scores.clone();
    const [rows, cols] = scores.shape;
    
    for (let i = 0; i < rows; i++) {
      for (let j = 0; j < cols; j++) {
        if (!mask[i][j]) {
          masked.set(-1e9, i, j); // Большое отрицательное число
        }
      }
    }
    
    return masked;
  }

  // Softmax по строкам матрицы
  softmaxRows(tensor) {
    const [rows, cols] = tensor.shape;
    const result = new Tensor(0, tensor.shape);
    
    for (let i = 0; i < rows; i++) {
      // Находим максимум в строке для численной стабильности
      let maxVal = -Infinity;
      for (let j = 0; j < cols; j++) {
        maxVal = Math.max(maxVal, tensor.get(i, j));
      }
      
      // Вычисляем exp и сумму
      let sumExp = 0;
      const expValues = [];
      for (let j = 0; j < cols; j++) {
        const exp = Math.exp(tensor.get(i, j) - maxVal);
        expValues.push(exp);
        sumExp += exp;
      }
      
      // Нормализация
      for (let j = 0; j < cols; j++) {
        result.set(expValues[j] / sumExp, i, j);
      }
    }
    
    return result;
  }

  // Создание causal mask (для авторегрессивной генерации)
  static createCausalMask(seqLen) {
    const mask = [];
    for (let i = 0; i < seqLen; i++) {
      mask[i] = [];
      for (let j = 0; j < seqLen; j++) {
        mask[i][j] = j <= i; // Разрешаем смотреть только на предыдущие токены
      }
    }
    return mask;
  }
}

/**
 * Multi-Head Attention
 * Использует несколько attention heads параллельно
 */
export class MultiHeadAttention {
  constructor(embeddingDim, numHeads) {
    this.embeddingDim = embeddingDim;
    this.numHeads = numHeads;
    this.headDim = Math.floor(embeddingDim / numHeads);
    
    if (embeddingDim % numHeads !== 0) {
      throw new Error('embeddingDim должен делиться на numHeads нацело');
    }
    
    // Создаем несколько attention heads
    this.heads = [];
    for (let i = 0; i < numHeads; i++) {
      this.heads.push(new SelfAttention(embeddingDim, this.headDim));
    }
    
    // Выходная проекция
    this.wo = Initializers.xavier([embeddingDim, embeddingDim]);
  }

  forward(x, mask = null) {
    // Применяем каждый head
    const headOutputs = [];
    const allAttentionWeights = [];
    
    for (const head of this.heads) {
      const { output, attentionWeights } = head.forward(x, mask);
      headOutputs.push(output);
      allAttentionWeights.push(attentionWeights);
    }
    
    // Конкатенация outputs всех heads
    const concatenated = this.concatenateHeads(headOutputs);
    
    // Финальная линейная проекция
    const output = TensorOps.matmul(concatenated, this.wo);
    
    return {
      output,
      attentionWeights: allAttentionWeights
    };
  }

  // Конкатенация outputs от разных heads
  concatenateHeads(headOutputs) {
    const seqLen = headOutputs[0].shape[0];
    const result = new Tensor(0, [seqLen, this.embeddingDim]);
    
    for (let i = 0; i < seqLen; i++) {
      let offset = 0;
      for (const headOutput of headOutputs) {
        for (let j = 0; j < this.headDim; j++) {
          result.set(headOutput.get(i, j), i, offset + j);
        }
        offset += this.headDim;
      }
    }
    
    return result;
  }

  // Клонирование
  clone() {
    const clone = new MultiHeadAttention(this.embeddingDim, this.numHeads);
    clone.heads = this.heads.map(h => {
      const headClone = new SelfAttention(h.embeddingDim, h.headDim);
      headClone.wq = h.wq.clone();
      headClone.wk = h.wk.clone();
      headClone.wv = h.wv.clone();
      return headClone;
    });
    clone.wo = this.wo.clone();
    return clone;
  }

  // Сохранение
  toJSON() {
    return {
      embeddingDim: this.embeddingDim,
      numHeads: this.numHeads,
      heads: this.heads.map(h => ({
        wq: h.wq.toArray(),
        wk: h.wk.toArray(),
        wv: h.wv.toArray()
      })),
      wo: this.wo.toArray()
    };
  }

  // Загрузка
  static fromJSON(json) {
    const mha = new MultiHeadAttention(json.embeddingDim, json.numHeads);
    mha.heads = json.heads.map((h, i) => {
      const head = mha.heads[i];
      head.wq = new Tensor(h.wq);
      head.wk = new Tensor(h.wk);
      head.wv = new Tensor(h.wv);
      return head;
    });
    mha.wo = new Tensor(json.wo);
    return mha;
  }
}
