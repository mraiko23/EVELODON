import { Tensor, TensorOps } from '../math/tensor.js';
import { Initializers } from '../math/initializers.js';
import { Activations } from '../math/activations.js';

/**
 * Feed-Forward Network
 * Используется в каждом слое Transformer
 */
export class FeedForward {
  constructor(embeddingDim, hiddenDim, dropout = 0.1) {
    this.embeddingDim = embeddingDim;
    this.hiddenDim = hiddenDim;
    this.dropout = dropout;
    
    // Первый линейный слой: embeddingDim -> hiddenDim
    this.w1 = Initializers.xavier([embeddingDim, hiddenDim]);
    this.b1 = Initializers.zeros([hiddenDim]);
    
    // Второй линейный слой: hiddenDim -> embeddingDim
    this.w2 = Initializers.xavier([hiddenDim, embeddingDim]);
    this.b2 = Initializers.zeros([embeddingDim]);
  }

  forward(x, training = false) {
    // x shape: [seqLen, embeddingDim]
    
    // Первый слой + активация GELU
    let hidden = TensorOps.matmul(x, this.w1);
    hidden = this.addBias(hidden, this.b1);
    hidden = Activations.gelu(hidden);
    
    // Dropout (только во время обучения)
    if (training && this.dropout > 0) {
      hidden = Activations.dropout(hidden, this.dropout);
    }
    
    // Второй слой
    let output = TensorOps.matmul(hidden, this.w2);
    output = this.addBias(output, this.b2);
    
    return output;
  }

  // Добавление bias к каждой строке
  addBias(tensor, bias) {
    const [rows, cols] = tensor.shape;
    const result = tensor.clone();
    
    for (let i = 0; i < rows; i++) {
      for (let j = 0; j < cols; j++) {
        result.set(tensor.get(i, j) + bias.data[j], i, j);
      }
    }
    
    return result;
  }

  // Клонирование
  clone() {
    const clone = new FeedForward(this.embeddingDim, this.hiddenDim, this.dropout);
    clone.w1 = this.w1.clone();
    clone.b1 = this.b1.clone();
    clone.w2 = this.w2.clone();
    clone.b2 = this.b2.clone();
    return clone;
  }

  // Сохранение
  toJSON() {
    return {
      embeddingDim: this.embeddingDim,
      hiddenDim: this.hiddenDim,
      dropout: this.dropout,
      w1: this.w1.toArray(),
      b1: this.b1.toArray(),
      w2: this.w2.toArray(),
      b2: this.b2.toArray()
    };
  }

  // Загрузка
  static fromJSON(json) {
    const ff = new FeedForward(json.embeddingDim, json.hiddenDim, json.dropout);
    ff.w1 = new Tensor(json.w1);
    ff.b1 = new Tensor(json.b1);
    ff.w2 = new Tensor(json.w2);
    ff.b2 = new Tensor(json.b2);
    return ff;
  }
}

/**
 * Layer Normalization
 */
export class LayerNorm {
  constructor(dim, epsilon = 1e-5) {
    this.dim = dim;
    this.epsilon = epsilon;
    
    // Обучаемые параметры
    this.gamma = Initializers.ones([dim]); // Scale
    this.beta = Initializers.zeros([dim]);  // Shift
  }

  forward(x) {
    // x shape: [seqLen, dim]
    const [seqLen, dim] = x.shape;
    const result = new Tensor(0, x.shape);
    
    // Нормализация по каждой строке
    for (let i = 0; i < seqLen; i++) {
      // Вычисление mean и variance для текущей строки
      let mean = 0;
      for (let j = 0; j < dim; j++) {
        mean += x.get(i, j);
      }
      mean /= dim;
      
      let variance = 0;
      for (let j = 0; j < dim; j++) {
        const diff = x.get(i, j) - mean;
        variance += diff * diff;
      }
      variance /= dim;
      
      const std = Math.sqrt(variance + this.epsilon);
      
      // Нормализация и масштабирование
      for (let j = 0; j < dim; j++) {
        const normalized = (x.get(i, j) - mean) / std;
        const scaled = normalized * this.gamma.data[j] + this.beta.data[j];
        result.set(scaled, i, j);
      }
    }
    
    return result;
  }

  // Клонирование
  clone() {
    const clone = new LayerNorm(this.dim, this.epsilon);
    clone.gamma = this.gamma.clone();
    clone.beta = this.beta.clone();
    return clone;
  }

  // Сохранение
  toJSON() {
    return {
      dim: this.dim,
      epsilon: this.epsilon,
      gamma: this.gamma.toArray(),
      beta: this.beta.toArray()
    };
  }

  // Загрузка
  static fromJSON(json) {
    const ln = new LayerNorm(json.dim, json.epsilon);
    ln.gamma = new Tensor(json.gamma, [json.dim]);
    ln.beta = new Tensor(json.beta, [json.dim]);
    return ln;
  }
}
