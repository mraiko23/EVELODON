import { Tensor, TensorOps } from '../math/tensor.js';
import { MultiHeadAttention, SelfAttention } from './attention.js';
import { FeedForward, LayerNorm } from './feedforward.js';
import { Activations } from '../math/activations.js';

/**
 * Transformer Block
 * Один слой трансформера, включающий:
 * - Multi-Head Attention
 * - Feed-Forward Network
 * - Layer Normalization
 * - Residual connections
 */
export class TransformerBlock {
  constructor(embeddingDim, numHeads, hiddenDim, dropout = 0.1) {
    this.embeddingDim = embeddingDim;
    this.numHeads = numHeads;
    this.hiddenDim = hiddenDim;
    this.dropout = dropout;
    
    // Multi-Head Attention
    this.attention = new MultiHeadAttention(embeddingDim, numHeads);
    
    // Feed-Forward Network
    this.feedForward = new FeedForward(embeddingDim, hiddenDim, dropout);
    
    // Layer Normalization
    this.norm1 = new LayerNorm(embeddingDim);
    this.norm2 = new LayerNorm(embeddingDim);
  }

  forward(x, mask = null, training = false) {
    // x shape: [seqLen, embeddingDim]
    
    // Multi-Head Attention с residual connection и layer norm
    // Pre-LN архитектура (норма перед attention)
    const normed1 = this.norm1.forward(x);
    const { output: attnOutput } = this.attention.forward(normed1, mask);
    
    // Residual connection
    let x1 = this.addResidual(x, attnOutput);
    
    // Feed-Forward с residual connection и layer norm
    const normed2 = this.norm2.forward(x1);
    const ffOutput = this.feedForward.forward(normed2, training);
    
    // Residual connection
    let output = this.addResidual(x1, ffOutput);
    
    return output;
  }

  // Добавление residual connection
  addResidual(x, residual) {
    const result = x.clone();
    for (let i = 0; i < result.size; i++) {
      result.data[i] += residual.data[i];
    }
    return result;
  }

  // Клонирование
  clone() {
    const clone = new TransformerBlock(
      this.embeddingDim,
      this.numHeads,
      this.hiddenDim,
      this.dropout
    );
    clone.attention = this.attention.clone();
    clone.feedForward = this.feedForward.clone();
    clone.norm1 = this.norm1.clone();
    clone.norm2 = this.norm2.clone();
    return clone;
  }

  // Сохранение
  toJSON() {
    return {
      embeddingDim: this.embeddingDim,
      numHeads: this.numHeads,
      hiddenDim: this.hiddenDim,
      dropout: this.dropout,
      attention: this.attention.toJSON(),
      feedForward: this.feedForward.toJSON(),
      norm1: this.norm1.toJSON(),
      norm2: this.norm2.toJSON()
    };
  }

  // Загрузка
  static fromJSON(json) {
    const block = new TransformerBlock(
      json.embeddingDim,
      json.numHeads,
      json.hiddenDim,
      json.dropout
    );
    block.attention = MultiHeadAttention.fromJSON(json.attention);
    block.feedForward = FeedForward.fromJSON(json.feedForward);
    block.norm1 = LayerNorm.fromJSON(json.norm1);
    block.norm2 = LayerNorm.fromJSON(json.norm2);
    return block;
  }
}

/**
 * Стек Transformer Blocks
 */
export class TransformerStack {
  constructor(numLayers, embeddingDim, numHeads, hiddenDim, dropout = 0.1) {
    this.numLayers = numLayers;
    this.embeddingDim = embeddingDim;
    this.numHeads = numHeads;
    this.hiddenDim = hiddenDim;
    this.dropout = dropout;
    
    // Создаем стек transformer blocks
    this.layers = [];
    for (let i = 0; i < numLayers; i++) {
      this.layers.push(new TransformerBlock(embeddingDim, numHeads, hiddenDim, dropout));
    }
    
    // Финальная layer normalization
    this.finalNorm = new LayerNorm(embeddingDim);
  }

  forward(x, mask = null, training = false) {
    let output = x;
    
    // Проходим через все слои
    for (const layer of this.layers) {
      output = layer.forward(output, mask, training);
    }
    
    // Финальная нормализация
    output = this.finalNorm.forward(output);
    
    return output;
  }

  // Клонирование
  clone() {
    const clone = new TransformerStack(
      this.numLayers,
      this.embeddingDim,
      this.numHeads,
      this.hiddenDim,
      this.dropout
    );
    clone.layers = this.layers.map(l => l.clone());
    clone.finalNorm = this.finalNorm.clone();
    return clone;
  }

  // Сохранение
  toJSON() {
    return {
      numLayers: this.numLayers,
      embeddingDim: this.embeddingDim,
      numHeads: this.numHeads,
      hiddenDim: this.hiddenDim,
      dropout: this.dropout,
      layers: this.layers.map(l => l.toJSON()),
      finalNorm: this.finalNorm.toJSON()
    };
  }

  // Загрузка
  static fromJSON(json) {
    const stack = new TransformerStack(
      json.numLayers,
      json.embeddingDim,
      json.numHeads,
      json.hiddenDim,
      json.dropout
    );
    stack.layers = json.layers.map(l => TransformerBlock.fromJSON(l));
    stack.finalNorm = LayerNorm.fromJSON(json.finalNorm);
    return stack;
  }
}
