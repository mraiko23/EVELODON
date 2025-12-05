/**
 * EVELODON - Языковая модель ИИ
 * Главный файл экспорта
 */

// Математические операции
export { Tensor, TensorOps } from './src/math/tensor.js';
export { Activations } from './src/math/activations.js';
export { Initializers } from './src/math/initializers.js';

// Токенизация
export { Tokenizer } from './src/tokenizer/tokenizer.js';
export { Embeddings, PositionalEncoding } from './src/tokenizer/embeddings.js';

// Модель
export { SelfAttention, MultiHeadAttention } from './src/model/attention.js';
export { FeedForward, LayerNorm } from './src/model/feedforward.js';
export { TransformerBlock, TransformerStack } from './src/model/transformer.js';
export { EvelodonModel } from './src/model/evelodon.js';

// Обучение
export { Optimizer, SGD, Adam, AdamW } from './src/training/optimizer.js';
export { Trainer } from './src/training/trainer.js';

// API
export { EvelodonAPI } from './src/api/evelodon-api.js';

// Версия по умолчанию
export { EvelodonAPI as default } from './src/api/evelodon-api.js';
