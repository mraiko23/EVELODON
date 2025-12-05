import { Tensor, TensorOps } from './tensor.js';

/**
 * Функции активации для нейронной сети
 */
export class Activations {
  // ReLU (Rectified Linear Unit)
  static relu(tensor) {
    return TensorOps.map(tensor, x => Math.max(0, x));
  }

  static reluDerivative(tensor) {
    return TensorOps.map(tensor, x => x > 0 ? 1 : 0);
  }

  // GELU (Gaussian Error Linear Unit) - используется в GPT
  static gelu(tensor) {
    return TensorOps.map(tensor, x => {
      return 0.5 * x * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (x + 0.044715 * Math.pow(x, 3))));
    });
  }

  static geluDerivative(tensor) {
    return TensorOps.map(tensor, x => {
      const cdf = 0.5 * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (x + 0.044715 * Math.pow(x, 3))));
      const pdf = Math.exp(-0.5 * x * x) / Math.sqrt(2 * Math.PI);
      return cdf + x * pdf;
    });
  }

  // Sigmoid
  static sigmoid(tensor) {
    return TensorOps.map(tensor, x => 1 / (1 + Math.exp(-x)));
  }

  static sigmoidDerivative(tensor) {
    return TensorOps.map(tensor, x => {
      const s = 1 / (1 + Math.exp(-x));
      return s * (1 - s);
    });
  }

  // Tanh
  static tanh(tensor) {
    return TensorOps.map(tensor, x => Math.tanh(x));
  }

  static tanhDerivative(tensor) {
    return TensorOps.map(tensor, x => {
      const t = Math.tanh(x);
      return 1 - t * t;
    });
  }

  // Softmax для всего тензора
  static softmax(tensor) {
    // Вычисление для последней размерности
    const maxVal = TensorOps.max(tensor);
    const expTensor = TensorOps.map(tensor, x => Math.exp(x - maxVal));
    const sumExp = TensorOps.sum(expTensor);
    return TensorOps.map(expTensor, x => x / sumExp);
  }

  // Softmax для 2D тензора по строкам
  static softmax2D(tensor) {
    if (tensor.shape.length !== 2) {
      throw new Error('softmax2D требует 2D тензор');
    }

    const [rows, cols] = tensor.shape;
    const result = new Tensor(0, tensor.shape);

    for (let i = 0; i < rows; i++) {
      let maxVal = -Infinity;
      for (let j = 0; j < cols; j++) {
        maxVal = Math.max(maxVal, tensor.get(i, j));
      }

      let sumExp = 0;
      const expValues = [];
      for (let j = 0; j < cols; j++) {
        const exp = Math.exp(tensor.get(i, j) - maxVal);
        expValues.push(exp);
        sumExp += exp;
      }

      for (let j = 0; j < cols; j++) {
        result.set(expValues[j] / sumExp, i, j);
      }
    }

    return result;
  }

  // Layer Normalization
  static layerNorm(tensor, epsilon = 1e-5) {
    const mean = TensorOps.mean(tensor);
    const variance = tensor.data.reduce((sum, x) => sum + Math.pow(x - mean, 2), 0) / tensor.size;
    const std = Math.sqrt(variance + epsilon);
    
    return TensorOps.map(tensor, x => (x - mean) / std);
  }

  // Dropout (для обучения)
  static dropout(tensor, rate = 0.1) {
    if (rate === 0) return tensor.clone();
    
    const scale = 1 / (1 - rate);
    return TensorOps.map(tensor, x => {
      return Math.random() > rate ? x * scale : 0;
    });
  }
}
