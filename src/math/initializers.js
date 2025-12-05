import { Tensor } from './tensor.js';

/**
 * Инициализаторы весов для нейронной сети
 */
export class Initializers {
  // Случайная инициализация (нормальное распределение)
  static randomNormal(shape, mean = 0, std = 1) {
    const size = shape.reduce((a, b) => a * b, 1);
    const data = new Array(size);
    
    for (let i = 0; i < size; i++) {
      // Box-Muller transform для генерации нормального распределения
      const u1 = Math.random();
      const u2 = Math.random();
      const z = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
      data[i] = mean + z * std;
    }
    
    return new Tensor(data, shape);
  }

  // Равномерное распределение
  static randomUniform(shape, min = -1, max = 1) {
    const size = shape.reduce((a, b) => a * b, 1);
    const data = new Array(size);
    
    for (let i = 0; i < size; i++) {
      data[i] = min + Math.random() * (max - min);
    }
    
    return new Tensor(data, shape);
  }

  // Xavier/Glorot инициализация
  static xavier(shape) {
    const [fanIn, fanOut] = shape.length >= 2 ? [shape[0], shape[1]] : [1, shape[0]];
    const limit = Math.sqrt(6 / (fanIn + fanOut));
    return this.randomUniform(shape, -limit, limit);
  }

  // He инициализация (для ReLU)
  static he(shape) {
    const fanIn = shape.length >= 2 ? shape[0] : shape[0];
    const std = Math.sqrt(2 / fanIn);
    return this.randomNormal(shape, 0, std);
  }

  // Нулевая инициализация
  static zeros(shape) {
    return new Tensor(0, shape);
  }

  // Единичная инициализация
  static ones(shape) {
    return new Tensor(1, shape);
  }

  // Константная инициализация
  static constant(shape, value) {
    return new Tensor(value, shape);
  }
}
