import { Tensor, TensorOps } from '../math/tensor.js';

/**
 * Базовый класс оптимизатора
 */
export class Optimizer {
  constructor(learningRate = 0.001) {
    this.learningRate = learningRate;
  }

  step(parameters, gradients) {
    throw new Error('Метод step должен быть реализован в подклассе');
  }
}

/**
 * Стохастический градиентный спуск (SGD)
 */
export class SGD extends Optimizer {
  constructor(learningRate = 0.001, momentum = 0) {
    super(learningRate);
    this.momentum = momentum;
    this.velocities = new Map();
  }

  step(parameters, gradients) {
    for (let i = 0; i < parameters.length; i++) {
      const param = parameters[i];
      const grad = gradients[i];

      if (!this.velocities.has(i)) {
        this.velocities.set(i, param.clone());
        // Инициализация нулями
        for (let j = 0; j < param.size; j++) {
          this.velocities.get(i).data[j] = 0;
        }
      }

      const velocity = this.velocities.get(i);

      // Обновление скорости и параметров
      for (let j = 0; j < param.size; j++) {
        velocity.data[j] = this.momentum * velocity.data[j] + this.learningRate * grad.data[j];
        param.data[j] -= velocity.data[j];
      }
    }
  }
}

/**
 * Adam оптимизатор
 * Adaptive Moment Estimation
 */
export class Adam extends Optimizer {
  constructor(learningRate = 0.001, beta1 = 0.9, beta2 = 0.999, epsilon = 1e-8) {
    super(learningRate);
    this.beta1 = beta1;
    this.beta2 = beta2;
    this.epsilon = epsilon;
    this.t = 0; // Временной шаг

    // Первые моменты (mean)
    this.m = new Map();
    // Вторые моменты (variance)
    this.v = new Map();
  }

  step(parameters, gradients) {
    this.t++;

    for (let i = 0; i < parameters.length; i++) {
      const param = parameters[i];
      const grad = gradients[i];

      // Инициализация моментов
      if (!this.m.has(i)) {
        this.m.set(i, param.clone());
        this.v.set(i, param.clone());

        // Заполняем нулями
        for (let j = 0; j < param.size; j++) {
          this.m.get(i).data[j] = 0;
          this.v.get(i).data[j] = 0;
        }
      }

      const m = this.m.get(i);
      const v = this.v.get(i);

      // Обновление моментов
      for (let j = 0; j < param.size; j++) {
        // Первый момент (momentum)
        m.data[j] = this.beta1 * m.data[j] + (1 - this.beta1) * grad.data[j];

        // Второй момент (RMSprop)
        v.data[j] = this.beta2 * v.data[j] + (1 - this.beta2) * grad.data[j] * grad.data[j];

        // Bias correction
        const mHat = m.data[j] / (1 - Math.pow(this.beta1, this.t));
        const vHat = v.data[j] / (1 - Math.pow(this.beta2, this.t));

        // Обновление параметров
        param.data[j] -= this.learningRate * mHat / (Math.sqrt(vHat) + this.epsilon);
      }
    }
  }

  reset() {
    this.t = 0;
    this.m.clear();
    this.v.clear();
  }
}

/**
 * AdamW оптимизатор (Adam с weight decay)
 */
export class AdamW extends Adam {
  constructor(learningRate = 0.001, beta1 = 0.9, beta2 = 0.999, epsilon = 1e-8, weightDecay = 0.01) {
    super(learningRate, beta1, beta2, epsilon);
    this.weightDecay = weightDecay;
  }

  step(parameters, gradients) {
    this.t++;

    for (let i = 0; i < parameters.length; i++) {
      const param = parameters[i];
      const grad = gradients[i];

      // Инициализация моментов
      if (!this.m.has(i)) {
        this.m.set(i, param.clone());
        this.v.set(i, param.clone());

        for (let j = 0; j < param.size; j++) {
          this.m.get(i).data[j] = 0;
          this.v.get(i).data[j] = 0;
        }
      }

      const m = this.m.get(i);
      const v = this.v.get(i);

      // Обновление моментов и параметров
      for (let j = 0; j < param.size; j++) {
        // Weight decay
        param.data[j] *= (1 - this.learningRate * this.weightDecay);

        // Первый момент
        m.data[j] = this.beta1 * m.data[j] + (1 - this.beta1) * grad.data[j];

        // Второй момент
        v.data[j] = this.beta2 * v.data[j] + (1 - this.beta2) * grad.data[j] * grad.data[j];

        // Bias correction
        const mHat = m.data[j] / (1 - Math.pow(this.beta1, this.t));
        const vHat = v.data[j] / (1 - Math.pow(this.beta2, this.t));

        // Обновление параметров
        param.data[j] -= this.learningRate * mHat / (Math.sqrt(vHat) + this.epsilon);
      }
    }
  }
}
