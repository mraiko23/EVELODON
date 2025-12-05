/**
 * Класс Tensor для работы с многомерными массивами
 * Базовая структура данных для нейронной сети
 */
export class Tensor {
  constructor(data, shape = null) {
    if (Array.isArray(data)) {
      this.data = this.flatten(data);
      this.shape = shape || this.inferShape(data);
    } else if (typeof data === 'number') {
      // Создание тензора заполненного одним значением
      this.data = new Array(shape.reduce((a, b) => a * b, 1)).fill(data);
      this.shape = shape;
    } else {
      throw new Error('Неверный формат данных для тензора');
    }
    this.size = this.data.length;
  }

  // Определение формы массива
  inferShape(arr) {
    const shape = [];
    let current = arr;
    while (Array.isArray(current)) {
      shape.push(current.length);
      current = current[0];
    }
    return shape;
  }

  // Преобразование многомерного массива в одномерный
  flatten(arr) {
    return arr.flat(Infinity);
  }

  // Получение элемента по индексам
  get(...indices) {
    const index = this.indicesToIndex(indices);
    return this.data[index];
  }

  // Установка элемента по индексам
  set(value, ...indices) {
    const index = this.indicesToIndex(indices);
    this.data[index] = value;
  }

  // Преобразование многомерных индексов в одномерный
  indicesToIndex(indices) {
    let index = 0;
    let multiplier = 1;
    for (let i = this.shape.length - 1; i >= 0; i--) {
      index += indices[i] * multiplier;
      multiplier *= this.shape[i];
    }
    return index;
  }

  // Преобразование одномерного индекса в многомерный
  indexToIndices(index) {
    const indices = [];
    let remaining = index;
    for (let i = this.shape.length - 1; i >= 0; i--) {
      const size = this.shape[i];
      indices.unshift(remaining % size);
      remaining = Math.floor(remaining / size);
    }
    return indices;
  }

  // Изменение формы тензора
  reshape(newShape) {
    const newSize = newShape.reduce((a, b) => a * b, 1);
    if (newSize !== this.size) {
      throw new Error(`Невозможно изменить форму: размеры не совпадают (${this.size} != ${newSize})`);
    }
    return new Tensor([...this.data], newShape);
  }

  // Создание копии тензора
  clone() {
    return new Tensor([...this.data], [...this.shape]);
  }

  // Преобразование в многомерный массив
  toArray() {
    if (this.shape.length === 1) {
      return [...this.data];
    }
    return this.unflatten(this.data, this.shape);
  }

  unflatten(data, shape) {
    if (shape.length === 1) {
      return data.slice(0, shape[0]);
    }
    const result = [];
    const size = shape.slice(1).reduce((a, b) => a * b, 1);
    for (let i = 0; i < shape[0]; i++) {
      result.push(this.unflatten(data.slice(i * size, (i + 1) * size), shape.slice(1)));
    }
    return result;
  }

  // Вывод информации о тензоре
  toString() {
    return `Tensor(shape=[${this.shape.join(', ')}], size=${this.size})`;
  }
}

/**
 * Математические операции с тензорами
 */
export class TensorOps {
  // Сложение тензоров или тензора и скаляра
  static add(a, b) {
    if (typeof b === 'number') {
      const result = a.clone();
      for (let i = 0; i < result.size; i++) {
        result.data[i] += b;
      }
      return result;
    }
    
    if (!this.shapesMatch(a.shape, b.shape)) {
      throw new Error(`Формы не совпадают: [${a.shape}] и [${b.shape}]`);
    }
    
    const result = a.clone();
    for (let i = 0; i < result.size; i++) {
      result.data[i] += b.data[i];
    }
    return result;
  }

  // Вычитание
  static subtract(a, b) {
    if (typeof b === 'number') {
      const result = a.clone();
      for (let i = 0; i < result.size; i++) {
        result.data[i] -= b;
      }
      return result;
    }
    
    if (!this.shapesMatch(a.shape, b.shape)) {
      throw new Error(`Формы не совпадают: [${a.shape}] и [${b.shape}]`);
    }
    
    const result = a.clone();
    for (let i = 0; i < result.size; i++) {
      result.data[i] -= b.data[i];
    }
    return result;
  }

  // Умножение поэлементное
  static multiply(a, b) {
    if (typeof b === 'number') {
      const result = a.clone();
      for (let i = 0; i < result.size; i++) {
        result.data[i] *= b;
      }
      return result;
    }
    
    if (!this.shapesMatch(a.shape, b.shape)) {
      throw new Error(`Формы не совпадают: [${a.shape}] и [${b.shape}]`);
    }
    
    const result = a.clone();
    for (let i = 0; i < result.size; i++) {
      result.data[i] *= b.data[i];
    }
    return result;
  }

  // Деление
  static divide(a, b) {
    if (typeof b === 'number') {
      const result = a.clone();
      for (let i = 0; i < result.size; i++) {
        result.data[i] /= b;
      }
      return result;
    }
    
    if (!this.shapesMatch(a.shape, b.shape)) {
      throw new Error(`Формы не совпадают: [${a.shape}] и [${b.shape}]`);
    }
    
    const result = a.clone();
    for (let i = 0; i < result.size; i++) {
      result.data[i] /= b.data[i];
    }
    return result;
  }

  // Матричное умножение
  static matmul(a, b) {
    if (a.shape.length !== 2 || b.shape.length !== 2) {
      throw new Error('Матричное умножение требует 2D тензоры');
    }
    
    const [m, n] = a.shape;
    const [n2, p] = b.shape;
    
    if (n !== n2) {
      throw new Error(`Несовместимые размеры для матричного умножения: [${a.shape}] и [${b.shape}]`);
    }
    
    const result = new Tensor(0, [m, p]);
    
    for (let i = 0; i < m; i++) {
      for (let j = 0; j < p; j++) {
        let sum = 0;
        for (let k = 0; k < n; k++) {
          sum += a.get(i, k) * b.get(k, j);
        }
        result.set(sum, i, j);
      }
    }
    
    return result;
  }

  // Транспонирование матрицы
  static transpose(tensor) {
    if (tensor.shape.length !== 2) {
      throw new Error('Транспонирование поддерживается только для 2D тензоров');
    }
    
    const [rows, cols] = tensor.shape;
    const result = new Tensor(0, [cols, rows]);
    
    for (let i = 0; i < rows; i++) {
      for (let j = 0; j < cols; j++) {
        result.set(tensor.get(i, j), j, i);
      }
    }
    
    return result;
  }

  // Применение функции к каждому элементу
  static map(tensor, fn) {
    const result = tensor.clone();
    for (let i = 0; i < result.size; i++) {
      result.data[i] = fn(result.data[i], i);
    }
    return result;
  }

  // Сумма всех элементов
  static sum(tensor) {
    return tensor.data.reduce((a, b) => a + b, 0);
  }

  // Среднее значение
  static mean(tensor) {
    return this.sum(tensor) / tensor.size;
  }

  // Максимальное значение
  static max(tensor) {
    return Math.max(...tensor.data);
  }

  // Минимальное значение
  static min(tensor) {
    return Math.min(...tensor.data);
  }

  // Проверка совпадения форм
  static shapesMatch(shape1, shape2) {
    if (shape1.length !== shape2.length) return false;
    return shape1.every((dim, i) => dim === shape2[i]);
  }

  // Конкатенация тензоров по оси
  static concat(tensors, axis = 0) {
    if (tensors.length === 0) {
      throw new Error('Нужен хотя бы один тензор для конкатенации');
    }

    const firstShape = tensors[0].shape;
    const ndim = firstShape.length;

    if (axis < 0 || axis >= ndim) {
      throw new Error(`Неверная ось: ${axis}`);
    }

    // Проверка совместимости форм
    for (let i = 1; i < tensors.length; i++) {
      for (let j = 0; j < ndim; j++) {
        if (j !== axis && tensors[i].shape[j] !== firstShape[j]) {
          throw new Error('Несовместимые формы для конкатенации');
        }
      }
    }

    // Вычисление новой формы
    const newShape = [...firstShape];
    newShape[axis] = tensors.reduce((sum, t) => sum + t.shape[axis], 0);

    const result = new Tensor(0, newShape);
    let offset = 0;

    // Простая реализация для 2D случая (axis=0)
    if (ndim === 2 && axis === 0) {
      for (const tensor of tensors) {
        for (let i = 0; i < tensor.shape[0]; i++) {
          for (let j = 0; j < tensor.shape[1]; j++) {
            result.set(tensor.get(i, j), offset + i, j);
          }
        }
        offset += tensor.shape[0];
      }
    }

    return result;
  }
}
