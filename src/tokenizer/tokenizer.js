/**
 * Токенизатор для преобразования текста в числовые последовательности
 * Использует Byte Pair Encoding (BPE) подход
 */
export class Tokenizer {
  constructor() {
    this.vocab = new Map(); // токен -> id
    this.reverseVocab = new Map(); // id -> токен
    this.nextId = 0;
    
    // Специальные токены
    this.specialTokens = {
      PAD: '<PAD>',
      UNK: '<UNK>',
      BOS: '<BOS>', // Beginning of sequence
      EOS: '<EOS>', // End of sequence
      MASK: '<MASK>'
    };
    
    // Добавляем специальные токены в словарь
    Object.values(this.specialTokens).forEach(token => {
      this.addToken(token);
    });
  }

  // Добавление токена в словарь
  addToken(token) {
    if (!this.vocab.has(token)) {
      this.vocab.set(token, this.nextId);
      this.reverseVocab.set(this.nextId, token);
      this.nextId++;
    }
    return this.vocab.get(token);
  }

  // Получение ID токена
  getTokenId(token) {
    return this.vocab.get(token) ?? this.vocab.get(this.specialTokens.UNK);
  }

  // Получение токена по ID
  getToken(id) {
    return this.reverseVocab.get(id) ?? this.specialTokens.UNK;
  }

  // Базовая токенизация текста (по словам и символам)
  tokenize(text) {
    // Нормализация текста
    text = text.toLowerCase().trim();
    
    // Разбиение на слова и знаки препинания
    const tokens = [];
    let currentWord = '';
    
    for (let i = 0; i < text.length; i++) {
      const char = text[i];
      
      if (/[a-zа-яё0-9]/i.test(char)) {
        currentWord += char;
      } else {
        if (currentWord) {
          tokens.push(currentWord);
          currentWord = '';
        }
        if (char.trim()) {
          tokens.push(char);
        }
      }
    }
    
    if (currentWord) {
      tokens.push(currentWord);
    }
    
    return tokens;
  }

  // Кодирование текста в последовательность ID
  encode(text, addSpecialTokens = true) {
    const tokens = this.tokenize(text);
    const ids = [];
    
    if (addSpecialTokens) {
      ids.push(this.vocab.get(this.specialTokens.BOS));
    }
    
    for (const token of tokens) {
      // Если токена нет в словаре, добавляем его
      if (!this.vocab.has(token)) {
        this.addToken(token);
      }
      ids.push(this.vocab.get(token));
    }
    
    if (addSpecialTokens) {
      ids.push(this.vocab.get(this.specialTokens.EOS));
    }
    
    return ids;
  }

  // Декодирование последовательности ID обратно в текст
  decode(ids, skipSpecialTokens = true) {
    const tokens = [];
    const specialTokenIds = new Set(
      Object.values(this.specialTokens).map(t => this.vocab.get(t))
    );
    
    for (const id of ids) {
      if (skipSpecialTokens && specialTokenIds.has(id)) {
        continue;
      }
      
      const token = this.reverseVocab.get(id);
      if (token) {
        tokens.push(token);
      }
    }
    
    // Восстановление текста
    let text = '';
    for (let i = 0; i < tokens.length; i++) {
      const token = tokens[i];
      
      // Добавляем пробел перед токеном, если это не знак препинания
      if (i > 0 && /[a-zа-яё0-9]/i.test(token[0])) {
        text += ' ';
      }
      
      text += token;
    }
    
    return text.trim();
  }

  // Обучение словаря на корпусе текстов
  fit(texts, maxVocabSize = 10000) {
    console.log('Обучение токенизатора...');
    
    // Подсчет частоты токенов
    const tokenFreq = new Map();
    
    for (const text of texts) {
      const tokens = this.tokenize(text);
      for (const token of tokens) {
        tokenFreq.set(token, (tokenFreq.get(token) || 0) + 1);
      }
    }
    
    // Сортировка по частоте
    const sortedTokens = Array.from(tokenFreq.entries())
      .sort((a, b) => b[1] - a[1])
      .slice(0, maxVocabSize - Object.keys(this.specialTokens).length);
    
    // Добавление наиболее частых токенов в словарь
    for (const [token, _] of sortedTokens) {
      this.addToken(token);
    }
    
    console.log(`Словарь создан: ${this.vocab.size} токенов`);
    return this;
  }

  // Паддинг последовательности до определенной длины
  pad(ids, maxLength, padId = null) {
    if (padId === null) {
      padId = this.vocab.get(this.specialTokens.PAD);
    }
    
    if (ids.length >= maxLength) {
      return ids.slice(0, maxLength);
    }
    
    const padded = [...ids];
    while (padded.length < maxLength) {
      padded.push(padId);
    }
    
    return padded;
  }

  // Сохранение словаря
  toJSON() {
    return {
      vocab: Array.from(this.vocab.entries()),
      nextId: this.nextId,
      specialTokens: this.specialTokens
    };
  }

  // Загрузка словаря
  static fromJSON(json) {
    const tokenizer = new Tokenizer();
    tokenizer.vocab = new Map(json.vocab);
    tokenizer.reverseVocab = new Map(json.vocab.map(([k, v]) => [v, k]));
    tokenizer.nextId = json.nextId;
    tokenizer.specialTokens = json.specialTokens;
    return tokenizer;
  }

  // Размер словаря
  get vocabSize() {
    return this.vocab.size;
  }
}
