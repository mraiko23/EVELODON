/**
 * OpenRouter API клиент для получения обучающих данных
 */

export class OpenRouterClient {
  constructor(apiKey) {
    this.apiKey = apiKey;
    this.baseUrl = 'https://openrouter.ai/api/v1/chat/completions';
    this.model = 'amazon/nova-2-lite-v1:free';
  }

  /**
   * Отправка запроса к модели
   */
  async query(messages, options = {}) {
    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), 60000); // 60 секунд таймаут
    
    try {
      console.log('\n🔍 [DEBUG] Отправка запроса к OpenRouter...');
      console.log('📤 Модель:', this.model);
      console.log('📤 Max tokens: БЕЗ ОГРАНИЧЕНИЙ (полный ответ)');
      
      const requestBody = {
        model: this.model,
        messages: messages,
        temperature: options.temperature || 0.8,
        // НЕТ ОГРАНИЧЕНИЯ НА ТОКЕНЫ - пусть генерирует полный ответ!
        // max_tokens не указываем чтобы модель сама решала когда закончить
        top_p: options.topP || 0.9,
        stream: false  // Явно выключаем стриминг
      };
      
      const startTime = Date.now();
      
      const response = await fetch(this.baseUrl, {
        method: 'POST',
        headers: {
          'Authorization': `Bearer ${this.apiKey}`,
          'Content-Type': 'application/json',
          'HTTP-Referer': 'https://evelodon.ai',
          'X-Title': 'EVELODON Training'
        },
        body: JSON.stringify(requestBody),
        signal: controller.signal
      });

      clearTimeout(timeout);
      const responseTime = Date.now() - startTime;
      console.log(`⏱️  Время ответа: ${responseTime}ms`);

      if (!response.ok) {
        const error = await response.text();
        console.error(`❌ API Error ${response.status}:`, error);
        throw new Error(`OpenRouter API error: ${response.status}`);
      }

      const rawText = await response.text();
      console.log(`📦 Размер ответа: ${rawText.length} символов`);
      
      const data = JSON.parse(rawText);
      
      console.log('🔍 [DEBUG] Структура ответа:', {
        hasChoices: !!data.choices,
        choicesLength: data.choices?.length || 0,
        usage: data.usage,
        model: data.model
      });
      
      if (!data.choices || data.choices.length === 0) {
        console.error('❌ API вернул пустой ответ');
        throw new Error('No response from API');
      }

      const content = data.choices[0].message.content;
      const finishReason = data.choices[0].finish_reason;
      
      console.log('📝 Длина контента:', content?.length || 0, 'символов');
      console.log('🏁 Finish reason:', finishReason);
      console.log('💬 Первые 200 символов:', content?.substring(0, 200));
      
      // Проверяем причину завершения
      if (finishReason === 'length') {
        console.warn('⚠️  ВНИМАНИЕ: Ответ обрезан по длине! Увеличиваю max_tokens...');
      }
      
      // Временно убираем проверку минимальной длины для отладки
      if (!content || content.trim().length === 0) {
        console.error('❌ Ответ пустой!');
        return null;
      }
      
      if (content.trim().length < 100) {
        console.warn(`⚠️  Ответ короткий: ${content.trim().length} символов (но сохраняем)`);
      }

      return content.trim();
    } catch (error) {
      clearTimeout(timeout);
      if (error.name === 'AbortError') {
        console.error('❌ Таймаут запроса (60 секунд)');
      } else {
        console.error('❌ Ошибка запроса к OpenRouter:', error.message);
      }
      return null;
    }
  }

  /**
   * Проверка доступности API
   */
  async testConnection() {
    try {
      const response = await this.query([
        { role: 'user', content: 'Привет! Это тест соединения.' }
      ]);
      return response !== null;
    } catch (error) {
      return false;
    }
  }
}
