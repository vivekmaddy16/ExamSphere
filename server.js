require('dotenv').config({ path: '.env.local' });
const express = require('express');
const cors = require('cors');

const app = express();

app.use(cors());
app.use(express.json({ limit: '50mb' }));

const GROK_API_KEY = process.env.api_key || process.env.NVIDIA_API_KEY;
const MODEL_NAME = 'deepseek-ai/deepseek-v4-flash';
const REQUEST_TIMEOUT_MS = Math.max(parseInt(process.env.NVIDIA_TIMEOUT_MS, 10) || 180000, 1000);
const DEFAULT_REASONING_EFFORT = process.env.NVIDIA_REASONING_EFFORT || 'none';

if (!GROK_API_KEY) {
  console.warn('[proxy] Missing env var api_key or NVIDIA_API_KEY. Set it before starting the server.');
}

function isValidMessages(messages) {
  if (!Array.isArray(messages) || messages.length === 0) return false;

  return messages.every(message => {
    if (!message || typeof message !== 'object') return false;
    const roleOk = typeof message.role === 'string' && message.role.trim().length > 0;
    const contentOk = typeof message.content === 'string' || Array.isArray(message.content);
    return roleOk && contentOk;
  });
}

app.post('/api/generate', async (req, res) => {
  try {
    const { messages, max_tokens } = req.body || {};

    if (!isValidMessages(messages)) {
      return res.status(400).json({
        error: 'Invalid request body: messages must be an array of {role, content} objects where content is a string or array.',
        receivedType: typeof messages,
        receivedValue: Array.isArray(messages)
          ? `Array(length=${messages.length})`
          : String(messages)
      });
    }

    if (!GROK_API_KEY) {
      return res.status(500).json({
        error: 'Server misconfiguration: missing api_key env var for NVIDIA DeepSeek'
      });
    }

    const safeMaxTokens = Math.min(Math.max(parseInt(max_tokens, 10) || 8000, 100), 16000);
    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS);

    console.log(`[proxy] /api/generate model=${MODEL_NAME} messages=${messages.length} max_tokens=${safeMaxTokens}`);

    const startedAt = Date.now();
    let response;

    try {
      response = await fetch('https://integrate.api.nvidia.com/v1/chat/completions', {
        method: 'POST',
        headers: {
          'Accept': 'application/json',
          'Content-Type': 'application/json',
          'Authorization': `Bearer ${GROK_API_KEY}`
        },
        body: JSON.stringify({
          model: MODEL_NAME,
          messages,
          temperature: 0.3,
          top_p: 1,
          max_tokens: safeMaxTokens,
          reasoning_effort: DEFAULT_REASONING_EFFORT,
          stream: false
        }),
        signal: controller.signal
      });
    } catch (error) {
      if (error?.name === 'AbortError') {
        throw new Error(`API request timeout after ${Math.round(REQUEST_TIMEOUT_MS / 1000)}s`);
      }
      throw error;
    } finally {
      clearTimeout(timeoutId);
    }

    const elapsed = Date.now() - startedAt;
    console.log(`[proxy] NVIDIA API responded in ${elapsed}ms with status ${response.status}`);

    let upstreamText = '';
    try {
      upstreamText = await response.text();
    } catch {
      upstreamText = '';
    }

    let upstream;
    try {
      upstream = upstreamText ? JSON.parse(upstreamText) : {};
    } catch {
      upstream = { raw: upstreamText };
    }

    if (!response.ok) {
      console.error('[proxy] NVIDIA DeepSeek API error:', {
        status: response.status,
        error: upstream?.error || upstream
      });
      return res.status(502).json({
        error: 'NVIDIA DeepSeek API request failed',
        upstreamStatus: response.status,
        upstream: upstream?.error || upstream
      });
    }

    return res.json(upstream);
  } catch (error) {
    console.error('[proxy] error:', error);
    return res.status(500).json({
      error: error?.message || 'Unknown server error'
    });
  }
});

app.get('/health', (_req, res) => {
  res.json({
    status: 'ok',
    model: MODEL_NAME,
    provider: 'NVIDIA DeepSeek',
    timeoutMs: REQUEST_TIMEOUT_MS,
    reasoningEffort: DEFAULT_REASONING_EFFORT
  });
});

const PORT = process.env.PORT || 3000;
app.listen(PORT, () => {
  console.log(`NVIDIA DeepSeek proxy server running on http://localhost:${PORT}`);
  console.log(`API key configured: ${GROK_API_KEY ? 'YES' : 'NO - set api_key env var'}`);
  console.log(`Proxy timeout: ${REQUEST_TIMEOUT_MS}ms`);
  console.log(`Reasoning effort: ${DEFAULT_REASONING_EFFORT}`);
});
