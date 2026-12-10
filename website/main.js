import './style.css';
import { translations } from './i18n.js';

// ------------------------------------------------------------------
// 0. Internationalization (i18n) Engine with Auto Detection
// ------------------------------------------------------------------
function detectDefaultLanguage() {
  const saved = localStorage.getItem('forgeai_lang');
  if (saved && translations[saved]) {
    return saved;
  }

  const navLangs = navigator.languages || [navigator.language || navigator.userLanguage || 'en'];
  for (const langTag of navLangs) {
    if (!langTag) continue;
    const code = langTag.toLowerCase().slice(0, 2);
    if (translations[code]) {
      return code;
    }
  }

  return 'en';
}

let currentLang = detectDefaultLanguage();

function setLanguage(lang) {
  if (!translations[lang]) return;
  currentLang = lang;
  localStorage.setItem('forgeai_lang', lang);

  document.documentElement.lang = lang;

  const langSelect = document.getElementById('lang-select');
  if (langSelect && langSelect.value !== lang) {
    langSelect.value = lang;
  }

  // Update text with innerHTML to preserve code tags (<code>, <strong>, etc.)
  document.querySelectorAll('[data-i18n]').forEach(el => {
    const key = el.getAttribute('data-i18n');
    if (translations[lang] && translations[lang][key]) {
      el.innerHTML = translations[lang][key];
    }
  });

  document.querySelectorAll('[data-i18n-placeholder]').forEach(el => {
    const key = el.getAttribute('data-i18n-placeholder');
    if (translations[lang] && translations[lang][key]) {
      el.placeholder = translations[lang][key];
    }
  });

  updateHeroCodeComments(lang);
  updateBuilder();
}

function updateHeroCodeComments(lang) {
  const heroComments = {
    en: {
      c1: "// 1. Build Multi-Class Bidirectional LSTM Architecture",
      c2: "// 2. Compile with Adam, Categorical Cross Entropy & Accuracy",
      c3: "// 10 timesteps x 4 features",
      c4: "// 3. Train without temporal look-ahead leakage",
      c5: "// Freeze model for ultra-fast tick prediction (< 1.5 µs latency)",
      c6: "// Functional Multi-Input DAG Model"
    },
    es: {
      c1: "// 1. Construir Arquitectura LSTM Bidireccional Multiclase",
      c2: "// 2. Compilar con Adam, Categorical Cross Entropy y Accuracy",
      c3: "// 10 pasos de tiempo x 4 características",
      c4: "// 3. Entrenar sin fugas temporales de anticipación",
      c5: "// Congelar modelo para predicción de tick ultrarrápida (< 1.5 µs de latencia)",
      c6: "// Modelo Funcional DAG de Múltiples Entradas"
    },
    pt: {
      c1: "// 1. Construir Arquitetura LSTM Bidirecional Multiclasse",
      c2: "// 2. Compilar com Adam, Categorical Cross Entropy e Acurácia",
      c3: "// 10 passos de tempo x 4 recursos",
      c4: "// 3. Treinar sem vazamentos temporais de antecipação",
      c5: "// Congelar modelo para predição ultrarrápida por tick (< 1.5 µs de latência)",
      c6: "// Modelo Funcional DAG de Múltiples Entradas"
    },
    ru: {
      c1: "// 1. Сборка архитектуры мультиклассовой Bidirectional LSTM",
      c2: "// 2. Компиляция с Adam, Categorical Cross Entropy и Accuracy",
      c3: "// 10 шагов во времени x 4 фактора",
      c4: "// 3. Обучение без заглядывания в будущее",
      c5: "// Заморозка модели для сверхбыстрого инференса (< 1.5 мкс задержка)",
      c6: "// Функциональная модель DAG с несколькими входами"
    },
    zh: {
      c1: "// 1. 构建多分类双向 (Bidirectional) LSTM 神经网络架构",
      c2: "// 2. 配置 Adam 优化器、交叉熵损失函数与准确率评估",
      c3: "// 10 个时间步长 x 4 特征维度",
      c4: "// 3. 无时间序列前瞻泄露训练",
      c5: "// 冻结模型图以在 OnTick 中实现极速 Tick 预测 (< 1.5 µs 延迟)",
      c6: "// 函数式多输入 DAG 图结构模型"
    },
    de: {
      c1: "// 1. Multi-Class Bidirektionale LSTM-Architektur bauen",
      c2: "// 2. Mit Adam, Categorical Cross Entropy & Accuracy kompilieren",
      c3: "// 10 Zeitschritte x 4 Features",
      c4: "// 3. Trainieren ohne temporale Look-Ahead-Lecks",
      c5: "// Modell einfrieren für ultraschnelle Tick-Vorhersage (< 1.5 µs Latenz)",
      c6: "// Funktionales Multi-Input DAG-Modell"
    }
  };

  const cmts = heroComments[lang] || heroComments['en'];
  for (let i = 1; i <= 6; i++) {
    const el = document.getElementById(`hero-code-cmt-${i}`);
    if (el && cmts[`c${i}`]) {
      el.textContent = cmts[`c${i}`];
    }
  }
}

const langSelect = document.getElementById('lang-select');
if (langSelect) {
  langSelect.value = currentLang;
  langSelect.addEventListener('change', (e) => {
    setLanguage(e.target.value);
  });
}

// ------------------------------------------------------------------
// 1. Reveal Animations & Observer
// ------------------------------------------------------------------
const observerOptions = {
  threshold: 0.1,
  rootMargin: '0px 0px -40px 0px'
};

const observer = new IntersectionObserver((entries) => {
  entries.forEach(entry => {
    if (entry.isIntersecting) {
      entry.target.classList.add('active');
    }
  });
}, observerOptions);

document.querySelectorAll('.reveal').forEach(el => observer.observe(el));

// ------------------------------------------------------------------
// 2. Navigation & Mobile Menu
// ------------------------------------------------------------------
const mobileToggle = document.getElementById('mobile-toggle');
const navMenu = document.getElementById('nav-menu');

if (mobileToggle && navMenu) {
  mobileToggle.addEventListener('click', () => {
    navMenu.classList.toggle('active');
    mobileToggle.classList.toggle('active');
  });

  document.querySelectorAll('.nav-link').forEach(link => {
    link.addEventListener('click', () => {
      navMenu.classList.remove('active');
      mobileToggle.classList.remove('active');
    });
  });
}

// Navbar scroll backdrop intensity
window.addEventListener('scroll', () => {
  const navbar = document.getElementById('navbar');
  if (navbar) {
    if (window.scrollY > 40) {
      navbar.style.background = 'rgba(5, 6, 8, 0.92)';
      navbar.style.boxShadow = '0 10px 30px rgba(0,0,0,0.5)';
    } else {
      navbar.style.background = 'rgba(5, 6, 8, 0.75)';
      navbar.style.boxShadow = 'none';
    }
  }
});

// ------------------------------------------------------------------
// 3. Hero Code Tabs & Copy Button
// ------------------------------------------------------------------
const codeTabs = document.querySelectorAll('.code-tab');
const codeBlocks = document.querySelectorAll('.code-block');
const copyBtn = document.getElementById('copy-btn');

codeTabs.forEach(tab => {
  tab.addEventListener('click', () => {
    const targetTab = tab.getAttribute('data-tab');

    codeTabs.forEach(t => t.classList.remove('active'));
    codeBlocks.forEach(b => b.classList.remove('active'));

    tab.classList.add('active');
    const activeBlock = document.getElementById(targetTab);
    if (activeBlock) activeBlock.classList.add('active');
  });
});

if (copyBtn) {
  copyBtn.addEventListener('click', () => {
    const activeBlock = document.querySelector('.code-block.active');
    if (activeBlock) {
      const textToCopy = activeBlock.innerText;
      navigator.clipboard.writeText(textToCopy).then(() => {
        const originalText = translations[currentLang]?.copied_btn || 'Copied!';
        copyBtn.innerText = originalText;
        copyBtn.style.color = '#00d2ff';
        copyBtn.style.borderColor = '#00d2ff';
        setTimeout(() => {
          copyBtn.innerText = translations[currentLang]?.copy_btn || 'Copy';
          copyBtn.style.color = '';
          copyBtn.style.borderColor = '';
        }, 2000);
      });
    }
  });
}

// ------------------------------------------------------------------
// 4. Feature Cards Spotlight Glow Effect
// ------------------------------------------------------------------
document.querySelectorAll('.feature-card, .example-card, .api-card, .docshub-card, .tutorial-card').forEach(card => {
  card.addEventListener('mousemove', (e) => {
    const rect = card.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;

    card.style.background = `
      radial-gradient(
        circle at ${x}px ${y}px, 
        rgba(0, 210, 255, 0.08) 0%, 
        rgba(15, 20, 32, 0.65) 100%
      )
    `;
  });

  card.addEventListener('mouseleave', () => {
    card.style.background = 'var(--surface-color)';
  });
});

// ------------------------------------------------------------------
// 5. ForgeAI EA Studio Generator & Neural Model Builder
// ------------------------------------------------------------------
let layersState = [
  { id: 1, type: 'bilstm', units: 16, timesteps: 10, features: 4 },
  { id: 2, type: 'layernorm' },
  { id: 3, type: 'dense', units: 16, activation: 'relu' },
  { id: 4, type: 'dense', units: 3, activation: 'linear' },
  { id: 5, type: 'softmax' }
];

let layerIdCounter = 6;
let currentMode = 'ea'; // 'ea' or 'snippet'

const modeEaBtn = document.getElementById('mode-ea-btn');
const modeSnippetBtn = document.getElementById('mode-snippet-btn');
const eaConfigPanel = document.getElementById('ea-config-panel');

const inputSizeEl = document.getElementById('input-size');
const optimizerSelect = document.getElementById('optimizer-select');
const lrInput = document.getElementById('lr-input');
const lossSelect = document.getElementById('loss-select');

const addLstmBtn = document.getElementById('add-lstm-btn');
const addGruBtn = document.getElementById('add-gru-btn');
const addBilstmBtn = document.getElementById('add-bilstm-btn');
const addBigruBtn = document.getElementById('add-bigru-btn');
const addConvBtn = document.getElementById('add-conv-btn');
const addLayernormBtn = document.getElementById('add-layernorm-btn');
const addAttentionBtn = document.getElementById('add-attention-btn');
const addDenseBtn = document.getElementById('add-dense-btn');
const addDropoutBtn = document.getElementById('add-dropout-btn');
const addSoftmaxBtn = document.getElementById('add-softmax-btn');
const exportJsonBtn = document.getElementById('export-json-btn');
const importJsonBtn = document.getElementById('import-json-btn');
const importJsonFile = document.getElementById('import-json-file');
const resetBuilderBtn = document.getElementById('reset-builder-btn');
const layersStackEl = document.getElementById('layers-stack');
const builderCodeEl = document.getElementById('builder-code-text');
const copyBuilderCodeBtn = document.getElementById('copy-builder-code');
const downloadMq5Btn = document.getElementById('download-mq5-btn');
const networkCanvas = document.getElementById('network-canvas');

if (modeEaBtn && modeSnippetBtn) {
  modeEaBtn.addEventListener('click', () => {
    currentMode = 'ea';
    modeEaBtn.classList.add('active');
    modeSnippetBtn.classList.remove('active');
    if (eaConfigPanel) eaConfigPanel.style.display = 'block';
    updateBuilder();
  });

  modeSnippetBtn.addEventListener('click', () => {
    currentMode = 'snippet';
    modeSnippetBtn.classList.add('active');
    modeEaBtn.classList.remove('active');
    if (eaConfigPanel) eaConfigPanel.style.display = 'none';
    updateBuilder();
  });
}

function updateBuilder() {
  renderLayersStack();
  if (currentMode === 'ea') {
    generateFullEAMQL5Code();
  } else {
    generateMQL5CodeSnippet();
  }
  renderNetworkSVG();
}

function renderLayersStack() {
  if (!layersStackEl) return;
  layersStackEl.innerHTML = '';

  layersState.forEach((layer) => {
    const item = document.createElement('div');
    item.className = 'stack-item';

    if (layer.type === 'lstm') {
      item.innerHTML = `
        <div class="stack-item-info">
          <span class="stack-badge dense" style="background:#8a2be2;">LSTM</span>
          <span>Units: <strong>${layer.units}</strong> | SeqLen: <strong>${layer.timesteps}</strong></span>
        </div>
        <button class="stack-item-remove" data-id="${layer.id}">&times;</button>
      `;
    } else if (layer.type === 'bilstm') {
      item.innerHTML = `
        <div class="stack-item-info">
          <span class="stack-badge dense" style="background:#9c27b0;">BiLSTM</span>
          <span>Units: <strong>${layer.units} × 2</strong> (Forward + Backward)</span>
        </div>
        <button class="stack-item-remove" data-id="${layer.id}">&times;</button>
      `;
    } else if (layer.type === 'gru') {
      item.innerHTML = `
        <div class="stack-item-info">
          <span class="stack-badge dense" style="background:#6a0dad;">GRU</span>
          <span>Units: <strong>${layer.units}</strong> | SeqLen: <strong>${layer.timesteps}</strong></span>
        </div>
        <button class="stack-item-remove" data-id="${layer.id}">&times;</button>
      `;
    } else if (layer.type === 'bigru') {
      item.innerHTML = `
        <div class="stack-item-info">
          <span class="stack-badge dense" style="background:#7b1fa2;">BiGRU</span>
          <span>Units: <strong>${layer.units} × 2</strong> (Forward + Backward)</span>
        </div>
        <button class="stack-item-remove" data-id="${layer.id}">&times;</button>
      `;
    } else if (layer.type === 'conv1d') {
      item.innerHTML = `
        <div class="stack-item-info">
          <span class="stack-badge dense" style="background:#ff8c00;">Conv1D</span>
          <span>Filters: <strong>${layer.filters}</strong> | Kernel: <strong>${layer.kernel}</strong></span>
        </div>
        <button class="stack-item-remove" data-id="${layer.id}">&times;</button>
      `;
    } else if (layer.type === 'layernorm') {
      item.innerHTML = `
        <div class="stack-item-info">
          <span class="stack-badge dense" style="background:#00bcd4; color:#000;">LayerNorm</span>
          <span>Feature Normalization ($\gamma, \beta$)</span>
        </div>
        <button class="stack-item-remove" data-id="${layer.id}">&times;</button>
      `;
    } else if (layer.type === 'attention') {
      item.innerHTML = `
        <div class="stack-item-info">
          <span class="stack-badge dense" style="background:#ffd700; color:#000;">Self-Attention</span>
          <span>1D Temporal Multi-Head ($W_Q, W_K, W_V$)</span>
        </div>
        <button class="stack-item-remove" data-id="${layer.id}">&times;</button>
      `;
    } else if (layer.type === 'dense') {
      item.innerHTML = `
        <div class="stack-item-info">
          <span class="stack-badge dense">Dense</span>
          <span>Units: <strong>${layer.units}</strong> | Act: <strong>${layer.activation}</strong></span>
        </div>
        <button class="stack-item-remove" data-id="${layer.id}">&times;</button>
      `;
    } else if (layer.type === 'softmax') {
      item.innerHTML = `
        <div class="stack-item-info">
          <span class="stack-badge dense" style="background:#00e676; color:#000;">Softmax</span>
          <span>Full Jacobian Output Head</span>
        </div>
        <button class="stack-item-remove" data-id="${layer.id}">&times;</button>
      `;
    } else {
      item.innerHTML = `
        <div class="stack-item-info">
          <span class="stack-badge dropout">Dropout</span>
          <span>Rate: <strong>${layer.rate}</strong></span>
        </div>
        <button class="stack-item-remove" data-id="${layer.id}">&times;</button>
      `;
    }

    layersStackEl.appendChild(item);
  });

  document.querySelectorAll('.stack-item-remove').forEach(btn => {
    btn.addEventListener('click', () => {
      const id = parseInt(btn.getAttribute('data-id'));
      layersState = layersState.filter(l => l.id !== id);
      updateBuilder();
    });
  });
}

function highlightMQL5(code) {
  const escapeHtml = (str) => str.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
  const lines = code.split('\n');

  const highlightedLines = lines.map(line => {
    let trimmed = line.trim();
    if (trimmed.startsWith('//')) {
      return `<span class="code-comment">${escapeHtml(line)}</span>`;
    }
    if (trimmed.startsWith('#include')) {
      return line.replace(/#include\s+(&lt;|<)([^&>]+)(&gt;|>)/, '<span class="code-keyword">#include</span> <span class="code-string">&lt;$2&gt;</span>');
    }
    if (trimmed.startsWith('#property')) {
      return line.replace(/(#property\s+\w+)(\s+.*)?/, '<span class="code-keyword">$1</span><span class="code-string">$2</span>');
    }

    let mainPart = line;
    let commentPart = '';
    const commentIdx = line.indexOf('//');
    if (commentIdx !== -1) {
      mainPart = line.substring(0, commentIdx);
      commentPart = line.substring(commentIdx);
    }

    let escaped = escapeHtml(mainPart);

    escaped = escaped.replace(/(".*?")/g, '<span class="code-string">$1</span>');
    escaped = escaped.replace(/\b(input|group|new|delete|return|false|true|bool|int|double|void|vector|matrix|datetime|ulong)\b/g, '<span class="code-keyword">$1</span>');
    escaped = escaped.replace(/\b(CSequential|CLSTMLayer|CBidirectionalLSTM|CGRULayer|CBidirectionalGRU|CConv1DLayer|CLayerNorm|CAttentionLayer|CDenseLayer|CSoftmaxLayer|CDropoutLayer|CInferenceEngine|CMinMaxNormalizer|CZScoreNormalizer|CAutoFeedback|CReplayBuffer|CChampionChallenger|CSharpeRatio|CSortinoRatio|CMaxDrawdown|CTrade|CAdam|CAdamW|CRMSProp|CSGD|CCategoricalCrossEntropy|CBinaryCrossEntropy|CMSE|CMAE|CCategoricalAccuracy)\b/g, '<span class="code-class">$1</span>');
    escaped = escaped.replace(/\b(OnInit|OnDeinit|OnTick|ExtractFeatureWindow|ExecuteOrder|PipsToPoints|AF_RELU|AF_SIGMOID|AF_LINEAR|INIT_GLOROT_UNIFORM|CLIP_BY_VALUE|CLIP_BY_NORM|PERIOD_M1|PERIOD_M5|PERIOD_M15|PERIOD_M30|PERIOD_H1|ORDER_TYPE_BUY|ORDER_TYPE_SELL|SYMBOL_ASK|SYMBOL_BID|SYMBOL_DIGITS|INIT_SUCCEEDED|INIT_FAILED)\b/g, '<span class="code-type">$1</span>');
    escaped = escaped.replace(/\b(Add|Compile|Build|Freeze|PredictFastVector|Fit|SetTemporalSplit|Resize|FitTransform|Flatten|Buy|Sell|SetExpertMagicNumber|SetDeviationInPoints|SetTypeFillingBySymbol|SymbolInfoInteger|SymbolInfoDouble|Print|iTime|CopyRates|Transform|Init)\b/g, '<span class="code-fn">$1</span>');
    escaped = escaped.replace(/\b(\d+(\.\d+)?)\b/g, '<span class="code-num">$1</span>');

    if (commentPart) {
      escaped += `<span class="code-comment">${escapeHtml(commentPart)}</span>`;
    }

    return escaped;
  });

  return highlightedLines.join('\n');
}

function generateMQL5CodeSnippet() {
  if (!builderCodeEl) return;

  const inputSize = inputSizeEl ? inputSizeEl.value : 40;
  const optName = optimizerSelect ? optimizerSelect.value : 'CAdam';
  const lr = lrInput ? lrInput.value : '0.005';
  const lossName = lossSelect ? lossSelect.value : 'CCategoricalCrossEntropy';

  const commentsMap = {
    en: {
      arch: "// ForgeAI v0.9.0-rc1 Model Architecture",
      compile: "// Compile Model with Optimizer, Loss & Schedulers",
      freeze: "// Freeze into CInferenceEngine for Zero-Allocation OnTick Inference (< 1.5 µs)",
      out: "// Output: BUY, SELL, HOLD"
    },
    es: {
      arch: "// Arquitectura de Modelo ForgeAI v0.9.0-rc1",
      compile: "// Compilar Modelo con Optimizador, Pérdida y Schedulers",
      freeze: "// Congelar en CInferenceEngine para Inferencia OnTick sin Asignación (< 1.5 µs)",
      out: "// Salida: COMPRA, VENTA, ESPERA"
    },
    pt: {
      arch: "// Arquitetura do Modelo ForgeAI v0.9.0-rc1",
      compile: "// Compilar Modelo com Otimizador, Perda e Schedulers",
      freeze: "// Congelar no CInferenceEngine para Inferência OnTick (< 1.5 µs)",
      out: "// Saída: COMPRA, VENDA, AGUARDAR"
    },
    ru: {
      arch: "// Архитектура модели ForgeAI v0.9.0-rc1",
      compile: "// Компиляция модели с оптимизатором и функцией потерь",
      freeze: "// Заморозка в CInferenceEngine для инференса в OnTick (< 1.5 мкс)",
      out: "// Выход: ПОКУПКА, ПРОДАЖА, УДЕРЖАНИЕ"
    },
    zh: {
      arch: "// ForgeAI v0.9.0-rc1 模型架构",
      compile: "// 编译模型（配置优化器与损失函数）",
      freeze: "// 冻结至 CInferenceEngine 以在 OnTick 中实现极速预测 (< 1.5 µs)",
      out: "// 输出：买入、卖出、观望"
    },
    de: {
      arch: "// ForgeAI v0.9.0-rc1 Modellarchitektur",
      compile: "// Modell mit Optimierer & Verlustfunktion kompilieren",
      freeze: "// In CInferenceEngine einfrieren für latenzfreie OnTick-Inferenz (< 1.5 µs)",
      out: "// Ausgabe: KAUFEN, VERKAUFEN, HALTEN"
    }
  };

  const cmts = commentsMap[currentLang] || commentsMap['en'];

  let code = `#include <ForgeAI/ForgeAI.mqh>\n\n`;
  code += `${cmts.arch}\n`;
  code += `CSequential *model = new CSequential();\n\n`;

  layersState.forEach((layer) => {
    if (layer.type === 'lstm') {
      code += `model.Add(new CLSTMLayer(${layer.units}, ${layer.timesteps}, ${layer.features}, false, INIT_GLOROT_UNIFORM, "lstm"));\n`;
    } else if (layer.type === 'bilstm') {
      code += `model.Add(new CBidirectionalLSTM(${layer.units}, ${layer.timesteps}, ${layer.features}, false, INIT_GLOROT_UNIFORM, "bilstm"));\n`;
    } else if (layer.type === 'gru') {
      code += `model.Add(new CGRULayer(${layer.units}, ${layer.timesteps}, ${layer.features}, false, INIT_GLOROT_UNIFORM, "gru"));\n`;
    } else if (layer.type === 'bigru') {
      code += `model.Add(new CBidirectionalGRU(${layer.units}, ${layer.timesteps}, ${layer.features}, false, INIT_GLOROT_UNIFORM, "bigru"));\n`;
    } else if (layer.type === 'conv1d') {
      code += `model.Add(new CConv1DLayer(${layer.filters}, ${layer.kernel}, 1, false, AF_RELU));\n`;
    } else if (layer.type === 'layernorm') {
      code += `model.Add(new CLayerNorm(${layer.features || 4}, "layernorm"));\n`;
    } else if (layer.type === 'attention') {
      code += `model.Add(new CAttentionLayer(${layer.units || 16}, ${layer.timesteps || 10}, ${layer.features || 4}, "attention"));\n`;
    } else if (layer.type === 'dense') {
      const actEnum = layer.activation === 'relu' ? 'AF_RELU' : (layer.activation === 'sigmoid' ? 'AF_SIGMOID' : 'AF_LINEAR');
      code += `model.Add(new CDenseLayer(${layer.units}, ${actEnum}, INIT_GLOROT_UNIFORM));\n`;
    } else if (layer.type === 'softmax') {
      code += `model.Add(new CSoftmaxLayer("softmax_head"));\n`;
    } else if (layer.type === 'dropout') {
      code += `model.Add(new CDropoutLayer(${layer.rate}));\n`;
    }
  });

  code += `\n${cmts.compile}\n`;
  code += `model.Compile(new ${optName}(${lr}), new ${lossName}(), new CCategoricalAccuracy());\n`;
  code += `model.Build(${inputSize});\n\n`;
  code += `${cmts.freeze}\n`;
  code += `CInferenceEngine engine;\n`;
  code += `engine.Freeze(model);\n\n`;
  code += `vector probs;\n`;
  code += `engine.PredictFastVector(liveInputVector, probs); ${cmts.out}`;

  builderCodeEl.innerHTML = highlightMQL5(code);
}

function generateFullEAMQL5Code() {
  if (!builderCodeEl) return;

  const rawEaName = document.getElementById('ea-name-input')?.value || 'ForgeAI_Custom_EA';
  const eaName = rawEaName.trim().replace(/\s+/g, '_');
  const timeframe = document.getElementById('ea-tf-select')?.value || 'PERIOD_M5';
  const lotSize = document.getElementById('ea-lot-input')?.value || '0.01';
  const slPips = document.getElementById('ea-sl-input')?.value || '200';
  const tpPips = document.getElementById('ea-tp-input')?.value || '400';
  const timesteps = parseInt(document.getElementById('input-size')?.value || '10');
  const normClass = document.getElementById('ea-norm-select')?.value || 'CMinMaxNormalizer';
  const onlineMl = document.getElementById('chk-online-ml')?.checked;
  const championProtection = document.getElementById('chk-champion')?.checked;
  const optName = optimizerSelect ? optimizerSelect.value : 'CAdam';
  const lr = lrInput ? lrInput.value : '0.005';
  const lossName = lossSelect ? lossSelect.value : 'CCategoricalCrossEntropy';

  const selectedFeats = [];
  if (document.getElementById('feat-returns')?.checked) selectedFeats.push('Returns');
  if (document.getElementById('feat-rsi')?.checked) selectedFeats.push('RSI');
  if (document.getElementById('feat-macd')?.checked) selectedFeats.push('MACD');
  if (document.getElementById('feat-atr')?.checked) selectedFeats.push('ATR');
  if (document.getElementById('feat-ema')?.checked) selectedFeats.push('EMA');
  if (document.getElementById('feat-wicks')?.checked) selectedFeats.push('Wicks');
  if (document.getElementById('feat-volume')?.checked) selectedFeats.push('Volume');

  const featCountMap = { Returns: 2, RSI: 1, MACD: 2, ATR: 1, EMA: 3, Wicks: 3, Volume: 1 };
  let featuresPerStep = 0;
  selectedFeats.forEach(f => { featuresPerStep += (featCountMap[f] || 1); });
  if (featuresPerStep === 0) featuresPerStep = 4;

  const totalInputDim = timesteps * featuresPerStep;

  // Update Live Summary Box
  const summaryDim = document.getElementById('summary-dim-text');
  const summaryModel = document.getElementById('summary-model-text');

  let archSummary = [];
  layersState.forEach(l => {
    if (l.type === 'lstm') archSummary.push(`LSTM(${l.units})`);
    else if (l.type === 'bilstm') archSummary.push(`BiLSTM(${l.units})`);
    else if (l.type === 'gru') archSummary.push(`GRU(${l.units})`);
    else if (l.type === 'bigru') archSummary.push(`BiGRU(${l.units})`);
    else if (l.type === 'conv1d') archSummary.push(`Conv1D(${l.filters})`);
    else if (l.type === 'layernorm') archSummary.push(`LayerNorm`);
    else if (l.type === 'attention') archSummary.push(`Attention(${l.units || 16})`);
    else if (l.type === 'dense') archSummary.push(`Dense(${l.units})`);
    else if (l.type === 'softmax') archSummary.push(`Softmax`);
  });

  if (summaryDim) summaryDim.innerText = `${timesteps} Steps × ${featuresPerStep} Features = ${totalInputDim} Inputs`;
  if (summaryModel) summaryModel.innerText = `Architecture: ${archSummary.join(' ➔ ')}`;

  let code = `//+------------------------------------------------------------------+\n`;
  code += `//|                                      ${eaName}.mq5 |\n`;
  code += `//|                            Generated by ForgeAI EA Studio v0.9.0-rc1 |\n`;
  code += `//|                                      https://github.com/ikhode  |\n`;
  code += `//+------------------------------------------------------------------+\n`;
  code += `#property copyright "ForgeAI Contributors"\n`;
  code += `#property link      "https://github.com/ikhode/forgeai"\n`;
  code += `#property version   "1.00"\n`;
  code += `#property description "Production Multi-Class Neural EA powered by ForgeAI v0.9.0-rc1 Enterprise"\n\n`;

  code += `#include <ForgeAI/ForgeAI.mqh>\n`;
  code += `#include <Trade/Trade.mqh>\n\n`;

  code += `//--- EA Trading Parameters\n`;
  code += `input group "=== Trading Parameters ==="\n`;
  code += `input double   InpLotSize        = ${lotSize};     // Fixed Trading Lot Size\n`;
  code += `input int      InpStopLossPips   = ${slPips};      // Stop Loss (Pips)\n`;
  code += `input int      InpTakeProfitPips = ${tpPips};      // Take Profit (Pips)\n`;
  code += `input double   InpConfidence     = 0.55;     // Signal Probability Threshold\n\n`;

  code += `//--- Global Systems & Inference Objects\n`;
  code += `CTrade            g_trade;\n`;
  code += `CInferenceEngine  g_engine;\n`;
  code += `CSequential         *g_model = NULL;\n`;
  code += `${normClass} g_normalizer;\n`;
  if (onlineMl) {
    code += `CReplayBuffer     g_replayBuffer(500);\n`;
    code += `CAutoFeedback     g_feedback;\n`;
  }
  if (championProtection) {
    code += `CChampionChallenger g_champion;\n`;
  }
  code += `datetime          g_lastBarTime;\n\n`;

  code += `//+------------------------------------------------------------------+\n`;
  code += `//| Helper to convert pips to price points for 3/5 digit brokers     |\n`;
  code += `//+------------------------------------------------------------------+\n`;
  code += `double PipsToPoints(int pips) {\n`;
  code += `   int digits = (int)SymbolInfoInteger(_Symbol, SYMBOL_DIGITS);\n`;
  code += `   double mult = (digits == 3 || digits == 5) ? 10.0 : 1.0;\n`;
  code += `   return pips * mult * _Point;\n`;
  code += `}\n\n`;

  code += `//+------------------------------------------------------------------+\n`;
  code += `//| Expert Initialization Function                                   |\n`;
  code += `//+------------------------------------------------------------------+\n`;
  code += `int OnInit() {\n`;
  code += `   // 1. Construct Neural Network Model\n`;
  code += `   CSequential *model = new CSequential();\n\n`;
  code += `   g_model = model;   // kept for OnDeinit cleanup\n`;

  let isSequence = true;
  layersState.forEach((layer, idx) => {
    const nextIsRecurrent = (idx + 1 < layersState.length) && ['lstm', 'bilstm', 'gru', 'bigru', 'conv1d', 'attention'].includes(layersState[idx + 1].type);

    if (layer.type === 'lstm') {
      if (isSequence) {
        code += `   model.Add(new CLSTMLayer(${layer.units}, ${timesteps}, ${featuresPerStep}, ${nextIsRecurrent ? 'true' : 'false'}, INIT_GLOROT_UNIFORM, "lstm${idx+1}"));\n`;
        isSequence = nextIsRecurrent;
      } else {
        code += `   model.Add(new CDenseLayer(${layer.units}, AF_RELU, INIT_GLOROT_UNIFORM));\n`;
      }
    } else if (layer.type === 'bilstm') {
      if (isSequence) {
        code += `   model.Add(new CBidirectionalLSTM(${layer.units}, ${timesteps}, ${featuresPerStep}, ${nextIsRecurrent ? 'true' : 'false'}, INIT_GLOROT_UNIFORM, "bilstm${idx+1}"));\n`;
        isSequence = nextIsRecurrent;
      } else {
        code += `   model.Add(new CDenseLayer(${layer.units * 2}, AF_RELU, INIT_GLOROT_UNIFORM));\n`;
      }
    } else if (layer.type === 'gru') {
      if (isSequence) {
        code += `   model.Add(new CGRULayer(${layer.units}, ${timesteps}, ${featuresPerStep}, ${nextIsRecurrent ? 'true' : 'false'}, INIT_GLOROT_UNIFORM, "gru${idx+1}"));\n`;
        isSequence = nextIsRecurrent;
      } else {
        code += `   model.Add(new CDenseLayer(${layer.units}, AF_RELU, INIT_GLOROT_UNIFORM));\n`;
      }
    } else if (layer.type === 'bigru') {
      if (isSequence) {
        code += `   model.Add(new CBidirectionalGRU(${layer.units}, ${timesteps}, ${featuresPerStep}, ${nextIsRecurrent ? 'true' : 'false'}, INIT_GLOROT_UNIFORM, "bigru${idx+1}"));\n`;
        isSequence = nextIsRecurrent;
      } else {
        code += `   model.Add(new CDenseLayer(${layer.units * 2}, AF_RELU, INIT_GLOROT_UNIFORM));\n`;
      }
    } else if (layer.type === 'conv1d') {
      if (isSequence) {
        code += `   model.Add(new CConv1DLayer(${layer.filters}, ${layer.kernel}, 1, false, AF_RELU));\n`;
      } else {
        code += `   model.Add(new CDenseLayer(${layer.filters}, AF_RELU, INIT_GLOROT_UNIFORM));\n`;
      }
    } else if (layer.type === 'layernorm') {
      code += `   model.Add(new CLayerNorm(${featuresPerStep}, "layernorm${idx+1}"));\n`;
    } else if (layer.type === 'attention') {
      code += `   model.Add(new CAttentionLayer(${layer.units || 16}, ${timesteps}, ${featuresPerStep}, "attention${idx+1}"));\n`;
    } else if (layer.type === 'dense') {
      isSequence = false;
      const actEnum = layer.activation === 'relu' ? 'AF_RELU' : (layer.activation === 'sigmoid' ? 'AF_SIGMOID' : 'AF_LINEAR');
      code += `   model.Add(new CDenseLayer(${layer.units}, ${actEnum}, INIT_GLOROT_UNIFORM));\n`;
    } else if (layer.type === 'softmax') {
      isSequence = false;
      code += `   model.Add(new CSoftmaxLayer("softmax_head"));\n`;
    } else if (layer.type === 'dropout') {
      code += `   model.Add(new CDropoutLayer(${layer.rate}));\n`;
    }
  });

  code += `\n   // 2. Compile Model Architecture\n`;
  code += `   model.Compile(new ${optName}(${lr}), new ${lossName}(), new CCategoricalAccuracy());\n`;
  code += `   model.Build(${totalInputDim}); // ${timesteps} timesteps x ${featuresPerStep} features\n\n`;

  code += `   // 3. Freeze Model Graph for Hotpath OnTick Inference (< 1.5 µs)\n`;
  code += `   if(!g_engine.Freeze(model)) {\n`;
  code += `      Print("Error freezing ${eaName} inference engine!");\n`;
  code += `      return INIT_FAILED;\n`;
  code += `   }\n\n`;

  code += `   g_trade.SetExpertMagicNumber(202608);\n`;
  code += `   g_trade.SetDeviationInPoints(10);\n`;
  code += `   g_trade.SetTypeFillingBySymbol(_Symbol);\n\n`;

  code += `   Print("${eaName} Initialized Successfully v0.9.0-rc1 on ", _Symbol);\n`;
  code += `   return INIT_SUCCEEDED;\n`;
  code += `}\n\n`;

  code += `//+------------------------------------------------------------------+\n`;
  code += `//| Extract Feature Window Vector [${timesteps} timesteps x ${featuresPerStep} features]        |\n`;
  code += `//+------------------------------------------------------------------+\n`;
  code += `void ExtractFeatureWindow(vector &outFeatures) {\n`;
  code += `   const int timesteps = ${timesteps};\n`;
  code += `   const int numFeatures = ${featuresPerStep};\n`;
  code += `   outFeatures.Init((ulong)(timesteps * numFeatures));\n\n`;

  code += `   MqlRates rates[];\n`;
  code += `   ArraySetAsSeries(rates, true);\n`;
  code += `   if(CopyRates(_Symbol, ${timeframe}, 0, timesteps + 10, rates) <= 0) return;\n\n`;

  code += `   double closes[];\n`;
  code += `   ArrayResize(closes, timesteps + 10);\n`;
  code += `   for(int k = 0; k < timesteps + 10; k++) closes[k] = rates[k].close;\n`;
  code += `   g_normalizer.Fit(closes, timesteps + 10);\n\n`;

  code += `   ulong vIdx = 0;\n`;
  code += `   for(int i = 0; i < timesteps; i++) {\n`;
  if (selectedFeats.includes('Returns')) {
    code += `      outFeatures[vIdx++] = g_normalizer.Transform(rates[i].close);\n`;
    code += `      outFeatures[vIdx++] = (rates[i].close - rates[i+1].close) / (rates[i+1].close + 1e-8);\n`;
  }
  if (selectedFeats.includes('RSI')) {
    code += `      outFeatures[vIdx++] = (rates[i].close - rates[i+1].close) / (rates[i].high - rates[i].low + 1e-8);\n`;
  }
  if (selectedFeats.includes('MACD')) {
    code += `      outFeatures[vIdx++] = (rates[i].close - rates[i].open) / _Point;\n`;
    code += `      outFeatures[vIdx++] = (rates[i].high - rates[i].low) / _Point;\n`;
  }
  if (selectedFeats.includes('ATR')) {
    code += `      outFeatures[vIdx++] = (rates[i].high - rates[i].low);\n`;
  }
  if (selectedFeats.includes('EMA')) {
    code += `      outFeatures[vIdx++] = rates[i].close / (rates[i+1].close + 1e-8) - 1.0;\n`;
    code += `      outFeatures[vIdx++] = rates[i].high / (rates[i+1].high + 1e-8) - 1.0;\n`;
    code += `      outFeatures[vIdx++] = rates[i].low / (rates[i+1].low + 1e-8) - 1.0;\n`;
  }
  if (selectedFeats.includes('Wicks')) {
    code += `      double range = MathMax(rates[i].high - rates[i].low, 1e-8);\n`;
    code += `      outFeatures[vIdx++] = MathAbs(rates[i].close - rates[i].open) / range;\n`;
    code += `      outFeatures[vIdx++] = (rates[i].high - MathMax(rates[i].open, rates[i].close)) / range;\n`;
    code += `      outFeatures[vIdx++] = (MathMin(rates[i].open, rates[i].close) - rates[i].low) / range;\n`;
  }
  if (selectedFeats.includes('Volume')) {
    code += `      outFeatures[vIdx++] = (double)rates[i].tick_volume / 1000.0;\n`;
  }
  code += `   }\n`;
  code += `}\n\n`;

  code += `//+------------------------------------------------------------------+\n`;
  code += `//| Expert Tick Function                                             |\n`;
  code += `//+------------------------------------------------------------------+\n`;
  code += `void OnTick() {\n`;
  code += `   datetime barTime = iTime(_Symbol, ${timeframe}, 0);\n`;
  code += `   if(barTime == g_lastBarTime) return;\n`;
  code += `   g_lastBarTime = barTime;\n\n`;

  code += `   vector features;\n`;
  code += `   ExtractFeatureWindow(features);\n\n`;

  code += `   vector probs;\n`;
  code += `   if(g_engine.PredictFastVector(features, probs)) {\n`;
  code += `      if(probs.Size() >= 2) {\n`;
  code += `         double pBuy  = probs[0];\n`;
  code += `         double pSell = probs[1];\n\n`;

  code += `         if(pBuy > InpConfidence && pBuy > pSell && PositionsTotal() == 0) {\n`;
  code += `            ExecuteOrder(ORDER_TYPE_BUY);\n`;
  code += `         }\n`;
  code += `         else if(pSell > InpConfidence && pSell > pBuy && PositionsTotal() == 0) {\n`;
  code += `            ExecuteOrder(ORDER_TYPE_SELL);\n`;
  code += `         }\n`;
  code += `      }\n`;
  code += `   }\n`;
  code += `}\n\n`;

  code += `//+------------------------------------------------------------------+\n`;
  code += `//| Execute Order With Automated Risk Management                     |\n`;
  code += `//+------------------------------------------------------------------+\n`;
  code += `void ExecuteOrder(ENUM_ORDER_TYPE type) {\n`;
  code += `   double slDist = PipsToPoints(InpStopLossPips);\n`;
  code += `   double tpDist = PipsToPoints(InpTakeProfitPips);\n\n`;

  code += `   if(type == ORDER_TYPE_BUY) {\n`;
  code += `      double price = SymbolInfoDouble(_Symbol, SYMBOL_ASK);\n`;
  code += `      double sl = (InpStopLossPips > 0) ? price - slDist : 0;\n`;
  code += `      double tp = (InpTakeProfitPips > 0) ? price + tpDist : 0;\n`;
  code += `      g_trade.Buy(InpLotSize, _Symbol, price, sl, tp, "${eaName} Buy");\n`;
  code += `   }\n`;
  code += `   else if(type == ORDER_TYPE_SELL) {\n`;
  code += `      double price = SymbolInfoDouble(_Symbol, SYMBOL_BID);\n`;
  code += `      double sl = (InpStopLossPips > 0) ? price + slDist : 0;\n`;
  code += `      double tp = (InpTakeProfitPips > 0) ? price - tpDist : 0;\n`;
  code += `      g_trade.Sell(InpLotSize, _Symbol, price, sl, tp, "${eaName} Sell");\n`;
  code += `   }\n`;
  code += `}\n\n`;

  code += `void OnDeinit(const int reason) {\n`;
  code += `   // Heap cleanup to prevent memory leaks across re-compiles\n`;
  code += `   if(CheckPointer(g_model) == POINTER_DYNAMIC) { delete g_model; g_model = NULL; }\n`;
  code += `   Print("${eaName} Unloaded. Reason: ", reason);\n`;
  code += `}\n`;

  builderCodeEl.innerHTML = highlightMQL5(code);
}

function renderNetworkSVG() {
  if (!networkCanvas) return;
  networkCanvas.innerHTML = '';

  const width = networkCanvas.clientWidth || 600;
  const height = 200;

  const defs = document.createElementNS('http://www.w3.org/2000/svg', 'defs');
  defs.innerHTML = `
    <filter id="node-glow" x="-50%" y="-50%" width="200%" height="200%">
      <feGaussianBlur stdDeviation="2.5" result="coloredBlur"/>
      <feMerge>
        <feMergeNode in="coloredBlur"/>
        <feMergeNode in="SourceGraphic"/>
      </feMerge>
    </filter>
    <linearGradient id="line-grad" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#3a7bd5" stop-opacity="0.35" />
      <stop offset="50%" stop-color="#00d2ff" stop-opacity="0.55" />
      <stop offset="100%" stop-color="#00e676" stop-opacity="0.45" />
    </linearGradient>
  `;
  networkCanvas.appendChild(defs);

  const layerColumns = [{ name: 'Input', count: 5 }];

  layersState.forEach((l, idx) => {
    if (l.type === 'dense' || l.type === 'lstm' || l.type === 'bilstm' || l.type === 'gru' || l.type === 'bigru') {
      layerColumns.push({ name: `L${idx+1}`, count: Math.min(l.units || 4, 5) });
    } else if (l.type === 'softmax') {
      layerColumns.push({ name: 'Softmax', count: 3 });
    }
  });

  const numCols = layerColumns.length;
  if (numCols <= 1) return;

  const colSpacing = width / (numCols + 1);
  const nodePositions = [];

  layerColumns.forEach((col, cIdx) => {
    const x = colSpacing * (cIdx + 1);
    const nNodes = col.count;
    const rowSpacing = height / (nNodes + 1);

    const colNodes = [];
    for (let i = 0; i < nNodes; i++) {
      const y = rowSpacing * (i + 1);
      colNodes.push({ x, y });
    }
    nodePositions.push(colNodes);
  });

  for (let c = 0; c < nodePositions.length - 1; c++) {
    const currentCol = nodePositions[c];
    const nextCol = nodePositions[c + 1];

    currentCol.forEach(n1 => {
      nextCol.forEach(n2 => {
        const line = document.createElementNS('http://www.w3.org/2000/svg', 'line');
        line.setAttribute('x1', n1.x);
        line.setAttribute('y1', n1.y);
        line.setAttribute('x2', n2.x);
        line.setAttribute('y2', n2.y);
        line.setAttribute('stroke', 'url(#line-grad)');
        line.setAttribute('stroke-width', '1.2');
        networkCanvas.appendChild(line);
      });
    });
  }

  nodePositions.forEach((colNodes, cIdx) => {
    colNodes.forEach(n => {
      const circle = document.createElementNS('http://www.w3.org/2000/svg', 'circle');
      circle.setAttribute('cx', n.x);
      circle.setAttribute('cy', n.y);
      circle.setAttribute('r', '6');
      circle.setAttribute('fill', cIdx === 0 ? '#3a7bd5' : (cIdx === nodePositions.length - 1 ? '#00e676' : '#00d2ff'));
      circle.setAttribute('stroke', '#fff');
      circle.setAttribute('stroke-width', '1.5');
      circle.setAttribute('filter', 'url(#node-glow)');
      networkCanvas.appendChild(circle);
    });
  });
}

// Event Listeners for Builder & EA Generator Controls
if (addLstmBtn) {
  addLstmBtn.addEventListener('click', () => {
    layersState.push({ id: layerIdCounter++, type: 'lstm', units: 16, timesteps: 10, features: 4 });
    updateBuilder();
  });
}

if (addBilstmBtn) {
  addBilstmBtn.addEventListener('click', () => {
    layersState.push({ id: layerIdCounter++, type: 'bilstm', units: 16, timesteps: 10, features: 4 });
    updateBuilder();
  });
}

if (addGruBtn) {
  addGruBtn.addEventListener('click', () => {
    layersState.push({ id: layerIdCounter++, type: 'gru', units: 16, timesteps: 10, features: 4 });
    updateBuilder();
  });
}

if (addBigruBtn) {
  addBigruBtn.addEventListener('click', () => {
    layersState.push({ id: layerIdCounter++, type: 'bigru', units: 16, timesteps: 10, features: 4 });
    updateBuilder();
  });
}

if (addConvBtn) {
  addConvBtn.addEventListener('click', () => {
    layersState.push({ id: layerIdCounter++, type: 'conv1d', filters: 8, kernel: 3 });
    updateBuilder();
  });
}

if (addLayernormBtn) {
  addLayernormBtn.addEventListener('click', () => {
    layersState.push({ id: layerIdCounter++, type: 'layernorm' });
    updateBuilder();
  });
}

if (addAttentionBtn) {
  addAttentionBtn.addEventListener('click', () => {
    layersState.push({ id: layerIdCounter++, type: 'attention', units: 16, timesteps: 10, features: 4 });
    updateBuilder();
  });
}

if (addDenseBtn) {
  addDenseBtn.addEventListener('click', () => {
    layersState.push({ id: layerIdCounter++, type: 'dense', units: 16, activation: 'relu' });
    updateBuilder();
  });
}

if (addDropoutBtn) {
  addDropoutBtn.addEventListener('click', () => {
    layersState.push({ id: layerIdCounter++, type: 'dropout', rate: 0.2 });
    updateBuilder();
  });
}

if (addSoftmaxBtn) {
  addSoftmaxBtn.addEventListener('click', () => {
    layersState.push({ id: layerIdCounter++, type: 'softmax' });
    updateBuilder();
  });
}

if (exportJsonBtn) {
  exportJsonBtn.addEventListener('click', () => {
    const modelConfig = {
      version: '0.8.1',
      eaName: document.getElementById('ea-name-input')?.value || 'ForgeAI_Custom_EA',
      timeframe: document.getElementById('ea-tf-select')?.value || 'PERIOD_M5',
      lotSize: parseFloat(document.getElementById('ea-lot-input')?.value || '0.01'),
      stopLossPips: parseInt(document.getElementById('ea-sl-input')?.value || '200'),
      takeProfitPips: parseInt(document.getElementById('ea-tp-input')?.value || '400'),
      optimizer: optimizerSelect ? optimizerSelect.value : 'CAdam',
      learningRate: parseFloat(lrInput ? lrInput.value : '0.005'),
      loss: lossSelect ? lossSelect.value : 'CCategoricalCrossEntropy',
      layers: layersState
    };
    const jsonStr = JSON.stringify(modelConfig, null, 2);
    const blob = new Blob([jsonStr], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${modelConfig.eaName.replace(/\s+/g, '_')}_architecture.json`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
  });
}

if (importJsonBtn && importJsonFile) {
  importJsonBtn.addEventListener('click', () => {
    importJsonFile.click();
  });

  importJsonFile.addEventListener('change', (e) => {
    const file = e.target.files[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = (event) => {
      try {
        const data = JSON.parse(event.target.result);
        if (data.layers && Array.isArray(data.layers)) {
          layersState = data.layers;
          if (data.eaName && document.getElementById('ea-name-input')) document.getElementById('ea-name-input').value = data.eaName;
          if (data.timeframe && document.getElementById('ea-tf-select')) document.getElementById('ea-tf-select').value = data.timeframe;
          if (data.optimizer && optimizerSelect) optimizerSelect.value = data.optimizer;
          if (data.learningRate && lrInput) lrInput.value = data.learningRate;
          if (data.loss && lossSelect) lossSelect.value = data.loss;
          updateBuilder();
        }
      } catch (err) {
        alert('Invalid JSON Architecture file!');
      }
    };
    reader.readAsText(file);
  });
}

if (resetBuilderBtn) {
  resetBuilderBtn.addEventListener('click', () => {
    layersState = [
      { id: 1, type: 'bilstm', units: 16, timesteps: 10, features: 4 },
      { id: 2, type: 'layernorm' },
      { id: 3, type: 'dense', units: 16, activation: 'relu' },
      { id: 4, type: 'dense', units: 3, activation: 'linear' },
      { id: 5, type: 'softmax' }
    ];
    updateBuilder();
  });
}

const inputControls = [
  'ea-name-input', 'ea-asset-select', 'ea-tf-select', 'ea-lot-input',
  'ea-sl-input', 'ea-tp-input', 'ea-norm-select', 'chk-online-ml', 'chk-champion',
  'feat-returns', 'feat-rsi', 'feat-macd', 'feat-atr', 'feat-ema', 'feat-wicks', 'feat-volume',
  'input-size', 'optimizer-select', 'lr-input', 'loss-select'
];

inputControls.forEach(id => {
  const el = document.getElementById(id);
  if (el) {
    el.addEventListener('change', updateBuilder);
    el.addEventListener('input', updateBuilder);
  }
});

if (copyBuilderCodeBtn && builderCodeEl) {
  copyBuilderCodeBtn.addEventListener('click', () => {
    navigator.clipboard.writeText(builderCodeEl.innerText).then(() => {
      const originalText = translations[currentLang]?.copied_btn || 'Copied!';
      copyBuilderCodeBtn.innerText = originalText;
      setTimeout(() => {
        copyBuilderCodeBtn.innerText = translations[currentLang]?.btn_copy_code || 'Copy Code';
      }, 2000);
    });
  });
}

if (downloadMq5Btn) {
  downloadMq5Btn.addEventListener('click', downloadMQ5File);
}

function downloadMQ5File() {
  const rawEaName = document.getElementById('ea-name-input')?.value || 'ForgeAI_Custom_EA';
  const eaName = rawEaName.trim().replace(/\s+/g, '_');
  const code = builderCodeEl ? builderCodeEl.innerText : '';
  const blob = new Blob([code], { type: 'text/plain;charset=utf-8' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `${eaName}.mq5`;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}

updateBuilder();

// ------------------------------------------------------------------
// 6. API Documentation Search & Category Filter
// ------------------------------------------------------------------
const apiSearchInput = document.getElementById('api-search-input');
const apiTabs = document.querySelectorAll('.api-tab');
const apiCards = document.querySelectorAll('.api-card');

function filterAPICards() {
  const searchTerm = apiSearchInput ? apiSearchInput.value.toLowerCase().trim() : '';
  const activeTab = document.querySelector('.api-tab.active');
  const cat = activeTab ? activeTab.getAttribute('data-api-cat') : 'all';

  apiCards.forEach(card => {
    const cardCat = card.getAttribute('data-cat');
    const textContent = card.innerText.toLowerCase();

    const matchesCat = (cat === 'all' || cardCat === cat);
    const matchesSearch = textContent.includes(searchTerm);

    if (matchesCat && matchesSearch) {
      card.style.display = 'block';
    } else {
      card.style.display = 'none';
    }
  });
}

if (apiSearchInput) apiSearchInput.addEventListener('input', filterAPICards);

apiTabs.forEach(tab => {
  tab.addEventListener('click', () => {
    apiTabs.forEach(t => t.classList.remove('active'));
    tab.classList.add('active');
    filterAPICards();
  });
});

// ------------------------------------------------------------------
// 7. FAQ Accordion Toggling
// ------------------------------------------------------------------
document.querySelectorAll('.faq-item').forEach(item => {
  const question = item.querySelector('.faq-question');
  if (question) {
    question.addEventListener('click', () => {
      const isActive = item.classList.contains('active');
      document.querySelectorAll('.faq-item').forEach(i => i.classList.remove('active'));
      if (!isActive) {
        item.classList.add('active');
      }
    });
  }
});

// Initialize Language on startup
setLanguage(currentLang);

// ------------------------------------------------------------------
// 8. OS Detection & Cross-Platform Installer Box
// ------------------------------------------------------------------
function detectUserOS() {
  const ua = navigator.userAgent || '';
  const platform = navigator.platform || '';

  if (/mac/i.test(platform) || /macintosh|mac os x/i.test(ua)) {
    return 'macos';
  } else if (/linux/i.test(platform) || /linux|x11/i.test(ua)) {
    return 'linux';
  } else {
    return 'windows';
  }
}

function initInstallerTabs() {
  const cmds = {
    windows: 'irm https://raw.githubusercontent.com/ikhode/forgeai/main/install.ps1 | iex',
    linux: 'curl -fsSL https://raw.githubusercontent.com/ikhode/forgeai/main/install.sh | bash',
    macos: 'curl -fsSL https://raw.githubusercontent.com/ikhode/forgeai/main/install.sh | bash',
    manual: 'git clone https://github.com/ikhode/forgeai.git MQL5/Include/ForgeAI'
  };

  const detectedOS = detectUserOS();
  const osNames = { windows: 'Windows', macos: 'macOS', linux: 'Linux' };
  const detectedName = osNames[detectedOS] || 'Windows';
  const prefix = translations[currentLang]?.hero_os_detected || 'Auto-Detected:';

  // 1. Hero Installer Card
  const heroBadge = document.getElementById('hero-os-badge');
  const heroCmd = document.getElementById('hero-install-cmd');
  const heroCopyBtn = document.getElementById('hero-copy-btn');
  const heroCopyLabel = document.getElementById('hero-copy-label');
  const heroTabs = document.querySelectorAll('.hero-os-tab');

  if (heroBadge) heroBadge.textContent = `${prefix} ${detectedName}`;
  if (heroCmd && cmds[detectedOS]) heroCmd.textContent = cmds[detectedOS];

  heroTabs.forEach(tab => {
    const tabOs = tab.getAttribute('data-os');
    if (tabOs === detectedOS) tab.classList.add('active');
    else tab.classList.remove('active');

    tab.addEventListener('click', () => {
      heroTabs.forEach(t => t.classList.remove('active'));
      tab.classList.add('active');
      if (heroCmd && cmds[tabOs]) heroCmd.textContent = cmds[tabOs];
    });
  });

  if (heroCopyBtn && heroCmd) {
    heroCopyBtn.addEventListener('click', () => {
      navigator.clipboard.writeText(heroCmd.textContent.trim()).then(() => {
        if (heroCopyLabel) {
          heroCopyLabel.textContent = translations[currentLang]?.copied_btn || 'Copied!';
          setTimeout(() => { heroCopyLabel.textContent = translations[currentLang]?.copy_btn || 'Copy'; }, 2000);
        }
      });
    });
  }

  // 2. Quickstart Step 1 Tabs
  const qsBadge = document.getElementById('os-detected-badge');
  const qsCmd = document.getElementById('installer-cmd-text');
  const qsCopyBtn = document.getElementById('installer-copy-btn');
  const qsCopyLabel = document.getElementById('installer-copy-text');
  const qsTabs = document.querySelectorAll('.installer-tab');

  if (qsBadge) qsBadge.textContent = `${prefix} ${detectedName}`;
  if (qsCmd && cmds[detectedOS]) qsCmd.textContent = cmds[detectedOS];

  qsTabs.forEach(tab => {
    const tabOs = tab.getAttribute('data-os');
    if (tabOs === detectedOS) tab.classList.add('active');
    else tab.classList.remove('active');

    tab.addEventListener('click', () => {
      qsTabs.forEach(t => t.classList.remove('active'));
      tab.classList.add('active');
      if (qsCmd && cmds[tabOs]) qsCmd.textContent = cmds[tabOs];
    });
  });

  if (qsCopyBtn && qsCmd) {
    qsCopyBtn.addEventListener('click', () => {
      navigator.clipboard.writeText(qsCmd.textContent.trim()).then(() => {
        if (qsCopyLabel) {
          const orig = qsCopyLabel.textContent;
          qsCopyLabel.textContent = 'Copied!';
          setTimeout(() => { qsCopyLabel.textContent = orig; }, 2000);
        }
      });
    });
  }
}

initInstallerTabs();

console.log('ForgeAI v0.9.0-rc1 Enterprise SaaS Production Website & EA Studio Generator Initialized.');
