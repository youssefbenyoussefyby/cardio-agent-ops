(() => {
  const form = document.querySelector('#upload-form');
  const input = document.querySelector('#audio-file');
  const zone = document.querySelector('#drop-zone');
  const selected = document.querySelector('#selected-file');
  const submit = document.querySelector('#submit-button');
  const modelVariant = document.querySelector('#model-variant');
  const result = document.querySelector('#result');
  const loader = document.querySelector('#loader');
  const steps = [...document.querySelectorAll('#steps li')];
  const SUBMIT_LABEL = 'Analyze recording';
  let file = null;

  // Fill the model list from the audio engine, so exported deep variants appear
  // without editing this page. The static options stay if the call fails.
  const LABELS = {
    svm_rbf: 'SVM RBF', decision_tree: 'Decision Tree', custom_cnn: 'Custom CNN',
    resnet18: 'ResNet18 transfer', transformer_cnn: 'Transformer-CNN',
    random_forest: 'Random Forest', xgboost: 'XGBoost',
  };
  fetch('/api/models')
    .then((response) => (response.ok ? response.json() : null))
    .then((data) => {
      if (!data || !Array.isArray(data.models) || !data.models.length) return;
      modelVariant.replaceChildren(...data.models.map((model) => {
        const option = document.createElement('option');
        option.value = model.model_variant;
        const name = LABELS[model.model_variant] || model.model_variant;
        const kind = model.input_type === 'mel_windows' ? 'deep, log-mel' : 'MFCC';
        const recall = typeof model.pathological_recall === 'number'
          ? ` · CV recall ${model.pathological_recall.toFixed(2)}` : '';
        const isDefault = model.model_variant === data.default_model_variant;
        option.textContent = `${name} (${kind})${recall}${isDefault ? ' · default' : ''}`;
        option.selected = isDefault;
        return option;
      }));
    })
    .catch(() => {});

  const formatSize = (bytes) => bytes < 1024 * 1024
    ? `${(bytes / 1024).toFixed(1)} KB`
    : `${(bytes / (1024 * 1024)).toFixed(2)} MB`;

  function setFile(candidate) {
    if (!candidate) return;
    file = candidate;
    document.querySelector('#file-name').textContent = candidate.name;
    document.querySelector('#file-size').textContent = formatSize(candidate.size);
    selected.hidden = false;
    submit.disabled = false;
    result.hidden = true;
  }

  input.addEventListener('change', () => setFile(input.files[0]));
  document.querySelector('#remove-file').addEventListener('click', () => {
    file = null;
    input.value = '';
    selected.hidden = true;
    submit.disabled = true;
  });
  for (const eventName of ['dragenter', 'dragover']) {
    zone.addEventListener(eventName, (event) => {
      event.preventDefault();
      zone.classList.add('dragging');
    });
  }
  for (const eventName of ['dragleave', 'drop']) {
    zone.addEventListener(eventName, (event) => {
      event.preventDefault();
      zone.classList.remove('dragging');
    });
  }
  zone.addEventListener('drop', (event) => setFile(event.dataTransfer.files[0]));

  // ---------- loader: one request, so the steps advance on a timer ----------
  let stepTimers = [];
  function setStep(index) {
    steps.forEach((li, i) => {
      li.classList.toggle('done', i < index);
      li.classList.toggle('active', i === index);
    });
  }
  function startLoader() {
    loader.hidden = false;
    setStep(0);
    stepTimers = [700, 2200, 4200].map((delay, i) => setTimeout(() => setStep(i + 1), delay));
  }
  function stopLoader() {
    stepTimers.forEach(clearTimeout);
    loader.hidden = true;
  }

  form.addEventListener('submit', async (event) => {
    event.preventDefault();
    if (!file) return;
    submit.disabled = true;
    submit.querySelector('span').textContent = 'Analyzing…';
    result.hidden = true;
    startLoader();
    try {
      const body = new FormData();
      body.append('file', file);
      body.append('model_variant', modelVariant.value);
      const response = await fetch('/analyze_pcg', { method: 'POST', body });
      const data = await response.json().catch(() => ({}));
      if (!response.ok) {
        const detail = typeof data.detail === 'string' ? data.detail : '';
        throw new Error(detail || `The analysis failed (HTTP ${response.status}). Check that all services are running, then try again.`);
      }
      result.className = 'result';
      result.innerHTML = renderResult(data);
      result.querySelectorAll('.more').forEach((button) => {
        button.addEventListener('click', () => {
          const quote = button.closest('.passage').querySelector('blockquote');
          const clamped = quote.classList.toggle('clamped');
          button.textContent = clamped ? 'Show full passage' : 'Show less';
        });
      });
      result.hidden = false;
      result.scrollIntoView({ behavior: 'smooth', block: 'start' });
    } catch (error) {
      result.className = 'result error';
      result.innerHTML = `${icon('alert')}<span>${esc(error.message || 'Upload failed. Please try again.')}</span>`;
      result.hidden = false;
    } finally {
      stopLoader();
      submit.disabled = !file;
      submit.querySelector('span').textContent = SUBMIT_LABEL;
    }
  });

  // ---------- result rendering ----------
  const RAG_MESSAGES = {
    retrieved: 'These passages from the indexed ESC clinical guidelines matched this result. They were given to the Cardiologist agent as context for the explanation.',
    no_results: 'No matching passages were found in the indexed guidelines, so the explanation does not claim guideline support.',
    unavailable: 'The guideline retrieval service could not be reached. The audio model result is still valid.',
    not_configured: 'Guideline retrieval is not configured.',
    not_attempted: 'Guideline retrieval was not attempted for this response.',
  };

  const icon = (name, cls = '') => `<svg class="icon ${cls}" aria-hidden="true"><use href="#i-${name}"/></svg>`;

  function renderResult(data) {
    const acoustic = data.acoustic_result || {};
    const details = data.details || {};
    const prob = Number(acoustic.pathological_probability);
    const threshold = Number(acoustic.threshold);
    const hasProb = Number.isFinite(prob);
    const hasThreshold = Number.isFinite(threshold);
    const isPath = acoustic.predicted_class === 'pathological';
    const modelName = modelVariant.options[modelVariant.selectedIndex]?.text || acoustic.algorithm || '';
    const pre = acoustic.preprocessing || {};
    const desc = pre.descriptors || {};

    const verdictText = isPath
      ? `The pathological probability (${pct(prob)}) is above the model's decision threshold (${pct(threshold)}). The recording has acoustic patterns associated with abnormal heart sounds, such as murmurs. A clinician should review it, for example with an echocardiogram.`
      : `The pathological probability (${pct(prob)}) is below the model's decision threshold (${pct(threshold)}). The recording resembles normal heart sounds. This does not rule out heart disease.`;

    const verdict = acoustic.predicted_class ? `
      <div class="verdict ${isPath ? 'pathological' : 'normal'}">
        <div class="verdict-head">
          <span class="verdict-icon">${isPath ? icon('alert') : icon('heart', 'icon-fill')}</span>
          <div>
            <h2 class="verdict-class">${isPath ? 'Pathological heart sound' : 'Normal heart sound'}</h2>
            <p class="verdict-text">${esc(verdictText)}</p>
          </div>
        </div>
        ${hasProb ? `
        <div class="gauge" role="img" aria-label="Pathological probability ${pct(prob)}${hasThreshold ? `, decision threshold ${pct(threshold)}` : ''}">
          <div class="gauge-bar">
            <div class="gauge-fill" style="width:${clamp(prob * 100)}%"></div>
            ${hasThreshold ? `<div class="gauge-threshold" style="left:${clamp(threshold * 100)}%"></div>` : ''}
          </div>
          <div class="gauge-legend"><span>Normal</span><span>Pathological probability <strong>${pct(prob)}</strong>${hasThreshold ? `<i class="key"></i>threshold ${pct(threshold)}` : ''}</span><span>Pathological</span></div>
        </div>` : ''}
      </div>` : '';

    // Explanation
    const auditStatus = details.audit_status;
    const tag = {
      approved: `<span class="tag approved">${icon('shield', 'icon-sm')} Approved by the Auditor</span>`,
      rejected: `<span class="tag rejected">${icon('alert', 'icon-sm')} Draft rejected: safe summary shown</span>`,
    }[auditStatus] || (auditStatus ? `<span class="tag neutral">Audit: ${esc(auditStatus.replace('_', ' '))}</span>` : '');
    const explanation = `
      <section class="block">
        <h3 class="block-title">Explanation ${tag}</h3>
        ${details.explanation_writer ? `<p class="byline">Written by ${esc(details.explanation_writer)}, checked by the Auditor agent</p>` : ''}
        ${data.explanation
          ? `<p class="explanation">${esc(data.explanation)}</p>`
          : '<p class="empty">No explanation this time: the LLM may be unconfigured or unreachable. The audio result above is still valid.</p>'}
      </section>`;

    // Guideline evidence: the passage text, then its source under it.
    const ragStatus = String(data.rag_status || 'not_configured');
    const citations = Array.isArray(data.citations) ? data.citations : [];
    const passages = citations.map((c, i) => {
      const url = safeHttpUrl(c.source_url);
      const title = esc(c.title || 'Untitled guideline');
      const titleHtml = url
        ? `<a class="src-title" href="${esc(url)}" target="_blank" rel="noopener noreferrer">${title}${icon('ext', 'icon-sm')}</a>`
        : `<span class="src-title">${title}</span>`;
      const text = c.text ? String(c.text) : '';
      const long = text.length > 360;
      const score = Number(c.score);
      return `
        <li><figure class="passage">
          <div class="passage-quote">${icon('quote')}
            <blockquote class="${long ? 'clamped' : ''}">${text ? esc(text) : '<em>Passage text not available.</em>'}</blockquote>
          </div>
          ${long ? '<button type="button" class="more">Show full passage</button>' : ''}
          <figcaption class="passage-source">
            <span class="ref">${i + 1}</span>
            <span class="src-body">${titleHtml}
              <span class="src-meta">${c.version ? `${esc(c.version)} · ` : ''}page ${Number(c.page) || 1}${Number.isFinite(score) ? ` · <span class="relevance" title="Similarity score from the vector search">relevance ${score.toFixed(2)}</span>` : ''}</span>
            </span>
          </figcaption>
        </figure></li>`;
    }).join('');
    const evidence = `
      <section class="block">
        <h3 class="block-title">${icon('book')} Guideline evidence <span class="tag neutral">${citations.length} passage${citations.length === 1 ? '' : 's'}</span></h3>
        <p class="lede">${esc(RAG_MESSAGES[ragStatus] || `Guideline retrieval status: ${ragStatus}.`)}</p>
        ${passages ? `<ol class="passages">${passages}</ol>` : ''}
      </section>`;

    // Aside: measurements, detected features, trace
    const rows = [
      ['Pathological probability', hasProb ? pct(prob) : '—'],
      ['Decision threshold', hasThreshold ? pct(threshold) : '—', 'Set for high pathological recall'],
      ['Heart rate', desc.heart_rate_bpm ? `${Number(desc.heart_rate_bpm).toFixed(0)} bpm` : '—', 'Estimated from the envelope'],
      ['Recording length', pre.duration_seconds ? `${Number(pre.duration_seconds).toFixed(1)} s` : '—'],
      ['Sampling rate', `${acoustic.sampling_rate_hz || 2000} Hz`, 'After resampling'],
      ['Signal quality', desc.signal_quality ? esc(desc.signal_quality) : '—'],
      ['Inference', acoustic.inference_ms ? `${Number(acoustic.inference_ms).toFixed(0)} ms` : '—', 'ONNX Runtime'],
    ].map(([label, value, hint]) => `<div><dt>${esc(label)}</dt><dd>${value}</dd>${hint ? `<small>${esc(hint)}</small>` : ''}</div>`).join('');
    const features = Array.isArray(acoustic.detected_features) && acoustic.detected_features.length
      ? `<div class="aside-section"><h3 class="aside-title">Detected features</h3><ul class="features">${acoustic.detected_features.map((f) => `<li>${esc(f)}</li>`).join('')}</ul></div>` : '';
    const STEP_NOTES = {
      'api-gateway': 'validated the WAV upload', 'audio-engine': 'ONNX classification',
      'rag-engine': 'ESC guideline search', 'agent-orchestrator': 'explanation agents',
    };
    const pipeline = ['api-gateway', ...(Array.isArray(details.pipeline) ? details.pipeline : [])];
    const agents = Array.isArray(details.agents) ? details.agents : [];
    const trace = `
      <div class="aside-section"><h3 class="aside-title">How it was produced</h3>
        <ol class="trace">${pipeline.map((s) => `<li>${esc(s)}<span>${esc(s === 'agent-orchestrator' && agents.length ? agents.join(' → ') : (STEP_NOTES[s] || ''))}</span></li>`).join('')}</ol>
        <p class="meta">Model: ${esc(modelName)}${acoustic.model_sha256 ? `<br>ONNX sha256 ${esc(String(acoustic.model_sha256).slice(0, 16))}…` : ''}<br>File: ${esc(data.filename || '')} · ${formatSize(Number(data.file_size_bytes) || 0)}</p>
      </div>`;

    return `${verdict}
      <div class="report">
        <div class="report-main">${explanation}${evidence}</div>
        <aside class="report-aside" aria-label="Measurements">
          <div class="aside-section"><h3 class="aside-title">Measurements</h3><dl class="readout">${rows}</dl></div>
          ${features}${trace}
        </aside>
      </div>
      <p class="disclaimer">${icon('info', 'icon-sm')} Automated output for clinician review. Decision support, not a diagnosis.</p>`;
  }

  function pct(value) {
    return Number.isFinite(value) ? `${(value * 100).toFixed(1)}%` : '—';
  }

  function clamp(value) {
    return Math.max(0, Math.min(100, value)).toFixed(1);
  }

  function esc(value) {
    return String(value).replace(/[&<>"']/g, (char) => ({
      '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
    })[char]);
  }

  function safeHttpUrl(value) {
    try {
      const url = new URL(value);
      return ['http:', 'https:'].includes(url.protocol) ? url.href : '';
    } catch {
      return '';
    }
  }
})();
