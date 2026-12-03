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
    submit.querySelector('span:first-child').textContent = 'Analyzing…';
    result.hidden = true;
    startLoader();
    try {
      const body = new FormData();
      body.append('file', file);
      body.append('model_variant', modelVariant.value);
      const response = await fetch('/analyze_pcg', { method: 'POST', body });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || 'Upload failed. Please try again.');
      result.className = 'result';
      result.innerHTML = renderResult(data);
      result.querySelectorAll('.more').forEach((button) => {
        button.addEventListener('click', () => {
          const quote = button.previousElementSibling;
          const clamped = quote.classList.toggle('clamped');
          button.textContent = clamped ? 'Show full passage' : 'Show less';
        });
      });
      result.hidden = false;
      result.scrollIntoView({ behavior: 'smooth', block: 'start' });
    } catch (error) {
      result.className = 'result error';
      result.textContent = error.message || 'Upload failed. Please try again.';
      result.hidden = false;
    } finally {
      stopLoader();
      submit.disabled = !file;
      submit.querySelector('span:first-child').textContent = SUBMIT_LABEL;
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
      ? `The model's pathological probability (${pct(prob)}) is above its decision threshold (${pct(threshold)}). The recording has acoustic patterns associated with abnormal heart sounds, such as murmurs. A clinician should review it, for example with an echocardiogram.`
      : `The model's pathological probability (${pct(prob)}) is below its decision threshold (${pct(threshold)}). The recording resembles normal heart sounds. This does not rule out heart disease.`;

    const verdict = acoustic.predicted_class ? `
      <div class="verdict ${isPath ? 'pathological' : 'normal'}">
        <div class="verdict-icon" aria-hidden="true">${isPath ? '⚠' : '♥'}</div>
        <div>
          <p class="verdict-label">Audio model result</p>
          <p class="verdict-class">${isPath ? 'Pathological heart sound' : 'Normal heart sound'}</p>
          <p class="verdict-text">${esc(verdictText)}</p>
        </div>
        ${hasProb ? `
        <div class="gauge" aria-label="Pathological probability ${pct(prob)}">
          <div class="gauge-bar">
            <div class="gauge-fill" style="width:${clamp(prob * 100)}%"></div>
            ${hasThreshold ? `<div class="gauge-threshold" style="left:calc(${clamp(threshold * 100)}% - 1px)" title="Decision threshold"></div>` : ''}
          </div>
          <div class="gauge-legend"><span>0% normal</span><span>Pathological probability <strong>${pct(prob)}</strong>${hasThreshold ? ` · threshold ${pct(threshold)} (yellow mark)` : ''}</span><span>100%</span></div>
        </div>` : ''}
      </div>` : '';

    const metrics = [
      ['Pathological probability', hasProb ? pct(prob) : '—', 'model output'],
      ['Decision threshold', hasThreshold ? pct(threshold) : '—', 'tuned for high recall'],
      ['Heart rate', desc.heart_rate_bpm ? `${Number(desc.heart_rate_bpm).toFixed(0)} bpm` : '—', 'estimated from the signal'],
      ['Recording length', pre.duration_seconds ? `${Number(pre.duration_seconds).toFixed(1)} s` : '—', `${acoustic.sampling_rate_hz || 2000} Hz after resampling`],
      ['Signal quality', desc.signal_quality ? esc(desc.signal_quality) : '—', 'clipping / silence check'],
      ['Inference time', acoustic.inference_ms ? `${Number(acoustic.inference_ms).toFixed(0)} ms` : '—', 'ONNX Runtime'],
    ].map(([label, value, hint]) => `<div class="metric"><span>${esc(label)}</span><strong>${value}</strong><small>${esc(hint)}</small></div>`).join('');
    const features = Array.isArray(acoustic.detected_features) && acoustic.detected_features.length
      ? `<div class="chips">${acoustic.detected_features.map((f) => `<span class="chip">${esc(f)}</span>`).join('')}</div>` : '';
    const modelSection = `
      <div class="section">
        <h3><span class="num">1</span> Acoustic analysis</h3>
        <div class="metrics">${metrics}</div>
        ${features}
        <p class="rag-intro" style="margin:12px 0 0">Model: <strong>${esc(modelName)}</strong>${acoustic.model_sha256 ? ` · ONNX sha256 ${esc(String(acoustic.model_sha256).slice(0, 12))}…` : ''}</p>
      </div>`;

    const auditStatus = details.audit_status;
    const badge = {
      approved: '<span class="audit-badge approved">✓ Approved by the Auditor agent</span>',
      rejected: '<span class="audit-badge rejected">Auditor rejected the draft: safe summary shown</span>',
    }[auditStatus] || (auditStatus ? `<span class="audit-badge neutral">Audit: ${esc(auditStatus)}</span>` : '');
    const writer = details.explanation_writer ? `<span class="writer">written by ${esc(details.explanation_writer)}</span>` : '';
    const explanationSection = `
      <div class="section">
        <h3><span class="num">2</span> Explanation ${badge} ${writer}</h3>
        ${data.explanation
          ? `<p class="explanation">${esc(data.explanation)}</p>`
          : '<p class="explanation">The explanation is unavailable: the LLM may be unconfigured or unreachable. The audio result above is still valid.</p>'}
      </div>`;

    const ragStatus = String(data.rag_status || 'not_configured');
    const citations = Array.isArray(data.citations) ? data.citations : [];
    const passages = citations.map((c, i) => {
      const url = safeHttpUrl(c.source_url);
      const title = esc(c.title || 'Untitled guideline');
      const titleHtml = url
        ? `<a href="${esc(url)}" target="_blank" rel="noopener noreferrer">${title} ↗</a>`
        : `<span class="src-title">${title}</span>`;
      const text = c.text ? String(c.text) : '';
      const long = text.length > 420;
      return `
        <figure class="passage">
          ${text
            ? `<blockquote class="${long ? 'clamped' : ''}">“${esc(text)}”</blockquote>${long ? '<button type="button" class="more">Show full passage</button>' : ''}`
            : '<blockquote><em>Passage text not available.</em></blockquote>'}
          <figcaption class="passage-source">
            <span>[${i + 1}]</span> ${titleHtml}
            ${c.version ? `<span>· ${esc(c.version)}</span>` : ''}
            <span>· page ${Number(c.page) || 1}</span>
            ${Number.isFinite(Number(c.score)) ? `<span class="relevance" title="Similarity score from the vector search">relevance ${Number(c.score).toFixed(2)}</span>` : ''}
          </figcaption>
        </figure>`;
    }).join('');
    const ragSection = `
      <div class="section">
        <h3><span class="num">3</span> Guideline evidence (RAG) <span class="audit-badge neutral">${esc(ragStatus)} · ${citations.length} passage${citations.length === 1 ? '' : 's'}</span></h3>
        <p class="rag-intro">${esc(RAG_MESSAGES[ragStatus] || `Guideline retrieval status: ${ragStatus}.`)}</p>
        ${passages}
      </div>`;

    const pipeline = Array.isArray(details.pipeline) ? details.pipeline : [];
    const agents = Array.isArray(details.agents) ? details.agents : [];
    const pipelineSection = `
      <div class="section">
        <h3><span class="num">4</span> How this result was produced</h3>
        <div class="pipeline">
          <span>api-gateway</span>${pipeline.map((s) => `<i>→</i><span>${esc(s)}</span>`).join('')}
          ${agents.length ? `<i>·</i> agents: ${agents.map((a) => `<span>${esc(a)}</span>`).join('<i>→</i>')}` : ''}
        </div>
        <p class="rag-intro" style="margin:12px 0 0">File: <strong>${esc(data.filename || '')}</strong> · ${formatSize(Number(data.file_size_bytes) || 0)}</p>
      </div>`;

    return `${verdict}${modelSection}${explanationSection}${ragSection}${pipelineSection}
      <div class="disclaimer">Automated output for clinician review. This is decision support, not a diagnosis.</div>`;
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
