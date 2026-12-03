(() => {
  const form = document.querySelector('#upload-form');
  const input = document.querySelector('#audio-file');
  const zone = document.querySelector('#drop-zone');
  const selected = document.querySelector('#selected-file');
  const submit = document.querySelector('#submit-button');
  const modelVariant = document.querySelector('#model-variant');
  const result = document.querySelector('#result');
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

  form.addEventListener('submit', async (event) => {
    event.preventDefault();
    if (!file) return;
    submit.disabled = true;
    submit.classList.add('busy');
    submit.querySelector('span:first-child').textContent = 'Uploading…';
    result.hidden = true;
    try {
      const body = new FormData();
      body.append('file', file);
      body.append('model_variant', modelVariant.value);
      const response = await fetch('/analyze_pcg', { method: 'POST', body });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || 'Upload failed. Please try again.');
      const acoustic = data.acoustic_result;
      const ragStatus = String(data.rag_status || 'not_configured');
      const ragMessages = {
        retrieved: 'Matching passages from indexed clinical guidelines were retrieved and provided as context to the explanation agent.',
        no_results: 'No matching passages were found in the indexed guidelines. The explanation should not claim guideline support.',
        unavailable: 'The guideline retrieval service could not be reached. The audio model result is still available.',
        not_configured: 'Guideline retrieval is not configured.',
        not_attempted: 'Guideline retrieval was not attempted for this response.'
      };
      const ragMessage = ragMessages[ragStatus]
        || `Guideline retrieval status: ${ragStatus}.`;
      // Show the Auditor's verdict next to the explanation so a rejected
      // draft (replaced server-side by a fixed safe summary) is never mistaken
      // for an approved one.
      const auditStatus = data.details && data.details.audit_status;
      const auditBadges = {
        approved: '<span class="audit-badge approved">Approved by Auditor</span>',
        rejected: '<span class="audit-badge rejected">Auditor rejected the draft: safe summary shown</span>',
      };
      const writer = data.details && data.details.explanation_writer;
      const auditBadge = (auditBadges[auditStatus] || '')
        + (writer ? ` <small>· written by ${escapeHtml(writer)}</small>` : '');
      const explanation = data.explanation
        ? `<br><br><strong>Explanation</strong>${auditBadge}<br>${escapeHtml(data.explanation)}`
        : `<br><br><strong>Explanation unavailable</strong><br>The LLM may be unconfigured or unreachable. The audio result is still available.`;
      const prediction = acoustic
        ? `<br><br><strong>Audio model result</strong><br>Class: ${escapeHtml(acoustic.predicted_class)} · Pathological probability: ${(Number(acoustic.pathological_probability) * 100).toFixed(1)}% · Model: ${escapeHtml(modelVariant.options[modelVariant.selectedIndex].text)}`
        : '';
      const citationList = Array.isArray(data.citations) ? data.citations : [];
      const rag = `<br><br><strong>Guideline retrieval (RAG)</strong><br>${escapeHtml(ragMessage)}<br><small>Status: ${escapeHtml(ragStatus)} · Sources: ${citationList.length}</small>`;
      const citations = citationList.length
        ? `<br><br><strong>Retrieved guideline sources</strong><ul>${citationList.map((citation) => {
          const page = Number(citation.page) || 1;
          const url = safeHttpUrl(citation.source_url);
          const source = url
            ? `<a href="${escapeHtml(url)}" target="_blank" rel="noopener noreferrer">${escapeHtml(citation.title)}</a>`
            : escapeHtml(citation.title);
          return `<li>${source} · page ${page}${citation.version ? ` · ${escapeHtml(citation.version)}` : ''}</li>`;
        }).join('')}</ul>`
        : '';
      result.className = 'result success';
      result.innerHTML = `<strong>Analysis complete</strong><br>${escapeHtml(data.message)}${prediction}${explanation}${rag}${citations}<br><br>File: ${escapeHtml(data.filename)} · ${formatSize(data.file_size_bytes)}<br><small>Automated output for clinician review; not a diagnosis.</small>`;
      result.hidden = false;
    } catch (error) {
      result.className = 'result error';
      result.textContent = error.message || 'Upload failed. Please try again.';
      result.hidden = false;
    } finally {
      submit.disabled = !file;
      submit.classList.remove('busy');
      submit.querySelector('span:first-child').textContent = 'Upload recording';
    }
  });

  function escapeHtml(value) {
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
