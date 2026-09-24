(() => {
  const form = document.querySelector('#upload-form');
  const input = document.querySelector('#audio-file');
  const zone = document.querySelector('#drop-zone');
  const selected = document.querySelector('#selected-file');
  const submit = document.querySelector('#submit-button');
  const result = document.querySelector('#result');
  let file = null;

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
      const response = await fetch('/analyze_pcg', { method: 'POST', body });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || 'Upload failed. Please try again.');
      result.className = 'result success';
      result.innerHTML = `<strong>Recording received</strong>${escapeHtml(data.message)}<br>File: ${escapeHtml(data.filename)} · ${formatSize(data.file_size_bytes)}`;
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
})();
