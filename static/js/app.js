/* ═══════════════════════════════════════════════════════════════════════════
   VrukshaVed Frontend — Plant Identification App
   ═══════════════════════════════════════════════════════════════════════════ */

const API_BASE = window.location.origin;

// ── State ──────────────────────────────────────────────────────────────────
let currentImageBlob = null;
let mediaStream = null;

// ── DOM References ─────────────────────────────────────────────────────────
const uploadArea     = document.getElementById('uploadArea');
const uploadIdle     = document.getElementById('uploadIdle');
const fileInput      = document.getElementById('fileInput');
const cameraBtn      = document.getElementById('cameraBtn');
const cameraView     = document.getElementById('cameraView');
const cameraFeed     = document.getElementById('cameraFeed');
const cameraCanvas   = document.getElementById('cameraCanvas');
const captureBtn     = document.getElementById('captureBtn');
const cancelCameraBtn = document.getElementById('cancelCameraBtn');
const imagePreview   = document.getElementById('imagePreview');
const previewImg     = document.getElementById('previewImg');
const analyzeBtn     = document.getElementById('analyzeBtn');
const clearBtn       = document.getElementById('clearBtn');
const resultsSection = document.getElementById('resultsSection');

// ── Leaf Scatter Animation ─────────────────────────────────────────────────
function initLeafScatter() {
  const container = document.getElementById('leafScatter');
  const symbols = ['🌿', '🍃', '🌱', '🍀', '☘️'];
  for (let i = 0; i < 14; i++) {
    const el = document.createElement('div');
    el.className = 'floating-leaf';
    el.textContent = symbols[Math.floor(Math.random() * symbols.length)];
    el.style.left = Math.random() * 100 + 'vw';
    el.style.animationDuration = (20 + Math.random() * 25) + 's';
    el.style.animationDelay = -(Math.random() * 30) + 's';
    el.style.fontSize = (14 + Math.random() * 14) + 'px';
    container.appendChild(el);
  }
}

// ── File Upload ───────────────────────────────────────────────────────────
fileInput.addEventListener('change', e => {
  const file = e.target.files[0];
  if (file) handleImageFile(file);
});

// Drag & Drop
uploadArea.addEventListener('dragover', e => {
  e.preventDefault();
  uploadArea.classList.add('drag-over');
});
uploadArea.addEventListener('dragleave', () => uploadArea.classList.remove('drag-over'));
uploadArea.addEventListener('drop', e => {
  e.preventDefault();
  uploadArea.classList.remove('drag-over');
  const file = e.dataTransfer.files[0];
  if (file && file.type.startsWith('image/')) handleImageFile(file);
});

function handleImageFile(file) {
  const reader = new FileReader();
  reader.onload = evt => {
    currentImageBlob = file;
    showPreview(evt.target.result);
  };
  reader.readAsDataURL(file);
}

// ── Camera ────────────────────────────────────────────────────────────────
cameraBtn.addEventListener('click', async () => {
  try {
    mediaStream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: 'environment', width: { ideal: 1280 }, height: { ideal: 720 } }
    });
    cameraFeed.srcObject = mediaStream;
    uploadIdle.style.display = 'none';
    cameraView.style.display = 'block';
  } catch (err) {
    alert('Camera access denied or not available. Please upload an image instead.');
  }
});

captureBtn.addEventListener('click', () => {
  const ctx = cameraCanvas.getContext('2d');
  cameraCanvas.width = cameraFeed.videoWidth;
  cameraCanvas.height = cameraFeed.videoHeight;
  ctx.drawImage(cameraFeed, 0, 0);

  cameraCanvas.toBlob(blob => {
    currentImageBlob = blob;
    const url = URL.createObjectURL(blob);
    showPreview(url);
    stopCamera();
  }, 'image/jpeg', 0.92);
});

cancelCameraBtn.addEventListener('click', () => {
  stopCamera();
  cameraView.style.display = 'none';
  uploadIdle.style.display = 'block';
});

function stopCamera() {
  if (mediaStream) {
    mediaStream.getTracks().forEach(t => t.stop());
    mediaStream = null;
  }
}

// ── Preview ───────────────────────────────────────────────────────────────
function showPreview(src) {
  uploadIdle.style.display = 'none';
  cameraView.style.display = 'none';
  imagePreview.style.display = 'flex';
  previewImg.src = src;
  resultsSection.style.display = 'none';
}

clearBtn.addEventListener('click', resetApp);

// ── Analyze ───────────────────────────────────────────────────────────────
analyzeBtn.addEventListener('click', async () => {
  if (!currentImageBlob) return;

  const btnText = analyzeBtn.querySelector('.btn-text');
  const spinner = analyzeBtn.querySelector('.btn-spinner');
  btnText.style.display = 'none';
  spinner.style.display = 'flex';
  analyzeBtn.disabled = true;

  try {
    const formData = new FormData();
    formData.append('file', currentImageBlob, 'leaf.jpg');

    const res = await fetch(`${API_BASE}/api/predict`, {
      method: 'POST',
      body: formData
    });

    if (!res.ok) {
      const err = await res.json();
      throw new Error(err.error || 'Server error');
    }

    const data = await res.json();
    displayResults(data);

  } catch (err) {
    alert('Error: ' + err.message + '\n\nMake sure the backend server is running on port 5000.');
  } finally {
    btnText.style.display = 'inline';
    spinner.style.display = 'none';
    analyzeBtn.disabled = false;
  }
});

// ── Display Results ───────────────────────────────────────────────────────
function displayResults(data) {
  resultsSection.style.display = 'block';
  resultsSection.scrollIntoView({ behavior: 'smooth', block: 'start' });

  const top = data.top_prediction;
  const info = data.plant_info || {};

  // Thumbnail
  document.getElementById('resultThumb').src = previewImg.src;
  document.getElementById('confidenceBadge').textContent = top.confidence_pct;

  // Identity
  document.getElementById('resultFamily').textContent =
    info.family ? `Family: ${info.family}` : '';
  document.getElementById('resultCommonName').textContent =
    top.plant_name.replace(/_/g, ' ');
  document.getElementById('resultBotanical').textContent =
    info.botanical_name ? info.botanical_name : '';
  document.getElementById('resultAyurvedic').textContent =
    info.ayurvedic_name ? `Ayurvedic name: ${info.ayurvedic_name}` : '';
  document.getElementById('resultHabitat').textContent =
    info.habitat || info.description || '';

  // Demo mode warning
  document.getElementById('demoWarning').style.display =
    data.demo_mode ? 'block' : 'none';

  // Medicinal Uses
  const ul = document.getElementById('usesList');
  ul.innerHTML = '';
  (info.medicinal_uses || ['Information not available']).forEach(use => {
    const li = document.createElement('li');
    li.textContent = use;
    ul.appendChild(li);
  });

  // Active Compounds
  const ct = document.getElementById('compoundsTags');
  ct.innerHTML = '';
  (info.active_compounds || []).forEach(c => {
    const span = document.createElement('span');
    span.className = 'compound-tag';
    span.textContent = c;
    ct.appendChild(span);
  });

  // Rasa Guna
  const rg = document.getElementById('rasaGrid');
  rg.innerHTML = '';
  if (info.rasa_guna) {
    Object.entries(info.rasa_guna).forEach(([label, value]) => {
      rg.innerHTML += `
        <div class="rasa-item">
          <span class="rasa-label">${label}</span>
          <span class="rasa-value">${value}</span>
        </div>`;
    });
  }

  // Dosage
  document.getElementById('dosageText').textContent = info.dosage_form || '';

  const pt = document.getElementById('partsTags');
  pt.innerHTML = '';
  (info.parts_used || []).forEach(p => {
    const span = document.createElement('span');
    span.className = 'part-tag';
    span.textContent = p;
    pt.appendChild(span);
  });

  document.getElementById('precautionBox').textContent =
    info.precautions ? '⚠️ ' + info.precautions : '';

  // Top 5 Bars
  const bars = document.getElementById('top5Bars');
  bars.innerHTML = '';
  data.all_predictions.forEach((pred, i) => {
    const pct = (pred.confidence * 100).toFixed(1);
    bars.innerHTML += `
      <div class="pred-bar">
        <span class="pred-name">${pred.plant}</span>
        <div class="pred-track">
          <div class="pred-fill ${i === 0 ? 'top-fill' : ''}" style="width: 0%"
               data-width="${pct}%"></div>
        </div>
        <span class="pred-pct">${pct}%</span>
      </div>`;
  });

  // Animate bars after render
  requestAnimationFrame(() => {
    document.querySelectorAll('.pred-fill').forEach(el => {
      el.style.width = el.dataset.width;
    });
  });
}

// ── Plants Grid ───────────────────────────────────────────────────────────
async function loadPlantsGrid() {
  try {
    const res = await fetch(`${API_BASE}/api/plants`);
    const data = await res.json();
    renderPlantsGrid(data.plants);

    document.getElementById('plantSearch').addEventListener('input', e => {
      const q = e.target.value.toLowerCase();
      renderPlantsGrid(data.plants.filter(p => p.toLowerCase().includes(q)));
    });
  } catch (err) {
    // Silent fail - backend may not be running
  }
}

function renderPlantsGrid(plants) {
  const grid = document.getElementById('plantGrid');
  grid.innerHTML = '';
  plants.forEach(name => {
    const div = document.createElement('div');
    div.className = 'plant-pill';
    div.innerHTML = `
      <span class="pill-name">${name}</span>
    `;
    div.addEventListener('click', () => showPlantModal(name));
    grid.appendChild(div);
  });
}

async function showPlantModal(name) {
  try {
    const res = await fetch(`${API_BASE}/api/plant/${encodeURIComponent(name)}`);
    const data = await res.json();
    if (data.found && data.info) {
      const info = data.info;
      alert(
        `${name}\n` +
        `📌 ${info.botanical_name}\n` +
        `🌿 Ayurvedic: ${info.ayurvedic_name}\n\n` +
        `Uses:\n${(info.medicinal_uses || []).join('\n')}\n\n` +
        `⚠️ ${info.precautions || 'No special precautions.'}`
      );
    }
  } catch (e) { /* silent */ }
}

// ── Reset ─────────────────────────────────────────────────────────────────
function resetApp() {
  currentImageBlob = null;
  fileInput.value = '';
  imagePreview.style.display = 'none';
  uploadIdle.style.display = 'block';
  resultsSection.style.display = 'none';
  document.getElementById('uploadSection') &&
    document.getElementById('uploadSection').scrollIntoView({ behavior: 'smooth' });
  window.scrollTo({ top: document.getElementById('upload-section').offsetTop - 80, behavior: 'smooth' });
}

// ── Init ──────────────────────────────────────────────────────────────────
document.addEventListener('DOMContentLoaded', () => {
  initLeafScatter();
  loadPlantsGrid();
});
