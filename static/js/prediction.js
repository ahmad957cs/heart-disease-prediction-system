/* ═══════════════════════════════════════════════════════════
   prediction.js — Real-time patient prediction form logic
   ═══════════════════════════════════════════════════════════ */

"use strict";

// ── Gauge SVG builder ─────────────────────────────────────────
function buildGaugeSVG(pct, color) {
  const r = 80, cx = 100, cy = 90;
  const full = Math.PI;  // 180°
  const angle = full * pct;
  const x = cx + r * Math.cos(Math.PI + angle);
  const y = cy + r * Math.sin(Math.PI + angle);
  const largeArc = angle > Math.PI / 2 ? 0 : 0;

  // track arc
  const trackStart = { x: cx - r, y: cy };
  const trackEnd   = { x: cx + r, y: cy };

  // filled arc
  const fillEnd = { x, y };
  const fillLarge = angle > Math.PI ? 1 : 0;

  // Color for fill
  const fillColors = {
    success: '#10b981',
    warning: '#f59e0b',
    danger:  '#ef4444',
    dark:    '#8b5cf6',
  };
  const fillColor = fillColors[color] || '#3b82f6';

  return `
  <svg viewBox="0 0 200 100" xmlns="http://www.w3.org/2000/svg" class="gauge-svg">
    <!-- track -->
    <path d="M ${trackStart.x} ${trackStart.y} A ${r} ${r} 0 0 1 ${trackEnd.x} ${trackEnd.y}"
          fill="none" stroke="rgba(99,130,190,0.15)" stroke-width="14" stroke-linecap="round"/>
    <!-- fill -->
    <path d="M ${trackStart.x} ${trackStart.y} A ${r} ${r} 0 ${fillLarge} 1 ${fillEnd.x} ${fillEnd.y}"
          fill="none" stroke="${fillColor}" stroke-width="14" stroke-linecap="round"
          style="transition: stroke-dasharray 0.6s ease"/>
    <!-- needle -->
    <line x1="${cx}" y1="${cy}"
          x2="${cx + (r - 20) * Math.cos(Math.PI + angle)}"
          y2="${cy + (r - 20) * Math.sin(Math.PI + angle)}"
          stroke="${fillColor}" stroke-width="3" stroke-linecap="round"/>
    <circle cx="${cx}" cy="${cy}" r="6" fill="${fillColor}"/>
    <!-- labels -->
    <text x="20" y="${cy + 18}" fill="rgba(143,163,192,0.7)" font-size="9" text-anchor="middle">0%</text>
    <text x="180" y="${cy + 18}" fill="rgba(143,163,192,0.7)" font-size="9" text-anchor="middle">100%</text>
  </svg>`;
}

// ── Load task sample values ───────────────────────────────────
function loadSample() {
  const sample = {
    age: 55, sex: 1, cp: 2, trestbps: 140, chol: 250,
    fbs: 0, restecg: 1, thalach: 150, exang: 0, oldpeak: 1.5,
    slope: 1, ca: 0, thal: 2,
  };
  Object.entries(sample).forEach(([k, v]) => {
    const el = document.getElementById('inp_' + k);
    if (el) el.value = v;
  });
}

// ── Gather form values ────────────────────────────────────────
function getFormValues() {
  const fields = ['age','sex','cp','trestbps','chol','fbs',
                  'restecg','thalach','exang','oldpeak','slope','ca','thal'];
  const data = {};
  let valid = true;
  fields.forEach(f => {
    const el = document.getElementById('inp_' + f);
    if (!el) return;
    const v = parseFloat(el.value);
    if (isNaN(v)) { el.style.borderColor = 'var(--accent-red)'; valid = false; }
    else { el.style.borderColor = ''; }
    data[f] = v;
  });
  return valid ? data : null;
}

// ── Submit prediction ─────────────────────────────────────────
async function submitPrediction() {
  const formData = getFormValues();
  if (!formData) {
    alert('Please fill all fields with valid numbers.');
    return;
  }

  const modelKey = document.getElementById('model_select')?.value || 'rf';
  formData.model = modelKey;

  const btn = document.getElementById('predictBtn');
  if (btn) { btn.disabled = true; btn.innerHTML = '<i class="fa-solid fa-circle-notch fa-spin me-2"></i>Predicting…'; }

  try {
    const r    = await fetch('/api/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(formData),
    });
    const data = await r.json();
    if (data.error) throw new Error(data.error);
    displayResult(data);
  } catch (e) {
    alert('Prediction error: ' + e.message);
  } finally {
    if (btn) { btn.disabled = false; btn.innerHTML = '<i class="fa-solid fa-heart-pulse me-2"></i>Predict Risk'; }
  }
}

// ── Display result ────────────────────────────────────────────
function displayResult(data) {
  const wrap = document.getElementById('resultWrap');
  if (!wrap) return;

  const isDis   = data.predicted_class === 1;
  const iconCls = isDis ? 'disease' : 'no-disease';
  const icon    = isDis ? 'fa-heart-crack' : 'fa-heart';
  const probPct = data.probability_pct;

  wrap.innerHTML = `
    <div class="prediction-result-card ${iconCls} animate-fade-up">
      <div class="prediction-class-icon ${iconCls}">
        <i class="fa-solid ${icon}"></i>
      </div>
      <div class="prediction-class-label">${data.predicted_label}</div>
      <div class="prediction-prob ${isDis ? 'text-accent-red' : 'text-accent-green'}">
        ${probPct.toFixed(1)}%
      </div>
      <div class="mb-8" style="font-size:.8rem;color:var(--text-muted)">Probability Score</div>
      <span class="pill pill-${data.risk_color}" style="font-size:.82rem;padding:5px 16px;">
        <i class="fa-solid fa-circle-dot me-1"></i>${data.risk_level} Risk
      </span>

      <div style="margin-top:20px;">
        ${buildGaugeSVG(probPct / 100, data.risk_color)}
      </div>

      <div class="divider"></div>

      <div class="grid-2" style="text-align:left;margin-top:4px;gap:10px;">
        <div>
          <div style="font-size:.72rem;color:var(--text-muted);font-weight:600;text-transform:uppercase;letter-spacing:.06em;">Predicted Class</div>
          <div style="font-size:1rem;font-weight:700;margin-top:3px;">${data.predicted_class} — ${data.predicted_label}</div>
        </div>
        <div>
          <div style="font-size:.72rem;color:var(--text-muted);font-weight:600;text-transform:uppercase;letter-spacing:.06em;">Model Used</div>
          <div style="font-size:1rem;font-weight:700;margin-top:3px;">${modelLabel(data.model_used)}</div>
        </div>
      </div>
    </div>
  `;

  wrap.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

function modelLabel(key) {
  return { lr: 'Logistic Regression', rf: 'Random Forest', knn: 'KNN (k=5)' }[key] || key;
}

// ── Load all-models sample prediction ────────────────────────
async function loadSamplePredictions() {
  try {
    const data = await fetch('/api/prediction_sample').then(r => r.json());
    const table = document.getElementById('samplePredTable');
    if (!table || !data) return;

    const rows = Object.entries(data).map(([key, r]) => `
      <tr>
        <td>${modelLabel(key)}</td>
        <td><span class="pill pill-${r.predicted_class === 1 ? 'red' : 'green'}">
          ${r.predicted_class === 1 ? 'Heart Disease' : 'No Disease'}
        </span></td>
        <td class="fw-700">${r.probability_pct.toFixed(2)}%</td>
        <td><span class="pill pill-${r.risk_color}">${r.risk_level}</span></td>
      </tr>
    `).join('');

    table.innerHTML = `
      <table class="table-custom w-100">
        <thead>
          <tr>
            <th>Model</th><th>Prediction</th><th>Probability</th><th>Risk</th>
          </tr>
        </thead>
        <tbody>${rows}</tbody>
      </table>
    `;
  } catch (e) {
    console.warn('Could not load sample predictions:', e);
  }
}

// ── Init ──────────────────────────────────────────────────────
document.addEventListener('DOMContentLoaded', () => {
  document.getElementById('loadSampleBtn')?.addEventListener('click', loadSample);
  document.getElementById('predictBtn')?.addEventListener('click', submitPrediction);
  loadSamplePredictions();
});

window.HDP_Prediction = { submitPrediction, loadSample, loadSamplePredictions };