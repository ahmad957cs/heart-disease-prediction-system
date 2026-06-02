/* ═══════════════════════════════════════════════════════════
   dashboard.js — Core app logic, data fetching, UI state
   Heart Disease Intelligence Platform
   ═══════════════════════════════════════════════════════════ */

"use strict";

// ── State ────────────────────────────────────────────────────
const APP = {
  theme:     localStorage.getItem('hdp_theme') || 'dark',
  evalData:  null,
  prepData:  null,
  pcaData:   null,
  trainData: null,
  predData:  null,
};

// ── Theme ────────────────────────────────────────────────────
function applyTheme(t) {
  APP.theme = t;
  document.documentElement.setAttribute('data-theme', t);
  localStorage.setItem('hdp_theme', t);
  document.querySelectorAll('.theme-icon').forEach(el => {
    el.className = 'theme-icon fa-solid ' + (t === 'dark' ? 'fa-sun' : 'fa-moon');
  });
}

function toggleTheme() {
  applyTheme(APP.theme === 'dark' ? 'light' : 'dark');
}

// ── Sidebar mobile ───────────────────────────────────────────
function openSidebar() {
  document.querySelector('.sidebar')?.classList.add('open');
  document.querySelector('.sidebar-overlay')?.classList.add('open');
}
function closeSidebar() {
  document.querySelector('.sidebar')?.classList.remove('open');
  document.querySelector('.sidebar-overlay')?.classList.remove('open');
}

// ── API fetch helper ─────────────────────────────────────────
async function apiFetch(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`HTTP ${r.status} — ${url}`);
  return r.json();
}

// ── Loading overlay ──────────────────────────────────────────
function showLoading(msg = 'Loading...') {
  const el = document.getElementById('loadingOverlay');
  if (!el) return;
  el.classList.remove('hidden');
  const txt = el.querySelector('.loading-text');
  if (txt) txt.textContent = msg;
}

function hideLoading() {
  document.getElementById('loadingOverlay')?.classList.add('hidden');
}

// ── Initialize (train all) ───────────────────────────────────
async function initializeModels() {
  showLoading('Training models — this may take 1-2 minutes…');
  try {
    const r = await fetch('/api/initialize', { method: 'POST' });
    const data = await r.json();
    if (data.status === 'ok') {
      hideLoading();
      window.location.reload();
    } else {
      hideLoading();
      alert('Error: ' + data.message);
    }
  } catch (e) {
    hideLoading();
    alert('Initialisation failed: ' + e.message);
  }
}

// ── Check models ready ───────────────────────────────────────
async function checkStatus() {
  try {
    const s = await apiFetch('/api/status');
    return s.models_ready;
  } catch { return false; }
}

// ── Format helpers ───────────────────────────────────────────
function pct(v)   { return (v * 100).toFixed(2) + '%'; }
function fmt4(v)  { return parseFloat(v).toFixed(4); }
function fmt2(v)  { return parseFloat(v).toFixed(2); }

function bestCell(arr, key) {
  const best = Math.max(...arr.map(r => r[key]));
  return best;
}

// ── Comparison table renderer ─────────────────────────────────
function renderComparisonTable(tableId, results) {
  const el = document.getElementById(tableId);
  if (!el) return;

  const metrics = [
    { key: 'accuracy',  label: 'Accuracy' },
    { key: 'precision', label: 'Precision' },
    { key: 'recall',    label: 'Recall' },
    { key: 'f1_score',  label: 'F1 Score' },
    { key: 'roc_auc',   label: 'ROC-AUC' },
  ];

  let html = `
    <table class="table-custom w-100">
      <thead>
        <tr>
          <th>Metric</th>
          ${results.map(r => `<th>${r.model}</th>`).join('')}
        </tr>
      </thead>
      <tbody>
  `;

  metrics.forEach(m => {
    const vals = results.map(r => r[m.key]);
    const best = Math.max(...vals);
    html += `<tr>
      <td class="fw-600 text-secondary" style="font-size:.82rem;font-weight:600;">${m.label}</td>
      ${results.map((r, i) => {
        const v = r[m.key];
        const isBest = v === best;
        return `<td class="${isBest ? 'best' : ''}">${pct(v)}${isBest ? ' <i class="fa-solid fa-crown" style="font-size:.65rem;color:var(--accent-amber)"></i>' : ''}</td>`;
      }).join('')}
    </tr>`;
  });

  // Confusion matrices as inline mini
  ['tn', 'fp', 'fn', 'tp'].forEach(cell => {
    const labelMap = { tn: 'TN', fp: 'FP', fn: 'FN', tp: 'TP' };
    html += `<tr>
      <td class="fw-600 text-secondary" style="font-size:.82rem;font-weight:600;">${labelMap[cell]}</td>
      ${results.map(r => `<td>${r[cell]}</td>`).join('')}
    </tr>`;
  });

  html += `</tbody></table>`;
  el.innerHTML = html;
}

// ── Confusion matrix card ────────────────────────────────────
function renderConfusionMatrix(containerId, result) {
  const el = document.getElementById(containerId);
  if (!el) return;
  el.innerHTML = `
    <div style="display:grid;grid-template-columns:1fr 1fr;gap:8px;max-width:280px;margin:0 auto;">
      <div class="cm-cell cm-tn">
        <span>${result.tn}</span>
        <span class="cm-label">True Neg</span>
      </div>
      <div class="cm-cell cm-fp">
        <span>${result.fp}</span>
        <span class="cm-label">False Pos</span>
      </div>
      <div class="cm-cell cm-fn">
        <span>${result.fn}</span>
        <span class="cm-label">False Neg</span>
      </div>
      <div class="cm-cell cm-tp">
        <span>${result.tp}</span>
        <span class="cm-label">True Pos</span>
      </div>
    </div>
  `;
}

// ── Export PDF ───────────────────────────────────────────────
function exportPDF() {
  window.print();
}

// ── Download JSON report ─────────────────────────────────────
function downloadReport() {
  const data = {
    preprocessing: APP.prepData,
    pca: APP.pcaData,
    evaluation: APP.evalData,
    training: APP.trainData,
    prediction: APP.predData,
    generated_at: new Date().toISOString(),
  };
  const blob = new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' });
  const a    = document.createElement('a');
  a.href     = URL.createObjectURL(blob);
  a.download = 'hdp_report.json';
  a.click();
}

// ── Mark active nav ──────────────────────────────────────────
function markActiveNav() {
  const path = window.location.pathname;
  document.querySelectorAll('.nav-item').forEach(el => {
    el.classList.remove('active');
    if (el.getAttribute('href') === path) el.classList.add('active');
  });
}

// ── DOM Ready ────────────────────────────────────────────────
document.addEventListener('DOMContentLoaded', () => {
  applyTheme(APP.theme);
  markActiveNav();

  document.querySelectorAll('.theme-toggle').forEach(btn => {
    btn.addEventListener('click', toggleTheme);
  });

  document.querySelector('.menu-btn')?.addEventListener('click', openSidebar);
  document.querySelector('.sidebar-overlay')?.addEventListener('click', closeSidebar);
});

// ── Export ───────────────────────────────────────────────────
window.HDP = {
  APP,
  apiFetch,
  showLoading,
  hideLoading,
  initializeModels,
  checkStatus,
  pct, fmt4, fmt2,
  renderComparisonTable,
  renderConfusionMatrix,
  exportPDF,
  downloadReport,
  toggleTheme,
};