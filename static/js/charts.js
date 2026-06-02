/* ═══════════════════════════════════════════════════════════
   charts.js — All Chart.js chart builders
   Heart Disease Intelligence Platform
   ═══════════════════════════════════════════════════════════ */

"use strict";

// ── Color helpers ────────────────────────────────────────────
const C = {
  blue:   '#3b82f6',
  cyan:   '#06b6d4',
  green:  '#10b981',
  amber:  '#f59e0b',
  red:    '#ef4444',
  purple: '#8b5cf6',
  pink:   '#ec4899',
  grid:   'rgba(99,130,190,0.10)',
  text:   () => getComputedStyle(document.documentElement)
                  .getPropertyValue('--text-secondary').trim() || '#8fa3c0',
};

const MODEL_COLORS = {
  'Logistic Regression': C.blue,
  'Random Forest':       C.green,
  'KNN (k=5)':           C.amber,
};

const MODEL_LABELS = {
  lr:  'Logistic Regression',
  rf:  'Random Forest',
  knn: 'KNN (k=5)',
};

// ── Shared defaults ──────────────────────────────────────────
Chart.defaults.font.family = "'DM Sans', sans-serif";
Chart.defaults.font.size   = 12;
Chart.defaults.color       = C.text();

function baseScales(opts = {}) {
  return {
    x: {
      grid: { color: C.grid, drawBorder: false },
      ticks: { color: C.text() },
      ...opts.x,
    },
    y: {
      grid: { color: C.grid, drawBorder: false },
      ticks: { color: C.text() },
      ...opts.y,
    },
  };
}

// ── Destroy helper ───────────────────────────────────────────
function destroyChart(id) {
  const existing = Chart.getChart(id);
  if (existing) existing.destroy();
}

// ═══════════════════════════════════════════════════════════
//  1. ROC Curve
// ═══════════════════════════════════════════════════════════
function buildROCChart(canvasId, evalData, usePca = false) {
  destroyChart(canvasId);
  const ctx = document.getElementById(canvasId);
  if (!ctx) return;

  const results = usePca ? evalData.pca.results : evalData.original.results;

  const datasets = results.map(r => ({
    label: `${r.model} (AUC ${r.roc_auc.toFixed(3)})`,
    data: r.roc_curve.fpr.map((x, i) => ({ x, y: r.roc_curve.tpr[i] })),
    borderColor: MODEL_COLORS[r.model.replace(' (PCA)', '')] || C.purple,
    backgroundColor: 'transparent',
    borderWidth: 2.5,
    pointRadius: 0,
    tension: 0.3,
  }));

  // Diagonal reference
  datasets.push({
    label: 'Random (AUC 0.500)',
    data: [{ x: 0, y: 0 }, { x: 1, y: 1 }],
    borderColor: 'rgba(180,180,180,0.4)',
    borderWidth: 1.5,
    borderDash: [6, 4],
    pointRadius: 0,
  });

  return new Chart(ctx, {
    type: 'scatter',
    data: { datasets },
    options: {
      responsive: true,
      maintainAspectRatio: true,
      animation: { duration: 800 },
      plugins: {
        legend: { labels: { color: C.text(), boxWidth: 28, font: { size: 11 } } },
        tooltip: {
          callbacks: {
            label: i => `FPR ${i.parsed.x.toFixed(3)}, TPR ${i.parsed.y.toFixed(3)}`,
          },
        },
      },
      scales: {
        x: {
          type: 'linear',
          title: { display: true, text: 'False Positive Rate', color: C.text() },
          min: 0, max: 1,
          grid: { color: C.grid },
          ticks: { color: C.text() },
        },
        y: {
          type: 'linear',
          title: { display: true, text: 'True Positive Rate', color: C.text() },
          min: 0, max: 1,
          grid: { color: C.grid },
          ticks: { color: C.text() },
        },
      },
    },
  });
}

// ═══════════════════════════════════════════════════════════
//  2. Metrics Bar Chart
// ═══════════════════════════════════════════════════════════
function buildMetricsChart(canvasId, evalData, usePca = false) {
  destroyChart(canvasId);
  const ctx = document.getElementById(canvasId);
  if (!ctx) return;

  const results  = usePca ? evalData.pca.results : evalData.original.results;
  const metrics  = ['accuracy', 'precision', 'recall', 'f1_score', 'roc_auc'];
  const mLabels  = ['Accuracy', 'Precision', 'Recall', 'F1 Score', 'ROC-AUC'];

  const datasets = results.map(r => ({
    label: r.model.replace(' (PCA)', ''),
    data: metrics.map(m => parseFloat((r[m] * 100).toFixed(2))),
    backgroundColor: (MODEL_COLORS[r.model.replace(' (PCA)', '')] || C.purple) + 'cc',
    borderColor:      MODEL_COLORS[r.model.replace(' (PCA)', '')] || C.purple,
    borderWidth: 1.5,
    borderRadius: 5,
  }));

  return new Chart(ctx, {
    type: 'bar',
    data: { labels: mLabels, datasets },
    options: {
      responsive: true,
      animation: { duration: 900, delay: ctx => ctx.dataIndex * 60 },
      plugins: {
        legend: { labels: { color: C.text(), font: { size: 11 } } },
        tooltip: { callbacks: { label: i => `${i.dataset.label}: ${i.parsed.y.toFixed(2)}%` } },
      },
      scales: {
        ...baseScales({ y: { min: 0, max: 100, ticks: { callback: v => v + '%', color: C.text() } } }),
      },
    },
  });
}

// ═══════════════════════════════════════════════════════════
//  3. Radar Chart
// ═══════════════════════════════════════════════════════════
function buildRadarChart(canvasId, evalData, usePca = false) {
  destroyChart(canvasId);
  const ctx = document.getElementById(canvasId);
  if (!ctx) return;

  const results = usePca ? evalData.pca.results : evalData.original.results;
  const metrics = ['accuracy', 'precision', 'recall', 'f1_score', 'roc_auc'];
  const mLabels = ['Accuracy', 'Precision', 'Recall', 'F1', 'ROC-AUC'];

  const datasets = results.map(r => {
    const col = MODEL_COLORS[r.model.replace(' (PCA)', '')] || C.purple;
    return {
      label: r.model.replace(' (PCA)', ''),
      data: metrics.map(m => parseFloat((r[m] * 100).toFixed(2))),
      borderColor: col,
      backgroundColor: col + '22',
      pointBackgroundColor: col,
      borderWidth: 2,
    };
  });

  return new Chart(ctx, {
    type: 'radar',
    data: { labels: mLabels, datasets },
    options: {
      responsive: true,
      animation: { duration: 800 },
      plugins: {
        legend: { labels: { color: C.text(), font: { size: 11 } } },
      },
      scales: {
        r: {
          min: 0, max: 100,
          grid: { color: C.grid },
          angleLines: { color: C.grid },
          pointLabels: { color: C.text(), font: { size: 11 } },
          ticks: { display: false },
        },
      },
    },
  });
}

// ═══════════════════════════════════════════════════════════
//  4. PCA Scree / Variance Chart
// ═══════════════════════════════════════════════════════════
function buildPCAVarianceChart(canvasId, pcaData) {
  destroyChart(canvasId);
  const ctx = document.getElementById(canvasId);
  if (!ctx) return;

  const full    = pcaData.full_explained_variance_ratio;
  const fullCum = pcaData.full_cumulative_variance;
  const n       = full.length;
  const labels  = Array.from({ length: n }, (_, i) => `PC${i + 1}`);

  return new Chart(ctx, {
    type: 'bar',
    data: {
      labels,
      datasets: [
        {
          label: 'Individual Variance (%)',
          data: full.map(v => (v * 100).toFixed(2)),
          backgroundColor: C.cyan + 'aa',
          borderColor: C.cyan,
          borderWidth: 1.5,
          borderRadius: 4,
          yAxisID: 'y',
        },
        {
          label: 'Cumulative Variance (%)',
          data: fullCum.map(v => (v * 100).toFixed(2)),
          type: 'line',
          borderColor: C.amber,
          backgroundColor: 'transparent',
          borderWidth: 2.5,
          pointRadius: 3,
          tension: 0.3,
          yAxisID: 'y',
        },
      ],
    },
    options: {
      responsive: true,
      animation: { duration: 900 },
      plugins: {
        legend: { labels: { color: C.text(), font: { size: 11 } } },
        tooltip: {
          callbacks: { label: i => `${i.dataset.label}: ${i.parsed.y}%` },
        },
        annotation: {
          annotations: {
            threshold: {
              type: 'line',
              yMin: 95, yMax: 95,
              borderColor: C.red,
              borderWidth: 1.5,
              borderDash: [5, 4],
              label: { content: '95%', display: true, color: C.red, font: { size: 10 } },
            },
          },
        },
      },
      scales: {
        x: { grid: { color: C.grid }, ticks: { color: C.text(), maxTicksLimit: 15 } },
        y: {
          min: 0, max: 105,
          grid: { color: C.grid },
          ticks: { color: C.text(), callback: v => v + '%' },
        },
      },
    },
  });
}

// ═══════════════════════════════════════════════════════════
//  5. PCA Selected Components Variance
// ═══════════════════════════════════════════════════════════
function buildPCAComponentsChart(canvasId, pcaData) {
  destroyChart(canvasId);
  const ctx = document.getElementById(canvasId);
  if (!ctx) return;

  const ratios  = pcaData.explained_variance_ratio;
  const cumul   = pcaData.cumulative_variance;
  const labels  = ratios.map((_, i) => `PC${i + 1}`);

  const gradient = ctx.getContext('2d');
  const grad = gradient.createLinearGradient(0, 0, 0, 300);
  grad.addColorStop(0, C.blue + 'cc');
  grad.addColorStop(1, C.purple + '44');

  return new Chart(ctx, {
    type: 'bar',
    data: {
      labels,
      datasets: [
        {
          label: 'Variance (%)',
          data: ratios.map(v => (v * 100).toFixed(3)),
          backgroundColor: grad,
          borderColor: C.blue,
          borderWidth: 1,
          borderRadius: 5,
        },
        {
          label: 'Cumulative (%)',
          data: cumul.map(v => (v * 100).toFixed(3)),
          type: 'line',
          borderColor: C.green,
          backgroundColor: 'transparent',
          borderWidth: 2,
          pointRadius: 4,
          pointBackgroundColor: C.green,
          tension: 0.35,
        },
      ],
    },
    options: {
      responsive: true,
      animation: { duration: 800 },
      plugins: {
        legend: { labels: { color: C.text(), font: { size: 11 } } },
      },
      scales: {
        x: { grid: { color: C.grid }, ticks: { color: C.text() } },
        y: {
          min: 0, max: 105,
          grid: { color: C.grid },
          ticks: { color: C.text(), callback: v => v + '%' },
        },
      },
    },
  });
}

// ═══════════════════════════════════════════════════════════
//  6. Target Distribution Doughnut
// ═══════════════════════════════════════════════════════════
function buildTargetDistChart(canvasId, prepData) {
  destroyChart(canvasId);
  const ctx = document.getElementById(canvasId);
  if (!ctx) return;

  const dist   = prepData.target_distribution;
  const no_hd  = dist[0] || 0;
  const yes_hd = dist[1] || 0;

  return new Chart(ctx, {
    type: 'doughnut',
    data: {
      labels: ['No Heart Disease', 'Heart Disease'],
      datasets: [{
        data: [no_hd, yes_hd],
        backgroundColor: [C.green + 'cc', C.red + 'cc'],
        borderColor: [C.green, C.red],
        borderWidth: 2,
        hoverOffset: 6,
      }],
    },
    options: {
      responsive: true,
      cutout: '68%',
      animation: { duration: 800 },
      plugins: {
        legend: { labels: { color: C.text(), font: { size: 12 }, padding: 16 } },
        tooltip: {
          callbacks: {
            label: i => {
              const total = i.dataset.data.reduce((a, b) => a + b, 0);
              return ` ${i.label}: ${i.raw} (${(i.raw / total * 100).toFixed(1)}%)`;
            },
          },
        },
      },
    },
  });
}

// ═══════════════════════════════════════════════════════════
//  7. Data Types / Feature horizontal bar
// ═══════════════════════════════════════════════════════════
function buildFeatureStatsChart(canvasId, prepData) {
  destroyChart(canvasId);
  const ctx = document.getElementById(canvasId);
  if (!ctx) return;

  const stats   = prepData.descriptive_stats;
  const feats   = Object.keys(stats.mean || {}).filter(f => f !== 'target');
  const means   = feats.map(f => parseFloat((stats.mean[f] || 0).toFixed(2)));
  const stds    = feats.map(f => parseFloat((stats.std[f]  || 0).toFixed(2)));

  const colors  = [C.blue, C.cyan, C.green, C.amber, C.red, C.purple, C.pink,
                   C.blue, C.cyan, C.green, C.amber, C.red, C.purple];

  return new Chart(ctx, {
    type: 'bar',
    data: {
      labels: feats,
      datasets: [
        {
          label: 'Mean',
          data: means,
          backgroundColor: colors.map(c => c + '99'),
          borderColor: colors,
          borderWidth: 1.5,
          borderRadius: 4,
        },
      ],
    },
    options: {
      indexAxis: 'y',
      responsive: true,
      animation: { duration: 800 },
      plugins: {
        legend: { display: false },
        tooltip: {
          callbacks: { label: i => ` Mean: ${i.parsed.x}` },
        },
      },
      scales: {
        x: { grid: { color: C.grid }, ticks: { color: C.text() } },
        y: { grid: { display: false }, ticks: { color: C.text(), font: { size: 11 } } },
      },
    },
  });
}

// ═══════════════════════════════════════════════════════════
//  8. Accuracy comparison across models + PCA vs Original
// ═══════════════════════════════════════════════════════════
function buildAccuracyCompareChart(canvasId, evalData) {
  destroyChart(canvasId);
  const ctx = document.getElementById(canvasId);
  if (!ctx) return;

  const orig = evalData.original.results;
  const pca  = evalData.pca.results;

  const mNames = ['Logistic Regression', 'Random Forest', 'KNN (k=5)'];

  const origAcc = mNames.map(n => {
    const r = orig.find(x => x.model === n);
    return r ? parseFloat((r.accuracy * 100).toFixed(2)) : 0;
  });

  const pcaAcc = mNames.map(n => {
    const r = pca.find(x => x.model.includes(n));
    return r ? parseFloat((r.accuracy * 100).toFixed(2)) : 0;
  });

  return new Chart(ctx, {
    type: 'bar',
    data: {
      labels: ['LR', 'RF', 'KNN'],
      datasets: [
        {
          label: 'Original Features',
          data: origAcc,
          backgroundColor: C.blue + 'bb',
          borderColor: C.blue,
          borderWidth: 1.5,
          borderRadius: 5,
        },
        {
          label: 'PCA Features',
          data: pcaAcc,
          backgroundColor: C.cyan + 'bb',
          borderColor: C.cyan,
          borderWidth: 1.5,
          borderRadius: 5,
        },
      ],
    },
    options: {
      responsive: true,
      animation: { duration: 700 },
      plugins: {
        legend: { labels: { color: C.text(), font: { size: 11 } } },
        tooltip: { callbacks: { label: i => `${i.dataset.label}: ${i.parsed.y.toFixed(2)}%` } },
      },
      scales: {
        x: { grid: { color: C.grid }, ticks: { color: C.text() } },
        y: {
          min: 0, max: 100,
          grid: { color: C.grid },
          ticks: { color: C.text(), callback: v => v + '%' },
        },
      },
    },
  });
}

// Export
window.HDP_Charts = {
  buildROCChart,
  buildMetricsChart,
  buildRadarChart,
  buildPCAVarianceChart,
  buildPCAComponentsChart,
  buildTargetDistChart,
  buildFeatureStatsChart,
  buildAccuracyCompareChart,
  MODEL_COLORS,
  MODEL_LABELS,
};