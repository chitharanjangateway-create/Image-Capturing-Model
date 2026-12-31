/* Hybrid VinVL-DINOv2 AI Research Platform Client */
const STATE = {
  lastResult: null,
  charts: {},
  status: null,
  evaluation: null,
  selectedFile: null,
};

function destroyChart(id) {
  if (STATE.charts[id]) {
    STATE.charts[id].destroy();
    delete STATE.charts[id];
  }
}

/* ---------------- Navigation ---------------- */
document.querySelectorAll('.nav-btn').forEach(btn => {
  btn.addEventListener('click', () => {
    const page = btn.dataset.page;
    document.querySelectorAll('.nav-btn').forEach(b => b.classList.remove('active'));
    document.querySelectorAll('.page').forEach(p => p.classList.remove('active'));
    btn.classList.add('active');
    const target = document.getElementById(`page-${page}`);
    if (target) target.classList.add('active');
    window.scrollTo({ top: 0, behavior: 'smooth' });
    // Resize Chart.js canvases cleanly after tab becomes visible
    setTimeout(() => {
      Object.values(STATE.charts).forEach(ch => { try { ch.resize(); } catch (_) {} });
    }, 60);
  });
});

/* ---------------- Initial Data Hydration ---------------- */
async function loadDashboard() {
  try {
    const [status, evalData, exps, samples] = await Promise.all([
      fetch('/api/status').then(r => r.json()),
      fetch('/api/evaluation').then(r => r.ok ? r.json() : null),
      fetch('/api/experiments').then(r => r.json()),
      fetch('/api/samples').then(r => r.json()),
    ]);
    STATE.status = status;
    STATE.evaluation = evalData;
    renderOverview(status, evalData);
    renderSamples(samples.samples || []);
    // Gracefully switch away from Mode 3 on low-RAM hosts (e.g. Render Free 512 MB)
    if (status.real_mode_available === false) {
      const modeSel = document.getElementById('capMode');
      const realOpt = modeSel.querySelector('option[value="real"]');
      if (realOpt) realOpt.textContent = 'Mode 3 — Pretrained Real-Photo Demo (Disabled: needs ≥2 GB RAM)';
      modeSel.value = 'hybrid';
      const cmpChk = document.getElementById('cmpIncludeBlip');
      if (cmpChk) cmpChk.checked = false;
    }
    if (evalData) {
      renderEvaluation(evalData);
      renderTraining(evalData, status);
      renderFusionGateChart(evalData);
    }
    renderExperiments(exps.experiments || []);
  } catch (err) {
    console.error('Dashboard init failed:', err);
  }
}

function renderOverview(st, ev) {
  const hw = st.hardware;
  const isGpu = hw.device === 'cuda';
  const side = document.getElementById('sidebarStatus');
  side.innerHTML = `
    <div><span class="status-dot ${isGpu ? '' : 'warn'}"></span>${isGpu ? hw.gpu.name : `CPU Mode (${hw.cpu_count} cores)`}</div>
    <div style="margin-top:4px">PyTorch ${hw.pytorch}</div>
    <div style="margin-top:2px">Processed this session: <strong>${st.processed_images_session}</strong></div>
  `;

  document.getElementById('hwBadge').textContent = isGpu ? 'CUDA GPU Active' : 'CPU Fallback Active';
  document.getElementById('hwGrid').innerHTML = `
    <div class="kv"><div class="kv-k">Compute Device</div><div class="kv-v">${hw.device.toUpperCase()}</div></div>
    <div class="kv"><div class="kv-k">CPU Logical Cores</div><div class="kv-v">${hw.cpu_count}</div></div>
    <div class="kv"><div class="kv-k">Python / PyTorch</div><div class="kv-v">${hw.python} / ${hw.pytorch.split('+')[0]}</div></div>
    <div class="kv"><div class="kv-k">Pretrained Cache</div><div class="kv-v">${st.pretrained_cache.dinov2_small && st.pretrained_cache.blip_base ? 'Ready' : 'Partial'}</div></div>
  `;

  document.getElementById('integrityNotice').innerHTML = `<strong>Research Integrity Notice:</strong> ${st.research_integrity.substitute_detector_note}`;

  const ds = st.datasets;
  const ck = st.checkpoints;
  document.getElementById('datasetStatusBox').innerHTML = `
    <div class="kv-grid">
      <div class="kv"><div class="kv-k">Local Ablation Dataset</div><div class="kv-v">${ds.local_ablation.available ? `${ds.local_ablation.total_images} imgs` : 'Missing'}</div><div class="kpi-sub">${ds.local_ablation.available ? `T:${ds.local_ablation.splits.train} V:${ds.local_ablation.splits.val} Te:${ds.local_ablation.splits.test}` : ''}</div></div>
      <div class="kv"><div class="kv-k">MS COCO Karpathy</div><div class="kv-v" style="color:${ds.coco_karpathy.aligned_ready ? 'var(--green)' : 'var(--amber)'}">${ds.coco_karpathy.aligned_ready ? 'Ready' : 'Not Downloaded'}</div><div class="kpi-sub">Use Colab GPU notebook</div></div>
      <div class="kv"><div class="kv-k">VinVL Baseline Ckpt</div><div class="kv-v">${ck.vinvl_baseline_custom.exists ? `${ck.vinvl_baseline_custom.size_mb} MB` : 'Missing'}</div></div>
      <div class="kv"><div class="kv-k">Hybrid Model Ckpt</div><div class="kv-v">${ck.hybrid_vinvl_dinov2_custom.exists ? `${ck.hybrid_vinvl_dinov2_custom.size_mb} MB` : 'Missing'}</div></div>
    </div>
  `;

  const headerPills = document.getElementById('headerPills');
  headerPills.innerHTML = `
    <span class="pill">${isGpu ? 'GPU' : 'CPU'} · PyTorch</span>
    <span class="pill green">${ck.hybrid_vinvl_dinov2_custom.exists ? 'Checkpoints Loaded' : 'No Checkpoint'}</span>
    <span class="pill violet">3 Model Modes</span>
  `;

  const hm = ev ? ev.measured_test_metrics.hybrid_vinvl_dinov2 : null;
  const dl = ev ? ev.measured_test_metrics.improvement_delta : null;
  document.getElementById('overviewKpis').innerHTML = `
    <div class="card"><div class="kpi-label">Measured CIDEr-D (Local)</div><div class="kpi-val cyan">${hm ? hm.CIDEr : '—'}</div><div class="delta ${dl && dl.CIDEr < 0 ? 'neg' : ''}">${dl ? `Δ ${dl.CIDEr >= 0 ? '+' : ''}${dl.CIDEr} vs Baseline` : 'Not run'}</div></div>
    <div class="card"><div class="kpi-label">Measured BLEU@4 (Local)</div><div class="kpi-val">${hm ? hm['BLEU@4'] : '—'}</div><div class="delta">${dl ? `Δ ${dl['BLEU@4'] >= 0 ? '+' : ''}${dl['BLEU@4']} vs Baseline` : 'Not run'}</div></div>
    <div class="card"><div class="kpi-label">Adaptive Fusion Gate</div><div class="kpi-val">${ev ? `${(ev.fusion_diagnostics.mean_alpha_obj * 100).toFixed(1)}%` : '—'}</div><div class="kpi-sub">Object α · Global ${(ev ? ev.fusion_diagnostics.mean_alpha_global * 100 : 0).toFixed(1)}%</div></div>
    <div class="card"><div class="kpi-label">COCO CIDEr Target</div><div class="kpi-val" style="color:var(--green)">143–146</div><div class="kpi-sub">Target only (Base: 140.4)</div></div>
  `;
}

function renderSamples(samples) {
  const gal = document.getElementById('sampleGallery');
  gal.innerHTML = samples.map(s => `
    <div class="samp" data-id="${s.image_id}">
      <img src="/sample-image/${s.image_id}" alt="${s.scene}">
      <div>${s.object} · ${s.scene}</div>
    </div>
  `).join('');
  gal.querySelectorAll('.samp').forEach(el => {
    el.addEventListener('click', () => runSamplePrediction(el.dataset.id));
  });
}

/* ---------------- Charts ---------------- */
const CHART_BASE_OPTS = {
  responsive: true,
  maintainAspectRatio: false,
  plugins: { legend: { labels: { color: '#cbd5e1', font: { size: 11 } } } },
  scales: {
    x: { ticks: { color: '#94a3b8' }, grid: { color: 'rgba(148,163,184,0.1)' } },
    y: { ticks: { color: '#94a3b8' }, grid: { color: 'rgba(148,163,184,0.1)' } },
  },
};

function renderFusionGateChart(ev) {
  const fd = ev.fusion_diagnostics || {};
  const objPct = ((fd.mean_alpha_obj || 0.5) * 100).toFixed(1);
  const glbPct = ((fd.mean_alpha_global || 0.5) * 100).toFixed(1);
  document.getElementById('fusionSplitBadge').textContent = `Obj ${objPct}% / Global ${glbPct}%`;
  const regions = fd.sample_region_alphas || [];
  destroyChart('gateChart');
  const ctx = document.getElementById('gateChart').getContext('2d');
  STATE.charts.gateChart = new Chart(ctx, {
    type: 'bar',
    data: {
      labels: regions.map((_, i) => `R${i}`),
      datasets: [
        { label: 'Object Gate (α %)', data: regions.map(v => +(v * 100).toFixed(1)), backgroundColor: '#64748b' },
        { label: 'DINOv2 Global Gate (1−α %)', data: regions.map(v => +((1 - v) * 100).toFixed(1)), backgroundColor: '#38bdf8' },
      ],
    },
    options: {
      ...CHART_BASE_OPTS,
      scales: {
        x: { stacked: true, ticks: { color: '#94a3b8' }, grid: { color: 'rgba(148,163,184,0.08)' } },
        y: { stacked: true, max: 100, ticks: { color: '#94a3b8' }, grid: { color: 'rgba(148,163,184,0.08)' } },
      },
    },
  });
}

function renderTraining(ev, st) {
  const info = ev.experiment_info;
  const bh = ev.training_history.vinvl_baseline;
  const hh = ev.training_history.hybrid_vinvl_dinov2;
  document.getElementById('trainKpis').innerHTML = `
    <div class="card"><div class="kpi-label">CE / SCST Epochs</div><div class="kpi-val">${info.ce_epochs} / ${info.scst_epochs}</div><div class="kpi-sub">seed=${info.seed}</div></div>
    <div class="card"><div class="kpi-label">Baseline Params</div><div class="kpi-val">${(info.baseline_params / 1e6).toFixed(2)}M</div><div class="kpi-sub">${info.baseline_train_time_sec}s total</div></div>
    <div class="card"><div class="kpi-label">Hybrid Params</div><div class="kpi-val cyan">${(info.hybrid_params / 1e6).toFixed(2)}M</div><div class="kpi-sub">${info.hybrid_train_time_sec}s total</div></div>
    <div class="card"><div class="kpi-label">Training State</div><div class="kpi-val" style="color:var(--green)">${st.training.state.toUpperCase()}</div><div class="kpi-sub">Latest ckpt saved</div></div>
  `;

  const mkLine = (canvasId, labels, baseArr, concatArr, hybArr, yLabel) => {
    destroyChart(canvasId);
    const ctx = document.getElementById(canvasId).getContext('2d');
    const datasets = [
      { label: 'VinVL Baseline', data: baseArr, borderColor: '#64748b', backgroundColor: '#64748b', tension: 0.25, pointRadius: 2 },
    ];
    if (concatArr && concatArr.length) {
      datasets.push({ label: 'Existing VinVL+DINOv2 (Concat)', data: concatArr, borderColor: '#a78bfa', backgroundColor: '#a78bfa', tension: 0.25, pointRadius: 2, borderDash: [4, 3] });
    }
    datasets.push({ label: 'Proposed Hybrid (AFFM+Cross-Attn)', data: hybArr, borderColor: '#38bdf8', backgroundColor: '#38bdf8', tension: 0.25, pointRadius: 2 });
    STATE.charts[canvasId] = new Chart(ctx, {
      type: 'line',
      data: { labels, datasets },
      options: {
        ...CHART_BASE_OPTS,
        plugins: { ...CHART_BASE_OPTS.plugins, tooltip: { mode: 'index', intersect: false } },
        scales: {
          x: { title: { display: true, text: 'Epoch', color: '#94a3b8' }, ticks: { color: '#94a3b8' }, grid: { color: 'rgba(148,163,184,0.08)' } },
          y: { title: { display: true, text: yLabel, color: '#94a3b8' }, ticks: { color: '#94a3b8' }, grid: { color: 'rgba(148,163,184,0.08)' } },
        },
      },
    });
  };
  const ch = ev.training_history.existing_vinvl_dinov2_concat || null;
  mkLine('lossChart', hh.epoch, bh.train_loss, ch ? ch.train_loss : null, hh.train_loss, 'Train Loss');
  mkLine('valLossChart', hh.epoch, bh.val_loss || [], ch ? (ch.val_loss || []) : null, hh.val_loss || [], 'Val CE Loss');
  mkLine('ciderCurveChart', hh.epoch, bh.val_cider, ch ? ch.val_cider : null, hh.val_cider, 'CIDEr-D');
  mkLine('bleuCurveChart', hh.epoch, bh.val_bleu4, ch ? ch.val_bleu4 : null, hh.val_bleu4, 'BLEU@4');
}

function renderEvaluation(ev) {
  const keys = ['BLEU@1', 'BLEU@2', 'BLEU@3', 'BLEU@4', 'METEOR', 'ROUGE-L', 'CIDEr', 'SPICE'];
  const bm = ev.measured_test_metrics.vinvl_baseline;
  const cm = ev.measured_test_metrics.existing_vinvl_dinov2_concat || null;
  const hm = ev.measured_test_metrics.hybrid_vinvl_dinov2;
  const dl = cm ? (ev.measured_test_metrics.improvement_vs_concat_delta || {}) : ev.measured_test_metrics.improvement_delta;
  const rel = cm ? (ev.measured_test_metrics.relative_vs_concat_pct || {}) : (ev.measured_test_metrics.relative_improvement_pct || {});

  document.getElementById('evalScopeBadge').textContent = `Measured · ${ev.experiment_info.test_images} Held-Out Imgs`;
  document.getElementById('evalTableBody').innerHTML = keys.map(k => {
    const abs = dl[k] !== undefined ? dl[k] : +(Number(hm[k]) - Number(cm ? cm[k] : bm[k])).toFixed(2);
    const refVal = cm ? Number(cm[k]) : Number(bm[k]);
    const rp = rel[k] !== undefined ? rel[k] : (refVal > 0 ? +((abs / refVal) * 100).toFixed(2) : 0);
    return `
      <tr>
        <td><strong>${k}</strong></td>
        <td>${Number(bm[k]).toFixed(2)}</td>
        <td>${cm ? Number(cm[k]).toFixed(2) : '—'}</td>
        <td style="color:var(--blue);font-weight:700">${Number(hm[k]).toFixed(2)}</td>
        <td class="delta ${abs < 0 ? 'neg' : ''}">${abs >= 0 ? '+' : ''}${Number(abs).toFixed(2)}</td>
        <td class="delta ${rp < 0 ? 'neg' : ''}">${rp >= 0 ? '+' : ''}${Number(rp).toFixed(2)}%</td>
      </tr>
    `;
  }).join('');

  document.getElementById('evalBackendNote').innerHTML =
    `<strong>Evaluator Backend:</strong> <code>${hm.evaluator_backend}</code> · ` +
    `These are <em>measured local controlled-ablation results</em> on <code>${ev.experiment_info.dataset}</code>, NOT MS COCO Karpathy 5k leaderboard scores.`;

  const targets = (ev.proposed_targets && ev.proposed_targets.metrics) || {};
  document.getElementById('targetTableBody').innerHTML = Object.entries(targets).map(([k, t]) => `
    <tr>
      <td><strong>${k}</strong></td>
      <td>${t.base_paper}</td>
      <td style="color:var(--green);font-weight:700">${t.target_label}</td>
      <td><span class="pill amber" style="font-size:10.5px;padding:3px 8px">GPU Pending</span></td>
    </tr>
  `).join('');

  destroyChart('evalBarChart');
  const ctx = document.getElementById('evalBarChart').getContext('2d');
  const barDatasets = [
    { label: 'VinVL Baseline', data: [bm['BLEU@1'], bm['BLEU@4'], bm.METEOR, bm['ROUGE-L'], bm.CIDEr, bm.SPICE], backgroundColor: '#64748b' },
  ];
  if (cm) {
    barDatasets.push({ label: 'Existing VinVL+DINOv2 (Concat)', data: [cm['BLEU@1'], cm['BLEU@4'], cm.METEOR, cm['ROUGE-L'], cm.CIDEr, cm.SPICE], backgroundColor: '#a78bfa' });
  }
  barDatasets.push({ label: 'Proposed Hybrid (AFFM+Cross-Attn)', data: [hm['BLEU@1'], hm['BLEU@4'], hm.METEOR, hm['ROUGE-L'], hm.CIDEr, hm.SPICE], backgroundColor: '#38bdf8' });

  STATE.charts.evalBarChart = new Chart(ctx, {
    type: 'bar',
    data: {
      labels: ['BLEU@1', 'BLEU@4', 'METEOR', 'ROUGE-L', 'CIDEr', 'SPICE'],
      datasets: barDatasets,
    },
    options: CHART_BASE_OPTS,
  });
}

function renderExperiments(exps) {
  document.getElementById('expCountBadge').textContent = `${exps.length} run${exps.length === 1 ? '' : 's'}`;
  const tb = document.getElementById('expTableBody');
  if (!exps.length) {
    tb.innerHTML = '<tr><td colspan="8" style="text-align:center;color:var(--muted)">No recorded experiments yet.</td></tr>';
    return;
  }
  tb.innerHTML = exps.map(e => {
    const hm = (e.metrics && e.metrics.hybrid_vinvl_dinov2) || {};
    const cfg = e.config || {};
    return `
      <tr>
        <td><code>${e.experiment_id}</code></td>
        <td><strong>${e.model_version}</strong></td>
        <td>${e.dataset_version}</td>
        <td>${cfg.ce_epochs || 0} / ${cfg.scst_epochs || 0}</td>
        <td>${hm['BLEU@4'] ?? '—'}</td>
        <td style="color:var(--blue);font-weight:700">${hm.CIDEr ?? '—'}</td>
        <td><span class="pill green" style="padding:2px 8px;font-size:10.5px">${e.status}</span></td>
        <td><button class="btn secondary sm" data-exp="${e.experiment_id}">Inspect</button></td>
      </tr>
    `;
  }).join('');
  tb.querySelectorAll('button[data-exp]').forEach(btn => {
    btn.addEventListener('click', () => {
      const found = exps.find(x => x.experiment_id === btn.dataset.exp);
      const card = document.getElementById('expDetailCard');
      card.style.display = 'block';
      document.getElementById('expDetailTitle').textContent = `Experiment ${found.experiment_id} — ${found.model_version}`;
      document.getElementById('expDetailJson').textContent = JSON.stringify(found, null, 2);
      card.scrollIntoView({ behavior: 'smooth', block: 'start' });
    });
  });
}

/* ---------------- Drag & Drop Upload ---------------- */
const dropzone = document.getElementById('dropzone');
const capFile = document.getElementById('capFile');
dropzone.addEventListener('click', () => capFile.click());
dropzone.addEventListener('dragover', e => { e.preventDefault(); dropzone.classList.add('drag'); });
dropzone.addEventListener('dragleave', () => dropzone.classList.remove('drag'));
dropzone.addEventListener('drop', e => {
  e.preventDefault(); dropzone.classList.remove('drag');
  if (e.dataTransfer.files.length) setSelectedFile(e.dataTransfer.files[0]);
});
capFile.addEventListener('change', () => { if (capFile.files.length) setSelectedFile(capFile.files[0]); });

function setSelectedFile(file) {
  STATE.selectedFile = file;
  document.getElementById('capPreview').style.display = 'flex';
  document.getElementById('capPreviewImg').src = URL.createObjectURL(file);
  document.getElementById('capFileName').textContent = file.name;
  document.getElementById('capFileMeta').textContent = `${(file.size / 1024).toFixed(1)} KB · ${file.type || 'image'}`;
}
document.getElementById('capRemoveBtn').addEventListener('click', () => {
  STATE.selectedFile = null; capFile.value = '';
  document.getElementById('capPreview').style.display = 'none';
});

/* ---------------- Inference Handlers ---------------- */
function showCaptionResult(data) {
  STATE.lastResult = data;
  document.getElementById('capProgress').style.display = 'none';
  document.getElementById('capGenerateBtn').disabled = false;
  if (data.error) { alert(data.error); return; }

  document.getElementById('capResultArea').style.display = 'grid';
  const modeLabel = data.mode === 'real'
    ? 'Mode 3 — Pretrained Real-Photo Demo (Not Hybrid Benchmark)'
    : data.mode === 'baseline'
      ? 'Mode 2 — VinVL Baseline (Custom Local Checkpoint)'
      : 'Mode 1 — Proposed Hybrid VinVL–DINOv2 (Custom Local Checkpoint)';
  const badge = document.getElementById('capModeBadge');
  badge.textContent = modeLabel;
  badge.className = `pill mb16 ${data.mode === 'real' ? 'violet' : data.mode === 'hybrid' ? 'green' : ''}`;

  document.getElementById('capMeta').textContent = `Engine: ${data.extractor}${data.latency_sec ? ` · Latency: ${data.latency_sec}s` : ''}`;
  const box = document.getElementById('capPrimaryBox');
  box.className = `cap-card ${data.mode === 'real' ? 'demo' : data.mode === 'hybrid' ? 'hybrid' : ''}`;
  document.getElementById('capPrimaryLbl').textContent = data.mode === 'real' ? 'Object-Grounded + DINOv2 Scene Caption (BLIP Demo)' : data.mode === 'baseline' ? 'VinVL Baseline Caption' : 'Proposed Hybrid Caption';
  document.getElementById('capPrimaryTxt').textContent = data.mode === 'baseline' ? data.baseline_caption : data.hybrid_caption;

  if (data.reference) {
    document.getElementById('capRefBox').style.display = 'block';
    document.getElementById('capRefTxt').textContent = data.reference;
  } else {
    document.getElementById('capRefBox').style.display = 'none';
  }

  const chips = document.getElementById('capChips');
  if (data.detected_objects && data.detected_objects.length) {
    chips.innerHTML = data.detected_objects.map(o => {
      const refTitle = o.coco_label ? ` title="Refined from COCO '${o.coco_label}' via BLIP open-vocab"` : '';
      const style = o.coco_label ? ' style="border-color:rgba(167,139,250,0.55);background:rgba(167,139,250,0.16);color:#ddd6fe"' : '';
      const arrow = o.coco_label ? ` <span style="opacity:.7;font-size:10px">(was ${o.coco_label})</span>` : '';
      return `<span class="chip"${style}${refTitle}>${o.label} ${Math.round(o.score * 100)}%${arrow}</span>`;
    }).join('');
  } else if (data.tags && data.tags.length) {
    chips.innerHTML = data.tags.map(t => `<span class="chip">${t}</span>`).join('');
  } else {
    chips.innerHTML = '<span class="kpi-sub">No objects above confidence threshold.</span>';
  }

  document.getElementById('capGateLabel').textContent = `Adaptive Fusion Balance — Object: ${data.alpha_obj_pct}% · DINOv2 Global: ${data.alpha_global_pct}%`;
  document.getElementById('capGateObj').style.width = `${data.alpha_obj_pct}%`;
  document.getElementById('capGateGlb').style.width = `${data.alpha_global_pct}%`;

  if (data.attn_plot_b64) {
    document.getElementById('capVisImg').src = `data:image/png;base64,${data.attn_plot_b64}`;
    document.getElementById('analysisPlot').src = `data:image/png;base64,${data.attn_plot_b64}`;
    document.getElementById('analysisEmpty').style.display = 'none';
    document.getElementById('analysisLive').style.display = 'block';
    const ds = data.dinov2_stats || {};
    document.getElementById('analysisStats').innerHTML = Object.keys(ds).length
      ? Object.entries(ds).map(([k, v]) => `<div class="kv"><div class="kv-k">DINOv2 ${k}</div><div class="kv-v">${v}</div></div>`).join('')
      : `<div class="kv"><div class="kv-k">Object Gate α</div><div class="kv-v">${data.alpha_obj_pct}%</div></div><div class="kv"><div class="kv-k">Global Gate 1−α</div><div class="kv-v">${data.alpha_global_pct}%</div></div>`;
  }
  // Update live per-region gate chart if backend returned region alphas
  if (Array.isArray(data.alpha_per_region) && data.alpha_per_region.length) {
    renderFusionGateChart({
      fusion_diagnostics: {
        mean_alpha_obj: (data.alpha_obj_pct || 50) / 100,
        mean_alpha_global: (data.alpha_global_pct || 50) / 100,
        sample_region_alphas: data.alpha_per_region,
      },
    });
  }
  document.getElementById('capDetectorNote').textContent = data.detector_note || 'Real model tensor output.';
}

document.getElementById('capGenerateBtn').addEventListener('click', async () => {
  if (!STATE.selectedFile) { alert('Please upload or drop an image first.'); return; }
  const mode = document.getElementById('capMode').value;
  document.getElementById('capProgress').style.display = 'block';
  document.getElementById('capProgressMsg').textContent = mode === 'real'
    ? 'Running Faster R-CNN + Meta DINOv2 + BLIP (real pretrained inference)...'
    : `Running custom local ${mode} checkpoint...`;
  document.getElementById('capGenerateBtn').disabled = true;

  const fd = new FormData();
  fd.append('image', STATE.selectedFile);
  fd.append('mode', mode);
  fd.append('beam_size', document.getElementById('capBeam').value);
  try {
    const r = await fetch('/api/predict-upload', { method: 'POST', body: fd });
    const rawText = await r.text();
    let payload;
    try {
      payload = JSON.parse(rawText);
    } catch (_) {
      throw new Error(`Server returned HTTP ${r.status} (non-JSON response). On Render Free (512 MB RAM), switch to Mode 1 or Mode 2.`);
    }
    if (!r.ok && !payload.error) {
      payload.error = `Request failed with HTTP ${r.status}`;
    }
    showCaptionResult(payload);
    // Refresh session processed counter silently
    fetch('/api/status').then(x => x.json()).then(s => renderOverview(s, STATE.evaluation));
  } catch (e) {
    document.getElementById('capProgressMsg').textContent = `Error: ${e.message || e}`;
    document.getElementById('capGenerateBtn').disabled = false;
  }
});

async function runSamplePrediction(imgId) {
  const beam = document.getElementById('capBeam').value;
  document.getElementById('capProgress').style.display = 'block';
  document.getElementById('capProgressMsg').textContent = `Evaluating held-out sample ${imgId}...`;
  const r = await fetch(`/api/predict-sample/${imgId}?beam_size=${beam}`);
  const data = await r.json();
  data.mode = 'hybrid';
  showCaptionResult(data);
}

document.getElementById('copyCapBtn').addEventListener('click', () => {
  if (!STATE.lastResult) return;
  const txt = STATE.lastResult.mode === 'baseline' ? STATE.lastResult.baseline_caption : STATE.lastResult.hybrid_caption;
  navigator.clipboard.writeText(txt).then(() => {
    const b = document.getElementById('copyCapBtn');
    const old = b.textContent;
    b.textContent = 'Copied!';
    setTimeout(() => { b.textContent = old; }, 1400);
  });
});
document.getElementById('downloadCapBtn').addEventListener('click', () => {
  if (!STATE.lastResult) return;
  const clean = { ...STATE.lastResult };
  delete clean.attn_plot_b64; delete clean.gate_plot_b64; delete clean.image_b64;
  const blob = new Blob([JSON.stringify(clean, null, 2)], { type: 'application/json' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'caption_result.json';
  a.click();
});

/* ---------------- Side-by-Side Comparison ---------------- */
document.getElementById('cmpRunBtn').addEventListener('click', async () => {
  const f = document.getElementById('cmpFile').files[0];
  if (!f) { alert('Please select an image to compare.'); return; }
  document.getElementById('cmpProgress').style.display = 'block';
  document.getElementById('cmpRunBtn').disabled = true;
  const fd = new FormData();
  fd.append('image', f);
  fd.append('include_blip', document.getElementById('cmpIncludeBlip').checked ? '1' : '0');
  try {
    const r = await fetch('/api/compare', { method: 'POST', body: fd });
    const rawText = await r.text();
    let data;
    try { data = JSON.parse(rawText); } catch (_) { throw new Error(`HTTP ${r.status} (non-JSON response)`); }
    document.getElementById('cmpProgress').style.display = 'none';
    document.getElementById('cmpRunBtn').disabled = false;
    if (!r.ok || data.error) { alert(data.error || `Comparison failed (HTTP ${r.status})`); return; }
    document.getElementById('cmpResult').style.display = 'block';
    const cards = [
      { title: 'Mode 2 · VinVL Baseline (Custom Local)', cls: '', cap: data.vinvl_baseline.caption, meta: `${data.vinvl_baseline.latency_sec}s · Object-only` },
      { title: 'Mode 1 · Proposed Hybrid VinVL–DINOv2', cls: 'hybrid', cap: data.hybrid_vinvl_dinov2.caption, meta: `${data.hybrid_vinvl_dinov2.latency_sec}s · Obj ${data.hybrid_vinvl_dinov2.alpha_obj_pct}% / Glb ${data.hybrid_vinvl_dinov2.alpha_global_pct}%` },
    ];
    if (data.blip_demo) {
      cards.push({ title: 'Mode 3 · Pretrained BLIP Demo (Real-Photo)', cls: 'demo', cap: data.blip_demo.caption, meta: `${data.blip_demo.latency_sec}s · Not hybrid benchmark` });
    }
    document.getElementById('cmpCards').innerHTML = cards.map(c => `
      <div class="card"><div class="kpi-label">${c.title}</div><div class="cap-card ${c.cls}"><div class="cap-text">${c.cap}</div></div><div class="kpi-sub mt16">${c.meta}</div></div>
    `).join('');
    let overlapTxt = `Word overlap (Baseline vs Hybrid): ${(data.semantic_overlap.baseline_vs_hybrid_jaccard * 100).toFixed(1)}% Jaccard`;
    if (data.detected_objects && data.detected_objects.length) {
      overlapTxt += ` · Detected objects: ${data.detected_objects.map(o => `${o.label} (${Math.round(o.score * 100)}%)`).join(', ')}`;
    }
    if (data.blip_demo_note) {
      overlapTxt += ` · Note: ${data.blip_demo_note}`;
    }
    document.getElementById('cmpOverlap').textContent = overlapTxt;
  } catch (e) {
    document.getElementById('cmpProgress').style.display = 'none';
    document.getElementById('cmpRunBtn').disabled = false;
    alert('Comparison failed: ' + e);
  }
});

loadDashboard();
