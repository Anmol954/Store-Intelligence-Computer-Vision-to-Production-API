/**
 * Retail CCTV Analytics - Web Application
 * Main JavaScript: tab switching, file upload, API integration, dashboard rendering
 */
(function () {
  'use strict';

  // =====================================================================
  // Configuration
  // =====================================================================
  const API_BASE = 'http://localhost:8000';
  const POLL_INTERVAL = 2000;
  const MAX_FEED = 80;
  const AUTO_START_ANALYSIS = true;

  // =====================================================================
  // State
  // =====================================================================
  let currentStoreId = null;
  let dashboardPollTimer = null;
  let selectedFiles = [];
  let isAnalyzing = false;
  let latestReportUrl = null;
  let fallbackStoreWarningShown = false;
  const feedEntries = [];

  // =====================================================================
  // DOM Helpers
  // =====================================================================
  const $ = (sel) => document.querySelector(sel);
  const $$ = (sel) => document.querySelectorAll(sel);

  // =====================================================================
  // Tab Switching
  // =====================================================================
  function initTabs() {
    const tabs = $$('.nav-tab');
    const panels = $$('.tab-panel');

    tabs.forEach((tab) => {
      tab.addEventListener('click', () => {
        const targetId = tab.dataset.tab;

        // Deactivate all tabs and panels
        tabs.forEach((t) => t.classList.remove('active'));
        panels.forEach((p) => p.classList.remove('active'));

        // Activate selected
        tab.classList.add('active');
        const target = document.getElementById(targetId);
        if (target) target.classList.add('active');

        // Start/stop dashboard polling
        if (targetId === 'tab-dashboard') {
          startDashboardPolling();
        } else {
          stopDashboardPolling();
        }

        // Load store analytics when switching to that tab
        if (targetId === 'tab-analytics') {
          loadStoreAnalytics();
        }
      });
    });
  }

  // =====================================================================
  // API Helper
  // =====================================================================
  async function apiFetch(path, options = {}) {
    try {
      const res = await fetch(`${API_BASE}${path}`, {
        ...options,
        headers: {
          'Accept': 'application/json',
          ...(options.headers || {}),
        },
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      return await res.json();
    } catch (e) {
      throw e;
    }
  }

  // =====================================================================
  // Health Check
  // =====================================================================
  async function checkHealth() {
    try {
      const data = await apiFetch('/health');
      setConnected(true);
      populateAllStoreSelectors(data.stores || []);
      return data;
    } catch (e) {
      setConnected(false);
      return null;
    }
  }

  function setConnected(online) {
    const dot = $('#healthDot');
    const text = $('#healthText');
    const banner = $('#connectingBanner');
    const liveDot = $('#liveDot');

    if (dot) dot.className = 'health-dot ' + (online ? 'online' : 'connecting');
    if (text) text.textContent = online ? 'Online' : 'Reconnecting...';
    if (banner) banner.classList.toggle('visible', !online);
    if (liveDot) liveDot.style.background = online ? 'var(--success)' : 'var(--warn)';
  }

  // =====================================================================
  // Store Selectors
  // =====================================================================
  let allStores = [];

  function populateAllStoreSelectors(stores) {
    allStores = stores.sort((a, b) => a.store_id.localeCompare(b.store_id));
    const fallbackStores = [
      { store_id: 'STORE_BLR_002', status: 'manual' },
      { store_id: 'STORE_MUM_001', status: 'manual' },
      { store_id: 'STORE_DEL_001', status: 'manual' },
    ];
    const storesForUi = allStores.length > 0 ? allStores : fallbackStores;

    // Populate all store selectors on the page
    const selectors = $$('.store-selector');
    selectors.forEach((sel) => {
      const prev = sel.value;
      sel.innerHTML = '';

      storesForUi.forEach((s) => {
        const opt = document.createElement('option');
        opt.value = s.store_id;
        const statusIcon = s.status === 'active' ? '\u2705' : s.status === 'manual' ? '\u270D\uFE0F' : '\u23F8\uFE0F';
        opt.textContent = `${s.store_id} ${statusIcon}`;
        sel.appendChild(opt);
      });

      if (prev && storesForUi.find((s) => s.store_id === prev)) {
        sel.value = prev;
      } else {
        sel.value = storesForUi[0].store_id;
      }
    });

    // Sync all selectors
    currentStoreId = storesForUi.length > 0 ? storesForUi[0].store_id : null;
    syncStoreSelectors(currentStoreId);

    if (allStores.length === 0 && !fallbackStoreWarningShown) {
      fallbackStoreWarningShown = true;
      addFeedEntry('warn', 'No stores reported by API yet. Using manual store list so you can upload your first video.');
    } else if (allStores.length > 0) {
      fallbackStoreWarningShown = false;
    }
  }

  function syncStoreSelectors(storeId) {
    $$('.store-selector').forEach((sel) => {
      sel.value = storeId;
    });
  }

  function initStoreSelectors() {
    $$('.store-selector').forEach((sel) => {
      sel.addEventListener('change', () => {
        currentStoreId = sel.value;
        syncStoreSelectors(currentStoreId);
        addFeedEntry('info', `Switched to store <strong>${currentStoreId}</strong>`);
        fetchAllDashboard();
      });
    });
  }

  // =====================================================================
  // File Upload (Upload Tab)
  // =====================================================================
  function initUpload() {
    const dropzone = $('#dropzone');
    const fileInput = $('#fileInput');
    const fileSelected = $('#fileSelected');
    const fileName = $('#fileName');
    const fileSize = $('#fileSize');
    const fileRemove = $('#fileRemove');
    const progressContainer = $('#progressContainer');
    const progressBar = $('#progressBar');
    const progressText = $('#progressText');
    const processingStatus = $('#processingStatus');
    const startBtn = $('#startAnalysisBtn');
    const downloadReportBtn = $('#downloadReportBtn');

    if (!dropzone) return;

    // Drag & drop events
    dropzone.addEventListener('dragover', (e) => {
      e.preventDefault();
      dropzone.classList.add('drag-over');
    });
    dropzone.addEventListener('dragleave', () => {
      dropzone.classList.remove('drag-over');
    });
    dropzone.addEventListener('drop', (e) => {
      e.preventDefault();
      dropzone.classList.remove('drag-over');
      const files = e.dataTransfer.files;
      if (files.length > 0) handleFilesSelect(files);
    });

    // Click to upload (delegated to the hidden input)
    dropzone.addEventListener('click', () => {
      fileInput.click();
    });

    fileInput.addEventListener('change', () => {
      if (fileInput.files.length > 0) {
        handleFilesSelect(fileInput.files);
      }
    });

    // Remove file
    fileRemove.addEventListener('click', (e) => {
      e.stopPropagation();
      resetUpload();
    });

    // Start analysis button
    startBtn.addEventListener('click', async () => {
      await uploadAndAnalyze();
    });

    if (downloadReportBtn) {
      downloadReportBtn.addEventListener('click', () => {
        if (!latestReportUrl) {
          addFeedEntry('warn', 'No report available yet. Run analysis first.');
          return;
        }
        window.open(`${API_BASE}${latestReportUrl}`, '_blank');
      });
    }
  }

  function handleFileSelect(file) {
    handleFilesSelect([file]);
  }

  function handleFilesSelect(files) {
    const validTypes = ['video/mp4', 'video/avi', 'video/quicktime', 'video/x-msvideo', 'video/x-matroska'];
    const validExtensions = ['.mp4', '.avi', '.mov', '.mkv'];
    const safeFiles = Array.from(files).filter(Boolean);

    if (safeFiles.length === 0) return;

    for (const file of safeFiles) {
      const ext = '.' + file.name.split('.').pop().toLowerCase();
      if (!validTypes.includes(file.type) && !validExtensions.includes(ext)) {
        addFeedEntry('error', `Invalid file type: ${ext}. Please upload .mp4, .avi, .mov, or .mkv files.`);
        return;
      }
    }

    selectedFiles = safeFiles;

    // Show file selected UI
    $('#fileSelected').classList.add('visible');
    $('#dropzone').style.display = 'none';

    const totalBytes = safeFiles.reduce((sum, file) => sum + file.size, 0);
    const previewNames = safeFiles.slice(0, 3).map((file) => file.name).join(', ');
    const remaining = safeFiles.length - 3;

    $('#fileName').textContent = safeFiles.length === 1
      ? safeFiles[0].name
      : `${safeFiles.length} videos selected`;
    $('#fileSize').textContent = safeFiles.length === 1
      ? formatFileSize(safeFiles[0].size)
      : `${formatFileSize(totalBytes)} total`;

    const fileInfo = $('#fileName');
    if (fileInfo) {
      fileInfo.title = safeFiles.length === 1
        ? safeFiles[0].name
        : `${previewNames}${remaining > 0 ? `, +${remaining} more` : ''}`;
    }

    $('#startAnalysisBtn').disabled = false;

    addFeedEntry('info', safeFiles.length === 1
      ? `File selected: <strong>${safeFiles[0].name}</strong> (${formatFileSize(safeFiles[0].size)})`
      : `${safeFiles.length} videos selected for batch analysis (${formatFileSize(totalBytes)} total)`);

    if (AUTO_START_ANALYSIS) {
      addFeedEntry('info', 'Auto-start is enabled. Starting analysis now...');
      uploadAndAnalyze();
    }
  }

  function resetUpload() {
    selectedFiles = [];
    $('#fileSelected').classList.remove('visible');
    $('#dropzone').style.display = '';
    $('#fileInput').value = '';
    $('#progressContainer').classList.remove('visible');
    $('#processingStatus').classList.remove('visible');
    $('#progressBar').style.width = '0%';
    $('#progressText').textContent = '0%';
    $('#startAnalysisBtn').disabled = true;
    const reportBtn = $('#downloadReportBtn');
    if (reportBtn) reportBtn.disabled = true;
    latestReportUrl = null;

    // Reset processing steps
    $$('.processing-step').forEach((s) => {
      s.className = 'processing-step pending';
      const icon = s.querySelector('i');
      if (icon) icon.className = 'fa-solid fa-circle';
    });
  }

  async function uploadAndAnalyze() {
    if (!selectedFiles.length || isAnalyzing) return;

    const storeId = $('#uploadStoreSelect')?.value;
    if (!storeId) {
      addFeedEntry('error', 'Please select a store before starting analysis.');
      return;
    }

    const cameraAngle = $('#cameraAngle')?.value || 'entry';
    const cameraByAngle = {
      entry: 'CAM_ENTRY_01',
      floor: 'CAM_FLOOR_01',
      billing: 'CAM_BILLING_01',
    };
    const cameraId = cameraByAngle[cameraAngle] || 'CAM_UPLOAD_01';

    const progressContainer = $('#progressContainer');
    const progressBar = $('#progressBar');
    const progressText = $('#progressText');
    const processingStatus = $('#processingStatus');
    const startBtn = $('#startAnalysisBtn');

    isAnalyzing = true;
    startBtn.disabled = true;
    progressContainer.classList.add('visible');
    processingStatus.classList.add('visible');

    resetProcessingSteps();
    setStepActive('step-extract');
    const uploadLabel = selectedFiles.length === 1
      ? `<strong>${selectedFiles[0].name}</strong>`
      : `<strong>${selectedFiles.length} videos</strong>`;

    addFeedEntry('info', `Uploading ${uploadLabel} for ${storeId} (${cameraId})...`);

    try {
      const result = await uploadVideosForAnalysis(selectedFiles, storeId, cameraId, (pct) => {
        progressBar.style.width = `${pct}%`;
        progressText.textContent = `${pct}%`;
        if (pct >= 100) {
          setStepDone('step-extract');
          setStepActive('step-detect');
        }
      });

      setStepDone('step-detect');
      setStepDone('step-track');
      setStepDone('step-analyze');
      setStepDone('step-complete');

      addFeedEntry('success', `Analysis complete: <strong>${result.events_ingested || 0}</strong> events ingested from ${result.videos_processed || selectedFiles.length} videos.`);

      if (result.report_download_url) {
        latestReportUrl = result.report_download_url;
        const reportBtn = $('#downloadReportBtn');
        if (reportBtn) reportBtn.disabled = false;
        addFeedEntry('success', 'Report is ready. Click <strong>Download Report</strong> to export the analysis CSV.');
      }

      if (Array.isArray(result.validation_errors) && result.validation_errors.length > 0) {
        addFeedEntry('warn', `${result.validation_errors.length} detected event(s) were skipped due to validation errors.`);
      }

      currentStoreId = storeId;
      syncStoreSelectors(storeId);
      await fetchAllDashboard();

      setTimeout(() => {
        const dashboardTab = document.querySelector('[data-tab="tab-dashboard"]');
        if (dashboardTab) dashboardTab.click();
      }, 700);
    } catch (e) {
      addFeedEntry('error', `Video analysis failed: ${e.message}`);
      resetProcessingSteps();
    } finally {
      isAnalyzing = false;
      startBtn.disabled = false;
    }
  }

  function uploadVideosForAnalysis(files, storeId, cameraId, onProgress) {
    return new Promise((resolve, reject) => {
      const form = new FormData();
      form.append('store_id', storeId);
      form.append('camera_id', cameraId);
      for (const file of files) {
        form.append('files', file, file.name);
      }

      const xhr = new XMLHttpRequest();
      xhr.open('POST', `${API_BASE}/videos/analyze-batch`);

      xhr.upload.onprogress = (evt) => {
        if (!evt.lengthComputable || !onProgress) return;
        const pct = Math.min(100, Math.round((evt.loaded / evt.total) * 100));
        onProgress(pct);
      };

      xhr.onload = () => {
        let body = {};
        try {
          body = xhr.responseText ? JSON.parse(xhr.responseText) : {};
        } catch {
          body = {};
        }

        if (xhr.status >= 200 && xhr.status < 300) {
          if (onProgress) onProgress(100);
          resolve(body);
          return;
        }

        const message = body.detail || body.error || `HTTP ${xhr.status}`;
        reject(new Error(message));
      };

      xhr.onerror = () => reject(new Error('Network error while uploading video'));
      xhr.send(form);
    });
  }

  function resetProcessingSteps() {
    $$('.processing-step').forEach((s) => {
      s.className = 'processing-step pending';
      const icon = s.querySelector('i');
      if (icon) icon.className = 'fa-solid fa-circle';
    });
  }

  function setStepActive(stepId) {
    const step = $('#' + stepId);
    if (!step) return;
    step.className = 'processing-step active';
    const icon = step.querySelector('i');
    if (icon) icon.className = 'fa-solid fa-spinner';
  }

  function setStepDone(stepId) {
    const step = $('#' + stepId);
    if (!step) return;
    step.className = 'processing-step done';
    const icon = step.querySelector('i');
    if (icon) icon.className = 'fa-solid fa-circle-check';
  }

  // =====================================================================
  // Dashboard Tab - Data Fetching & Rendering
  // =====================================================================
  function startDashboardPolling() {
    if (dashboardPollTimer) return;
    fetchAllDashboard();
    dashboardPollTimer = setInterval(async () => {
      const h = await checkHealth();
      if (h && currentStoreId) {
        await fetchAllDashboard();
      }
    }, POLL_INTERVAL);
  }

  function stopDashboardPolling() {
    if (dashboardPollTimer) {
      clearInterval(dashboardPollTimer);
      dashboardPollTimer = null;
    }
  }

  async function fetchAllDashboard() {
    if (!currentStoreId) return;

    const lastUpdated = $('#lastUpdated');
    if (lastUpdated) {
      lastUpdated.textContent = new Date().toLocaleTimeString('en-IN', {
        hour12: true,
        hour: '2-digit',
        minute: '2-digit',
        second: '2-digit',
      });
    }

    await Promise.allSettled([
      fetchMetrics(),
      fetchFunnel(),
      fetchHeatmap(),
      fetchAnomalies(),
    ]);
  }

  // --- Metrics ---
  async function fetchMetrics() {
    if (!currentStoreId) return;
    try {
      const data = await apiFetch(`/stores/${currentStoreId}/metrics`);
      renderMetrics(data);
      addFeedEntry('success', `Metrics refreshed for <strong>${currentStoreId}</strong>`);
    } catch (e) {
      addFeedEntry('error', `Failed to load metrics: ${e.message}`);
    }
  }

  function renderMetrics(d) {
    setValue('mv-visitors', d.unique_visitors != null ? formatNumber(d.unique_visitors) : '--');
    setSub('ms-visitors', 'foot traffic counted');

    const cr = d.conversion_rate;
    setValue('mv-conversion', cr != null ? (cr * 100).toFixed(1) + '%' : '--');
    updateCardClass('mc-conversion', cr, 0.20, 0.10);
    setSub('ms-conversion', cr != null ? (cr >= 0.20 ? 'Above target' : cr >= 0.10 ? 'Near target' : 'Below target') : '');

    const qd = d.current_queue_depth;
    setValue('mv-queue', qd != null ? qd : '--');
    const mcq = $('#mc-queue');
    if (mcq) mcq.className = 'metric-card ' + (qd > 5 ? 'danger' : qd > 3 ? 'warn' : 'accent');
    setSub('ms-queue', qd > 5 ? 'Staffing alert recommended' : 'Normal wait times');

    setValue('mv-revenue', d.total_revenue != null ? formatINR(d.total_revenue) : '--');
    setSub('ms-revenue', 'INR total today');

    const ar = d.abandonment_rate;
    setValue('mv-abandon', ar != null ? (ar * 100).toFixed(1) + '%' : '--');
    if (ar != null) {
      const mca = $('#mc-abandon');
      if (mca) mca.className = 'metric-card ' + (ar > 0.30 ? 'danger' : ar > 0.15 ? 'warn' : 'accent');
    }
    setSub('ms-abandon', ar != null ? (ar > 0.30 ? 'Critical - investigate' : ar > 0.15 ? 'Elevated' : 'Within normal range') : '');

    if (d.avg_dwell_per_zone && Object.keys(d.avg_dwell_per_zone).length > 0) {
      addFeedEntry('info', `Avg dwell: <strong>${formatMs(d.avg_dwell_per_zone)}</strong> per zone`);
    }
  }

  // --- Funnel ---
  async function fetchFunnel() {
    if (!currentStoreId) return;
    try {
      const data = await apiFetch(`/stores/${currentStoreId}/funnel`);
      renderFunnel(data);
    } catch (e) {
      addFeedEntry('error', `Failed to load funnel: ${e.message}`);
    }
  }

  function renderFunnel(d) {
    const container = $('#funnelContainer');
    if (!container) return;
    if (!d.stages || d.stages.length === 0) {
      container.innerHTML = '<div class="funnel-empty"><i class="fa-solid fa-filter-circle-xmark"></i> No funnel data available</div>';
      return;
    }
    const maxVisitors = Math.max(...d.stages.map((s) => s.visitors), 1);
    container.innerHTML = d.stages
      .map((stage, i) => {
        const pct = Math.max((stage.visitors / maxVisitors) * 100, 15);
        const dropHtml =
          i > 0
            ? `<div class="funnel-dropoff"><span class="drop-arrow">\u25BC</span> <span class="drop-val">${(stage.dropoff_pct * 100).toFixed(1)}%</span> drop</div>`
            : '<div class="funnel-dropoff"></div>';
        return `
        <div class="funnel-stage">
          <div class="funnel-bar-wrap">
            <div class="funnel-bar" style="width:${pct}%;">
              <span class="funnel-bar-label">${stage.stage}</span>
              <span class="funnel-bar-count">${formatNumber(stage.visitors)}</span>
            </div>
          </div>
          ${dropHtml}
        </div>`;
      })
      .join('');
  }

  // --- Heatmap ---
  async function fetchHeatmap() {
    if (!currentStoreId) return;
    try {
      const data = await apiFetch(`/stores/${currentStoreId}/heatmap`);
      renderHeatmap(data);
    } catch (e) {
      addFeedEntry('error', `Failed to load heatmap: ${e.message}`);
    }
  }

  function renderHeatmap(d) {
    const grid = $('#heatmapGrid');
    if (!grid) return;
    if (!d.zones || d.zones.length === 0) {
      grid.innerHTML = '<div class="heatmap-empty"><i class="fa-solid fa-map"></i> No zone data available</div>';
      return;
    }
    grid.innerHTML = d.zones
      .map((z) => {
        const intLevel = getIntensityLevel(z.intensity);
        const conf = z.data_confidence;
        const confClass = conf ? 'high' : 'low';
        const confPct = conf ? 'OK' : 'LOW';
        return `
        <div class="zone-card intensity-${intLevel}">
          <span class="zone-confidence ${confClass}">${confPct}</span>
          <div class="zone-name"><i class="fa-solid fa-location-dot"></i> ${z.zone_id}</div>
          <div class="zone-stat"><span>Visits</span><span class="zone-stat-val">${formatNumber(z.visit_count)}</span></div>
          <div class="zone-stat"><span>Avg Dwell</span><span class="zone-stat-val">${formatMs(z.avg_dwell_ms)}</span></div>
          <div class="zone-stat"><span>Intensity</span><span class="zone-stat-val">${(z.intensity * 100).toFixed(0)}%</span></div>
        </div>`;
      })
      .join('');
  }

  // --- Anomalies ---
  async function fetchAnomalies() {
    if (!currentStoreId) return;
    try {
      const data = await apiFetch(`/stores/${currentStoreId}/anomalies`);
      renderAnomalies(data);
    } catch (e) {
      addFeedEntry('error', `Failed to load anomalies: ${e.message}`);
    }
  }

  function renderAnomalies(d) {
    const list = $('#anomalyList');
    if (!list) return;
    if (!d.anomalies || d.anomalies.length === 0) {
      list.innerHTML = '<div class="anomalies-empty"><i class="fa-solid fa-circle-check"></i> No active anomalies</div>';
      return;
    }
    list.innerHTML = d.anomalies
      .map((a) => {
        const sev = (a.severity || 'info').toLowerCase();
        const sevClass = sev === 'critical' ? 'sev-critical' : sev === 'warn' || sev === 'warning' ? 'sev-warn' : 'sev-info';
        const icon = sev === 'critical' ? 'fa-circle-xmark' : sev === 'warn' || sev === 'warning' ? 'fa-triangle-exclamation' : 'fa-circle-info';
        return `
        <div class="anomaly-item ${sevClass}">
          <div class="anomaly-sev-icon"><i class="fa-solid ${icon}"></i></div>
          <div class="anomaly-body">
            <div class="anomaly-type">${a.anomaly_type} <span class="sev-tag">${sev.toUpperCase()}</span></div>
            <div class="anomaly-desc">${a.description}</div>
            ${a.suggested_action ? `<div class="anomaly-action"><i class="fa-solid fa-lightbulb"></i> ${a.suggested_action}</div>` : ''}
            ${a.detected_at ? `<div class="anomaly-time"><i class="fa-regular fa-clock"></i> ${formatTimestamp(a.detected_at)}</div>` : ''}
          </div>
        </div>`;
      })
      .join('');

    d.anomalies.forEach((a) => {
      const sev = (a.severity || 'info').toLowerCase();
      const feedType = sev === 'critical' ? 'error' : sev === 'warn' || sev === 'warning' ? 'warn' : 'info';
      addFeedEntry(feedType, `Anomaly: <strong>${a.anomaly_type}</strong> \u2014 ${a.description}`);
    });
  }

  // =====================================================================
  // Store Analytics Tab
  // =====================================================================
  async function loadStoreAnalytics() {
    const tbody = $('#analyticsTableBody');
    if (!tbody) return;

    if (allStores.length === 0) {
      tbody.innerHTML = '<tr><td colspan="7" style="text-align:center;color:var(--text-muted);padding:2rem;">No stores available. Check API connection.</td></tr>';
      return;
    }

    // Show loading
    tbody.innerHTML = allStores.map(() => '<tr><td colspan="7"><div class="skeleton skeleton-line"></div></td></tr>').join('');

    const rows = [];
    for (const store of allStores) {
      try {
        const metrics = await apiFetch(`/stores/${store.store_id}/metrics`);
        rows.push({ store, metrics });
      } catch (e) {
        rows.push({ store, metrics: null, error: e.message });
      }
    }

    tbody.innerHTML = rows
      .map(({ store, metrics, error }) => {
        const statusClass = store.status === 'active' ? 'active' : 'stale';
        const statusLabel = store.status === 'active' ? 'Active' : 'Stale';

        if (error || !metrics) {
          return `
          <tr>
            <td><strong>${store.store_id}</strong></td>
            <td><span class="badge-status ${statusClass}">${statusLabel}</span></td>
            <td colspan="5" style="color:var(--text-muted);">Error loading metrics</td>
          </tr>`;
        }

        const cr = metrics.conversion_rate;
        const ar = metrics.abandonment_rate;
        const qd = metrics.current_queue_depth;

        return `
        <tr>
          <td><strong>${store.store_id}</strong></td>
          <td><span class="badge-status ${statusClass}">${statusLabel}</span></td>
          <td>${metrics.unique_visitors != null ? formatNumber(metrics.unique_visitors) : '--'}</td>
          <td>${cr != null ? (cr * 100).toFixed(1) + '%' : '--'}</td>
          <td>${qd != null ? qd : '--'}</td>
          <td>${metrics.total_revenue != null ? formatINR(metrics.total_revenue) : '--'}</td>
          <td>${ar != null ? (ar * 100).toFixed(1) + '%' : '--'}</td>
        </tr>`;
      })
      .join('');
  }

  // Export analytics as CSV
  function exportAnalytics() {
    const table = $('#analyticsTable');
    if (!table) return;

    const rows = table.querySelectorAll('tbody tr');
    if (rows.length === 0) return;

    let csv = 'Store ID,Status,Visitors,Conversion Rate,Queue Depth,Revenue,Abandonment Rate\n';
    rows.forEach((row) => {
      const cells = row.querySelectorAll('td');
      const rowData = Array.from(cells).map((c) => c.textContent.trim());
      csv += rowData.join(',') + '\n';
    });

    const blob = new Blob([csv], { type: 'text/csv' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `store_analytics_${new Date().toISOString().slice(0, 10)}.csv`;
    a.click();
    URL.revokeObjectURL(url);

    addFeedEntry('success', 'Analytics exported as CSV');
  }

  // =====================================================================
  // Activity Feed
  // =====================================================================
  function addFeedEntry(type, message) {
    const now = new Date();
    const ts = now.toLocaleTimeString('en-IN', { hour12: false, hour: '2-digit', minute: '2-digit', second: '2-digit' });
    feedEntries.unshift({ type, message, ts });
    if (feedEntries.length > MAX_FEED) feedEntries.pop();
    renderFeed();
  }

  function renderFeed() {
    const list = $('#feedList');
    if (!list) return;
    if (feedEntries.length === 0) {
      list.innerHTML = '<div class="feed-empty"><i class="fa-solid fa-satellite-dish"></i> Waiting for events...</div>';
      return;
    }
    list.innerHTML = feedEntries
      .map(
        (e) =>
          `<div class="feed-entry feed-${e.type}"><span class="feed-ts">${e.ts}</span><span class="feed-msg">${e.message}</span></div>`
      )
      .join('');
  }

  // =====================================================================
  // Formatting Helpers
  // =====================================================================
  function formatNumber(n) {
    if (n == null) return '--';
    if (n >= 100000) return (n / 1000).toFixed(0) + 'K';
    if (n >= 10000) return (n / 1000).toFixed(1) + 'K';
    return n.toLocaleString('en-IN');
  }

  function formatINR(n) {
    if (n == null) return '--';
    return '\u20B9' + n.toLocaleString('en-IN', { maximumFractionDigits: 0 });
  }

  function formatMs(ms) {
    if (ms == null || !Number.isFinite(ms)) return '--';
    if (ms < 1000) return ms + 'ms';
    if (ms < 60000) return (ms / 1000).toFixed(1) + 's';
    return Math.floor(ms / 60000) + 'm ' + Math.round((ms % 60000) / 1000) + 's';
  }

  function formatFileSize(bytes) {
    if (bytes < 1024) return bytes + ' B';
    if (bytes < 1048576) return (bytes / 1024).toFixed(1) + ' KB';
    return (bytes / 1048576).toFixed(1) + ' MB';
  }

  function formatTimestamp(ts) {
    try {
      const d = new Date(ts);
      if (isNaN(d.getTime())) return ts;
      return d.toLocaleTimeString('en-IN', { hour12: true, hour: '2-digit', minute: '2-digit', second: '2-digit' });
    } catch {
      return ts;
    }
  }

  function getIntensityLevel(intensity) {
    if (intensity == null) return 0;
    if (intensity <= 0.2) return 0;
    if (intensity <= 0.4) return 1;
    if (intensity <= 0.6) return 2;
    if (intensity <= 0.8) return 3;
    return 4;
  }

  // Metric rendering helpers
  function setValue(id, text) {
    const el = document.getElementById(id);
    if (!el) return;
    el.classList.remove('skeleton', 'skeleton-value');
    el.textContent = text;
  }

  function setSub(id, text) {
    const el = document.getElementById(id);
    if (el) el.textContent = text;
  }

  function updateCardClass(id, rate, good, warn) {
    const el = document.getElementById(id);
    if (!el) return;
    if (rate == null) {
      el.className = 'metric-card';
    } else if (rate >= good) {
      el.className = 'metric-card success';
    } else if (rate >= warn) {
      el.className = 'metric-card warn';
    } else {
      el.className = 'metric-card danger';
    }
  }

  // =====================================================================
  // Initialization
  // =====================================================================
  async function init() {
    initTabs();
    initStoreSelectors();
    initUpload();
    initExportButton();

    addFeedEntry('info', 'Retail CCTV Analytics initialized \u2014 connecting to API...');

    // Initial health check to load stores
    const health = await checkHealth();
    if (health && health.stores && health.stores.length > 0) {
      addFeedEntry('success', `Loaded <strong>${health.stores.length}</strong> store(s) from API`);
    }
  }

  function initExportButton() {
    const exportBtn = $('#exportBtn');
    if (exportBtn) {
      exportBtn.addEventListener('click', exportAnalytics);
    }
  }

  // Boot
  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }
})();
