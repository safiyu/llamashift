// Default runtime parameters
const DEFAULT_PARAMS = {
    ctxSize: 16384,
    nParallel: 1,
    nGpuLayers: 99,
    temperature: 0.7,
    maxTokens: 4096,
    topP: 0.9,
    batchSize: 2048,
    threads: 0,
};

// State
let appState = {
    models: [],
    host: {},
    gpus: { nvidia: null, amd: null },
    activeLogModel: null,
    logPollIntervalId: null,
    consoleFirstLoad: true,
    chatModelId: null,
    chatHistory: [],
    chatAbortController: null,
    isInitialized: false,
    serverMode: 'single_port',
    togglingModels: new Set(),
    fetchInFlight: false,
    fetchSeq: 0,
    authModalOpen: false,
    wsPort: null,
    ws: null,
    wsConnected: false,
    wsReconnectDelay: 2000,
    wsReconnectTimer: null,
    wsManualClose: false,
    httpPollIntervalId: null,
    activeBenchmarkModel: null,
    benchmarkRunning: false,
    benchmarkTimerId: null,
};

function parseIntOrDefault(val, fallback) {
    if (val === undefined || val === null || String(val).trim() === '') return fallback;
    const n = parseInt(val, 10);
    return Number.isNaN(n) ? fallback : n;
}

function parseFloatOrDefault(val, fallback) {
    if (val === undefined || val === null || String(val).trim() === '') return fallback;
    const n = parseFloat(val);
    return Number.isNaN(n) ? fallback : n;
}

function getStoredApiKey() {
    try {
        return sessionStorage.getItem('llamashift_api_key') || localStorage.getItem('llamashift_api_key') || '';
    } catch (e) {
        return '';
    }
}

function setStoredApiKey(key) {
    try {
        if (key) {
            sessionStorage.setItem('llamashift_api_key', key);
            localStorage.setItem('llamashift_api_key', key);
        } else {
            sessionStorage.removeItem('llamashift_api_key');
            localStorage.removeItem('llamashift_api_key');
        }
    } catch (e) { /* private mode */ }
}

async function apiFetch(url, options = {}) {
    const headers = Object.assign({}, options.headers || {});
    const apiKey = getStoredApiKey();
    if (apiKey && !headers['X-API-Key'] && !headers['Authorization']) {
        headers['X-API-Key'] = apiKey;
    }
    const resp = await fetch(url, Object.assign({}, options, { headers }));
    if (resp.status === 401 && url.startsWith('/api/') && !appState.authModalOpen) {
        appState.authModalOpen = true;
        const overlay = document.getElementById('api-key-overlay');
        if (overlay) {
            openModal('api-key-overlay');
            const input = document.getElementById('api-key-input');
            if (input) input.focus();
        }
    }
    return resp;
}

async function populateAvailableFilesList() {
    const datalist = document.getElementById('available-files-list');
    if (!datalist) return;
    try {
        const res = await apiFetch('/api/files');
        if (!res.ok) return;
        const data = await res.json();
        const files = Array.isArray(data.files) ? data.files : [];
        datalist.innerHTML = '';
        files.forEach(f => {
            const name = typeof f === 'string' ? f : (f && (f.name || f.filename));
            if (!name) return;
            const opt = document.createElement('option');
            opt.value = name;
            datalist.appendChild(opt);
        });
    } catch (e) {
        // non-fatal
    }
}

function syncModeToggleUI(mode) {
    const toggle = document.getElementById('mode-toggle');
    const display = document.getElementById('mode-display');
    const isMulti = mode === 'multi_port';
    if (toggle) toggle.checked = isMulti;
    if (display) display.textContent = isMulti ? 'MULTI' : 'SINGLE';
}

async function handleModeToggleChange() {
    const toggle = document.getElementById('mode-toggle');
    if (!toggle) return;
    const newMode = toggle.checked ? 'multi_port' : 'single_port';
    const prevMode = appState.serverMode;
    toggle.disabled = true;
    try {
        const res = await apiFetch('/api/config', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ mode: newMode }),
        });
        const data = await res.json().catch(() => ({}));
        if (res.ok && data.success) {
            appState.serverMode = data.mode || newMode;
            syncModeToggleUI(appState.serverMode);
            if (data.warning) {
                showToast(data.warning, 'info');
            } else {
                showToast(`Mode switched to ${appState.serverMode === 'multi_port' ? 'MULTI-PORT' : 'SINGLE-PORT'}`, 'success');
            }
            await fetchSystemState(false);
        } else {
            syncModeToggleUI(prevMode);
            showToast(data.error || data.message || 'Failed to switch mode', 'error');
        }
    } catch (err) {
        syncModeToggleUI(prevMode);
        showToast('Error switching mode: ' + err.message, 'error');
    } finally {
        toggle.disabled = false;
    }
}

// Pending model ID for single-port confirmation modal
let pendingModelId = null;

// SVG Circle circumference for gauges: 2 * Math.PI * r(40) = 251
const GAUGE_CIRCUMFERENCE = 251;

// Initialize
document.addEventListener('DOMContentLoaded', () => {
    initUI();
    initConfigEditor();
    initModelRemoval();
    initModelsToolbar(); // Search + filter chips for the switchboard
    updateWsStatusPill('connecting');
    fetchSystemState(true).finally(() => {
        connectTelemetryWS();
    });

    window.addEventListener('beforeunload', disconnectTelemetryWS);

    // Set up real-time clocks
    setInterval(updateClock, 1000);
});

function initUI() {
    // Header actions
    document.getElementById('btn-refresh').addEventListener('click', () => {
        fetchSystemState(true);
    });

    document.getElementById('btn-stop-all').addEventListener('click', handleStopAll);

    // Header mode toggle
    const modeToggle = document.getElementById('mode-toggle');
    if (modeToggle) {
        modeToggle.addEventListener('change', handleModeToggleChange);
    }

    // Management API key modal buttons
    const btnSaveApiKey = document.getElementById('btn-save-api-key');
    if (btnSaveApiKey) {
        btnSaveApiKey.addEventListener('click', async () => {
            const input = document.getElementById('api-key-input');
            const key = input ? input.value.trim() : '';
            setStoredApiKey(key);
            appState.authModalOpen = false;
            closeModal('api-key-overlay');
            await fetchSystemState(true);
            disconnectTelemetryWS();
            connectTelemetryWS();
        });
    }

    // Benchmark modal buttons
    const btnCloseBenchmark = document.getElementById('btn-close-benchmark');
    if (btnCloseBenchmark) {
        btnCloseBenchmark.addEventListener('click', closeBenchmarkModal);
    }
    const btnCloseBenchmarkFooter = document.getElementById('btn-close-benchmark-footer');
    if (btnCloseBenchmarkFooter) {
        btnCloseBenchmarkFooter.addEventListener('click', closeBenchmarkModal);
    }
    const btnRunBenchmark = document.getElementById('btn-run-benchmark');
    if (btnRunBenchmark) {
        btnRunBenchmark.addEventListener('click', handleRunBenchmark);
    }
    const btnCancelApiKey = document.getElementById('btn-cancel-api-key');
    if (btnCancelApiKey) {
        btnCancelApiKey.addEventListener('click', () => {
            appState.authModalOpen = false;
            closeModal('api-key-overlay');
        });
    }

    // Add model button -> open new model overlay
    const btnAddModel = document.getElementById('btn-add-model');
    if (btnAddModel) {
        btnAddModel.addEventListener('click', () => {
            populateAvailableFilesList();
            openModal('new-model-overlay');
        });
    }

    // Restart service button
    const btnRestartService = document.getElementById('btn-restart-service');
    if (btnRestartService) {
        btnRestartService.addEventListener('click', () => {
            openModal('restart-confirm-overlay');
        });
    }

    // Start all models button
    const btnStartAll = document.getElementById('btn-start-all');
    if (btnStartAll) {
        btnStartAll.addEventListener('click', handleStartAll);
    }

    // Config modal button - note: btn-config-modal may not exist in HTML, but handle if added
    const btnConfigModal = document.getElementById('btn-config-modal');
    if (btnConfigModal) {
        btnConfigModal.addEventListener('click', () => {
            openModelConfigModal();
        });
    }

    // Console controls
    document.getElementById('btn-close-console').addEventListener('click', closeConsole);
    initConsoleResize();

    // New model overlay buttons
    const btnCreateModel = document.getElementById('btn-create-model');
    if (btnCreateModel) {
        btnCreateModel.addEventListener('click', handleCreateModel);
    }

    const btnCloseNewModel = document.getElementById('btn-close-new-model');
    if (btnCloseNewModel) {
        btnCloseNewModel.addEventListener('click', () => {
            closeModal('new-model-overlay');
        });
    }

    const btnCancelNewModel = document.getElementById('btn-cancel-new-model');
    if (btnCancelNewModel) {
        btnCancelNewModel.addEventListener('click', () => {
            closeModal('new-model-overlay');
        });
    }

    // Restart overlay buttons
    const btnConfirmRestart = document.getElementById('btn-confirm-restart');
    if (btnConfirmRestart) {
        btnConfirmRestart.addEventListener('click', handleRestartService);
    }

    const btnCloseRestart = document.getElementById('btn-close-restart');
    const btnCloseRestartModal = document.getElementById('btn-close-restart-modal');
    const btnCancelRestart = document.getElementById('btn-cancel-restart');
    if (btnCloseRestart) {
        btnCloseRestart.addEventListener('click', () => {
            closeModal('restart-confirm-overlay');
        });
    }
    if (btnCloseRestartModal) {
        btnCloseRestartModal.addEventListener('click', () => {
            closeModal('restart-confirm-overlay');
        });
    }
    if (btnCancelRestart) {
        btnCancelRestart.addEventListener('click', () => {
            closeModal('restart-confirm-overlay');
        });
    }

    // Theme toggle button
    const btnThemeToggle = document.getElementById('btn-theme-toggle');
    if (btnThemeToggle) {
        const icon = btnThemeToggle.querySelector('i');
        if (icon && document.documentElement.classList.contains('theme-obsidian')) {
            icon.className = 'fa-solid fa-moon';
        }
        btnThemeToggle.addEventListener('click', toggleAppTheme);
    }

    // Single port confirmation modal buttons
    if (document.getElementById('btn-close-single-port-confirm')) {
        document.getElementById('btn-close-single-port-confirm').addEventListener('click', () => {
            closeModal('single-port-confirm-overlay');
            pendingModelId = null;
        });
    }
    if (document.getElementById('btn-cancel-single-port')) {
        document.getElementById('btn-cancel-single-port').addEventListener('click', () => {
            closeModal('single-port-confirm-overlay');
            pendingModelId = null;
        });
    }
    if (document.getElementById('btn-confirm-single-port')) {
        document.getElementById('btn-confirm-single-port').addEventListener('click', () => {
            closeModal('single-port-confirm-overlay');
            if (pendingModelId) {
                executeModelToggle(pendingModelId);
                pendingModelId = null;
            }
        });
    }

    // Config modal buttons
    const btnCloseConfigModal = document.getElementById('btn-close-config-modal');
    if (btnCloseConfigModal) {
        btnCloseConfigModal.addEventListener('click', () => {
            closeModal('model-config-overlay');
        });
    }

    const btnSaveConfig = document.getElementById('btn-save-config');
    if (btnSaveConfig) {
        btnSaveConfig.addEventListener('click', handleSaveConfig);
    }

    const btnResetConfig = document.getElementById('btn-reset-config');
    if (btnResetConfig) {
        btnResetConfig.addEventListener('click', handleResetConfig);
    }

    // Playground controls
    document.getElementById('btn-playground-toggle').addEventListener('click', togglePlayground);
    document.getElementById('btn-close-playground').addEventListener('click', closePlayground);
    document.getElementById('chat-model-select').addEventListener('change', handleChatModelChange);
    document.getElementById('btn-send-chat').addEventListener('click', handleSendChat);
    document.getElementById('chat-input').addEventListener('keydown', (e) => {
        if (e.key === 'Enter' && !e.shiftKey) {
            e.preventDefault();
            handleSendChat();
        }
    });

    // Toast close button
    const btnCloseToast = document.getElementById('btn-close-toast');
    if (btnCloseToast) {
        btnCloseToast.addEventListener('click', () => {
            const toast = document.getElementById('toast-container');
            if (toast) toast.classList.remove('show');
        });
    }

    // Export models button
    const btnExportModels = document.getElementById('btn-export-models');
    if (btnExportModels) {
        btnExportModels.addEventListener('click', handleExportModels);
    }

    // Import models button
    const btnImportModels = document.getElementById('btn-import-models');
    if (btnImportModels) {
        btnImportModels.addEventListener('click', () => openModal('import-models-overlay'));
    }

    // Import modal buttons
    const btnCloseImportModels = document.getElementById('btn-close-import-models');
    if (btnCloseImportModels) {
        btnCloseImportModels.addEventListener('click', () => closeModal('import-models-overlay'));
    }

    const btnCancelImport = document.getElementById('btn-cancel-import');
    if (btnCancelImport) {
        btnCancelImport.addEventListener('click', () => closeModal('import-models-overlay'));
    }

    const btnSelectImportFile = document.getElementById('btn-select-import-file');
    if (btnSelectImportFile) {
        btnSelectImportFile.addEventListener('click', () => {
            document.getElementById('import-file-input').click();
        });
    }

    const importFileInput = document.getElementById('import-file-input');
    if (importFileInput) {
        importFileInput.addEventListener('change', handleImportFileSelect);
    }

    const btnConfirmImport = document.getElementById('btn-confirm-import');
    if (btnConfirmImport) {
        btnConfirmImport.addEventListener('click', handleImportModels);
    }

    // Config Editor button in header
    const btnConfigEditor = document.getElementById('btn-config-editor');
    if (btnConfigEditor) {
        btnConfigEditor.addEventListener('click', openConfigEditor);
    }
}

/* ======================================== */
/* Models Toolbar - search + filter chips   */
/* ======================================== */

// Apply a saved theme before paint to avoid a flash of the default theme.
function applySavedTheme() {
    try {
        if (localStorage.getItem('llamashift_theme') === 'obsidian') {
            document.documentElement.classList.add('theme-obsidian');
        }
    } catch (e) { /* private mode */ }
}
applySavedTheme();

// Toggle between Cyber-Deck (default) and Obsidian Studio.
function toggleAppTheme() {
    const root = document.documentElement;
    const isObsidian = root.classList.toggle('theme-obsidian');
    try { localStorage.setItem('llamashift_theme', isObsidian ? 'obsidian' : 'cyber'); } catch (e) {}
    const icon = document.querySelector('#btn-theme-toggle i');
    if (icon) icon.className = isObsidian ? 'fa-solid fa-moon' : 'fa-solid fa-circle-half-stroke';
}

// Classify a model's engine for the filter chips.
// Returns a set of keys, e.g. {'rocm':true} or {'rocm':true,'cuda':true} for dual-GPU.
function getModelEngineKeys(model) {
    const gpuStr = (model.gpu || '').toLowerCase();
    const devStr = Array.isArray(model.devices) ? model.devices.join(',').toLowerCase() : (model.device || '').toLowerCase();
    const keys = {};
    if (gpuStr.includes('dual') || (devStr.includes('vulkan') && devStr.includes('rocm'))) {
        keys.rocm = true;
        keys.cuda = true; // dual = mixed engine
    } else if (gpuStr.includes('nvidia') || devStr.includes('cuda')) {
        keys.cuda = true;
    } else if (gpuStr.includes('amd') || devStr.includes('rocm')) {
        keys.rocm = true;
    } else if (gpuStr.includes('metal') || devStr.includes('metal')) {
        keys.metal = true;
    } else {
        keys.cpu = true;
    }
    return keys;
}

function initModelsToolbar() {
    const searchInput = document.getElementById('models-search');
    const clearBtn = document.getElementById('btn-clear-search');
    const chipsContainer = document.getElementById('models-filter-chips');
    if (!searchInput || !chipsContainer) return;

    searchInput.addEventListener('input', () => {
        const wrap = searchInput.closest('.models-search-wrap');
        if (wrap) wrap.classList.toggle('has-value', searchInput.value.length > 0);
        applyModelFilter();
    });

    if (clearBtn) {
        clearBtn.addEventListener('click', () => {
            searchInput.value = '';
            const wrap = searchInput.closest('.models-search-wrap');
            if (wrap) wrap.classList.remove('has-value');
            searchInput.focus();
            applyModelFilter();
        });
    }

    chipsContainer.addEventListener('click', (e) => {
        const chip = e.target.closest('.filter-chip');
        if (!chip) return;
        chipsContainer.querySelectorAll('.filter-chip').forEach(c => c.classList.remove('active'));
        chip.classList.add('active');
        applyModelFilter();
    });
}

// Apply the active search text + chip filter to the models grid.
// Called after every render so new cards respect the current filter.
function applyModelFilter() {
    const grid = document.getElementById('models-grid');
    if (!grid || !appState.models) return;

    const searchInput = document.getElementById('models-search');
    const chipsContainer = document.getElementById('models-filter-chips');
    const query = (searchInput ? searchInput.value : '').trim().toLowerCase();
    const activeChip = chipsContainer ? chipsContainer.querySelector('.filter-chip.active') : null;
    const filterKey = activeChip ? activeChip.dataset.filter : 'all';

    let visibleCount = 0;
    let runningCount = 0;

    for (const model of appState.models) {
        const card = document.getElementById(`card-${model.id}`);
        if (!card) continue;

        if (model.status === 'running') runningCount++;

        // Text match across name, id, endpoint, desc, engine label, port
        let matchesQuery = true;
        if (query) {
            const engineKeys = getModelEngineKeys(model);
            const haystack = [
                model.name, model.id, model.endpoint, model.desc,
                model.gpu, model.size, model.filename,
                model.port,
                engineKeys.rocm ? 'amd rocm' : '',
                engineKeys.cuda ? 'nvidia cuda' : '',
                engineKeys.metal ? 'metal' : '',
                engineKeys.cpu ? 'cpu' : ''
            ].join(' ').toLowerCase();
            matchesQuery = haystack.includes(query);
        }

        // Chip match
        let matchesFilter = true;
        if (filterKey !== 'all') {
            const engineKeys = getModelEngineKeys(model);
            switch (filterKey) {
                case 'active': matchesFilter = model.status === 'running'; break;
                case 'rocm': matchesFilter = !!engineKeys.rocm; break;
                case 'cuda': matchesFilter = !!engineKeys.cuda; break;
                case 'metal': matchesFilter = !!engineKeys.metal; break;
                case 'cpu': matchesFilter = !!engineKeys.cpu; break;
            }
        }

        const visible = matchesQuery && matchesFilter;
        card.style.display = visible ? '' : 'none';
        if (visible) visibleCount++;
    }

    // Keep chip counts live
    const countAll = document.getElementById('count-all');
    if (countAll) countAll.textContent = appState.models.length;
    const countActive = document.getElementById('count-active');
    if (countActive) countActive.textContent = runningCount;

    // Empty-state hint when the filter hides everything
    let emptyHint = grid.querySelector('.models-empty-hint');
    if (visibleCount === 0 && appState.models.length > 0) {
        if (!emptyHint) {
            emptyHint = document.createElement('div');
            emptyHint.className = 'models-empty-hint';
            grid.appendChild(emptyHint);
        }
        emptyHint.textContent = 'No models match this filter.';
        emptyHint.style.display = 'block';
    } else if (emptyHint) {
        emptyHint.style.display = 'none';
    }
}

/**
 * Close a modal by ID
 */
function closeModal(modalId) {
    const modal = document.getElementById(modalId);
    if (modal) {
        modal.classList.remove('open');
    }
}

/**
 * Open a modal by ID
 */
function openModal(modalId) {
    const modal = document.getElementById(modalId);
    if (modal) {
        modal.classList.add('open');
    }
}

/**
 * Show a custom confirmation modal
 */
function showConfirmModal(message, onConfirm, onCancel) {
    let modal = document.getElementById('confirm-modal-overlay');
    if (!modal) {
        modal = document.createElement('div');
        modal.id = 'confirm-modal-overlay';
        modal.className = 'modal-overlay';
        modal.innerHTML = `
            <div class="config-modal" style="max-width: 440px; width: 90%;">
                <div class="config-modal-header">
                    <div class="config-modal-title">
                        <i class="fa-solid fa-triangle-exclamation" style="color: var(--neon-glow);"></i>
                        CONFIRM ACTION
                    </div>
                </div>
                <div class="config-modal-body">
                    <p id="confirm-modal-message" style="font-size: 0.9rem; color: var(--text-secondary); line-height: 1.6; margin-bottom: 24px; text-align: center;"></p>
                    <div style="display: flex; justify-content: center; gap: 12px; margin-top: 8px;">
                        <button id="confirm-modal-cancel" type="button" class="btn btn-secondary" style="min-width: 110px; padding: 8px 16px;">Cancel</button>
                        <button id="confirm-modal-confirm" type="button" class="btn btn-start" style="min-width: 110px; padding: 8px 16px;">Confirm</button>
                    </div>
                </div>
            </div>
        `;
        document.body.appendChild(modal);
        
        document.getElementById('confirm-modal-cancel').addEventListener('click', () => {
            closeModal('confirm-modal-overlay');
            if (modal._onCancel) modal._onCancel();
        });
        document.getElementById('confirm-modal-confirm').addEventListener('click', () => {
            closeModal('confirm-modal-overlay');
            if (modal._onConfirm) modal._onConfirm();
        });
    }
    modal._onConfirm = onConfirm;
    modal._onCancel = onCancel;
    document.getElementById('confirm-modal-message').textContent = message;
    openModal('confirm-modal-overlay');
}

/**
 * Handle creating a new model
 */
async function handleCreateModel() {
    const idInput = document.getElementById('new-model-id');
    const nameInput = document.getElementById('new-model-name');
    const descInput = document.getElementById('new-model-desc');
    const filenameInput = document.getElementById('new-model-filename');
    const portInput = document.getElementById('new-model-port');
    const ctxSizeInput = document.getElementById('new-model-ctxSize');
    const nParallelInput = document.getElementById('new-model-nParallel');
    const nGpuLayersInput = document.getElementById('new-model-nGpuLayers');
    const batchSizeInput = document.getElementById('new-model-batchSize');
    const deviceSelect = document.getElementById('new-model-device');
    const binaryPathInput = document.getElementById('new-model-binaryPath');
    const dedicatedInput = document.getElementById('new-model-dedicated');

    const id = idInput ? idInput.value.trim() : '';
    const name = nameInput ? nameInput.value.trim() : '';
    const filename = filenameInput ? filenameInput.value.trim() : '';

    if (!id || !name || !filename) {
        showToast('Please fill in Model ID, Name, and Filename', 'error');
        return;
    }

    const payload = {
        id,
        name,
        desc: descInput ? descInput.value.trim() : '',
        filename,
        port: portInput ? parseIntOrDefault(portInput.value, 9000) : 9000,
        ctxSize: ctxSizeInput ? parseIntOrDefault(ctxSizeInput.value, 16384) : 16384,
        nParallel: nParallelInput ? parseIntOrDefault(nParallelInput.value, 1) : 1,
        nGpuLayers: nGpuLayersInput ? parseIntOrDefault(nGpuLayersInput.value, 99) : 99,
        batchSize: batchSizeInput ? parseIntOrDefault(batchSizeInput.value, 2048) : 2048,
        devices: deviceSelect ? Array.from(deviceSelect.selectedOptions).map(o => o.value) : ['ROCm0']
    };

    if (binaryPathInput && binaryPathInput.value.trim()) {
        payload.binaryPath = binaryPathInput.value.trim();
    }
    if (dedicatedInput) {
        payload.dedicated = dedicatedInput.checked;
    }

    const btnCreate = document.getElementById('btn-create-model');
    if (btnCreate) btnCreate.disabled = true;
    try {
        const response = await apiFetch('/api/models', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload)
        });

        const result = await response.json();

        if (result.success) {
            showToast('Model created successfully!', 'success');
            closeModal('new-model-overlay');
            if (idInput) idInput.value = '';
            if (nameInput) nameInput.value = '';
            if (descInput) descInput.value = '';
            if (filenameInput) filenameInput.value = '';
            if (binaryPathInput) binaryPathInput.value = '';
            if (dedicatedInput) dedicatedInput.checked = false;
            await fetchSystemState(true);
        } else {
            showToast(result.error || result.message || 'Failed to create model', 'error');
        }
    } catch (error) {
        showToast('Error creating model: ' + error.message, 'error');
    } finally {
        if (btnCreate) btnCreate.disabled = false;
    }
}

/**
 * Handle restarting the service
 */
async function handleRestartService() {
    const btnConfirm = document.getElementById('btn-confirm-restart');
    if (btnConfirm) btnConfirm.disabled = true;
    showRestartLoader();

    try {
        const response = await apiFetch('/api/restart', { method: 'POST' });
        const result = await response.json();

        if (result.success) {
            showToast('Service restarting...', 'success');
            closeModal('restart-confirm-overlay');
            
            // Poll until server is ready
            const ready = await waitForServerToBeReady();
            
            if (ready) {
                // Server is fully ready - show success state briefly before reload
                showToast('Service restarted successfully!', 'success');
                // Keep loader visible during reload
                setTimeout(() => window.location.reload(), 1500);
            } else {
                // Timeout occurred - server might still be starting
                console.log('Health check timeout, attempting reload anyway...');
                // Keep loader visible during reload
                setTimeout(() => window.location.reload(), 2000);
            }
        } else {
            hideRestartLoader();
            showToast(result.error || result.message || 'Failed to restart service', 'error');
        }
    } catch (error) {
        hideRestartLoader();
        showToast('Error restarting service: ' + error.message, 'error');
    } finally {
        if (btnConfirm) btnConfirm.disabled = false;
    }
}

/**
 * Show loader overlay during restart
 */
function showRestartLoader() {
    // Remove existing loader if any
    const existingLoader = document.getElementById('restart-loader-overlay');
    if (existingLoader) existingLoader.remove();
    
    // Create loader overlay
    const loaderOverlay = document.createElement('div');
    loaderOverlay.id = 'restart-loader-overlay';
    loaderOverlay.className = 'modal-overlay open';
    loaderOverlay.innerHTML = `
        <div class="config-modal" style="max-width: 440px;">
            <div class="config-modal-header">
                <div class="config-modal-title">
                    <i class="fa-solid fa-arrows-spin" style="color: var(--neon-glow); animation: spin 2s linear infinite;"></i>
                    RESTARTING SERVICE
                </div>
            </div>
            <div class="config-modal-body">
                <p style="font-size: 0.9rem; color: var(--text-secondary); line-height: 1.6;">
                    Stopping all models and restarting the system service...
                </p>
                <div style="margin: 20px 0;">
                    <div class="progress-bar" style="width: 100%; height: 4px; background: rgba(255,255,255,0.1); border-radius: 2px; overflow: hidden;">
                        <div class="progress-fill" style="width: 100%; height: 100%; background: var(--neon-glow); animation: pulse 1.5s ease-in-out infinite;"></div>
                    </div>
                </div>
                <p style="font-size: 0.8rem; color: var(--text-muted); text-align: center;">
                    Please wait while the service initializes...
                </p>
            </div>
        </div>
    `;
    
    document.body.appendChild(loaderOverlay);
}

/**
 * Hide loader overlay after restart completes
 */
function hideRestartLoader() {
    const loader = document.getElementById('restart-loader-overlay');
    if (loader) {
        loader.remove();
    }
}

/**
 * Poll the server until it's back online, with a timeout
 */
async function waitForServerToBeReady(maxWaitMs = 60000, pollIntervalMs = 1000) {
    // Initial 5 second sleep to allow server to start shutting down
    console.log('Waiting 5 seconds for server to begin restart...');
    await new Promise(resolve => setTimeout(resolve, 5000));
    
    const startTime = Date.now();
    
    while (Date.now() - startTime < maxWaitMs) {
        try {
            const response = await fetch('/api/health', { method: 'GET', cache: 'no-store' });
            if (response.ok) {
                const data = await response.json();
                if (data.status === 'ok') {
                    console.log('Server is ready!');
                    return true;
                }
            } else if (response.status === 503) {
                // Server still starting up, continue polling
                console.log('Server is starting up...');
            }
        } catch (e) {
            // Server not ready yet, continue polling
        }
        
        // Wait before next poll
        await new Promise(resolve => setTimeout(resolve, pollIntervalMs));
    }
    
    console.warn('Server still not ready after timeout, proceeding anyway...');
    return false;
}

/**
 * Handle starting all models
 */
async function handleStartAll() {
    showConfirmModal('Start all stopped models?', async () => {
        try {
            const response = await apiFetch('/api/start_all', { method: 'POST' });
            const result = await response.json();

            if (result.success) {
                showToast(result.message || 'All models starting...', 'success');
                await fetchSystemState(true);
            } else {
                showToast(result.error || result.message || 'Failed to start all models', 'error');
            }
        } catch (error) {
            showToast('Error starting models: ' + error.message, 'error');
        }
    });
}

/**
 * Handle stopping all models
 */
async function handleStopAll() {
    showConfirmModal('Stop all running models?', async () => {
        try {
            const response = await apiFetch('/api/stop_all', { method: 'POST' });
            const result = await response.json();

            if (result.success) {
                showToast(result.message || 'All models stopping...', 'success');
                await fetchSystemState(true);
            } else {
                showToast(result.error || result.message || 'Failed to stop all models', 'error');
            }
        } catch (error) {
            showToast('Error stopping models: ' + error.message, 'error');
        }
    });
}

/**
 * Open the model config modal
 */
async function openModelConfigModal() {
    // This function is triggered if a config button exists
    // The model-specific config is opened via model cards
    showToast('Use the config button on individual model cards', 'info');
}

/**
 * Open a model's config overlay
 */
async function openModelEditConfig(modelId) {
    const model = appState.models.find(m => m.id === modelId);
    if (!model) return;

    // Populate the config modal with model data
    document.getElementById('config-model-id').value = model.id;
    document.getElementById('config-name').value = model.name || '';
    document.getElementById('config-desc').value = model.desc || '';
    document.getElementById('config-ctxSize').value = model.ctxSize ?? 16384;
    document.getElementById('config-nParallel').value = model.nParallel ?? 1;
    document.getElementById('config-batchSize').value = model.batchSize ?? 2048;
    document.getElementById('config-nGpuLayers').value = model.nGpuLayers ?? 99;
    document.getElementById('config-threads').value = model.threads ?? 0;
    document.getElementById('config-port').value = model.port ?? 9000;
    document.getElementById('config-temperature').value = model.temperature ?? 0.7;
    document.getElementById('config-maxTokens').value = model.maxTokens ?? 4096;
    document.getElementById('config-topP').value = model.topP ?? 0.9;
    document.getElementById('config-extraArgs').value = (model.extraArgs || []).join(' ');
    const binInput = document.getElementById('config-binaryPath');
    if (binInput) binInput.value = model.binaryPath || '';
    const dedInput = document.getElementById('config-dedicated');
    if (dedInput) dedInput.checked = !!model.dedicated;

    // Set device selections (always reset previous selections)
    const deviceSelect = document.getElementById('config-device');
    if (deviceSelect) {
        const selectedSet = new Set(Array.isArray(model.devices) ? model.devices : []);
        const options = deviceSelect.options;
        for (let i = 0; i < options.length; i++) {
            options[i].selected = selectedSet.has(options[i].value);
        }
    }

    // Wire up delete button in modal
    const btnDeleteModal = document.getElementById('btn-delete-model-modal');
    if (btnDeleteModal) {
        btnDeleteModal.onclick = () => {
            closeModal('model-config-overlay');
            promptRemoveModel(model.id, model.name || model.id, model.filename || '');
        };
    }

    openModal('model-config-overlay');
}

/**
 * Handle saving model config
 */
async function handleSaveConfig() {
    const modelId = document.getElementById('config-model-id').value;
    if (!modelId) {
        showToast('No model ID found', 'error');
        return;
    }

    const configData = {
        id: modelId,
        name: document.getElementById('config-name').value,
        desc: document.getElementById('config-desc').value,
        ctxSize: parseIntOrDefault(document.getElementById('config-ctxSize').value, 16384),
        nParallel: parseIntOrDefault(document.getElementById('config-nParallel').value, 1),
        batchSize: parseIntOrDefault(document.getElementById('config-batchSize').value, 2048),
        nGpuLayers: parseIntOrDefault(document.getElementById('config-nGpuLayers').value, 99),
        threads: parseIntOrDefault(document.getElementById('config-threads').value, 0),
        port: parseIntOrDefault(document.getElementById('config-port').value, 9000),
        temperature: parseFloatOrDefault(document.getElementById('config-temperature').value, 0.7),
        maxTokens: parseIntOrDefault(document.getElementById('config-maxTokens').value, 4096),
        topP: parseFloatOrDefault(document.getElementById('config-topP').value, 0.9),
        extraArgs: document.getElementById('config-extraArgs').value.split(' ').filter(Boolean)
    };

    const binInput = document.getElementById('config-binaryPath');
    if (binInput) {
        configData.binaryPath = binInput.value.trim();
    }
    const dedInput = document.getElementById('config-dedicated');
    if (dedInput) {
        configData.dedicated = dedInput.checked;
    }

    // Get selected devices
    const deviceSelect = document.getElementById('config-device');
    if (deviceSelect) {
        configData.devices = Array.from(deviceSelect.selectedOptions).map(o => o.value);
    }

    const btnSave = document.getElementById('btn-save-config');
    if (btnSave) btnSave.disabled = true;
    try {
        const response = await apiFetch(`/api/models/${encodeURIComponent(modelId)}`, {
            method: 'PUT',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(configData)
        });

        const result = await response.json();

        if (result.success) {
            showToast('Model configuration saved!', 'success');
            closeModal('model-config-overlay');
            await fetchSystemState(true);
        } else {
            showToast(result.error || result.message || 'Failed to save configuration', 'error');
        }
    } catch (error) {
        showToast('Error saving config: ' + error.message, 'error');
    } finally {
        if (btnSave) btnSave.disabled = false;
    }
}

/**
 * Handle resetting config to defaults
 */
async function handleResetConfig() {
    const modelId = document.getElementById('config-model-id').value;
    if (!modelId) return;

    const model = appState.models.find(m => m.id === modelId);
    if (!model) return;

    // Reset to defaults
    document.getElementById('config-name').value = model.name || '';
    document.getElementById('config-desc').value = model.desc || '';
    document.getElementById('config-ctxSize').value = model.ctxSize ?? 16384;
    document.getElementById('config-nParallel').value = model.nParallel ?? 1;
    document.getElementById('config-batchSize').value = model.batchSize ?? 2048;
    document.getElementById('config-nGpuLayers').value = model.nGpuLayers ?? 99;
    document.getElementById('config-threads').value = model.threads ?? 0;
    document.getElementById('config-port').value = model.port ?? 9000;
    document.getElementById('config-temperature').value = model.temperature ?? 0.7;
    document.getElementById('config-maxTokens').value = model.maxTokens ?? 4096;
    document.getElementById('config-topP').value = model.topP ?? 0.9;
    document.getElementById('config-extraArgs').value = (model.extraArgs || []).join(' ');

    const binInputReset = document.getElementById('config-binaryPath');
    if (binInputReset) binInputReset.value = model.binaryPath || '';
    const dedInputReset = document.getElementById('config-dedicated');
    if (dedInputReset) dedInputReset.checked = !!model.dedicated;

    const deviceSelect = document.getElementById('config-device');
    if (deviceSelect && model.devices) {
        const options = deviceSelect.options;
        for (let i = 0; i < options.length; i++) {
            options[i].selected = model.devices.includes(options[i].value);
        }
    }

    showToast('Config reset to model defaults', 'success');
}

/**
 * Show toast notification
 */
function showToast(message, type = 'info') {
    let container = document.getElementById('toast-container');
    if (!container) {
        container = document.createElement('div');
        container.id = 'toast-container';
        container.className = 'toast-container';
        document.body.appendChild(container);
    } else if (!container.classList.contains('toast-container')) {
        container.classList.add('toast-container');
    }

    const toast = document.createElement('div');
    toast.className = `toast ${type} toast-${type} animate-progress`;
    const iconEl = document.createElement('i');
    iconEl.className = `fa-solid toast-icon ${type === 'success' ? 'fa-check-circle' : type === 'error' ? 'fa-exclamation-circle' : 'fa-info-circle'}`;
    const msgEl = document.createElement('span');
    msgEl.className = 'toast-message';
    msgEl.textContent = message == null ? '' : String(message);
    const closeBtn = document.createElement('button');
    closeBtn.className = 'toast-close';
    closeBtn.setAttribute('aria-label', 'Close notification');
    closeBtn.innerHTML = '<i class="fa-solid fa-xmark"></i>';
    toast.appendChild(iconEl);
    toast.appendChild(msgEl);
    toast.appendChild(closeBtn);
    container.appendChild(toast);

    requestAnimationFrame(() => {
        toast.classList.add('show');
    });

    const dismiss = () => {
        toast.classList.remove('show');
        setTimeout(() => toast.remove(), 300);
    };

    let removeTimeout = setTimeout(dismiss, 4000);

    closeBtn.addEventListener('click', (e) => {
        e.stopPropagation();
        clearTimeout(removeTimeout);
        dismiss();
    });

    toast.addEventListener('mouseenter', () => {
        clearTimeout(removeTimeout);
        toast.style.setProperty('--animation-paused', 'true');
        toast.classList.remove('animate-progress');
        toast.classList.add('pause-progress');
    });

    toast.addEventListener('mouseleave', () => {
        toast.style.removeProperty('--animation-paused');
        toast.classList.remove('pause-progress');
        toast.classList.add('animate-progress');
        removeTimeout = setTimeout(dismiss, 2500);
    });
}

function updateClock() {
    const clockNode = document.getElementById('system-time');
    const now = new Date();
    clockNode.textContent = now.toTimeString().split(' ')[0];
}

// ─── WebSocket Telemetry Stream (with HTTP fallback) ──────────────────────

function updateWsStatusPill(state) {
    const pill = document.getElementById('ws-status-pill');
    const label = document.getElementById('ws-status-label');
    if (!pill || !label) return;
    pill.classList.remove('ws-live', 'ws-fallback', 'ws-connecting');
    if (state === 'live') {
        pill.classList.add('ws-live');
        label.textContent = 'LIVE (WS)';
        pill.title = 'Connected to real-time WebSocket telemetry stream';
    } else if (state === 'fallback') {
        pill.classList.add('ws-fallback');
        label.textContent = 'POLLING';
        pill.title = 'WebSocket unavailable — falling back to 2s HTTP polling (reconnecting...)';
    } else {
        pill.classList.add('ws-connecting');
        label.textContent = 'CONNECTING';
        pill.title = 'Connecting to WebSocket telemetry stream...';
    }
}

function buildTelemetryWsUrl(wsPort) {
    const proto = (typeof window !== 'undefined' && window.location && window.location.protocol === 'https:') ? 'wss:' : 'ws:';
    const host = (typeof window !== 'undefined' && window.location && window.location.hostname) ? window.location.hostname : 'localhost';
    const port = wsPort || 28002;
    const base = `${proto}//${host}:${port}`;
    const apiKey = getStoredApiKey();
    return apiKey ? `${base}?token=${encodeURIComponent(apiKey)}` : base;
}

function startHttpFallbackPolling() {
    if (appState.httpPollIntervalId) return;
    appState.httpPollIntervalId = setInterval(() => {
        if (!appState.wsConnected) {
            fetchSystemState(false);
        }
    }, 2000);
}

function stopHttpFallbackPolling() {
    if (appState.httpPollIntervalId) {
        clearInterval(appState.httpPollIntervalId);
        appState.httpPollIntervalId = null;
    }
}

function disconnectTelemetryWS() {
    appState.wsManualClose = true;
    if (appState.wsReconnectTimer) {
        clearTimeout(appState.wsReconnectTimer);
        appState.wsReconnectTimer = null;
    }
    if (appState.ws) {
        try {
            appState.ws.close();
        } catch (e) { /* ignore */ }
        appState.ws = null;
    }
    appState.wsConnected = false;
}

function connectTelemetryWS() {
    if (typeof WebSocket === 'undefined') {
        updateWsStatusPill('fallback');
        startHttpFallbackPolling();
        return;
    }
    appState.wsManualClose = false;
    if (appState.wsReconnectTimer) {
        clearTimeout(appState.wsReconnectTimer);
        appState.wsReconnectTimer = null;
    }
    if (appState.ws && (appState.ws.readyState === WebSocket.OPEN || appState.ws.readyState === WebSocket.CONNECTING)) {
        return;
    }

    updateWsStatusPill(appState.httpPollIntervalId ? 'fallback' : 'connecting');
    const url = buildTelemetryWsUrl(appState.wsPort);
    let ws;
    try {
        ws = new WebSocket(url);
    } catch (e) {
        updateWsStatusPill('fallback');
        startHttpFallbackPolling();
        return;
    }
    appState.ws = ws;

    ws.addEventListener('open', () => {
        if (appState.ws !== ws) return;
        appState.wsConnected = true;
        appState.wsReconnectDelay = 2000;
        stopHttpFallbackPolling();
        updateWsStatusPill('live');
    });

    ws.addEventListener('message', (event) => {
        if (appState.ws !== ws) return;
        let msg;
        try {
            msg = JSON.parse(event.data);
        } catch (e) {
            return;
        }
        if (!msg || typeof msg !== 'object') return;

        if (msg.type === 'telemetry') {
            applySystemSnapshot({
                models: msg.status && Array.isArray(msg.status.models) ? msg.status.models : undefined,
                host: msg.host,
                gpus: msg.gpu,
                mode: msg.status ? msg.status.mode : undefined,
            }, false);
        } else if (msg.type === 'state') {
            if (msg.reason === 'idle_unload' && Array.isArray(msg.unloaded) && msg.unloaded.length > 0) {
                showToast(`Idle unload: ${msg.unloaded.join(', ')}`, 'info');
            }
            fetchSystemState(false);
        } else if (msg.type === 'benchmark') {
            if (msg.status === 'complete' && msg.result && msg.model) {
                const target = appState.models.find(m => m.id === msg.model);
                if (target) {
                    target.lastBenchmark = msg.result;
                    updateModelCardDOM(target);
                }
                if (appState.activeBenchmarkModel === msg.model) {
                    renderBenchmarkMetrics(msg.result);
                    loadBenchmarkHistory(msg.model);
                }
            }
        }
    });

    ws.addEventListener('close', (event) => {
        if (appState.ws === ws) {
            appState.ws = null;
        }
        appState.wsConnected = false;
        if (appState.wsManualClose) return;

        if (event && event.code === 4401) {
            updateWsStatusPill('fallback');
            if (!appState.authModalOpen) {
                appState.authModalOpen = true;
                openModal('api-key-overlay');
                const input = document.getElementById('api-key-input');
                if (input) input.focus();
            }
            return;
        }

        updateWsStatusPill('fallback');
        startHttpFallbackPolling();
        const delay = appState.wsReconnectDelay;
        appState.wsReconnectDelay = Math.min(appState.wsReconnectDelay * 2, 30000);
        appState.wsReconnectTimer = setTimeout(() => {
            appState.wsReconnectTimer = null;
            connectTelemetryWS();
        }, delay);
    });

    ws.addEventListener('error', () => {
        // close event will handle fallback & reconnect
    });
}

function applySystemSnapshot({ models, host, gpus, mode }, forceRender = false) {
    if (Array.isArray(models)) appState.models = models;
    if (host && typeof host === 'object') appState.host = host;
    if (gpus && typeof gpus === 'object') appState.gpus = gpus;
    if (mode) {
        appState.serverMode = mode;
        syncModeToggleUI(mode);
    }
    renderDashboard(forceRender);
    updateChatModelDropdown();
    appState.isInitialized = true;
}

// REST API calls
async function fetchSystemState(forceRender = false) {
    if (!forceRender && appState.fetchInFlight) return;
    const seq = ++appState.fetchSeq;
    appState.fetchInFlight = true;
    try {
        const statusRes = await apiFetch('/api/status');
        if (!statusRes.ok) throw new Error(`API server returned ${statusRes.status}`);
        const statusData = await statusRes.json();

        let gpuData = null;
        try {
            const gpuRes = await apiFetch('/api/gpu');
            if (gpuRes.ok) gpuData = await gpuRes.json();
        } catch (e) { /* keep existing */ }

        let serverMode = statusData.mode || appState.serverMode;
        try {
            const configRes = await apiFetch('/api/config');
            if (configRes.ok) {
                const configData = await configRes.json();
                serverMode = configData.mode || serverMode;
                if (configData.wsPort) appState.wsPort = configData.wsPort;
            }
        } catch (e) { /* keep existing */ }

        if (seq !== appState.fetchSeq) return;

        applySystemSnapshot({
            models: Array.isArray(statusData.models) ? statusData.models : [],
            host: statusData.host || {},
            gpus: gpuData || appState.gpus,
            mode: serverMode,
        }, forceRender);
    } catch (err) {
        console.error('Failed to sync system status:', err);
    } finally {
        if (seq === appState.fetchSeq) {
            appState.fetchInFlight = false;
        }
    }
}

function renderDashboard(forceRender = false) {
    // 1. CPU Tile (telemetry grid)
    updateCpuTile(appState.host);

    // 1b. RAM Tile (telemetry grid)
    updateRamTile(appState.host);

    // 2. Host Stats (guarded: elements may not exist in all layouts)
    const _hostCpu = document.getElementById('host-cpu');
    if (_hostCpu) _hostCpu.textContent = appState.host.cpu_load ? appState.host.cpu_load.toFixed(2) : '0.00';
    const _hostRam = document.getElementById('host-ram');
    if (_hostRam) _hostRam.textContent = appState.host.mem_pct ? appState.host.mem_pct + '%' : '0%';
    const _hostRamBar = document.getElementById('host-ram-bar');
    if (_hostRamBar) _hostRamBar.style.width = appState.host.mem_pct ? appState.host.mem_pct + '%' : '0%';

    // 3. GPU Telemetry — dynamic tiles
    renderGpuTiles(appState.gpus);

    // 4. Unified Grid List (render real status immediately on forceRender, sync additions/removals incrementally)
    const grid = document.getElementById('models-grid');
    if (!grid) return;

    if (forceRender || !appState.isInitialized || grid.children.length === 0) {
        grid.innerHTML = '';
        appState.models.forEach(model => {
            const card = createModelCardDOM(model);
            grid.appendChild(card);
            updateModelCardDOM(model);
        });
    } else {
        const currentIds = new Set(appState.models.map(m => m.id));
        Array.from(grid.children).forEach(el => {
            const id = el.dataset.modelId || (el.id.startsWith('card-') ? el.id.slice(5) : null);
            if (id && !currentIds.has(id)) {
                el.remove();
            }
        });
        appState.models.forEach(model => {
            if (!document.getElementById(`card-${model.id}`)) {
                const card = createModelCardDOM(model);
                grid.appendChild(card);
            }
            updateModelCardDOM(model);
        });
    }

    // Keep the search/filter toolbar in sync with the new grid state
    applyModelFilter();
}

function updateCpuTile(host) {
    if (!host || Object.keys(host).length === 0) return;

    // CPU load gauge (displayed as average load mapped to 0-100% scale, capped at cpu_count)
    const cpuValue = document.getElementById('cpu-value');
    const cpuLoadavg = document.getElementById('cpu-loadavg');
    const cpuCores = document.getElementById('cpu-cores');
    const cpuTemp = document.getElementById('cpu-temp');
    const cpuGaugeProgress = document.getElementById('cpu-gauge-progress');
    const cpuModel = document.getElementById('cpu-model');

    if (cpuValue) {
        const load = host.cpu_load || 0;
        const cpuCount = host.cpu_count || 1;
        // Load average mapped to percentage of total capacity
        const loadPct = Math.min(100, (load / cpuCount) * 100);
        cpuValue.textContent = loadPct.toFixed(0);

        // Update gauge arc (--pct 0-100 drives the 270° SVG arc length)
        if (cpuGaugeProgress) {
            cpuGaugeProgress.style.setProperty('--pct', loadPct);
        }
    }

    if (cpuLoadavg) {
        const avg1 = host.load_avg_1m || 0;
        const avg5 = host.load_avg_5m || 0;
        const avg15 = host.load_avg_15m || 0;
        cpuLoadavg.textContent = `${avg1.toFixed(2)}, ${avg5.toFixed(2)}, ${avg15.toFixed(2)}`;
    }

    if (cpuCores) {
        cpuCores.textContent = host.cpu_count || '--';
    }

    if (cpuTemp) {
        const temp = host.cpu_temp;
        if (temp !== undefined && temp !== null && temp > 0) {
            cpuTemp.textContent = `${temp.toFixed(0)}°C`;
        } else {
            cpuTemp.textContent = '--°C';
        }
    }

    // Update CPU model name from host
    if (host.cpu_model) {
        if (cpuModel) cpuModel.textContent = host.cpu_model;
        const cpuModelSubtitle = document.getElementById('cpu-model-subtitle');
        if (cpuModelSubtitle) cpuModelSubtitle.textContent = host.cpu_model;
    }
}

function updateRamTile(host) {
    if (!host || Object.keys(host).length === 0) return;

    const ramValue = document.getElementById('ram-value');
    const ramGaugeProgress = document.getElementById('ram-gauge-progress');
    const ramBar = document.getElementById('ram-bar');
    const ramUsed = document.getElementById('ram-used');
    const ramCached = document.getElementById('ram-cached');
    const ramSwap = document.getElementById('ram-swap');

    const memPct = host.mem_pct || 0;
    const memUsed = host.mem_used || 0;  // MiB
    const memTotal = host.mem_total || 0;  // MiB
    const memCached = host.mem_cached || 0;  // MiB
    const swapUsed = host.swap_used || 0;  // MiB

    // Gauge value (percentage)
    if (ramValue) ramValue.textContent = memPct.toFixed(1);

    // Gauge arc (--pct 0-100 drives the 270° SVG arc length)
    if (ramGaugeProgress) {
        ramGaugeProgress.style.setProperty('--pct', memPct);
    }

    // Used bar
    if (ramBar) ramBar.style.width = `${memPct}%`;

    // Used text: "X.X / Y.Y GB"
    if (ramUsed) {
        ramUsed.textContent = `${(memUsed / 1024).toFixed(1)} / ${(memTotal / 1024).toFixed(1)} GB`;
    }

    // Cached text
    if (ramCached) {
        ramCached.textContent = `${(memCached / 1024).toFixed(1)} GB`;
    }

    // Swap text
    if (ramSwap) {
        ramSwap.textContent = swapUsed > 0 ? `${(swapUsed / 1024).toFixed(1)} GB` : '0.0 GB';
    }
}

/**
 * Render GPU tiles dynamically based on what /api/gpu returns.
 * Server returns { nvidia: data|null, amd: data|null } where each has:
 *   { name, temp, util, mem_used, mem_total, power }
 * Only renders tiles for detected GPUs (up to 3 for consumers).
 */
let _gpuTileKeys = []; // track which gpu tiles exist for incremental update

function renderGpuTiles(gpus) {
    if (!gpus) return;

    const grid = document.getElementById('telemetry-grid');
    if (!grid) return;

    // Build list of detected GPUs: { key, brand, data }
    const detected = [];
    if (gpus.nvidia) detected.push({ key: 'nvidia', brand: 'nvidia', data: gpus.nvidia });
    if (gpus.amd) detected.push({ key: 'amd', brand: 'amd', data: gpus.amd });

    // Cap at 3 GPUs for consumer setups
    const gpusToShow = detected.slice(0, 3);
    const currentKeys = gpusToShow.map(g => g.key);

    // Remove tiles for GPUs no longer detected
    const existingTileIds = Array.from(grid.querySelectorAll('.gpu-tile')).map(el => el.id);
    for (const tileId of existingTileIds) {
        const tileKey = tileId.replace('tile-gpu-', '');
        if (!_gpuTileKeys.includes(tileKey) || !currentKeys.includes(tileKey)) {
            if (!_gpuTileKeys.includes(tileKey)) {
                // never tracked, shouldn't happen
            } else if (!currentKeys.includes(tileKey)) {
                document.getElementById(tileId)?.remove();
            }
        }
    }

    // Build or update tiles
    for (const gpu of gpusToShow) {
        let tile = document.getElementById(`tile-gpu-${gpu.key}`);
        if (!tile) {
            tile = document.createElement('div');
            tile.id = `tile-gpu-${gpu.key}`;
            tile.className = `telemetry-tile ${gpu.brand}-tile gpu-tile`;
            _gpuTileKeys.push(gpu.key);
            grid.appendChild(tile);
        }
        updateSingleGpuTile(tile, gpu);
    }

    _gpuTileKeys = currentKeys;
}

function updateSingleGpuTile(tile, gpu) {
    const { brand, data } = gpu;
    const isNvidia = brand === 'nvidia';

    // Find running model on this GPU
    const runningModel = appState.models.find(m => {
        if (m.status !== 'running') return false;
        const gpuUpper = (m.gpu || '').toUpperCase();
        if (isNvidia) return gpuUpper.includes('NVIDIA') || gpuUpper.includes('CUDA');
        return gpuUpper.includes('AMD') || gpuUpper.includes('ROCM');
    });

    const gpuName = data.name || (isNvidia ? 'NVIDIA GPU' : 'AMD GPU');
    // Trim brand prefixes for cleaner display
    const cleanName = gpuName.replace(/^NVIDIA\s*/i, '').replace(/^GeForce\s*/i, '').replace(/^AMD\s*/i, '').replace(/^Radeon\s*/i, '').trim();
    const shortName = cleanName.length > 20 ? cleanName.substring(0, 20) + '…' : cleanName;
    const util = data.util || 0;
    const temp = data.temp || 0;
    const tempPct = Math.min(100, (temp / 90) * 100);
    const memUsed = data.mem_used || 0;
    const memTotal = data.mem_total || 0;
    const vramPct = memTotal > 0 ? (memUsed / memTotal) * 100 : 0;
    const power = data.power || 0;

    const neonVar = isNvidia ? 'var(--nvidia-neon)' : 'var(--amd-neon)';
    const glowVar = isNvidia ? 'var(--nvidia-glow)' : 'var(--amd-glow)';
    const brandLabel = isNvidia ? 'NVIDIA' : 'AMD';

    const statusColor = runningModel ? neonVar : 'var(--text-muted)';
    const statusText = runningModel ? runningModel.name.toUpperCase() : 'STANDBY';

    tile.className = `telemetry-tile ${brand}-tile gpu-tile`;
    tile.innerHTML = `
        <div class="tile-header">
            <div class="tile-label">
                <div class="tile-icon"><i class="fa-solid fa-microchip" style="${isNvidia ? 'color: var(--nvidia-neon)' : ''}"></i></div>
                <span class="tile-title">${brandLabel}</span>
            </div>
            <span class="tile-badge" style="color: ${statusColor}; border-color: ${runningModel ? (isNvidia ? 'rgba(118,185,0,0.3)' : 'rgba(0,243,255,0.3)') : 'var(--glass-border)'};">${escapeHtml(statusText)}</span>
        </div>
        <div class="tile-body">
            <div class="circular-gauge">
                <div class="gauge-ring"></div>
                <div class="gauge-ring-progress" style="--pct: ${Math.min(100, Math.max(0, util))}"><svg viewBox="0 0 100 100" aria-hidden="true"><path d="M 21.716 78.284 A 40 40 0 1 1 78.284 78.284" pathLength="100"></path></svg></div>
                <div class="gauge-center">
                    <span class="gauge-value">${util.toFixed(0)}</span>
                    <span class="gauge-unit">UTIL</span>
                    <span class="gauge-subtitle">${escapeHtml(shortName)}</span>
                </div>
            </div>
            <div class="tile-details">
                <div class="detail-bar-row">
                    <span class="detail-label">TEMP</span>
                    <div class="detail-bar-bg">
                        <div class="detail-bar-fill temp-bar-fill" style="width: ${tempPct}%"></div>
                    </div>
                    <span class="detail-bar-value">${temp > 0 ? temp.toFixed(0) + '°C' : '--°C'}</span>
                </div>
                <div class="detail-bar-row">
                    <span class="detail-label">VRAM</span>
                    <div class="detail-bar-bg">
                        <div class="detail-bar-fill vram-bar-fill" style="width: ${vramPct}%"></div>
                    </div>
                    <span class="detail-bar-value">${(memUsed / 1024).toFixed(1)} / ${(memTotal / 1024).toFixed(1)} GB</span>
                </div>
                <div class="detail-bar-row">
                    <span class="detail-label">POWER</span>
                    <span class="detail-bar-value">${power > 0 ? power.toFixed(1) + ' W' : '-- W'}</span>
                </div>
            </div>
        </div>
    `;
}

function updateGpuCard(prefix, gpuData) {
    const activeText = document.getElementById(`${prefix}-active`);
    const tempText = document.getElementById(`${prefix}-temp`);
    const tempFill = document.getElementById(`${prefix}-temp-bar`);
    const loadText = document.getElementById(`${prefix}-load`);
    const loadFill = document.getElementById(`${prefix}-load-fill`);
    const vramText = document.getElementById(`${prefix}-vram-text`);
    const vramBar = document.getElementById(`${prefix}-vram-bar`);
    const powerText = document.getElementById(`${prefix}-power`);

    // Find running model on this GPU (case-insensitive matching)
    const runningModel = appState.models.find(m => {
        if (m.status !== 'running') return false;
        const gpuUpper = (m.gpu || '').toUpperCase();
        if (prefix === 'nvidia') return gpuUpper.includes('NVIDIA') || gpuUpper.includes('CUDA') || gpuUpper.includes('GPU');
        if (prefix === 'amd') return gpuUpper.includes('AMD') || gpuUpper.includes('ROCM') || gpuUpper.includes('GPU');
        return false;
    });
    if (activeText) {
        if (runningModel) {
            activeText.textContent = runningModel.name.toUpperCase();
            activeText.style.color = prefix === 'nvidia' ? 'var(--nvidia-neon)' : 'var(--amd-neon)';
            activeText.style.borderColor = prefix === 'nvidia' ? 'rgba(118, 185, 0, 0.3)' : 'rgba(0, 243, 255, 0.3)';
        } else {
            activeText.textContent = 'INACTIVE';
            activeText.style.color = 'var(--text-muted)';
            activeText.style.borderColor = 'var(--glass-border)';
        }
    }

    if (gpuData) {
        // Temp (max expected 100C)
        const temp = gpuData.temp || 0;
        if (tempText) tempText.textContent = temp.toFixed(0);
        const tempPct = Math.min(100, (temp / 90) * 100); // 90C as full scale
        if (tempFill) tempFill.style.strokeDashoffset = GAUGE_CIRCUMFERENCE - (GAUGE_CIRCUMFERENCE * tempPct) / 100;

        // Load (util)
        const load = gpuData.util || 0;
        if (loadText) loadText.textContent = load.toFixed(0);
        if (loadFill) loadFill.style.strokeDashoffset = GAUGE_CIRCUMFERENCE - (GAUGE_CIRCUMFERENCE * load) / 100;

        // VRAM
        const used = gpuData.mem_used || 0;
        const total = gpuData.mem_total || 0;
        if (vramText) vramText.textContent = `${used.toLocaleString()} / ${total.toLocaleString()} MiB`;
        const vramPct = total > 0 ? (used / total) * 100 : 0;
        if (vramBar) vramBar.style.width = `${vramPct}%`;

        // Update VRAM text (use text element if exists, otherwise use bar element)
        const vramTextEl = document.getElementById(`${prefix}-vram`) || vramText;
        if (vramTextEl) {
            vramTextEl.textContent = `${(used/1024).toFixed(1)} / ${(total/1024).toFixed(1)} GB`;
        }

        // Power
        if (powerText) powerText.textContent = gpuData.power ? `${gpuData.power.toFixed(1)} W` : 'N/A';
    } else {
        if (tempText) tempText.textContent = '--°C';
        if (tempFill) tempFill.style.width = '0%';
        if (loadText) loadText.textContent = '--';
        if (loadFill) loadFill.style.strokeDashoffset = GAUGE_CIRCUMFERENCE;
        const vramTextEl = document.getElementById(`${prefix}-vram`);
        if (vramTextEl) vramTextEl.textContent = '0.0 / 0.0 GB';
        if (vramBar) vramBar.style.width = '0%';
        if (powerText) powerText.textContent = '-- W';
    }
}

function formatTokensShort(n) {
    if (typeof n !== 'number' || isNaN(n) || n === 0) return '0';
    if (n >= 1048576) return (n / 1048576).toFixed(1) + 'M';
    if (n >= 1024) return (n / 1024).toFixed(1) + 'k';
    return n.toString();
}

function createModelCardDOM(model) {
    const safeId = escapeHtml(model.id);
    const effPort = model.effectivePort || model.port;
    const card = document.createElement('div');
    card.id = `card-${model.id}`;
    card.dataset.modelId = model.id;

    // Determine card layout and classes (case-insensitive)
    const isDualGpu = (model.gpu || '').toLowerCase().includes('dual') || (model.gpu || '').toLowerCase().includes('nvidia');
    card.className = `model-card ${isDualGpu ? 'dual-group-card' : 'amd-group-card'}`;

    // Resolve hardware badge dynamically (shared with the toolbar filter chips)
    let hwLabel = 'CPU (Host)';
    let hwClass = 'cpu-hw';
    let hwIcon = 'fa-solid fa-microchip';

    const engineKeys = getModelEngineKeys(model);
    const gpuStr = (model.gpu || '').toLowerCase();

    if (engineKeys.rocm && engineKeys.cuda) {
        hwLabel = 'Dual GPU (ROCm+Vulkan)';
        hwClass = 'dual-hw';
        hwIcon = 'fa-solid fa-layer-group';
    } else if (engineKeys.cuda) {
        hwLabel = model.gpu || 'NVIDIA CUDA';
        hwClass = 'nvidia-hw';
        hwIcon = 'fa-solid fa-microchip';
    } else if (engineKeys.rocm) {
        hwLabel = model.gpu || 'AMD ROCm';
        hwClass = 'amd-hw';
        hwIcon = 'fa-solid fa-microchip';
    } else if (engineKeys.metal) {
        hwLabel = 'Apple Metal';
        hwClass = 'metal-hw';
        hwIcon = 'fa-brands fa-apple';
    } else if (model.gpu) {
        hwLabel = model.gpu;
        hwClass = gpuStr.includes('nvidia') || gpuStr.includes('cuda') ? 'nvidia-hw' : 'amd-hw';
        hwIcon = 'fa-solid fa-microchip';
    }

    // Construct accurate display command from actual model config
    const binary = model.binaryPath || "llama-server";
    const deviceStr = (Array.isArray(model.devices) && model.devices.length > 0)
        ? model.devices.join(',')
        : 'CPU0';
    const modelArg = `~/models/${model.filename || ''}`;
    const mmprojArg = model.mmproj ? ` \\\n  --mmproj ~/models/${model.mmproj}` : '';
    const nglVal = model.nGpuLayers ?? 99;
    const ctxVal = model.ctxSize ?? 16384;
    const npVal = model.nParallel ?? 1;
    let extraArgsStr = `-ngl ${nglVal} --ctx-size ${ctxVal} -np ${npVal}`;
    if (model.extraArgs && model.extraArgs.length > 0) {
        extraArgsStr += ` \\\n  ${model.extraArgs.join(' ')}`;
    }
    const displayCmd = `${binary} \\\n  --model ${modelArg}${mmprojArg} \\\n  --device ${deviceStr} \\\n  ${extraArgsStr} \\\n  --port ${effPort}`;

    const ctxBadge = model.ctxSize ? `<span class="meta-badge ctx-badge" title="Context Size"><i class="fa-solid fa-brain"></i> ${Math.round(model.ctxSize >= 1024 ? model.ctxSize / 1024 : model.ctxSize)}${model.ctxSize >= 1024 ? 'k' : ''} ctx</span>` : '';

    card.innerHTML = `
        <div class="model-card-header">
            <div class="model-name-wrapper">
                <span class="model-name">${escapeHtml(model.name)}</span>
                <div class="model-id-endpoint-row">
                    <span class="model-id-badge" title="Click to copy Model ID for API requests (OpenAI/v1)">
                        <i class="fa-solid fa-fingerprint"></i> <span class="id-text">${safeId}</span> <i class="fa-regular fa-copy copy-icon"></i>
                    </span>
                    <span class="model-endpoint-badge" title="Click to copy endpoint URL">
                        <i class="fa-solid fa-link"></i> <span class="endpoint-text">${escapeHtml(model.endpoint)}</span>
                    </span>
                </div>
            </div>
            <span class="model-status-pill status-stopped" id="status-${safeId}">
                <i class="fa-solid fa-circle"></i> STOPPED
            </span>
        </div>
        
        <div class="model-meta-row">
            <span class="meta-badge size-badge" title="Model VRAM Footprint"><i class="fa-solid fa-weight-hanging"></i> ${escapeHtml(model.size)}</span>
            <span class="meta-badge hw-badge ${hwClass}" title="Hardware Engine">
                <i class="${hwIcon}"></i> ${escapeHtml(hwLabel)}
            </span>
            ${ctxBadge}
            <span class="meta-badge bench-badge" id="bench-badge-${safeId}" style="display: none;" title="Latest benchmark (click for details)"></span>
        </div>
        
        <div class="model-desc">${escapeHtml(model.desc)}</div>

        <div class="model-command-inspector" id="cmdwrap-${safeId}">
            <button class="cmd-inspect-btn" type="button" aria-expanded="false">
                <i class="fa-solid fa-chevron-right cmd-chevron"></i>
                <i class="fa-solid fa-terminal"></i> INSPECT COMMAND
                <span class="cmd-port-chip">:port ${escapeHtml(effPort)}</span>
            </button>
            <div class="model-command-preview" id="cmd-${safeId}" title="Execution command" style="display: none;">
                ${escapeHtml(displayCmd)}
            </div>
        </div>

        <div class="model-process-stats" id="stats-${safeId}" style="display: none;">
            <div class="stat-box">
                <span class="stat-label">PID</span>
                <span class="stat-value" id="pid-${safeId}">--</span>
            </div>
            <div class="stat-box">
                <span class="stat-label">CPU</span>
                <span class="stat-value" id="cpu-${safeId}">--</span>
            </div>
            <div class="stat-box">
                <span class="stat-label">Memory</span>
                <span class="stat-value" id="mem-${safeId}">--</span>
            </div>
            <div class="stat-box stat-box-uptime">
                <span class="stat-label">Uptime</span>
                <span class="stat-value" id="uptime-${safeId}">00:00</span>
            </div>
        </div>

        <div class="context-bar-wrap" id="ctx-wrap-${safeId}" style="display: none;">
            <div class="context-bar-header">
                <span class="context-bar-label"><i class="fa-solid fa-brain"></i> CURRENT CONTEXT</span>
                <span class="context-bar-text" id="ctx-text-${safeId}">0 / 0 tokens (0%)</span>
            </div>
            <div class="context-bar-track">
                <div class="context-bar-fill" id="ctx-fill-${safeId}" style="width: 0%;"></div>
            </div>
        </div>

        <div class="model-card-actions">
            <div class="model-card-tools">
                <button class="btn btn-secondary btn-config" title="Edit model configuration">
                    <i class="fa-solid fa-gear"></i> CONFIG
                </button>
                <button class="btn btn-secondary btn-logs" title="View runtime logs">
                    <i class="fa-solid fa-terminal"></i> LOGS
                </button>
                <button class="btn btn-secondary btn-bench" title="Run speed & VRAM benchmark">
                    <i class="fa-solid fa-gauge-high"></i> BENCH
                </button>
                <button class="btn btn-secondary btn-delete" title="Remove model" aria-label="Remove model">
                    <i class="fa-solid fa-trash-can"></i>
                </button>
            </div>
            <div class="model-card-primary-actions">
                <button class="btn btn-secondary btn-chat" id="btn-chat-${safeId}" title="Test model in Chat Playground" style="display: none;">
                    <i class="fa-solid fa-comments"></i> CHAT
                </button>
                <button class="btn btn-start" id="btn-toggle-${safeId}">
                    <i class="fa-solid fa-play"></i> START SERVER
                </button>
            </div>
        </div>
    `;

    // Bind event listeners directly (avoids JS string-injection XSS & apostrophe SyntaxErrors)
    const idBadge = card.querySelector('.model-id-badge');
    if (idBadge) idBadge.addEventListener('click', (e) => copyModelId(e, model.id));

    const epBadge = card.querySelector('.model-endpoint-badge');
    if (epBadge) epBadge.addEventListener('click', (e) => copyEndpoint(e, model.endpoint));

    const inspectBtn = card.querySelector('.cmd-inspect-btn');
    if (inspectBtn) inspectBtn.addEventListener('click', () => toggleCommandInspector(model.id, inspectBtn));

    const cfgBtn = card.querySelector('.btn-config');
    if (cfgBtn) cfgBtn.addEventListener('click', () => openModelEditConfig(model.id));

    const logsBtn = card.querySelector('.btn-logs');
    if (logsBtn) logsBtn.addEventListener('click', () => openConsole(model.id));

    const benchBtn = card.querySelector('.btn-bench');
    if (benchBtn) benchBtn.addEventListener('click', () => openBenchmarkModal(model.id));

    const benchBadge = card.querySelector('.bench-badge');
    if (benchBadge) benchBadge.addEventListener('click', () => openBenchmarkModal(model.id));

    const chatBtn = card.querySelector('.btn-chat');
    if (chatBtn) chatBtn.addEventListener('click', () => launchPlaygroundForModel(model.id));

    const delBtn = card.querySelector('.btn-delete');
    if (delBtn) delBtn.addEventListener('click', () => promptRemoveModel(model.id, model.name || model.id, model.filename || ''));

    const toggleBtn = card.querySelector('.btn-start');
    if (toggleBtn) toggleBtn.addEventListener('click', () => toggleModel(model.id));

    return card;
}

function updateModelCardDOM(model) {
    const card = document.getElementById(`card-${model.id}`);
    if (!card) return;

    const statusPill = document.getElementById(`status-${model.id}`);
    const statsBox = document.getElementById(`stats-${model.id}`);
    const uptimeRow = document.getElementById(`uptime-row-${model.id}`);
    const cmdWrap = document.getElementById(`cmdwrap-${model.id}`);

    const pidVal = document.getElementById(`pid-${model.id}`);
    const cpuVal = document.getElementById(`cpu-${model.id}`);
    const memVal = document.getElementById(`mem-${model.id}`);
    const uptimeVal = document.getElementById(`uptime-${model.id}`);
    const ctxVal = document.getElementById(`ctx-${model.id}`);
    const ctxWrap = document.getElementById(`ctx-wrap-${model.id}`);
    const ctxText = document.getElementById(`ctx-text-${model.id}`);
    const ctxFill = document.getElementById(`ctx-fill-${model.id}`);
    const toggleBtn = document.getElementById(`btn-toggle-${model.id}`);
    const chatBtn = document.getElementById(`btn-chat-${model.id}`);

    // Update benchmark badge regardless of running/stopped state
    const benchBadge = document.getElementById(`bench-badge-${model.id}`);
    if (benchBadge) {
        const b = model.lastBenchmark;
        if (b && typeof b.decode_tps === 'number') {
            benchBadge.style.display = 'inline-flex';
            benchBadge.innerHTML = `<i class="fa-solid fa-gauge-high"></i> ${b.decode_tps.toFixed(1)} tok/s`;
            const vramGb = b.peak_vram_mib > 0 ? ` | Peak VRAM: ${(b.peak_vram_mib / 1024).toFixed(1)} GB` : '';
            benchBadge.title = `Decode: ${b.decode_tps.toFixed(1)} tok/s | Prefill: ${(b.prefill_tps || 0).toFixed(1)} tok/s | TTFT: ${(b.ttft_ms || 0).toFixed(0)} ms${vramGb} (click for details)`;
        } else {
            benchBadge.style.display = 'none';
        }
    }

    // Do not clobber in-flight DEPLOYING.../STOPPING... UI state on background polls
    if (appState.togglingModels && appState.togglingModels.has(model.id)) {
        return;
    }

    // Single port mode logic: only one model can run at a time
    const isSinglePort = appState.serverMode === 'single_port';
    const anyRunning = appState.models.some(m => m.status === 'running');
    const isRunning = model.status === 'running';
    const cmdExpanded = !!_cmdExpandedState[model.id];

    if (isRunning) {
        // Model is running (works for both single_port and multi_port modes)
        card.classList.add('running-card');
        card.classList.remove('switching-card');

        statusPill.className = 'model-status-pill status-running';
        statusPill.innerHTML = '<i class="fa-solid fa-circle-play"></i> RUNNING';

        statsBox.style.display = 'grid';
        if (uptimeRow) uptimeRow.style.display = 'flex';
        if (cmdWrap) cmdWrap.style.display = 'none';

        pidVal.textContent = model.pid;
        cpuVal.textContent = `${model.cpu}%`;
        memVal.textContent = `${model.memory}%`;
        uptimeVal.textContent = model.uptime;

        if (model.context && model.context.total > 0) {
            const used = model.context.used || 0;
            const total = model.context.total || 0;
            const pct = model.context.pct !== undefined ? model.context.pct : (total > 0 ? Number(((used / total) * 100).toFixed(1)) : 0);

            if (ctxVal) {
                ctxVal.textContent = `${formatTokensShort(used)} / ${formatTokensShort(total)}`;
                ctxVal.title = `${used.toLocaleString()} / ${total.toLocaleString()} tokens (${pct}%)`;
            }
            if (ctxWrap) ctxWrap.style.display = 'block';
            if (ctxText) {
                ctxText.textContent = `${used.toLocaleString()} / ${total.toLocaleString()} tokens (${pct}%)`;
            }
            if (ctxFill) {
                const clampedPct = Math.min(100, Math.max(0, pct));
                ctxFill.style.width = `${clampedPct}%`;
                if (clampedPct > 85) {
                    ctxFill.style.background = 'var(--rose-neon, #ff3366)';
                    ctxFill.style.boxShadow = '0 0 8px var(--rose-glow, rgba(255, 51, 102, 0.4))';
                } else if (clampedPct > 65) {
                    ctxFill.style.background = 'var(--amber-neon, #f59e0b)';
                    ctxFill.style.boxShadow = '0 0 8px var(--amber-glow, rgba(245, 158, 11, 0.4))';
                } else {
                    ctxFill.style.background = 'var(--amd-neon, #00f3ff)';
                    ctxFill.style.boxShadow = '0 0 8px var(--amd-glow, rgba(0, 243, 255, 0.4))';
                }
            }
        } else {
            if (ctxVal) ctxVal.textContent = model.ctxSize ? `${formatTokensShort(model.ctxSize)} ctx` : '--';
            if (ctxWrap) ctxWrap.style.display = 'none';
        }

        if (chatBtn) chatBtn.style.display = 'inline-flex';

        toggleBtn.className = 'btn btn-stop';
        toggleBtn.innerHTML = '<i class="fa-solid fa-stop"></i> STOP SERVER';
        toggleBtn.disabled = false;
    } else {
        // Normal stopped state (works for both single-port and multi-port)
        // In single-port mode, STOPPED models remain clickable to allow switching
        card.classList.remove('running-card');
        card.classList.remove('switching-card');

        statusPill.className = 'model-status-pill status-stopped';
        statusPill.innerHTML = '<i class="fa-solid fa-circle"></i> STOPPED';

        statsBox.style.display = 'none';
        if (uptimeRow) uptimeRow.style.display = 'none';
        if (ctxWrap) ctxWrap.style.display = 'none';

        if (cmdWrap) {
            cmdWrap.style.display = 'block';
            const cmdPreview = document.getElementById(`cmd-${model.id}`);
            const cmdBtn = cmdWrap.querySelector('.cmd-inspect-btn');
            if (cmdPreview) cmdPreview.style.display = cmdExpanded ? 'block' : 'none';
            if (cmdBtn) {
                cmdBtn.setAttribute('aria-expanded', cmdExpanded ? 'true' : 'false');
                cmdBtn.classList.toggle('expanded', cmdExpanded);
            }
        }

        if (chatBtn) chatBtn.style.display = 'none';

        toggleBtn.className = 'btn btn-start';
        toggleBtn.innerHTML = '<i class="fa-solid fa-play"></i> START SERVER';
        toggleBtn.disabled = false;
        toggleBtn.style.opacity = '1';
        toggleBtn.style.cursor = 'pointer';
    }
}

// Copy utilities

// Expanded-state for the "Inspect Command" accordions, keyed by model id.
// Kept at module scope (not on the model object) because appState.models is
// replaced with fresh objects on every poll, which would forget the choice.
const _cmdExpandedState = {};

// Toggle the collapsible "Inspect Command" accordion on a model card.
function toggleCommandInspector(modelId, btn) {
    const cmdPreview = document.getElementById(`cmd-${modelId}`);
    if (!cmdPreview) return;
    const nowExpanded = cmdPreview.style.display === 'none';
    cmdPreview.style.display = nowExpanded ? 'block' : 'none';
    _cmdExpandedState[modelId] = nowExpanded;
    if (btn) {
        btn.setAttribute('aria-expanded', nowExpanded ? 'true' : 'false');
        btn.classList.toggle('expanded', nowExpanded);
    }
}
function fallbackCopyTextToClipboard(text) {
    const textarea = document.createElement('textarea');
    textarea.value = text;
    textarea.setAttribute('readonly', '');
    textarea.setAttribute('aria-hidden', 'true');
    textarea.style.position = 'fixed';
    textarea.style.top = '-9999px';
    textarea.style.left = '-9999px';
    textarea.style.opacity = '0';

    const selection = typeof document.getSelection === 'function' ? document.getSelection() : null;
    const savedRange = selection && selection.rangeCount > 0 ? selection.getRangeAt(0) : null;

    document.body.appendChild(textarea);
    try {
        if (typeof textarea.focus === 'function') textarea.focus();
        textarea.select();
        textarea.setSelectionRange(0, textarea.value.length);
        const copied = document.execCommand('copy');
        if (!copied) {
            throw new Error('execCommand("copy") returned false');
        }
    } finally {
        if (textarea.parentNode) {
            textarea.parentNode.removeChild(textarea);
        }
        if (selection && savedRange) {
            selection.removeAllRanges();
            selection.addRange(savedRange);
        }
    }
}

function copyTextToClipboard(text) {
    if (
        typeof navigator !== 'undefined' &&
        navigator.clipboard &&
        typeof navigator.clipboard.writeText === 'function' &&
        (typeof window === 'undefined' || window.isSecureContext !== false)
    ) {
        return navigator.clipboard.writeText(text).catch(() => {
            fallbackCopyTextToClipboard(text);
        });
    }
    try {
        fallbackCopyTextToClipboard(text);
        return Promise.resolve();
    } catch (err) {
        return Promise.reject(err);
    }
}

function copyEndpoint(e, endpoint) {
    e.stopPropagation();
    const badge = e.target.closest('.model-endpoint-badge');
    if (!badge || badge.dataset.copying) return;
    copyTextToClipboard(endpoint).then(() => {
        if (badge.dataset.copying) return;
        badge.dataset.copying = 'true';
        // Simple micro glow-toast
        const oldHtml = badge.innerHTML;
        badge.innerHTML = '<i class="fa-solid fa-check" style="color: var(--status-online);"></i> COPIED!';
        setTimeout(() => {
            badge.innerHTML = oldHtml;
            delete badge.dataset.copying;
        }, 1200);
    }).catch(err => {
        console.error('Failed to copy endpoint:', err);
        if (typeof showToast === 'function') {
            showToast('Failed to copy endpoint to clipboard', 'error');
        }
    });
}

function copyModelId(e, modelId) {
    e.stopPropagation();
    const badge = e.target.closest('.model-id-badge');
    if (!badge || badge.dataset.copying) return;
    copyTextToClipboard(modelId).then(() => {
        if (badge.dataset.copying) return;
        badge.dataset.copying = 'true';
        const oldHtml = badge.innerHTML;
        badge.innerHTML = '<i class="fa-solid fa-check" style="color: var(--status-online);"></i> COPIED ID!';
        badge.classList.add('copied');
        setTimeout(() => {
            badge.innerHTML = oldHtml;
            badge.classList.remove('copied');
            delete badge.dataset.copying;
        }, 1200);
    }).catch(err => {
        console.error('Failed to copy model ID:', err);
        if (typeof showToast === 'function') {
            showToast('Failed to copy model ID to clipboard', 'error');
        }
    });
}

function launchPlaygroundForModel(modelId) {
    const drawer = document.getElementById('playground-drawer');
    if (drawer) drawer.classList.add('open');
    updateChatModelDropdown();
    const select = document.getElementById('chat-model-select');
    if (select) {
        select.value = modelId;
        handleChatModelChange();
    }
}

// Controller functions
async function toggleModel(modelId) {
    const model = appState.models.find(m => m.id === modelId);
    if (!model) return;

    // Check if another model conflicts and show confirmation modal
    if (model.status === 'stopped') {
        const isSinglePort = appState.serverMode === 'single_port';
        let conflictingModel = null;

        if (model.dedicated) {
            // Dedicated model on separate port: only conflicts if another model runs on that exact port
            conflictingModel = appState.models.find(m => 
                m.id !== modelId && m.status === 'running' && m.port === model.port
            );
        } else if (isSinglePort) {
            // Switched model in single-port mode: only conflicts with other non-dedicated running models
            conflictingModel = appState.models.find(m => 
                m.id !== modelId && m.status === 'running' && !m.dedicated
            );
        } else {
            // Multi-port mode: only conflicts if another model uses the same port
            conflictingModel = appState.models.find(m => 
                m.id !== modelId && m.status === 'running' && m.port === model.port
            );
        }

        if (conflictingModel) {
            const confirmMessage = document.getElementById('single-port-confirm-message');
            if (confirmMessage) {
                confirmMessage.innerHTML = `Starting <strong>${escapeHtml(model.name)}</strong> will stop the currently running model <strong>${escapeHtml(conflictingModel.name)}</strong>. Continue?`;
            }
            pendingModelId = modelId;
            openModal('single-port-confirm-overlay');
            return;
        }
    }

    // Direct toggle (no confirmation needed)
    executeModelToggle(modelId);
}

/**
 * Execute the actual model toggle (start/stop) after confirmation or when no confirmation needed
 */
async function executeModelToggle(modelId) {
    const model = appState.models.find(m => m.id === modelId);
    if (!model) return;
    if (appState.togglingModels.has(modelId)) return;

    const toggleBtn = document.getElementById(`btn-toggle-${modelId}`);
    const statusPill = document.getElementById(`status-${modelId}`);
    appState.togglingModels.add(modelId);

    try {
        if (model.status === 'stopped') {
            if (toggleBtn) toggleBtn.disabled = true;
            if (statusPill) {
                statusPill.className = 'model-status-pill status-loading';
                statusPill.innerHTML = '<i class="fa-solid fa-spinner fa-spin"></i> DEPLOYING...';
            }

            const res = await apiFetch('/api/start', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ model: modelId })
            });
            const data = await res.json().catch(() => ({}));

            if (!res.ok) {
                throw new Error(data.error || data.message || `Failed to start (${res.status})`);
            }

            if (Array.isArray(data.warnings) && data.warnings.length > 0) {
                showToast(data.warnings[0], 'info');
            }
            openConsole(modelId);
        } else if (model.status === 'running') {
            if (toggleBtn) toggleBtn.disabled = true;
            if (statusPill) {
                statusPill.className = 'model-status-pill status-loading';
                statusPill.innerHTML = '<i class="fa-solid fa-spinner fa-spin"></i> STOPPING...';
            }

            const res = await apiFetch('/api/stop', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ model: modelId })
            });
            const data = await res.json().catch(() => ({}));

            if (!res.ok) {
                throw new Error(data.error || data.message || `Failed to stop (${res.status})`);
            }

            model.status = 'stopped';
            if (statusPill) {
                statusPill.className = 'model-status-pill status-stopped';
                statusPill.innerHTML = '<i class="fa-solid fa-circle"></i> STOPPED';
            }
        }
    } catch (err) {
        if (statusPill) {
            statusPill.className = 'model-status-pill';
            statusPill.innerHTML = '<i class="fa-solid fa-circle-xmark"></i> FAILED';
        }
        showToast(err.message || 'Operation failed', 'error');
        console.error('Model toggle failed:', err);
    } finally {
        appState.togglingModels.delete(modelId);
        await fetchSystemState(false);
    }
}

const CONSOLE_MIN_HEIGHT = 160;
const CONSOLE_MAX_RATIO = 0.92;
const CONSOLE_STORAGE_KEY = 'llamashift_console_height';

function initConsoleResize() {
    const drawer = document.getElementById('logs-drawer');
    const handle = document.getElementById('console-resize-handle');
    const maxBtn = document.getElementById('btn-maximize-console');
    if (!drawer || !handle) return;

    let isMaximized = false;
    let savedRestoreHeight = null;

    const getMaxHeight = () => Math.max(CONSOLE_MIN_HEIGHT, Math.floor(window.innerHeight * CONSOLE_MAX_RATIO));
    const getMaximizedHeight = () => Math.min(getMaxHeight(), Math.floor(window.innerHeight * 0.88));
    const getDefaultHeight = () => Math.max(CONSOLE_MIN_HEIGHT, Math.min(getMaxHeight(), Math.floor(window.innerHeight * 0.42)));
    const clampHeight = (h) => Math.max(CONSOLE_MIN_HEIGHT, Math.min(getMaxHeight(), Math.round(h)));

    const updateMaxBtn = () => {
        if (!maxBtn) return;
        const icon = maxBtn.querySelector('i');
        if (isMaximized) {
            if (icon) icon.className = 'fa-solid fa-down-left-and-up-right-to-center';
            maxBtn.title = 'Restore logs panel height';
            maxBtn.setAttribute('aria-label', 'Restore logs panel height');
        } else {
            if (icon) icon.className = 'fa-solid fa-up-right-and-down-left-from-center';
            maxBtn.title = 'Expand logs panel';
            maxBtn.setAttribute('aria-label', 'Expand logs panel');
        }
    };

    const persistHeight = (h) => {
        try {
            localStorage.setItem(CONSOLE_STORAGE_KEY, String(h));
        } catch (e) { /* private mode */ }
    };

    const readPersistedHeight = () => {
        try {
            const raw = localStorage.getItem(CONSOLE_STORAGE_KEY);
            const parsed = raw ? parseInt(raw, 10) : NaN;
            return Number.isFinite(parsed) ? parsed : null;
        } catch (e) {
            return null;
        }
    };

    const setConsoleHeight = (h, { save = false } = {}) => {
        const clamped = clampHeight(h);
        drawer.style.setProperty('--console-height', `${clamped}px`);
        if (save) persistHeight(clamped);
        return clamped;
    };

    // Restore persisted height if available
    const initialPersisted = readPersistedHeight();
    if (initialPersisted !== null) {
        const applied = setConsoleHeight(initialPersisted);
        isMaximized = applied >= getMaximizedHeight() - 12;
        if (!isMaximized) savedRestoreHeight = applied;
    } else {
        savedRestoreHeight = getDefaultHeight();
    }
    updateMaxBtn();

    const toggleMaximize = () => {
        if (isMaximized) {
            const restore = savedRestoreHeight !== null ? savedRestoreHeight : getDefaultHeight();
            isMaximized = false;
            setConsoleHeight(restore, { save: true });
        } else {
            const current = drawer.getBoundingClientRect().height || readPersistedHeight() || getDefaultHeight();
            savedRestoreHeight = clampHeight(current);
            isMaximized = true;
            setConsoleHeight(getMaximizedHeight(), { save: false });
        }
        updateMaxBtn();
    };

    let dragging = false;
    let activePointerId = null;

    const endDrag = () => {
        if (!dragging) return;
        dragging = false;
        activePointerId = null;
        drawer.classList.remove('resizing');
        document.body.classList.remove('console-resizing');
        window.removeEventListener('pointermove', onPointerMove);
        window.removeEventListener('pointerup', onPointerUp);
        window.removeEventListener('pointercancel', onPointerUp);
        const finalHeight = clampHeight(drawer.getBoundingClientRect().height);
        setConsoleHeight(finalHeight, { save: true });
        isMaximized = finalHeight >= getMaximizedHeight() - 12;
        if (!isMaximized) savedRestoreHeight = finalHeight;
        updateMaxBtn();
    };

    const onPointerMove = (e) => {
        if (!dragging) return;
        if (activePointerId !== null && e.pointerId !== activePointerId) return;
        const newHeight = clampHeight(window.innerHeight - e.clientY);
        drawer.style.setProperty('--console-height', `${newHeight}px`);
    };

    const onPointerUp = (e) => {
        if (activePointerId !== null && e.pointerId !== activePointerId) return;
        endDrag();
    };

    handle.addEventListener('pointerdown', (e) => {
        if (e.button !== undefined && e.button !== 0) return;
        e.preventDefault();
        dragging = true;
        activePointerId = e.pointerId;
        drawer.classList.add('resizing');
        document.body.classList.add('console-resizing');
        window.addEventListener('pointermove', onPointerMove);
        window.addEventListener('pointerup', onPointerUp);
        window.addEventListener('pointercancel', onPointerUp);
    });

    handle.addEventListener('dblclick', () => {
        toggleMaximize();
    });

    handle.addEventListener('keydown', (e) => {
        const current = drawer.getBoundingClientRect().height || readPersistedHeight() || getDefaultHeight();
        let next = null;
        if (e.key === 'ArrowUp') next = current + 32;
        else if (e.key === 'ArrowDown') next = current - 32;
        else if (e.key === 'Home') next = getMaxHeight();
        else if (e.key === 'End') next = CONSOLE_MIN_HEIGHT;
        if (next !== null) {
            e.preventDefault();
            const applied = setConsoleHeight(next, { save: true });
            isMaximized = applied >= getMaximizedHeight() - 12;
            if (!isMaximized) savedRestoreHeight = applied;
            updateMaxBtn();
        }
    });

    if (maxBtn) {
        maxBtn.addEventListener('click', toggleMaximize);
    }

    window.addEventListener('resize', () => {
        const inlineVal = drawer.style.getPropertyValue('--console-height');
        if (!inlineVal) return;
        const parsed = parseInt(inlineVal, 10);
        if (!Number.isFinite(parsed)) return;
        const clamped = clampHeight(parsed);
        if (clamped !== parsed) {
            drawer.style.setProperty('--console-height', `${clamped}px`);
        }
    });
}

/**
 * Open the console/drawer for a model's logs
 */
function openConsole(modelId) {
    if (appState.logPollIntervalId) {
        clearInterval(appState.logPollIntervalId);
        appState.logPollIntervalId = null;
    }

    appState.activeLogModel = modelId;
    appState.consoleFirstLoad = true;
    const model = appState.models.find(m => m.id === modelId);

    const modelLabel = document.getElementById('current-log-model') || document.getElementById('console-model-label');
    const drawer = document.getElementById('logs-drawer');
    const content = document.getElementById('console-content');

    if (modelLabel) {
        modelLabel.textContent = model ? model.name.toUpperCase() : modelId.toUpperCase();
    }

    if (drawer) drawer.classList.add('open');
    if (content) content.textContent = 'Opening console log stream...';

    pollLogs();
    appState.logPollIntervalId = setInterval(pollLogs, 1500);
}

function closeConsole() {
    const drawer = document.getElementById('logs-drawer');
    if (drawer) drawer.classList.remove('open');

    if (appState.logPollIntervalId) {
        clearInterval(appState.logPollIntervalId);
        appState.logPollIntervalId = null;
    }
    appState.activeLogModel = null;
}

async function pollLogs() {
    const requestedModel = appState.activeLogModel;
    if (!requestedModel) return;

    try {
        const res = await apiFetch(`/api/logs?model=${encodeURIComponent(requestedModel)}&lines=150`);
        if (!res.ok) throw new Error('Log read failure');
        const data = await res.json();

        // Drop stale responses if user switched models or closed drawer mid-flight
        if (appState.activeLogModel !== requestedModel) return;

        const content = document.getElementById('console-content');
        const body = document.getElementById('console-body');
        const nearBottom = appState.consoleFirstLoad || !body || (body.scrollHeight - body.scrollTop - body.clientHeight < 48);
        if (content) content.textContent = data.logs || 'Server log is empty.';
        if (body && nearBottom) body.scrollTop = body.scrollHeight;
        appState.consoleFirstLoad = false;
    } catch (err) {
        console.error('Logs polling error:', err);
    }
}

// Chat Playground logic
function togglePlayground() {
    const drawer = document.getElementById('playground-drawer');
    drawer.classList.toggle('open');
}

function closePlayground() {
    const drawer = document.getElementById('playground-drawer');
    drawer.classList.remove('open');
}

function updateChatModelDropdown() {
    const select = document.getElementById('chat-model-select');
    const runningModels = appState.models.filter(m => m.status === 'running');

    const previousSelection = select.value;

    // Clear and keep first option
    select.innerHTML = '<option value="">-- Select Running Model --</option>';

    runningModels.forEach(m => {
        const opt = document.createElement('option');
        opt.value = m.id;
        opt.textContent = m.name;
        select.appendChild(opt);
    });

    // Restore previous selection if still running; only call handleChatModelChange when changed
    if (runningModels.some(m => m.id === previousSelection)) {
        select.value = previousSelection;
    } else if (runningModels.length > 0) {
        select.value = runningModels[0].id;
        if (appState.chatModelId !== runningModels[0].id) {
            handleChatModelChange();
        }
    } else {
        select.value = '';
        if (appState.chatModelId !== null) {
            handleChatModelChange();
        }
    }
}

function stripThinkingTags(text) {
    if (!text) return '';
    return String(text)
        .replace(/<thinking>[\s\S]*?<\/thinking>/g, '')
        .replace(/<thinking>[\s\S]*$/g, '');
}

function handleChatModelChange() {
    if (appState.chatAbortController) {
        appState.chatAbortController.abort();
        appState.chatAbortController = null;
    }

    const select = document.getElementById('chat-model-select');
    const modelId = select.value;

    const alertBox = document.getElementById('playground-alert');
    const chatInput = document.getElementById('chat-input');
    const sendBtn = document.getElementById('btn-send-chat');

    if (modelId) {
        appState.chatModelId = modelId;
        alertBox.style.display = 'none';
        chatInput.disabled = false;
        sendBtn.disabled = false;

        // Reset chat history when changing models
        appState.chatHistory = [];
        const modelData = appState.models.find(m => m.id === modelId);
        const modelName = modelData?.name || 'LLM';
        const messagesContainer = document.getElementById('chat-messages');
        messagesContainer.innerHTML = `
            <div class="chat-bubble assistant-bubble system-message">
                <div class="bubble-avatar"><i class="fa-solid fa-robot"></i></div>
                <div class="bubble-content">
                    <strong>SAFIYUWS Core Playground</strong>
                    <p>Inference pipeline connected with <strong>${escapeHtml(modelName)}</strong>. Ready for prompts.</p>
                </div>
            </div>
        `;
    } else {
        appState.chatModelId = null;
        alertBox.style.display = 'flex';
        chatInput.disabled = true;
        sendBtn.disabled = true;
        chatInput.value = '';
    }
}

async function handleSendChat() {
    const inputNode = document.getElementById('chat-input');
    const prompt = inputNode.value.trim();
    if (!prompt || !appState.chatModelId) return;

    if (appState.chatAbortController) {
        appState.chatAbortController.abort();
    }
    const controller = new AbortController();
    appState.chatAbortController = controller;
    const activeModelId = appState.chatModelId;

    inputNode.value = '';
    inputNode.disabled = true;
    document.getElementById('btn-send-chat').disabled = true;

    // 1. Add User bubble
    appendBubble('user', prompt);
    appState.chatHistory.push({ role: 'user', content: prompt });
    const historyLengthBeforeReply = appState.chatHistory.length;

    // 2. Add Assistant streaming bubble
    const assistantId = 'stream-' + Date.now();
    appendStreamingBubble(assistantId);

    const body = document.getElementById('playground-body');
    body.scrollTop = body.scrollHeight;

    const selectedModel = appState.models.find(m => m.id === activeModelId);
    if (!selectedModel) {
        appState.chatHistory.pop();
        replaceStreamingBubbleWithError(assistantId, 'Selected model is no longer active.');
        appState.chatAbortController = null;
        resetInputState();
        return;
    }

    let fullReply = '';
    let committed = false;
    const contentEl = document.getElementById(`${assistantId}-content`);

    const processLine = (line) => {
        const trimmed = line.trim();
        if (!trimmed || !trimmed.startsWith('data: ')) return false;
        const dataStr = trimmed.slice(6);
        if (dataStr === '[DONE]') return true;
        try {
            const json = JSON.parse(dataStr);
            const delta = json.choices?.[0]?.delta?.content;
            if (delta) {
                fullReply += delta;
                if (contentEl && appState.chatModelId === activeModelId) {
                    contentEl.textContent = stripThinkingTags(fullReply);
                    body.scrollTop = body.scrollHeight;
                }
            }
        } catch (e) {
            // Skip non-JSON SSE lines
        }
        return false;
    };

    try {
        // Use the same-origin gateway proxy so chat works on LAN HTTP, HTTPS, and single-port mode
        const response = await apiFetch('/v1/chat/completions', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            signal: controller.signal,
            body: JSON.stringify({
                model: selectedModel.id,
                messages: appState.chatHistory,
                temperature: selectedModel.temperature ?? 0.7,
                max_tokens: selectedModel.maxTokens ?? 4096,
                stream: true
            })
        });

        if (!response.ok) {
            let errText = `Inference fail (Code ${response.status})`;
            try {
                const errJson = await response.json();
                errText = errJson?.error?.message || errJson?.error || errText;
            } catch (e) { /* ignore */ }
            throw new Error(errText);
        }

        const reader = response.body.getReader();
        const decoder = new TextDecoder('utf-8');
        let buffer = '';

        while (true) {
            const { done, value } = await reader.read();
            if (done) break;

            buffer += decoder.decode(value, { stream: true });
            const lines = buffer.split('\n');
            buffer = lines.pop();

            for (const line of lines) {
                if (processLine(line)) {
                    committed = true;
                    break;
                }
            }
            if (committed) break;
        }

        // Process any trailing line without a newline
        if (!committed && buffer.trim()) {
            processLine(buffer);
        }

        // Commit assistant reply if still on the same model (even if stream closed without [DONE])
        if (appState.chatModelId === activeModelId && fullReply) {
            appState.chatHistory.push({
                role: 'assistant',
                content: stripThinkingTags(fullReply)
            });
        }
        const titleEl = document.getElementById(`${assistantId}-name`);
        if (titleEl) {
            titleEl.innerHTML = `<span class="chat-model-badge">${escapeHtml(selectedModel.name)}</span>`;
        }
        if (contentEl) contentEl.classList.remove('streaming');

    } catch (err) {
        if (err && err.name === 'AbortError') {
            if (contentEl) contentEl.classList.remove('streaming');
            return;
        }
        // Remove orphaned user prompt if the turn failed before any reply was committed
        if (appState.chatModelId === activeModelId && appState.chatHistory.length === historyLengthBeforeReply) {
            appState.chatHistory.pop();
        }
        console.error('Inference error:', err);
        replaceStreamingBubbleWithError(assistantId, `Failed to obtain completion.\n\n${err.message || String(err)}`);
    } finally {
        if (appState.chatAbortController === controller) {
            appState.chatAbortController = null;
        }
        if (appState.chatModelId) {
            resetInputState();
        }
        body.scrollTop = body.scrollHeight;
    }
}

function appendBubble(role, text) {
    const container = document.getElementById('chat-messages');
    const bubble = document.createElement('div');
    bubble.className = `chat-bubble ${role}-bubble`;

    const avatarIcon = role === 'user' ? 'fa-user' : 'fa-brain';
    const modelForName = appState.models.find(m => m.id === appState.chatModelId);
    const authorName = role === 'user' ? 'You' : (modelForName?.name || 'LLM');

    bubble.innerHTML = `
        <div class="bubble-avatar"><i class="fa-solid ${avatarIcon}"></i></div>
        <div class="bubble-content">
            <strong>${authorName}</strong>
            <p>${escapeHtml(text)}</p>
        </div>
    `;
    container.appendChild(bubble);
}

function appendThinkingBubble() {
    const container = document.getElementById('chat-messages');
    const bubble = document.createElement('div');
    const id = 'thinking-' + Date.now();
    bubble.id = id;
    bubble.className = 'chat-bubble assistant-bubble';

    const thinkingModel = appState.models.find(m => m.id === appState.chatModelId);
    const authorName = thinkingModel?.name || 'LLM';

    bubble.innerHTML = `
        <div class="bubble-avatar"><i class="fa-solid fa-brain"></i></div>
        <div class="bubble-content">
            <strong>${authorName} (THINKING...)</strong>
            <div class="typing-indicator">
                <span></span>
                <span></span>
                <span></span>
            </div>
        </div>
    `;
    container.appendChild(bubble);
    return id;
}

function removeBubble(id) {
    const node = document.getElementById(id);
    if (node) node.remove();
}

function appendStreamingBubble(assistantId) {
    const container = document.getElementById('chat-messages');
    const bubble = document.createElement('div');
    bubble.className = 'chat-bubble assistant-bubble';
    bubble.id = assistantId;

    const selectedModel = appState.models.find(m => m.id === appState.chatModelId);
    const modelName = selectedModel?.name || 'LLM';

    bubble.innerHTML = `
        <div class="bubble-avatar"><i class="fa-solid fa-brain"></i></div>
        <div class="bubble-content">
            <strong id="${assistantId}-name"><span class="chat-model-badge">${escapeHtml(modelName)}</span> <span class="streaming-label">(streaming...)</span></strong>
            <div id="${assistantId}-content" class="streaming"><div class="typing-indicator"><span></span><span></span><span></span></div></div>
        </div>
    `;
    container.appendChild(bubble);
    return assistantId;
}

function replaceStreamingBubbleWithError(assistantId, errorMsg) {
    const bubble = document.getElementById(assistantId);
    if (!bubble) return;
    const contentEl = document.getElementById(`${assistantId}-content`);
    const titleEl = document.getElementById(`${assistantId}-name`);

    if (contentEl) {
        contentEl.classList.remove('streaming');
        contentEl.innerHTML = `<p class="error-text">${escapeHtml(errorMsg)}</p>`;
    }
    if (titleEl) {
        titleEl.innerHTML = `<span class="chat-model-badge">${errorMsg.includes('no longer active') ? 'ERROR' : 'LLM'}</span>`;
    }
}

function resetInputState() {
    const inputNode = document.getElementById('chat-input');
    inputNode.disabled = false;
    inputNode.focus();
    document.getElementById('btn-send-chat').disabled = false;
}

function escapeHtml(text) {
    if (text === null || text === undefined) return "";
    return String(text)
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;")
        .replace(/'/g, "&#039;");
}

/**
 * Export all model configurations as JSON file
 */
async function handleExportModels() {
    try {
        const response = await apiFetch('/api/models/export');
        if (!response.ok) throw new Error('Export failed');
        
        const data = await response.json();
        if (!data.success) {
            showToast(data.error || data.message || 'Export failed', 'error');
            return;
        }

        // Wrap in { models: ... } so exported files match /api/models/import
        const modelsJson = JSON.stringify({ models: data.models }, null, 2);
        const blob = new Blob([modelsJson], { type: 'application/json' });
        const url = URL.createObjectURL(blob);
        
        const a = document.createElement('a');
        a.href = url;
        a.download = data.filename || 'llamashift-models-export.json';
        document.body.appendChild(a);
        a.click();
        document.body.removeChild(a);
        
        URL.revokeObjectURL(url);
        showToast(`Exported ${data.count} model(s) successfully!`, 'success');
    } catch (error) {
        showToast('Export failed: ' + error.message, 'error');
    }
}

/**
 * Handle file selection for import
 */
function handleImportFileSelect(event) {
    const file = event.target.files[0];
    const selectedText = document.getElementById('import-file-selected');
    
    if (file) {
        if (selectedText) {
            selectedText.textContent = `Selected: ${file.name}`;
            selectedText.style.color = 'var(--text-primary)';
        }
        
        // Enable the import button
        const confirmBtn = document.getElementById('btn-confirm-import');
        if (confirmBtn) {
            confirmBtn.disabled = false;
        }
    }
}

/**
 * Import models from JSON file
 */
async function handleImportModels() {
    const fileInput = document.getElementById('import-file-input');
    const file = fileInput.files[0];
    
    if (!file) {
        showToast('Please select a JSON file first', 'error');
        return;
    }

    try {
        const content = await file.text();
        const modelsData = JSON.parse(content);
        
        // Validate the structure - should have a 'models' object
        if (!modelsData.models || typeof modelsData.models !== 'object') {
            showToast('Invalid JSON format. Expected { "models": {...} }', 'error');
            return;
        }

        // Send to server for import
        const response = await apiFetch('/api/models/import', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ models: modelsData.models })
        });
        
        const result = await response.json();
        
        if (result.success) {
            showToast(`Imported ${result.count} model(s) successfully!`, 'success');
            closeModal('import-models-overlay');
            
            // Reset file input and clear selection text
            fileInput.value = '';
            const selectedText = document.getElementById('import-file-selected');
            if (selectedText) {
                selectedText.textContent = '';
            }
            
            // Disable import button
            const confirmBtn = document.getElementById('btn-confirm-import');
            if (confirmBtn) {
                confirmBtn.disabled = true;
            }
            
            // Refresh system state
            await fetchSystemState(true);
        } else {
            showToast(result.error || result.message || 'Import failed', 'error');
        }
    } catch (error) {
        if (error instanceof SyntaxError) {
            showToast('Invalid JSON file. Please check the file format.', 'error');
        } else {
            showToast('Import failed: ' + error.message, 'error');
        }
    }
}


// ========================================= //
// Config Editor Modal                       //
// ========================================= //

function initConfigEditor() {
    const textarea = document.getElementById('config-editor-textarea');
    const btnClose = document.getElementById('btn-close-config-editor');
    const btnCancel = document.getElementById('btn-cancel-config-editor');
    const btnFormat = document.getElementById('btn-format-config');
    const btnReload = document.getElementById('btn-reload-config');
    const btnSave = document.getElementById('btn-save-config-editor');

    if (btnClose) btnClose.addEventListener('click', () => closeModal('config-editor-overlay'));
    if (btnCancel) btnCancel.addEventListener('click', () => closeModal('config-editor-overlay'));

    if (textarea) {
        // Tab key support - insert 4 spaces
        textarea.addEventListener('keydown', (e) => {
            if (e.key === 'Tab') {
                e.preventDefault();
                const start = textarea.selectionStart;
                const end = textarea.selectionEnd;
                const value = textarea.value;
                textarea.value = value.substring(0, start) + '    ' + value.substring(end);
                textarea.selectionStart = textarea.selectionEnd = start + 4;
                validateConfigEditorContent();
            }
        });

        // Realtime syntax check and line/char counting
        textarea.addEventListener('input', validateConfigEditorContent);
    }

    if (btnFormat) {
        btnFormat.addEventListener('click', () => {
            if (!textarea) return;
            try {
                const parsed = JSON.parse(textarea.value);
                textarea.value = JSON.stringify(parsed, null, 4);
                validateConfigEditorContent();
                showToast('JSON formatted with 4 spaces', 'success');
            } catch (err) {
                showToast('Cannot format: ' + err.message, 'error');
            }
        });
    }

    if (btnReload) {
        btnReload.addEventListener('click', () => {
            loadRawConfig(true);
        });
    }

    if (btnSave) {
        btnSave.addEventListener('click', saveRawConfig);
    }
}

async function openConfigEditor() {
    openModal('config-editor-overlay');
    await loadRawConfig(false);
}

async function loadRawConfig(notify = false) {
    const textarea = document.getElementById('config-editor-textarea');
    if (!textarea) return;
    try {
        const response = await apiFetch('/api/config/raw');
        const data = await response.json();
        if (data.success && typeof data.content === 'string') {
            textarea.value = data.content;
            validateConfigEditorContent();
            if (notify) {
                showToast('Configuration reloaded from server', 'info');
            }
        } else {
            showToast(data.error || 'Failed to load config.json', 'error');
        }
    } catch (err) {
        showToast('Network error loading config.json: ' + err.message, 'error');
    }
}

function validateConfigEditorContent() {
    const textarea = document.getElementById('config-editor-textarea');
    const statusPill = document.getElementById('config-editor-status');
    const details = document.getElementById('config-editor-details');
    const linesEl = document.getElementById('config-editor-lines');
    const charsEl = document.getElementById('config-editor-chars');
    const btnSave = document.getElementById('btn-save-config-editor');

    if (!textarea) return;
    const val = textarea.value;
    const lines = val.split('\n').length;
    const chars = val.length;

    if (linesEl) linesEl.textContent = 'Lines: ' + lines;
    if (charsEl) charsEl.textContent = 'Characters: ' + chars;

    try {
        JSON.parse(val);
        if (statusPill) {
            statusPill.className = 'editor-status-pill status-valid';
            statusPill.innerHTML = '<i class="fa-solid fa-check"></i> Valid JSON';
        }
        if (details) {
            details.className = 'status-details';
            details.textContent = 'Ready to save';
        }
        if (btnSave) btnSave.disabled = false;
        return true;
    } catch (err) {
        if (statusPill) {
            statusPill.className = 'editor-status-pill status-invalid';
            statusPill.innerHTML = '<i class="fa-solid fa-xmark"></i> Syntax Error';
        }
        if (details) {
            details.className = 'status-details error';
            details.textContent = err.message;
        }
        if (btnSave) btnSave.disabled = true;
        return false;
    }
}

async function saveRawConfig() {
    const textarea = document.getElementById('config-editor-textarea');
    const btnSave = document.getElementById('btn-save-config-editor');
    if (!textarea) return;

    if (!validateConfigEditorContent()) {
        showToast('Cannot save: Invalid JSON syntax', 'error');
        return;
    }

    const originalHtml = btnSave ? btnSave.innerHTML : '';
    if (btnSave) {
        btnSave.disabled = true;
        btnSave.innerHTML = '<i class="fa-solid fa-spinner fa-spin"></i> Saving...';
    }

    try {
        const response = await apiFetch('/api/config/raw', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ content: textarea.value })
        });
        const data = await response.json();
        if (response.ok && data.success) {
            showToast('Configuration saved and applied successfully', 'success');
            closeModal('config-editor-overlay');
            fetchSystemState(true);
        } else {
            showToast(data.error || 'Failed to save configuration', 'error');
        }
    } catch (err) {
        showToast('Error saving configuration: ' + err.message, 'error');
    } finally {
        if (btnSave) {
            btnSave.disabled = false;
            btnSave.innerHTML = originalHtml;
        }
    }
}

// ========================================= //
// Model Removal Modal                       //
// ========================================= //

let pendingDeleteModel = null;

function initModelRemoval() {
    const btnClose = document.getElementById('btn-close-delete-model');
    const btnCancel = document.getElementById('btn-cancel-delete-model');
    const btnConfirm = document.getElementById('btn-confirm-delete-model');

    if (btnClose) btnClose.addEventListener('click', () => {
        closeModal('delete-model-overlay');
        pendingDeleteModel = null;
    });
    if (btnCancel) btnCancel.addEventListener('click', () => {
        closeModal('delete-model-overlay');
        pendingDeleteModel = null;
    });

    if (btnConfirm) {
        btnConfirm.addEventListener('click', handleConfirmDeleteModel);
    }
}

function promptRemoveModel(modelId, modelName, modelFilename) {
    pendingDeleteModel = { id: modelId, name: modelName || modelId, filename: modelFilename || '' };

    const nameEl = document.getElementById('delete-model-name-display');
    const idEl = document.getElementById('delete-model-id-display');
    const activeWarning = document.getElementById('delete-model-active-warning');
    const fileContainer = document.getElementById('delete-model-file-container');
    const fileDisplay = document.getElementById('delete-model-file-display');
    const fileCheckbox = document.getElementById('delete-model-file-checkbox');

    if (nameEl) nameEl.textContent = modelName || modelId;
    if (idEl) idEl.textContent = modelId;

    // Check if model is currently running
    const model = appState.models.find(m => m.id === modelId);
    const isRunning = model && model.status === 'running';
    if (activeWarning) {
        activeWarning.style.display = isRunning ? 'flex' : 'none';
    }

    if (fileCheckbox) fileCheckbox.checked = false;
    if (fileContainer) {
        if (modelFilename) {
            fileContainer.style.display = 'block';
            if (fileDisplay) fileDisplay.textContent = modelFilename;
        } else {
            fileContainer.style.display = 'none';
        }
    }

    openModal('delete-model-overlay');
}

async function handleConfirmDeleteModel() {
    if (!pendingDeleteModel) return;

    const btnConfirm = document.getElementById('btn-confirm-delete-model');
    const fileCheckbox = document.getElementById('delete-model-file-checkbox');
    const deleteFile = fileCheckbox ? fileCheckbox.checked : false;

    const originalHtml = btnConfirm ? btnConfirm.innerHTML : '';
    if (btnConfirm) {
        btnConfirm.disabled = true;
        btnConfirm.innerHTML = '<i class="fa-solid fa-spinner fa-spin"></i> Removing...';
    }

    const modelId = pendingDeleteModel.id;

    try {
        const url = '/api/models?model=' + encodeURIComponent(modelId) + '&delete_file=' + deleteFile + '&force=true';
        const response = await apiFetch(url, { method: 'DELETE' });
        const data = await response.json();

        if (response.ok && data.success) {
            closeModal('delete-model-overlay');
            const fileMsg = data.file_deleted ? ' (weights deleted from disk)' : '';
            showToast("Model '" + modelId + "' removed successfully" + fileMsg, 'success');

            // Animate card removal
            const card = document.getElementById('card-' + modelId);
            if (card) {
                card.style.transition = 'all 0.3s ease';
                card.style.opacity = '0';
                card.style.transform = 'scale(0.95)';
                setTimeout(() => card.remove(), 300);
            }

            // Update local state
            appState.models = appState.models.filter(m => m.id !== modelId);

            pendingDeleteModel = null;
            fetchSystemState(false);
        } else {
            showToast(data.error || 'Failed to remove model', 'error');
        }
    } catch (err) {
        showToast('Error removing model: ' + err.message, 'error');
    } finally {
        if (btnConfirm) {
            btnConfirm.disabled = false;
            btnConfirm.innerHTML = originalHtml;
        }
    }
}

// ─── Benchmark Runner Modal ───────────────────────────────────────────────

function formatBenchmarkTime(ts) {
    if (!ts) return '--';
    try {
        const d = new Date(ts * 1000);
        return d.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
    } catch (e) {
        return '--';
    }
}

function renderBenchmarkMetrics(result) {
    const decodeEl = document.getElementById('bench-decode-tps');
    const prefillEl = document.getElementById('bench-prefill-tps');
    const ttftEl = document.getElementById('bench-ttft');
    const peakEl = document.getElementById('bench-peak-gpu');
    const peakSubEl = document.getElementById('bench-peak-gpu-sub');

    if (!result) {
        if (decodeEl) decodeEl.textContent = '--';
        if (prefillEl) prefillEl.textContent = '--';
        if (ttftEl) ttftEl.textContent = '--';
        if (peakEl) peakEl.textContent = '--';
        if (peakSubEl) peakSubEl.textContent = 'VRAM / Temp / W';
        return;
    }

    if (decodeEl) decodeEl.textContent = (result.decode_tps ?? 0).toFixed(1);
    if (prefillEl) prefillEl.textContent = (result.prefill_tps ?? 0).toFixed(1);
    if (ttftEl) ttftEl.textContent = (result.ttft_ms ?? 0).toFixed(0);
    if (peakEl) {
        peakEl.textContent = result.peak_vram_mib > 0
            ? `${(result.peak_vram_mib / 1024).toFixed(1)}G`
            : '--';
    }
    if (peakSubEl) {
        const parts = [];
        if (result.peak_temp_c > 0) parts.push(`${result.peak_temp_c.toFixed(0)}°C`);
        if (result.peak_power_w > 0) parts.push(`${result.peak_power_w.toFixed(0)}W`);
        peakSubEl.textContent = parts.length ? parts.join(' / ') : 'VRAM peak';
    }
}

function renderBenchmarkHistory(history) {
    const tbody = document.getElementById('benchmark-history-body');
    if (!tbody) return;
    if (!Array.isArray(history) || history.length === 0) {
        tbody.innerHTML = '<tr><td colspan="6" class="bench-empty">No benchmark runs yet.</td></tr>';
        return;
    }
    tbody.innerHTML = history.map(r => {
        const vramStr = r.peak_vram_mib > 0 ? `${(r.peak_vram_mib / 1024).toFixed(1)} GB` : '--';
        return `
            <tr>
                <td>${escapeHtml(formatBenchmarkTime(r.timestamp))}</td>
                <td>${escapeHtml(r.preset || '--')}</td>
                <td>${escapeHtml((r.decode_tps ?? 0).toFixed(1))} tok/s</td>
                <td>${escapeHtml((r.prefill_tps ?? 0).toFixed(1))} tok/s</td>
                <td>${escapeHtml((r.ttft_ms ?? 0).toFixed(0))} ms</td>
                <td>${escapeHtml(vramStr)}</td>
            </tr>
        `;
    }).join('');
}

async function loadBenchmarkHistory(modelId) {
    try {
        const res = await apiFetch(`/api/benchmarks?model=${encodeURIComponent(modelId)}`);
        if (!res.ok) return;
        const data = await res.json();
        if (appState.activeBenchmarkModel !== modelId) return;
        renderBenchmarkMetrics(data.latest || null);
        renderBenchmarkHistory(data.history || []);
    } catch (e) {
        console.error('Failed to load benchmark history:', e);
    }
}

function openBenchmarkModal(modelId) {
    const model = appState.models.find(m => m.id === modelId);
    appState.activeBenchmarkModel = modelId;

    const titleEl = document.getElementById('benchmark-model-title');
    if (titleEl) titleEl.textContent = model ? model.name : modelId;

    const statusEl = document.getElementById('benchmark-status');
    if (statusEl && !appState.benchmarkRunning) statusEl.style.display = 'none';

    renderBenchmarkMetrics(model ? model.lastBenchmark : null);
    renderBenchmarkHistory([]);
    openModal('benchmark-overlay');
    loadBenchmarkHistory(modelId);
}

function closeBenchmarkModal() {
    closeModal('benchmark-overlay');
    appState.activeBenchmarkModel = null;
}

async function handleRunBenchmark() {
    const modelId = appState.activeBenchmarkModel;
    if (!modelId || appState.benchmarkRunning) return;

    const presetEl = document.getElementById('benchmark-preset');
    const preset = presetEl ? presetEl.value : 'quick';
    const runBtn = document.getElementById('btn-run-benchmark');
    const statusEl = document.getElementById('benchmark-status');
    const statusText = document.getElementById('benchmark-status-text');

    appState.benchmarkRunning = true;
    const origHtml = runBtn ? runBtn.innerHTML : '';
    if (runBtn) {
        runBtn.disabled = true;
        runBtn.innerHTML = '<i class="fa-solid fa-spinner fa-spin"></i> Running...';
    }
    const startedAt = Date.now();
    if (statusEl) statusEl.style.display = 'flex';
    if (statusText) statusText.textContent = `Running '${preset}' benchmark (cold-starting if needed)... 0s`;
    appState.benchmarkTimerId = setInterval(() => {
        const elapsed = Math.floor((Date.now() - startedAt) / 1000);
        if (statusText) statusText.textContent = `Running '${preset}' benchmark... ${elapsed}s`;
    }, 1000);

    try {
        const res = await apiFetch('/api/benchmark', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ model: modelId, preset }),
        });
        const data = await res.json().catch(() => ({}));
        if (!res.ok || !data.success) {
            throw new Error(data.error || data.message || `Benchmark failed (HTTP ${res.status})`);
        }
        const result = data.result;
        const target = appState.models.find(m => m.id === modelId);
        if (target) {
            target.lastBenchmark = result;
            updateModelCardDOM(target);
        }
        if (appState.activeBenchmarkModel === modelId) {
            renderBenchmarkMetrics(result);
            await loadBenchmarkHistory(modelId);
        }
        showToast(`Benchmark complete: ${(result.decode_tps || 0).toFixed(1)} tok/s decode`, 'success');
    } catch (err) {
        showToast(err.message || 'Benchmark failed', 'error');
        console.error('Benchmark error:', err);
    } finally {
        appState.benchmarkRunning = false;
        if (appState.benchmarkTimerId) {
            clearInterval(appState.benchmarkTimerId);
            appState.benchmarkTimerId = null;
        }
        if (statusEl) statusEl.style.display = 'none';
        if (runBtn) {
            runBtn.disabled = false;
            runBtn.innerHTML = origHtml || '<i class="fa-solid fa-play"></i> Run Benchmark';
        }
    }
}

// Expose functions globally for inline onclick handlers
window.openConfigEditor = openConfigEditor;
window.promptRemoveModel = promptRemoveModel;
