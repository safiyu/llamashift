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
    gpus: { nvidia: null, amd: null, metal: null, gpus: [] },
    dataDir: '~/models',
    binaryPath: '',
    binaryExists: true,
    detectedBinary: '',
    detectedBinaries: [],
    dataDirModels: [],
    modelTemplates: [],
    templateCategory: 'all',
    templateSearch: '',
    envCheckEvaluated: false,
    availableDevices: [],
    activeLogModel: null,
    logModelUserPinned: false,
    logPollIntervalId: null,
    consoleFirstLoad: true,
    rawLogText: '',
    logFilter: '',
    consoleAutoScroll: true,
    consoleWrap: true,
    consoleCollapsed: false,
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
    initEnvCheckModal();
    initModelRemoval();
    initModelsToolbar(); // Search + filter chips for the switchboard
    updateWsStatusPill('connecting');
    fetchAppVersion();
    Promise.all([
        populateDeviceSelectors(),
        fetchSystemState(true),
    ]).finally(() => {
        connectTelemetryWS();
        evaluateEnvironmentChecks();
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
            populateDeviceSelectors();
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

    // Console / Dual-panel controls
    initDualPanelLogs();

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
        devices: deviceSelect ? Array.from(deviceSelect.selectedOptions).map(o => o.value) : ['CPU0']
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

    // Set device selections (ensure any custom saved device has an option)
    const deviceSelect = document.getElementById('config-device');
    if (deviceSelect) {
        const savedDevices = Array.isArray(model.devices) ? model.devices : [];
        const existingValues = new Set(Array.from(deviceSelect.options).map(o => o.value));
        savedDevices.forEach(dev => {
            if (dev && !existingValues.has(dev)) {
                const opt = document.createElement('option');
                opt.value = dev;
                opt.textContent = `${dev} (Custom)`;
                deviceSelect.appendChild(opt);
                existingValues.add(dev);
            }
        });
        const selectedSet = new Set(savedDevices);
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
    syncLogModelDropdown();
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
                if (configData.dataDir) appState.dataDir = configData.dataDir;
                if (typeof configData.binaryPath === 'string') appState.binaryPath = configData.binaryPath;
                if (typeof configData.binaryExists === 'boolean') appState.binaryExists = configData.binaryExists;
                if (typeof configData.detectedBinary === 'string') appState.detectedBinary = configData.detectedBinary;
                if (Array.isArray(configData.detectedBinaries)) appState.detectedBinaries = configData.detectedBinaries;
                if (Array.isArray(configData.dataDirModels)) appState.dataDirModels = configData.dataDirModels;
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
 * Fetch running version from /api/version and update footer.
 */
async function fetchAppVersion() {
    try {
        const res = await fetch('/api/version', { cache: 'no-store' });
        if (!res.ok) return;
        const data = await res.json();
        const el = document.getElementById('app-version');
        if (el && data && data.version) {
            el.textContent = `v${data.version}`;
        }
    } catch (e) {
        // non-fatal
    }
}

/**
 * Populate model device selectors dynamically from /api/devices while preserving fallbacks.
 */
async function populateDeviceSelectors() {
    try {
        const res = await apiFetch('/api/devices');
        if (!res.ok) return;
        const detected = await res.json();
        if (!Array.isArray(detected)) return;
        appState.availableDevices = detected;

        const mapped = [];
        detected.forEach(dev => {
            if (!dev || !dev.id) return;
            const rawId = String(dev.id);
            const parts = rawId.split('-');
            const idx = parts.length > 1 ? parts[parts.length - 1] : '0';
            let code = null;
            if (dev.type === 'nvidia') code = `CUDA${idx}`;
            else if (dev.type === 'amd') code = `ROCm${idx}`;
            else if (dev.type === 'metal') code = `Metal${idx}`;
            if (!code) return;
            const vramGb = dev.vram > 0 ? ` (${(dev.vram / 1024).toFixed(0)} GB)` : '';
            mapped.push({ value: code, label: `${code} — ${dev.name || code}${vramGb}` });
        });

        const fallbackOptions = [
            { value: 'CPU0', label: 'CPU0 (CPU)' },
            { value: 'CUDA0', label: 'CUDA0 (NVIDIA GPU 0)' },
            { value: 'CUDA1', label: 'CUDA1 (NVIDIA GPU 1)' },
            { value: 'ROCm0', label: 'ROCm0 (AMD GPU 0)' },
            { value: 'ROCm1', label: 'ROCm1 (AMD GPU 1)' },
            { value: 'Vulkan0', label: 'Vulkan0 (Vulkan GPU 0)' },
            { value: 'Vulkan1', label: 'Vulkan1 (Vulkan GPU 1)' },
            { value: 'Metal0', label: 'Metal0 (Apple Metal)' },
        ];

        const updateSelect = (selectId, { defaultToDetected = false } = {}) => {
            const select = document.getElementById(selectId);
            if (!select) return;
            const prevSelected = new Set(Array.from(select.selectedOptions).map(o => o.value));
            const seen = new Set();
            const entries = [];

            const addEntry = (value, label) => {
                if (!value || seen.has(value)) return;
                seen.add(value);
                entries.push({ value, label });
            };

            addEntry('CPU0', 'CPU0 (CPU)');
            mapped.forEach(m => addEntry(m.value, m.label));
            fallbackOptions.forEach(f => addEntry(f.value, f.label));
            prevSelected.forEach(val => addEntry(val, `${val} (Custom)`));

            select.innerHTML = '';
            entries.forEach(entry => {
                const opt = document.createElement('option');
                opt.value = entry.value;
                opt.textContent = entry.label;
                if (prevSelected.has(entry.value)) opt.selected = true;
                select.appendChild(opt);
            });

            if (defaultToDetected && (prevSelected.size === 0 || (prevSelected.size === 1 && prevSelected.has('CPU0')))) {
                if (mapped.length > 0) {
                    Array.from(select.options).forEach(opt => {
                        opt.selected = opt.value === mapped[0].value;
                    });
                }
            }
        };

        updateSelect('config-device', { defaultToDetected: false });
        updateSelect('new-model-device', { defaultToDetected: true });
    } catch (e) {
        // non-fatal; keep static fallback options
    }
}

/**
 * Render GPU tiles dynamically based on what /api/gpu returns.
 * Supports multi-GPU arrays (gpus.gpus) as well as legacy { nvidia, amd, metal } keys.
 * Renders up to 4 GPU tiles.
 */
let _gpuTileKeys = []; // track which gpu tiles exist for incremental update

function renderGpuTiles(gpus) {
    if (!gpus) return;

    const grid = document.getElementById('telemetry-grid');
    if (!grid) return;

    const detected = [];
    if (Array.isArray(gpus.gpus) && gpus.gpus.length > 0) {
        gpus.gpus.forEach((entry, idx) => {
            if (!entry || typeof entry !== 'object') return;
            const brand = entry.brand || (String(entry.id || '').startsWith('amd') ? 'amd' : (String(entry.id || '').startsWith('metal') ? 'metal' : 'nvidia'));
            const key = entry.id || `${brand}-${idx}`;
            detected.push({ key, brand, index: entry.index ?? idx, data: entry });
        });
    } else {
        if (gpus.nvidia) detected.push({ key: 'nvidia', brand: 'nvidia', index: 0, data: gpus.nvidia });
        if (gpus.amd) detected.push({ key: 'amd', brand: 'amd', index: 0, data: gpus.amd });
        if (gpus.metal) detected.push({ key: 'metal', brand: 'metal', index: 0, data: gpus.metal });
    }

    const gpusToShow = detected.slice(0, 4);
    const currentKeys = gpusToShow.map(g => g.key);

    // Remove tiles for GPUs no longer detected
    const existingTileIds = Array.from(grid.querySelectorAll('.gpu-tile')).map(el => el.id);
    for (const tileId of existingTileIds) {
        const tileKey = tileId.replace('tile-gpu-', '');
        if (!currentKeys.includes(tileKey)) {
            document.getElementById(tileId)?.remove();
        }
    }

    // Build or update tiles
    for (const gpu of gpusToShow) {
        let tile = document.getElementById(`tile-gpu-${gpu.key}`);
        if (!tile) {
            tile = document.createElement('div');
            tile.id = `tile-gpu-${gpu.key}`;
            tile.className = `telemetry-tile ${gpu.brand}-tile gpu-tile`;
            grid.appendChild(tile);
        }
        updateSingleGpuTile(tile, gpu, gpusToShow);
    }

    _gpuTileKeys = currentKeys;
}

function updateSingleGpuTile(tile, gpu, allGpus = []) {
    const { brand, data, index = 0 } = gpu;
    const isNvidia = brand === 'nvidia';
    const isMetal = brand === 'metal';
    const sameBrandCount = allGpus.filter(g => g.brand === brand).length;

    // Find running model on this GPU (match device index when multiple same-brand GPUs exist)
    const runningModel = appState.models.find(m => {
        if (m.status !== 'running') return false;
        const devs = Array.isArray(m.devices) ? m.devices.map(d => String(d).toUpperCase()) : [];
        const gpuUpper = (m.gpu || '').toUpperCase();
        if (isNvidia) {
            if (devs.length > 0 && sameBrandCount > 1) return devs.some(d => d === `CUDA${index}`);
            return devs.some(d => d.startsWith('CUDA')) || gpuUpper.includes('NVIDIA') || gpuUpper.includes('CUDA');
        }
        if (isMetal) {
            return devs.some(d => d.startsWith('METAL')) || gpuUpper.includes('METAL') || gpuUpper.includes('APPLE');
        }
        if (devs.length > 0 && sameBrandCount > 1) return devs.some(d => d === `ROCM${index}` || d === `HIP${index}`);
        return devs.some(d => d.startsWith('ROCM') || d.startsWith('HIP')) || gpuUpper.includes('AMD') || gpuUpper.includes('ROCM');
    });

    const defaultName = isNvidia ? 'NVIDIA GPU' : (isMetal ? 'Apple Metal GPU' : 'AMD GPU');
    const gpuName = data.name || defaultName;
    const cleanName = gpuName.replace(/^NVIDIA\s*/i, '').replace(/^GeForce\s*/i, '').replace(/^AMD\s*/i, '').replace(/^Radeon\s*/i, '').trim();
    const shortName = cleanName.length > 20 ? cleanName.substring(0, 20) + '…' : cleanName;
    const util = data.util || 0;
    const temp = data.temp || 0;
    const tempPct = Math.min(100, (temp / 90) * 100);
    const memUsed = data.mem_used || 0;
    const memTotal = data.mem_total || 0;
    const vramPct = memTotal > 0 ? (memUsed / memTotal) * 100 : 0;
    const power = data.power || 0;

    const neonVar = isNvidia ? 'var(--nvidia-neon)' : (isMetal ? '#e2e8f0' : 'var(--amd-neon)');
    const brandBase = isNvidia ? 'NVIDIA' : (isMetal ? 'METAL' : 'AMD');
    const brandLabel = sameBrandCount > 1 ? `${brandBase} ${index}` : brandBase;
    const iconClass = isMetal ? 'fa-brands fa-apple' : 'fa-solid fa-microchip';
    const activeBorder = isNvidia
        ? 'rgba(118,185,0,0.3)'
        : (isMetal ? 'rgba(226,232,240,0.3)' : 'rgba(0,243,255,0.3)');

    const statusColor = runningModel ? neonVar : 'var(--text-muted)';
    const statusText = runningModel ? runningModel.name.toUpperCase() : 'STANDBY';
    const memLabel = isMetal ? 'UNIFIED' : 'VRAM';

    tile.className = `telemetry-tile ${brand}-tile gpu-tile`;
    tile.innerHTML = `
        <div class="tile-header">
            <div class="tile-label">
                <div class="tile-icon"><i class="${iconClass}" style="${isNvidia ? 'color: var(--nvidia-neon)' : (isMetal ? 'color: #e2e8f0' : '')}"></i></div>
                <span class="tile-title">${brandLabel}</span>
            </div>
            <span class="tile-badge" style="color: ${statusColor}; border-color: ${runningModel ? activeBorder : 'var(--glass-border)'};">${escapeHtml(statusText)}</span>
        </div>
        <div class="tile-body">
            <div class="circular-gauge">
                <div class="gauge-ring"></div>
                <div class="gauge-ring-progress" style="--pct: ${Math.min(100, Math.max(0, util))}"><svg viewBox="0 0 100 100" aria-hidden="true"><path d="M 21.716 78.284 A 40 40 0 1 1 78.284 78.284" pathLength="100"></path></svg></div>
                <div class="gauge-center">
                    <span class="gauge-value">${isMetal && util === 0 ? '--' : util.toFixed(0)}</span>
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
                    <span class="detail-label">${memLabel}</span>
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
    const dataDirPrefix = (appState.dataDir || '~/models').replace(/\/+$/, '');
    const modelArg = `${dataDirPrefix}/${model.filename || ''}`;
    const mmprojArg = model.mmproj ? ` \\\n  --mmproj ${dataDirPrefix}/${model.mmproj}` : '';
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

        <div class="model-process-stats model-idle-stats" id="idle-stats-${safeId}">
            <div class="stat-box">
                <span class="stat-label">Port</span>
                <span class="stat-value">${escapeHtml(effPort)}</span>
            </div>
            <div class="stat-box">
                <span class="stat-label">GPU Layers</span>
                <span class="stat-value">${escapeHtml(nglVal)}</span>
            </div>
            <div class="stat-box">
                <span class="stat-label">Parallel</span>
                <span class="stat-value">${escapeHtml(npVal)}</span>
            </div>
            <div class="stat-box">
                <span class="stat-label">Batch</span>
                <span class="stat-value">${escapeHtml(model.batchSize ?? 2048)}</span>
            </div>
        </div>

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
    if (logsBtn) logsBtn.addEventListener('click', () => openConsole(model.id, { userSelected: true }));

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
    const idleStats = document.getElementById(`idle-stats-${model.id}`);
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
        if (idleStats) idleStats.style.display = 'none';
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
        if (idleStats) idleStats.style.display = 'grid';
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
            openConsole(modelId, { userSelected: true });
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

const SPLIT_MIN_PCT = 30;
const SPLIT_MAX_PCT = 78;
const SPLIT_DEFAULT_PCT = 60;
const SPLIT_STORAGE_KEY = 'llamashift_dual_split_pct';
const CONSOLE_COLLAPSED_KEY = 'llamashift_console_collapsed';

function parseModelSizeMB(model) {
    if (!model) return 0;
    const raw = String(model.size || '').trim();
    const match = raw.match(/^([\d.]+)\s*(TB|T|GB|G|MB|M|KB|K|B)?$/i);
    if (match) {
        const val = parseFloat(match[1]);
        if (Number.isFinite(val) && val > 0) {
            const unit = (match[2] || 'GB').toUpperCase();
            if (unit === 'TB' || unit === 'T') return val * 1024 * 1024;
            if (unit === 'GB' || unit === 'G') return val * 1024;
            if (unit === 'MB' || unit === 'M') return val;
            if (unit === 'KB' || unit === 'K') return val / 1024;
            if (unit === 'B') return val / (1024 * 1024);
        }
    }
    const mem = parseFloat(model.memory);
    return Number.isFinite(mem) && mem > 0 ? mem : 0;
}

function pickDefaultLogModel(models) {
    const list = Array.isArray(models) ? models : [];
    if (list.length === 0) return null;
    const running = list.filter(m => m && m.status === 'running');
    if (running.length === 0) return list[0];
    let best = running[0];
    let bestSize = parseModelSizeMB(best);
    for (let i = 1; i < running.length; i++) {
        const sz = parseModelSizeMB(running[i]);
        if (sz > bestSize) {
            best = running[i];
            bestSize = sz;
        }
    }
    return best;
}

function setConsoleCollapsed(collapsed, { save = true } = {}) {
    const workspace = document.getElementById('dual-workspace');
    const toggleBtn = document.getElementById('btn-toggle-logs-panel');
    appState.consoleCollapsed = !!collapsed;

    if (workspace) {
        workspace.classList.toggle('logs-collapsed', appState.consoleCollapsed);
    }
    if (toggleBtn) {
        toggleBtn.classList.toggle('active', !appState.consoleCollapsed);
        toggleBtn.title = appState.consoleCollapsed ? 'Show live logs panel' : 'Hide live logs panel';
    }
    if (save) {
        try {
            localStorage.setItem(CONSOLE_COLLAPSED_KEY, appState.consoleCollapsed ? '1' : '0');
        } catch (e) { /* private mode */ }
    }

    if (appState.consoleCollapsed) {
        if (appState.logPollIntervalId) {
            clearInterval(appState.logPollIntervalId);
            appState.logPollIntervalId = null;
        }
    } else {
        if (appState.activeLogModel) {
            openConsole(appState.activeLogModel, { silentExpand: true });
        } else if (appState.models.length > 0) {
            const preferred = pickDefaultLogModel(appState.models);
            if (preferred) openConsole(preferred.id, { silentExpand: true, userSelected: false });
        }
    }
}

function updateActiveLogIndicators() {
    const model = appState.models.find(m => m.id === appState.activeLogModel);
    const dot = document.getElementById('console-model-dot');
    if (dot) {
        dot.classList.toggle('running', !!(model && model.status === 'running'));
    }

    const select = document.getElementById('log-model-select');
    if (select && appState.activeLogModel && select.value !== appState.activeLogModel) {
        select.value = appState.activeLogModel;
    }

    const modelLabel = document.getElementById('current-log-model');
    if (modelLabel) {
        modelLabel.textContent = model ? model.name.toUpperCase() : (appState.activeLogModel ? appState.activeLogModel.toUpperCase() : 'None');
    }

    document.querySelectorAll('.model-card').forEach(card => {
        const logsBtn = card.querySelector('.btn-logs');
        if (!logsBtn) return;
        const isActive = card.dataset.modelId === appState.activeLogModel;
        logsBtn.classList.toggle('active-log-btn', isActive);
    });
}

function syncLogModelDropdown() {
    const select = document.getElementById('log-model-select');
    if (!select) return;

    const models = Array.isArray(appState.models) ? appState.models : [];
    const currentId = appState.activeLogModel;
    const exists = currentId && models.some(m => m.id === currentId);

    // Rebuild options only when model list or statuses change
    const signature = models.map(m => `${m.id}:${m.status}:${m.name}`).join('|');
    if (select.dataset.signature !== signature) {
        select.dataset.signature = signature;
        select.innerHTML = '';
        if (models.length === 0) {
            const opt = document.createElement('option');
            opt.value = '';
            opt.textContent = '-- No Models --';
            select.appendChild(opt);
        } else {
            models.forEach(m => {
                const opt = document.createElement('option');
                opt.value = m.id;
                const statusMarker = m.status === 'running' ? '● ' : '○ ';
                opt.textContent = `${statusMarker}${m.name || m.id}`;
                select.appendChild(opt);
            });
        }
    }

    if (!exists) {
        appState.logModelUserPinned = false;
    }

    const preferred = pickDefaultLogModel(models);
    if (preferred && (!exists || (!appState.logModelUserPinned && preferred.id !== appState.activeLogModel))) {
        if (!appState.consoleCollapsed) {
            openConsole(preferred.id, { silentExpand: true, userSelected: false });
            return;
        }
        appState.activeLogModel = preferred.id;
    } else if (!exists && models.length === 0) {
        appState.activeLogModel = null;
        if (appState.logPollIntervalId) {
            clearInterval(appState.logPollIntervalId);
            appState.logPollIntervalId = null;
        }
        appState.rawLogText = '';
        renderConsoleLogs();
    }

    updateActiveLogIndicators();
}

function initDualPanelLogs() {
    const workspace = document.getElementById('dual-workspace');
    const splitter = document.getElementById('workspace-splitter');
    const closeBtn = document.getElementById('btn-close-console');
    const reopenBtn = document.getElementById('btn-reopen-console');
    const headerToggleBtn = document.getElementById('btn-toggle-logs-panel');
    const logSelect = document.getElementById('log-model-select');
    const filterInput = document.getElementById('console-filter-input');
    const clearFilterBtn = document.getElementById('btn-clear-log-filter');
    const wrapBtn = document.getElementById('btn-console-wrap');
    const autoBtn = document.getElementById('btn-console-autoscroll');
    const copyBtn = document.getElementById('btn-console-copy');
    const consoleBody = document.getElementById('console-body');

    const clampSplit = (pct) => Math.max(SPLIT_MIN_PCT, Math.min(SPLIT_MAX_PCT, Math.round(pct * 10) / 10));

    const applySplit = (pct, { save = false } = {}) => {
        const clamped = clampSplit(pct);
        if (workspace) {
            workspace.style.setProperty('--split-left', `${clamped}%`);
        }
        if (save) {
            try {
                localStorage.setItem(SPLIT_STORAGE_KEY, String(clamped));
            } catch (e) { /* private mode */ }
        }
        return clamped;
    };

    const readSavedSplit = () => {
        try {
            const raw = localStorage.getItem(SPLIT_STORAGE_KEY);
            const parsed = raw ? parseFloat(raw) : NaN;
            return Number.isFinite(parsed) ? parsed : SPLIT_DEFAULT_PCT;
        } catch (e) {
            return SPLIT_DEFAULT_PCT;
        }
    };

    const readSavedCollapsed = () => {
        try {
            return localStorage.getItem(CONSOLE_COLLAPSED_KEY) === '1';
        } catch (e) {
            return false;
        }
    };

    applySplit(readSavedSplit(), { save: false });
    setConsoleCollapsed(readSavedCollapsed(), { save: false });

    // Splitter drag / dblclick / keyboard resize
    if (workspace && splitter) {
        let dragging = false;
        let activePointerId = null;

        const onPointerMove = (e) => {
            if (!dragging) return;
            if (activePointerId !== null && e.pointerId !== activePointerId) return;
            const rect = workspace.getBoundingClientRect();
            if (rect.width <= 0) return;
            const pct = ((e.clientX - rect.left) / rect.width) * 100;
            applySplit(pct, { save: false });
        };

        const endDrag = (e) => {
            if (!dragging) return;
            if (e && activePointerId !== null && e.pointerId !== undefined && e.pointerId !== activePointerId) return;
            dragging = false;
            activePointerId = null;
            workspace.classList.remove('resizing');
            document.body.classList.remove('split-resizing');
            window.removeEventListener('pointermove', onPointerMove);
            window.removeEventListener('pointerup', endDrag);
            window.removeEventListener('pointercancel', endDrag);
            const raw = workspace.style.getPropertyValue('--split-left');
            const parsed = parseFloat(raw);
            if (Number.isFinite(parsed)) {
                applySplit(parsed, { save: true });
            }
        };

        splitter.addEventListener('pointerdown', (e) => {
            if (e.button !== undefined && e.button !== 0) return;
            e.preventDefault();
            dragging = true;
            activePointerId = e.pointerId;
            workspace.classList.add('resizing');
            document.body.classList.add('split-resizing');
            window.addEventListener('pointermove', onPointerMove);
            window.addEventListener('pointerup', endDrag);
            window.addEventListener('pointercancel', endDrag);
        });

        splitter.addEventListener('dblclick', () => {
            applySplit(SPLIT_DEFAULT_PCT, { save: true });
        });

        splitter.addEventListener('keydown', (e) => {
            const current = parseFloat(workspace.style.getPropertyValue('--split-left')) || SPLIT_DEFAULT_PCT;
            let next = null;
            if (e.key === 'ArrowLeft') next = current - 3;
            else if (e.key === 'ArrowRight') next = current + 3;
            else if (e.key === 'Home') next = SPLIT_MIN_PCT;
            else if (e.key === 'End') next = SPLIT_MAX_PCT;
            if (next !== null) {
                e.preventDefault();
                applySplit(next, { save: true });
            }
        });
    }

    // Collapse / Reopen controls
    if (closeBtn) closeBtn.addEventListener('click', closeConsole);
    if (reopenBtn) reopenBtn.addEventListener('click', () => setConsoleCollapsed(false));
    if (headerToggleBtn) {
        headerToggleBtn.addEventListener('click', () => setConsoleCollapsed(!appState.consoleCollapsed));
    }

    // Model selector dropdown
    if (logSelect) {
        logSelect.addEventListener('change', (e) => {
            const modelId = e.target.value;
            if (modelId) {
                openConsole(modelId, { userSelected: true });
            }
        });
    }

    // Log filter input + clear button
    if (filterInput) {
        filterInput.addEventListener('input', () => {
            appState.logFilter = filterInput.value;
            const wrap = filterInput.closest('.console-filter-wrap');
            if (wrap) wrap.classList.toggle('has-value', filterInput.value.length > 0);
            renderConsoleLogs();
        });
    }
    if (clearFilterBtn && filterInput) {
        clearFilterBtn.addEventListener('click', () => {
            filterInput.value = '';
            appState.logFilter = '';
            const wrap = filterInput.closest('.console-filter-wrap');
            if (wrap) wrap.classList.remove('has-value');
            filterInput.focus();
            renderConsoleLogs();
        });
    }

    // Wrap toggle
    if (wrapBtn && consoleBody) {
        wrapBtn.addEventListener('click', () => {
            appState.consoleWrap = !appState.consoleWrap;
            consoleBody.classList.toggle('no-wrap', !appState.consoleWrap);
            wrapBtn.classList.toggle('active', appState.consoleWrap);
        });
    }

    // Auto-scroll toggle & manual scroll detection
    if (autoBtn) {
        autoBtn.addEventListener('click', () => {
            appState.consoleAutoScroll = !appState.consoleAutoScroll;
            autoBtn.classList.toggle('active', appState.consoleAutoScroll);
            if (appState.consoleAutoScroll && consoleBody) {
                consoleBody.scrollTop = consoleBody.scrollHeight;
            }
        });
    }

    if (consoleBody) {
        consoleBody.addEventListener('scroll', () => {
            const distFromBottom = consoleBody.scrollHeight - consoleBody.scrollTop - consoleBody.clientHeight;
            const atBottom = distFromBottom < 48;
            if (atBottom && !appState.consoleAutoScroll) {
                appState.consoleAutoScroll = true;
                if (autoBtn) autoBtn.classList.add('active');
            } else if (!atBottom && appState.consoleAutoScroll) {
                appState.consoleAutoScroll = false;
                if (autoBtn) autoBtn.classList.remove('active');
            }
        }, { passive: true });
    }

    // Copy logs button
    if (copyBtn) {
        copyBtn.addEventListener('click', () => {
            const text = appState.rawLogText || (document.getElementById('console-content')?.textContent || '');
            copyTextToClipboard(text).then(() => {
                showToast('Logs copied to clipboard', 'success');
            }).catch(() => {
                showToast('Failed to copy logs', 'error');
            });
        });
    }
}

function renderConsoleLogs() {
    const content = document.getElementById('console-content');
    const body = document.getElementById('console-body');
    if (!content) return;

    const raw = appState.rawLogText || '';
    const query = (appState.logFilter || '').trim().toLowerCase();

    let displayText = raw || 'Server log is empty.';
    if (query && raw) {
        const matched = raw.split('\n').filter(line => line.toLowerCase().includes(query));
        displayText = matched.length > 0 ? matched.join('\n') : `No log lines match "${appState.logFilter.trim()}".`;
    }

    content.textContent = displayText;
    if (body && (appState.consoleFirstLoad || appState.consoleAutoScroll)) {
        body.scrollTop = body.scrollHeight;
    }
    appState.consoleFirstLoad = false;
}

/**
 * Open/switch the docked console panel to a model's logs
 */
function openConsole(modelId, { silentExpand = false, userSelected = false } = {}) {
    if (!modelId) return;

    if (userSelected) {
        appState.logModelUserPinned = true;
    }

    if (!silentExpand && appState.consoleCollapsed) {
        setConsoleCollapsed(false);
    }

    if (appState.logPollIntervalId) {
        clearInterval(appState.logPollIntervalId);
        appState.logPollIntervalId = null;
    }

    appState.activeLogModel = modelId;
    appState.consoleFirstLoad = true;
    appState.rawLogText = '';

    const content = document.getElementById('console-content');
    if (content) content.textContent = 'Opening console log stream...';

    updateActiveLogIndicators();

    pollLogs();
    appState.logPollIntervalId = setInterval(pollLogs, 1500);
}

function closeConsole() {
    setConsoleCollapsed(true);
}

async function pollLogs() {
    const requestedModel = appState.activeLogModel;
    if (!requestedModel || appState.consoleCollapsed) return;

    try {
        const res = await apiFetch(`/api/logs?model=${encodeURIComponent(requestedModel)}&lines=200`);
        if (!res.ok) throw new Error('Log read failure');
        const data = await res.json();

        // Drop stale responses if user switched models or collapsed panel mid-flight
        if (appState.activeLogModel !== requestedModel || appState.consoleCollapsed) return;

        appState.rawLogText = data.logs || 'Server log is empty.';
        renderConsoleLogs();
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
                    <strong>LlamaShift Playground</strong>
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
    const btnToggleTemplates = document.getElementById('btn-toggle-templates');
    const btnDetectBinary = document.getElementById('btn-detect-binary');
    const templatesPanel = document.getElementById('config-templates-panel');
    const templateSearch = document.getElementById('template-search-input');
    const templateChips = document.getElementById('template-category-chips');

    if (btnClose) btnClose.addEventListener('click', () => closeModal('config-editor-overlay'));
    if (btnCancel) btnCancel.addEventListener('click', () => closeModal('config-editor-overlay'));

    if (btnToggleTemplates && templatesPanel) {
        btnToggleTemplates.addEventListener('click', () => {
            const collapsed = templatesPanel.classList.toggle('collapsed');
            btnToggleTemplates.classList.toggle('active', !collapsed);
        });
    }

    if (btnDetectBinary) {
        btnDetectBinary.addEventListener('click', handleDetectBinaryInEditor);
    }

    if (templateSearch) {
        templateSearch.addEventListener('input', () => {
            appState.templateSearch = templateSearch.value;
            renderModelTemplates();
        });
    }

    if (templateChips) {
        templateChips.addEventListener('click', (e) => {
            const chip = e.target.closest('.template-chip');
            if (!chip) return;
            templateChips.querySelectorAll('.template-chip').forEach(c => c.classList.remove('active'));
            chip.classList.add('active');
            appState.templateCategory = chip.dataset.category || 'all';
            renderModelTemplates();
        });
    }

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
    await Promise.all([
        loadRawConfig(false),
        loadModelTemplates(),
    ]);
}

async function handleDetectBinaryInEditor() {
    const textarea = document.getElementById('config-editor-textarea');
    if (!textarea) return;
    try {
        const res = await apiFetch('/api/config');
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const cfg = await res.json();
        const detected = cfg.detectedBinary || (Array.isArray(cfg.detectedBinaries) && cfg.detectedBinaries[0]) || '';
        appState.detectedBinary = detected;
        appState.detectedBinaries = Array.isArray(cfg.detectedBinaries) ? cfg.detectedBinaries : [];
        appState.binaryExists = !!cfg.binaryExists;

        if (!detected) {
            showToast('llama-server was not found on this machine. Please install llama.cpp first.', 'error');
            evaluateEnvironmentChecks({ force: true });
            return;
        }

        let parsed;
        try {
            parsed = JSON.parse(textarea.value);
        } catch (err) {
            showToast('Fix JSON syntax errors before updating binaryPath', 'error');
            return;
        }
        parsed.binaryPath = detected;
        textarea.value = JSON.stringify(parsed, null, 4);
        validateConfigEditorContent();
        showToast(`Detected llama-server: ${detected}`, 'success');
    } catch (err) {
        showToast('Error detecting llama-server: ' + err.message, 'error');
    }
}

async function loadModelTemplates() {
    const listEl = document.getElementById('config-templates-list');
    if (!listEl) return;
    if (Array.isArray(appState.modelTemplates) && appState.modelTemplates.length > 0) {
        renderModelTemplates();
        return;
    }
    try {
        const res = await apiFetch('/api/templates');
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const data = await res.json();
        appState.modelTemplates = Array.isArray(data.templates) ? data.templates : [];
        renderModelTemplates();
    } catch (err) {
        listEl.innerHTML = `<div class="templates-empty">Failed to load templates: ${escapeHtml(err.message)}</div>`;
    }
}

function renderModelTemplates() {
    const listEl = document.getElementById('config-templates-list');
    if (!listEl) return;
    const all = Array.isArray(appState.modelTemplates) ? appState.modelTemplates : [];
    const cat = appState.templateCategory || 'all';
    const q = (appState.templateSearch || '').trim().toLowerCase();

    const filtered = all.filter(tpl => {
        if (cat !== 'all' && tpl.category !== cat) return false;
        if (!q) return true;
        const hay = `${tpl.name} ${tpl.id} ${tpl.category} ${tpl.vramHint} ${tpl.summary}`.toLowerCase();
        return hay.includes(q);
    });

    if (filtered.length === 0) {
        listEl.innerHTML = '<div class="templates-empty">No templates match your search.</div>';
        return;
    }

    listEl.innerHTML = '';
    filtered.forEach(tpl => {
        const card = document.createElement('div');
        card.className = 'template-card';
        card.innerHTML = `
            <div class="template-card-top">
                <div class="template-card-name">${escapeHtml(tpl.name)}</div>
                <button type="button" class="btn-insert-template" title="Insert ${escapeHtml(tpl.name)} into config.json">
                    <i class="fa-solid fa-plus"></i> Add
                </button>
            </div>
            <div class="template-card-meta">
                <span class="template-badge">${escapeHtml(tpl.category)}</span>
                <span class="template-badge template-badge-vram">${escapeHtml(tpl.vramHint)}</span>
                <span class="template-badge">${Math.round((tpl.config?.ctxSize || 0) / 1024)}k ctx</span>
            </div>
            <p class="template-card-desc">${escapeHtml(tpl.summary)}</p>
        `;
        const btn = card.querySelector('.btn-insert-template');
        if (btn) btn.addEventListener('click', () => insertModelTemplateIntoEditor(tpl));
        listEl.appendChild(card);
    });
}

function insertModelTemplateIntoEditor(tpl) {
    const textarea = document.getElementById('config-editor-textarea');
    if (!textarea || !tpl || !tpl.config) return;

    let parsed;
    try {
        parsed = JSON.parse(textarea.value);
    } catch (err) {
        showToast('Fix JSON syntax errors before inserting a template', 'error');
        return;
    }

    if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
        showToast('Config root must be a JSON object', 'error');
        return;
    }
    if (!parsed.models || typeof parsed.models !== 'object' || Array.isArray(parsed.models)) {
        parsed.models = {};
    }

    // Generate unique model key
    let modelId = tpl.id;
    let suffix = 2;
    while (Object.prototype.hasOwnProperty.call(parsed.models, modelId)) {
        modelId = `${tpl.id}_${suffix++}`;
    }

    // Pick best detected device or CPU0 fallback
    const firstGpu = Array.isArray(appState.availableDevices) && appState.availableDevices.length > 0
        ? appState.availableDevices[0]
        : null;
    let devices = ['CPU0'];
    let gpuLabel = 'CPU';
    let hasGpu = false;
    if (firstGpu && firstGpu.id) {
        const parts = String(firstGpu.id).split('-');
        const idx = parts.length > 1 ? parts[parts.length - 1] : '0';
        if (firstGpu.type === 'nvidia') {
            devices = [`CUDA${idx}`];
            gpuLabel = firstGpu.name || `NVIDIA GPU ${idx}`;
            hasGpu = true;
        } else if (firstGpu.type === 'amd') {
            devices = [`ROCm${idx}`];
            gpuLabel = firstGpu.name || `AMD GPU ${idx}`;
            hasGpu = true;
        } else if (firstGpu.type === 'metal') {
            devices = [`Metal${idx}`];
            gpuLabel = firstGpu.name || 'Apple Metal';
            hasGpu = true;
        }
    }

    // Pick port cleanly
    const mode = parsed.mode || 'single_port';
    const masterPort = parseIntOrDefault(parsed.masterPort, 9000);
    const tplCfg = Object.assign({}, tpl.config);
    let port = masterPort;
    if (mode === 'multi_port' || tplCfg.dedicated) {
        const usedPorts = new Set(
            Object.values(parsed.models)
                .map(m => parseIntOrDefault(m && m.port, 0))
                .filter(Boolean)
        );
        port = parseIntOrDefault(tplCfg.port, masterPort);
        while (usedPorts.has(port)) port += 1;
    }

    const entry = Object.assign({}, tplCfg, {
        id: modelId,
        gpu: gpuLabel,
        devices,
        port,
        endpoint: `http://localhost:${port}/v1`,
    });
    if (!hasGpu) {
        entry.nGpuLayers = 0;
    }

    parsed.models[modelId] = entry;
    const formatted = JSON.stringify(parsed, null, 4);
    textarea.value = formatted;
    validateConfigEditorContent();

    // Scroll & highlight the inserted key inside the editor
    const needle = `"${modelId}":`;
    const pos = formatted.indexOf(needle);
    if (pos >= 0) {
        textarea.focus();
        textarea.setSelectionRange(pos, pos + needle.length);
        const lineBefore = formatted.slice(0, pos).split('\n').length;
        const approxLineHeight = 21.7;
        textarea.scrollTop = Math.max(0, (lineBefore - 4) * approxLineHeight);
    }

    showToast(`Added "${modelId}" template — update "filename" if needed, then click Save & Apply.`, 'success');
}

// ========================================= //
// Startup Environment Check Modal           //
// ========================================= //

const ENV_CHECK_DISMISS_KEY = 'llamashift_env_check_dismissed';

function initEnvCheckModal() {
    const btnClose = document.getElementById('btn-close-env-check');
    const btnDismiss = document.getElementById('btn-env-dismiss');
    const btnOpenConfig = document.getElementById('btn-env-open-config');
    const btnRecheck = document.getElementById('btn-env-recheck');

    const closeAndMaybeRemember = () => {
        const dontShow = document.getElementById('env-check-dont-show');
        const overlay = document.getElementById('env-check-overlay');
        if (dontShow && dontShow.checked && overlay && overlay.dataset.signature) {
            try {
                localStorage.setItem(ENV_CHECK_DISMISS_KEY, overlay.dataset.signature);
            } catch (e) { /* private mode */ }
        }
        closeModal('env-check-overlay');
    };

    if (btnClose) btnClose.addEventListener('click', closeAndMaybeRemember);
    if (btnDismiss) btnDismiss.addEventListener('click', closeAndMaybeRemember);
    if (btnOpenConfig) {
        btnOpenConfig.addEventListener('click', () => {
            closeModal('env-check-overlay');
            openConfigEditor();
        });
    }
    if (btnRecheck) {
        btnRecheck.addEventListener('click', async () => {
            btnRecheck.disabled = true;
            try {
                await Promise.all([populateDeviceSelectors(), fetchSystemState(false)]);
                evaluateEnvironmentChecks({ force: true });
            } finally {
                btnRecheck.disabled = false;
            }
        });
    }
}

function evaluateEnvironmentChecks({ force = false } = {}) {
    if (!force && appState.envCheckEvaluated) return;
    if (appState.authModalOpen) return;
    appState.envCheckEvaluated = true;

    const missingBinary = appState.binaryExists === false
        && (!Array.isArray(appState.detectedBinaries) || appState.detectedBinaries.length === 0);

    const hasGpuDevice = Array.isArray(appState.availableDevices) && appState.availableDevices.length > 0;
    const g = appState.gpus || {};
    const hasGpuTelemetry = Boolean(
        g.nvidia || g.amd || g.metal || (Array.isArray(g.gpus) && g.gpus.length > 0)
    );
    const noGpu = !hasGpuDevice && !hasGpuTelemetry;

    const signature = [
        missingBinary ? 'no_binary' : '',
        noGpu ? 'no_gpu' : '',
    ].filter(Boolean).join('|');

    if (!signature) {
        if (force) {
            closeModal('env-check-overlay');
            showToast('All checks passed! llama.cpp and GPU ready.', 'success');
        }
        return;
    }

    if (!force) {
        try {
            if (localStorage.getItem(ENV_CHECK_DISMISS_KEY) === signature) {
                return;
            }
        } catch (e) { /* private mode */ }
    }

    const overlay = document.getElementById('env-check-overlay');
    const noBinaryCard = document.getElementById('env-check-no-binary');
    const noGpuCard = document.getElementById('env-check-no-gpu');
    const dontShow = document.getElementById('env-check-dont-show');

    if (noBinaryCard) noBinaryCard.style.display = missingBinary ? 'flex' : 'none';
    if (noGpuCard) noGpuCard.style.display = noGpu ? 'flex' : 'none';
    if (dontShow) dontShow.checked = false;
    if (overlay) overlay.dataset.signature = signature;

    openModal('env-check-overlay');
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
