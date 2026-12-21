'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const { ApiError, createClient } = require('../labeler-api.js');
const { PendingUpdateQueue } = require('../labeler-save-queue.js');

const source = fs.readFileSync(
    process.env.LABELER_TEST_SOURCE || path.join(__dirname, '..', 'labeler.js'),
    'utf8',
);

function extract(name) {
    const start = source.search(new RegExp('    (?:async )?function ' + name + '\\('));
    assert(start >= 0, `Could not find function ${name}`);
    let depth = 0;
    const bodyStart = source.indexOf(') {', start) + 2;
    for (let i = bodyStart; i < source.length; i++) {
        if (source[i] === '{') depth++;
        if (source[i] === '}' && --depth === 0) return source.slice(start, i + 1);
    }
    throw new Error(`Unbalanced function: ${name}`);
}

function deferred() {
    let resolve;
    let reject;
    const promise = new Promise((res, rej) => {
        resolve = res;
        reject = rej;
    });
    return { promise, resolve, reject };
}

function createFakeTimers() {
    let nextId = 1;
    const active = new Map();
    const cleared = [];
    return {
        active,
        cleared,
        setInterval(fn, ms) {
            const id = nextId++;
            active.set(id, { fn, ms });
            return id;
        },
        clearInterval(id) {
            if (active.has(id)) {
                active.delete(id);
                cleared.push(id);
            }
        },
    };
}

async function testSaveSurvivesModeSwitchAndTeardown() {
    const pendingRequests = [];
    const client = createClient({
        retryBaseMs: 0,
        fetchImpl: async (url, init) => {
            const gate = deferred();
            pendingRequests.push({ url, init, gate });
            if (init && init.signal) {
                init.signal.addEventListener('abort', () => {
                    gate.reject(new DOMException('aborted', 'AbortError'));
                }, { once: true });
            }
            return gate.promise;
        },
    });

    const pendingUpdates = new PendingUpdateQueue();
    pendingUpdates.upsert({ serial: 101, box_cat_ids: 'Twix' });

    let updateInfoCalls = 0;
    let unloadSyncCalls = 0;
    const statuses = [];
    const button = {
        disabled: false,
        textContent: 'Save All',
        attrs: new Map(),
        setAttribute(k, v) { this.attrs.set(k, v); },
        removeAttribute(k) { this.attrs.delete(k); },
    };
    let domAttached = true;

    const context = {
        AbortController,
        Date,
        Number,
        Array,
        String,
        encodeURIComponent,
        API_RETRY_MAX_ATTEMPTS: 1,
        SAVE_BATCH_MAX: 50,
        apiClient: client,
        pendingUpdates,
        labelerRequestController: new AbortController(),
        labelerActive: true,
        saveInFlight: false,
        getLabelerSessionId: () => 'sess-1',
        document: {
            getElementById: (id) => {
                if (!domAttached) return null;
                if (id === 'btn-save-all') return button;
                return null;
            },
        },
        unmarkRefSerialFlagged: () => {},
        setStatus: (msg) => { statuses.push(msg); },
        updateInfo: () => {
            if (!domAttached) throw new Error('DOM detached');
            updateInfoCalls += 1;
        },
        syncPendingUnloadWarning: () => { unloadSyncCalls += 1; },
    };

    context.boxEditRevision ??= 0;
    context.scheduleCanvasDraw ??= () => context.drawCanvas?.();
    context.updateInfo ??= () => {};
    vm.createContext(context);
    vm.runInContext([
        extract('ensureLabelerRequestController'),
        extract('apiPost'),
        extract('saveAllPending'),
    ].join('\n'), context);

    // 1. Mode switch while save is in flight
    const modeSwitchSave = context.saveAllPending();
    assert.equal(context.saveInFlight, true);
    assert.equal(pendingRequests.length, 1);

    context.labelerRequestController.abort();
    context.ensureLabelerRequestController();
    assert.equal(pendingRequests[0].init.signal?.aborted ?? false, false);

    pendingRequests[0].gate.resolve(new Response(
        JSON.stringify({ saved: 1, saved_serials: [101] }),
        { status: 200, headers: { 'Content-Type': 'application/json' } },
    ));
    await modeSwitchSave;

    assert.equal(context.saveInFlight, false);
    assert.equal(pendingUpdates.length, 0);
    assert.equal(updateInfoCalls, 1);
    assert.equal(button.disabled, true);
    assert.equal(button.textContent, 'Save All');
    assert.match(statuses.at(-1), /Saved 1 update/);

    // 2. Teardown while save is in flight (with detached DOM)
    pendingUpdates.upsert({ serial: 202, box_cat_ids: 'Mango' });
    const teardownSave = context.saveAllPending();
    assert.equal(context.saveInFlight, true);
    assert.equal(pendingRequests.length, 2);

    context.labelerActive = false;
    domAttached = false;
    context.labelerRequestController.abort();
    assert.equal(pendingRequests[1].init.signal?.aborted ?? false, false);

    pendingRequests[1].gate.resolve(new Response(
        JSON.stringify({ saved: 1, saved_serials: [202] }),
        { status: 200, headers: { 'Content-Type': 'application/json' } },
    ));
    await teardownSave;

    assert.equal(context.saveInFlight, false);
    assert.equal(pendingUpdates.length, 0);
    assert.equal(updateInfoCalls, 1);
    assert.equal(unloadSyncCalls, 1);
}

async function testPreclaimDeduplication() {
    const timers = createFakeTimers();

    async function runScenario(settleFn) {
        const claimRequests = [];
        let expiredCalls = 0;
        const diags = [];

        const context = {
            Date,
            Number,
            String,
            Map,
            setInterval: timers.setInterval,
            clearInterval: timers.clearInterval,
            CLAIM_HEARTBEAT_MS: 10000,
            CLAIM_ACQUIRE_TIMEOUT_MS: 5000,
            CLAIM_PRECLAIM_TIMEOUT_MS: 5000,
            labelerActive: true,
            sessionExpired: false,
            claimTimer: null,
            currentClaim: null,
            prefetchedClaims: new Map(),
            lastClaimErrorKind: '',
            lastClaimErrorMessage: '',
            apiPost: async (endpoint, payload) => {
                const gate = deferred();
                claimRequests.push({ endpoint, payload, gate });
                return gate.promise;
            },
            postUiDiag: async (event, data) => { diags.push({ event, data }); },
            handleSessionExpired: () => { expiredCalls += 1; context.sessionExpired = true; },
        };

        context.boxEditRevision ??= 0;
    context.scheduleCanvasDraw ??= () => context.drawCanvas?.();
    context.updateInfo ??= () => {};
    vm.createContext(context);
        vm.runInContext([
            extract('getApiErrorStatus'),
            extract('isNoImageApiError'),
            extract('isTransientApiError'),
            extract('isAuthApiError'),
            extract('classifyClaimError'),
            extract('stopClaimHeartbeat'),
            extract('startClaimHeartbeat'),
            extract('claimCacheKey'),
            extract('prunePrefetchedClaims'),
            extract('claimQueueItem'),
            extract('preclaimItem'),
        ].join('\n'), context);

        const item = { serial: 555 };
        context.preclaimItem(item, 'classify');
        assert.equal(claimRequests.length, 1);

        // Immediately invoke claimQueueItem while preclaim is still in flight.
        const claimPromise = context.claimQueueItem(item, 'classify');
        assert.equal(claimRequests.length, 1, 'Expected claimQueueItem to await in-flight preclaim');

        settleFn(claimRequests[0].gate);
        const result = await claimPromise;
        return { result, claimRequests, context, expiredCalls, diags };
    }

    // Granted
    const granted = await runScenario((gate) => gate.resolve({ granted: true }));
    assert.equal(granted.result, 'granted');
    assert.equal(granted.claimRequests.length, 1);
    assert.deepEqual({ ...granted.context.currentClaim }, { mode: 'classify', serial: 555 });
    assert.equal(granted.context.prefetchedClaims.size, 0);
    assert(granted.context.claimTimer !== null);
    granted.context.stopClaimHeartbeat();

    // Denied
    const denied = await runScenario((gate) => gate.resolve({ granted: false }));
    assert.equal(denied.result, 'denied');
    assert.equal(denied.claimRequests.length, 1);
    assert.equal(denied.context.currentClaim, null);
    assert.equal(denied.context.prefetchedClaims.size, 0);

    // Transient 503 -> retry
    const retry = await runScenario((gate) => gate.reject(new ApiError('API error: 503', { status: 503, retryable: true })));
    assert.equal(retry.result, 'retry');
    assert.equal(retry.claimRequests.length, 1);
    assert.equal(retry.context.lastClaimErrorKind, 'network');
    assert.equal(retry.diags.length, 1);
    assert.equal(retry.diags[0].event, 'claim_acquire_error');

    // HTTP 401 -> auth
    const auth = await runScenario((gate) => gate.reject(new ApiError('API error: 401', { status: 401, retryable: false })));
    assert.equal(auth.result, 'auth');
    assert.equal(auth.claimRequests.length, 1);
    assert.equal(auth.context.lastClaimErrorKind, 'auth');
    assert.equal(auth.expiredCalls, 1);
    assert.equal(auth.diags.length, 0);
}

async function testAuth401StopsRetriesAndTimers() {
    const timers = createFakeTimers();
    const overlays = [];
    const statuses = [];
    const diags = [];
    let waitCalls = 0;
    let claimAcquireCalls = 0;

    const context = {
        AbortController,
        Date,
        Math,
        Number,
        String,
        Map,
        setInterval: timers.setInterval,
        clearInterval: timers.clearInterval,
        CLAIM_HEARTBEAT_MS: 10000,
        CLAIM_ACQUIRE_TIMEOUT_MS: 5000,
        CLAIM_PRECLAIM_TIMEOUT_MS: 5000,
        CLAIM_RETRY_REFRESH_COOLDOWN_MS: 30000,
        SESSION_WARM_TICK_MS: 333,
        labelerActive: true,
        labelerMode: 'classify',
        sessionExpired: false,
        labelerRequestController: new AbortController(),
        loadCurrentItemModeToken: 1,
        loadCurrentItemInFlight: false,
        loadCurrentItemQueued: false,
        queue: [{ serial: 777 }],
        queueIndex: 0,
        modePositions: { classify: 0 },
        queueAdvanceMeta: {},
        currentClaim: { mode: 'classify', serial: 700 },
        prefetchedClaims: new Map(),
        lastClaimErrorKind: '',
        lastClaimErrorMessage: '',
        warmTimer: null,
        prefetchTimer: null,
        retrainPollId: null,
        claimTimer: null,
        document: { getElementById: () => null },
        apiGet: async () => ({ enabled: false }),
        apiPost: async (endpoint, payload) => {
            if (endpoint === '/api/labeler/claim' && payload.action === 'acquire') {
                claimAcquireCalls += 1;
                throw new ApiError('API error: 401', { status: 401, retryable: false });
            }
            return {};
        },
        runWarmTick: () => {},
        prefetchPredictions: () => {},
        prefetchImages: () => {},
        prefetchDetection: () => {},
        prefetchDetectionRefine: () => {},
        primeHotNextDetectItem: () => {},
        primeHotNextClassifyItem: () => {},
        prefetchManualCandidates: () => {},
        _cancelClassifyItemLoadOverlayWait: () => {},
        setWarmOverlay: (visible, title, sub, pct) => { overlays.push({ visible, title, sub, pct }); },
        setStatus: (msg) => { statuses.push(msg); },
        postUiDiag: async (event, data) => { diags.push({ event, data }); },
        waitMs: async () => { waitCalls += 1; },
        refreshQueueMode: async () => {},
        removeQueueItemAtIndex: () => {},
        applyModeQueue: () => {},
        updateInfo: () => {},
        releaseCurrentClaim: async () => {},
        clearCanvas: () => {},
    };

    context.boxEditRevision ??= 0;
    context.scheduleCanvasDraw ??= () => context.drawCanvas?.();
    context.updateInfo ??= () => {};
    vm.createContext(context);
    vm.runInContext([
        extract('getApiErrorStatus'),
        extract('isNoImageApiError'),
        extract('isTransientApiError'),
        extract('isAuthApiError'),
        extract('classifyClaimError'),
        extract('stopClaimHeartbeat'),
        extract('startClaimHeartbeat'),
        extract('handleSessionExpired'),
        extract('formatRetrainStatus'),
        extract('refreshRetrainStatus'),
        extract('startRetrainStatusPoll'),
        extract('stopRetrainStatusPoll'),
        extract('togglePrefetchTimer'),
        extract('startWarmLoop'),
        extract('stopWarmLoop'),
        extract('claimCacheKey'),
        extract('prunePrefetchedClaims'),
        extract('claimQueueItem'),
        extract('preclaimItem'),
        extract('loadCurrentItem'),
    ].join('\n'), context);

    // Start all 4 background timers before 401 occurs.
    context.startWarmLoop();
    context.togglePrefetchTimer(true);
    context.startRetrainStatusPoll();
    context.startClaimHeartbeat();
    assert.equal(timers.active.size, 4);

    // Trigger loadCurrentItem() and queue a second call while it is in flight.
    const loadPromise = context.loadCurrentItem();
    await context.loadCurrentItem();
    assert.equal(context.loadCurrentItemQueued, true);
    await loadPromise;

    assert.equal(claimAcquireCalls, 1, 'Must not retry after HTTP 401');
    assert.equal(waitCalls, 0, 'Must exit immediately without waiting 4s');
    assert.equal(diags.filter((d) => d.event === 'claim_retry').length, 0);
    assert.equal(context.sessionExpired, true);
    assert.equal(context.labelerRequestController.signal.aborted, true);
    assert.equal(context.warmTimer, null);
    assert.equal(context.prefetchTimer, null);
    assert.equal(context.retrainPollId, null);
    assert.equal(context.claimTimer, null);
    assert.equal(timers.active.size, 0, 'All 4 timers must be cleared');
    assert.equal(overlays.length, 1);
    assert.equal(overlays[0].visible, true);
    assert.equal(overlays[0].title, 'Session expired');
    assert.match(statuses.at(-1), /session expired/i);

    // Attempting to restart timers or load again while expired must be a no-op.
    context.startWarmLoop();
    context.togglePrefetchTimer(true);
    context.startRetrainStatusPoll();
    context.startClaimHeartbeat();
    context.preclaimItem({ serial: 888 }, 'classify');
    await context.loadCurrentItem();
    assert.equal(timers.active.size, 0);
    assert.equal(claimAcquireCalls, 1);
}

function createDetectorHarness(overrides = {}) {
    const apiCalls = [];
    const warmCalls = [];
    const waitCalls = [];
    const statuses = [];
    const autoSkips = [];
    const detectPrefetch = new Map();
    let drawCalls = 0;
    let updateInfoCalls = 0;

    const context = {
        Array,
        Boolean,
        Error,
        Math,
        Map,
        Number,
        Object,
        Set,
        String,
        DETECTOR_MANUAL_REFINE_PASSES: 1,
        labelerActive: true,
        labelerMode: 'detect',
        loadCurrentItemModeToken: 1,
        currentSerial: 101,
        currentItem: { serial: 101, url: 'https://example.com/101.jpg' },
        currentBoxes: [],
        currentSamMaskTiles: [],
        currentLabels: [],
        selectedBoxIdx: 0,
        boxesTouched: false,
        boxEditRevision: 0,
        detectorRequestToken: 0,
        detectAutoRefineInFlight: new Set(),
        detectExtraRefinedSerials: new Set(),
        detectPrefetch,
        apiPost: async (endpoint, payload, opts) => {
            const gate = deferred();
            apiCalls.push({ endpoint, payload, opts, gate });
            return gate.promise;
        },
        warmCachedImage: async (serial) => {
            const gate = deferred();
            warmCalls.push({ serial, gate });
            return gate.promise;
        },
        waitMs: async (ms) => {
            const gate = deferred();
            waitCalls.push({ ms, gate });
            return gate.promise;
        },
        parseYoloBoxes: (text) => {
            if (!text || !String(text).trim()) return [];
            return String(text).trim().split('\n').map((line) => {
                const [cx, cy, w, h] = line.trim().split(/\s+/).map(Number);
                return { cx, cy, w, h };
            });
        },
        normalizeSamMaskTiles: (tiles) => (Array.isArray(tiles) ? tiles.slice() : []),
        detectRefineSucceeded: (diag, count) => count > 0 && diag?.ok !== false,
        _getDetectEntry: (key) => detectPrefetch.get(String(key)) || null,
        setDetectEntry: (key, raw, refined, ready, diag, polygons, tiles) => {
            detectPrefetch.set(String(key), { raw, refined, ready, diag, polygons, tiles });
        },
        getDrawParams: () => ({ imgW: 1000, imgH: 800, scale: 1 }),
        drawCanvas: () => { drawCalls += 1; },
        setStatus: (msg) => { statuses.push(msg); },
        updateInfo: () => { updateInfoCalls += 1; },
        autoSkipCurrentItem: (reason, extra) => { autoSkips.push({ reason, extra }); },
        ...overrides,
    };

    context.boxEditRevision ??= 0;
    context.scheduleCanvasDraw ??= () => context.drawCanvas?.();
    context.updateInfo ??= () => {};
    vm.createContext(context);
    vm.runInContext([
        extract('isNoImageApiError'),
        extract('isAbortApiError'),
        extract('beginDetectorRequestContext'),
        extract('isDetectorRequestStale'),
        extract('runDetection'),
        extract('runSamRefine'),
        extract('autoRefineCurrent'),
        extract('nudgeBox'),
        extract('addBox'),
        extract('deleteSelectedBox'),
    ].join('\n'), context);

    return {
        context,
        apiCalls,
        warmCalls,
        waitCalls,
        statuses,
        autoSkips,
        detectPrefetch,
        get drawCalls() { return drawCalls; },
        get updateInfoCalls() { return updateInfoCalls; },
    };
}

async function testAdvanceDuringDetection() {
    const h = createDetectorHarness();
    const { context } = h;

    const detectA = context.runDetection();
    assert.equal(h.apiCalls.length, 1);
    assert.equal(h.apiCalls[0].endpoint, '/api/labeler/detect');
    assert.equal(h.apiCalls[0].payload.serial, 101);
    assert.equal(h.apiCalls[0].payload.url, 'https://example.com/101.jpg');

    // User advances to photo B before photo A detection finishes.
    context.currentSerial = 202;
    context.currentItem = { serial: 202, url: 'https://example.com/202.jpg' };
    const photoBBoxes = [{ cx: 0.3, cy: 0.4, w: 0.2, h: 0.2 }];
    const photoBTiles = [{ tile: 'b-tile' }];
    context.currentBoxes = photoBBoxes.map((b) => ({ ...b }));
    context.currentSamMaskTiles = photoBTiles.slice();
    context.selectedBoxIdx = 0;
    context.boxesTouched = false;
    context.boxEditRevision += 1;
    context.setDetectEntry('202', '0.3 0.4 0.2 0.2', '0.3 0.4 0.2 0.2', true, null, [], photoBTiles);
    h.statuses.push('Ready - sn202');

    // Photo A resolves late.
    h.apiCalls[0].gate.resolve({
        boxes_yolo: '0.5 0.5 0.4 0.4',
        raw_boxes_yolo: '0.5 0.5 0.4 0.4',
        sam_refined: true,
        sam_mask_tiles: [{ tile: 'a-tile' }],
    });
    await detectA;

    assert.deepEqual(context.currentBoxes, photoBBoxes);
    assert.deepEqual(context.currentSamMaskTiles, photoBTiles);
    assert.equal(h.detectPrefetch.get('202').refined, '0.3 0.4 0.2 0.2');
    assert.equal(h.detectPrefetch.has('101'), false);
    assert.equal(context.detectExtraRefinedSerials.has('101'), false);
    assert.equal(context.detectExtraRefinedSerials.has('202'), false);
    assert.equal(h.statuses.at(-1), 'Ready - sn202');
    assert.equal(h.drawCalls, 0);
    assert.equal(h.updateInfoCalls, 0);
}

async function testAdvanceDuringDetectionRetryAndStaleNoImageSkip() {
    // 1. Advance during retry loop stops subsequent warm/wait/retry calls and uses captured serial.
    const h = createDetectorHarness();
    const { context } = h;

    const detectA = context.runDetection();
    assert.equal(h.apiCalls.length, 1);

    // First attempt fails with no-image error.
    h.apiCalls[0].gate.reject(new ApiError('API error: 400 No image available', { status: 400 }));
    await new Promise((resolve) => setImmediate(resolve));

    assert.equal(h.warmCalls.length, 1);
    assert.equal(h.warmCalls[0].serial, 101);

    // Advance to photo B while warmCachedImage is awaiting.
    context.currentSerial = 202;
    context.currentItem = { serial: 202, url: 'https://example.com/202.jpg' };
    context.currentBoxes = [{ cx: 0.2, cy: 0.2, w: 0.1, h: 0.1 }];
    context.boxEditRevision += 1;
    h.statuses.push('Ready - sn202');

    h.warmCalls[0].gate.resolve();
    await detectA;

    assert.equal(h.waitCalls.length, 0, 'Must not call waitMs after becoming stale');
    assert.equal(h.apiCalls.length, 1, 'Must not issue retry detect after becoming stale');
    assert.equal(h.autoSkips.length, 0, 'Must not auto-skip photo B');
    assert.equal(h.statuses.at(-1), 'Ready - sn202');
    assert.deepEqual(context.currentBoxes, [{ cx: 0.2, cy: 0.2, w: 0.1, h: 0.1 }]);

    // 2. Stale no-image error on initial call after advancing never calls autoSkipCurrentItem.
    const h2 = createDetectorHarness();
    const detectA2 = h2.context.runDetection();
    h2.context.currentSerial = 303;
    h2.context.currentItem = { serial: 303, url: 'https://example.com/303.jpg' };
    h2.context.boxEditRevision += 1;
    h2.statuses.push('Ready - sn303');

    h2.apiCalls[0].gate.reject(new ApiError('API error: 400 No image available', { status: 400 }));
    await detectA2;

    assert.equal(h2.warmCalls.length, 0);
    assert.equal(h2.autoSkips.length, 0);
    assert.equal(h2.statuses.at(-1), 'Ready - sn303');
}

async function testManualEditDuringSamRefineDiscardsStaleResponse() {
    for (const editKind of ['nudge', 'add', 'delete']) {
        const initialBoxes = [
            { cx: 0.5, cy: 0.5, w: 0.3, h: 0.3 },
            { cx: 0.2, cy: 0.2, w: 0.1, h: 0.1 },
        ];
        const h = createDetectorHarness({
            currentBoxes: initialBoxes.map((b) => ({ ...b })),
            currentSamMaskTiles: [null, null],
            currentLabels: ['', ''],
        });
        const { context } = h;
        const revBefore = context.boxEditRevision;

        const refinePromise = context.runSamRefine();
        assert.equal(h.apiCalls.length, 1);
        assert.equal(h.apiCalls[0].endpoint, '/api/labeler/refine');

        if (editKind === 'nudge') {
            context.nudgeBox('br', 20, 10);
        } else if (editKind === 'add') {
            context.addBox();
        } else {
            context.deleteSelectedBox();
        }
        assert.equal(context.boxEditRevision, revBefore + 1, `Expected ${editKind} to increment boxEditRevision`);
        const boxesAfterEdit = context.currentBoxes.map((b) => ({ ...b }));
        const statusAfterEdit = h.statuses.at(-1);
        const drawsAfterEdit = h.drawCalls;

        h.apiCalls[0].gate.resolve({
            boxes_yolo: '0.8 0.8 0.1 0.1',
            sam_mask_tiles: [{ tile: 'stale-refine' }],
            refine_diag: { ok: true },
        });
        await refinePromise;

        assert.deepEqual(context.currentBoxes.map((b) => ({ ...b })), boxesAfterEdit, `Manual ${editKind} must be preserved`);
        assert.equal(h.detectPrefetch.has('101'), false, `Stale refine after ${editKind} must not write cache`);
        assert.equal(context.detectExtraRefinedSerials.has('101'), false);
        assert.equal(h.statuses.at(-1), statusAfterEdit);
        assert.equal(h.drawCalls, drawsAfterEdit);
    }
}

async function testManualEditBeforeSamRefineAppliesRefinement() {
    const h = createDetectorHarness({
        currentBoxes: [{ cx: 0.5, cy: 0.5, w: 0.3, h: 0.3 }],
        currentSamMaskTiles: [null],
    });
    const { context } = h;

    // User manually nudges the box first (boxesTouched becomes true).
    context.nudgeBox('br', 20, 10);
    assert.equal(context.boxesTouched, true);
    assert.equal(context.boxEditRevision, 1);

    // Then user presses 'e' to refine the edited box, with no further edits while in flight.
    const refinePromise = context.runSamRefine();
    assert.equal(h.apiCalls.length, 1);
    assert.equal(h.apiCalls[0].endpoint, '/api/labeler/refine');

    h.apiCalls[0].gate.resolve({
        boxes_yolo: '0.52 0.51 0.31 0.31',
        sam_mask_tiles: [{ tile: 'refined-tile' }],
        refine_diag: { ok: true },
    });
    await refinePromise;

    assert.deepEqual(context.currentBoxes, [{ cx: 0.52, cy: 0.51, w: 0.31, h: 0.31 }]);
    assert.deepEqual(context.currentSamMaskTiles, [{ tile: 'refined-tile' }]);
    assert.equal(h.detectPrefetch.get('101').refined, '0.52 0.51 0.31 0.31');
    assert.equal(context.detectExtraRefinedSerials.has('101'), true);
    assert.equal(h.statuses.at(-1), 'Refined 1 box(es)');
    assert.equal(h.updateInfoCalls, 1);
}

async function testModeSwitchAndTeardownDuringDetectorFlows() {
    // 1. Mode switch during autoRefineCurrent drops response and cleans up in-flight tracking.
    const hAuto = createDetectorHarness({
        currentBoxes: [{ cx: 0.4, cy: 0.4, w: 0.2, h: 0.2 }],
        currentSamMaskTiles: [null],
    });
    const autoPromise = hAuto.context.autoRefineCurrent();
    assert.equal(hAuto.apiCalls.length, 1);
    assert.equal(hAuto.context.detectAutoRefineInFlight.has('101'), true);

    hAuto.context.labelerMode = 'classify';
    hAuto.context.loadCurrentItemModeToken += 1;
    hAuto.statuses.push('Switching to classify...');

    hAuto.apiCalls[0].gate.resolve({
        boxes_yolo: '0.9 0.9 0.1 0.1',
        sam_mask_tiles: [{ tile: 'stale-auto' }],
        refine_diag: { ok: true },
    });
    await autoPromise;

    assert.equal(hAuto.context.detectAutoRefineInFlight.has('101'), false);
    assert.deepEqual(hAuto.context.currentBoxes, [{ cx: 0.4, cy: 0.4, w: 0.2, h: 0.2 }]);
    assert.equal(hAuto.detectPrefetch.has('101'), false);
    assert.equal(hAuto.context.detectExtraRefinedSerials.has('101'), false);
    assert.equal(hAuto.statuses.at(-1), 'Switching to classify...');
    assert.equal(hAuto.drawCalls, 0);

    // 2. Teardown / aborted failures during runDetection and runSamRefine exit silently.
    const hDetect = createDetectorHarness();
    const detectPromise = hDetect.context.runDetection();
    hDetect.context.labelerActive = false;
    hDetect.context.loadCurrentItemModeToken += 1;
    const detectStatusBefore = hDetect.statuses.at(-1);
    hDetect.apiCalls[0].gate.reject(new ApiError('API request canceled', { code: 'aborted' }));
    await detectPromise;
    assert.equal(hDetect.autoSkips.length, 0);
    assert.equal(hDetect.statuses.at(-1), detectStatusBefore);

    const hRefine = createDetectorHarness({
        currentBoxes: [{ cx: 0.4, cy: 0.4, w: 0.2, h: 0.2 }],
        currentSamMaskTiles: [null],
    });
    const refinePromise = hRefine.context.runSamRefine();
    hRefine.context.labelerActive = false;
    hRefine.context.loadCurrentItemModeToken += 1;
    const refineStatusBefore = hRefine.statuses.at(-1);
    hRefine.apiCalls[0].gate.reject(new ApiError('API request canceled', { code: 'aborted' }));
    await refinePromise;
    assert.equal(hRefine.statuses.at(-1), refineStatusBefore);
    assert.equal(hRefine.detectPrefetch.has('101'), false);
}

async function main() {
    await testSaveSurvivesModeSwitchAndTeardown();
    await testPreclaimDeduplication();
    await testAuth401StopsRetriesAndTimers();
    await testAdvanceDuringDetection();
    await testAdvanceDuringDetectionRetryAndStaleNoImageSkip();
    await testManualEditDuringSamRefineDiscardsStaleResponse();
    await testManualEditBeforeSamRefineAppliesRefinement();
    await testModeSwitchAndTeardownDuringDetectorFlows();
    console.log('labeler lifecycle guards: all checks passed');
}

main().catch((error) => {
    console.error(error);
    process.exitCode = 1;
});
