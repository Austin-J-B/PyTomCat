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

function createLoadPredictionsHarness(overrides = {}) {
    const identifyRequests = [];
    const renderSnapshots = [];
    const statuses = [];
    const predCache = new Map();
    const listEl = {
        innerHTML: '',
        items: [],
        querySelectorAll(selector) {
            if (selector === '.prediction-item') return this.items;
            return [];
        },
    };

    const context = {
        Array,
        Map,
        Math,
        Number,
        Set,
        String,
        CLASSIFY_REFS_PER_CAT_TARGET: 3,
        CLASSIFY_WARM_JOIN_TIMEOUT_MS: 1000,
        labelerMode: 'classify',
        currentSerial: 101,
        currentItem: { serial: 101, url: '/img/101.jpg' },
        currentBoxes: [{ cx: 0.5, cy: 0.5, w: 0.2, h: 0.2 }],
        currentLabels: [''],
        currentCropIdx: 0,
        currentPredictions: [],
        loadPredictionsBusy: false,
        loadPredictionsQueued: false,
        loadPredictionsQueuedForce: false,
        classifierWarmItemKey: '101',
        predCache,
        classifyWarmInFlight: new Set(),
        document: {
            getElementById(id) {
                if (id === 'predictions-list') return listEl;
                return null;
            },
        },
        getPredCacheKey: (item) => (item ? `sn:${item.serial}` : ''),
        _getPredCache: (key) => predCache.get(key) || null,
        _setPredCache: (key, value) => { predCache.set(key, value); },
        clampPredictionCropIdx: () => {},
        _predictionLoadedRefDepthForCrop: () => ({ targetCount: 0, candidatesAtDepth: 0 }),
        _predictionLoadedRefCoverageForCrop: () => ({ candidatesWithRefs: 1, targetCount: 1 }),
        _predictionHasOptionsForCrop: (preds, cropIdx) => Boolean(
            Array.isArray(preds)
            && preds[cropIdx]
            && Array.isArray(preds[cropIdx].predictions)
            && preds[cropIdx].predictions.length > 0,
        ),
        _predictionRefsAtTargetForCrop: () => true,
        _predictionRefsSufficientForCrop: () => true,
        prefetchDisplayRefsForCrop: () => {},
        prefetchUpcomingClassifyCrop: async () => {},
        primeHotNextClassifyItem: () => {},
        _refreshCurrentPredictionRefs: async () => {},
        postUiDiag: async () => {},
        compactRefImageQueueDiag: () => ({}),
        _waitFor: async () => false,
        setStatus: (msg) => { statuses.push(msg); },
        isNoImageApiError: () => false,
        warmCachedImage: async () => {},
        waitMs: async () => {},
        mergePredictionResults: (cached, incoming) => (
            Array.isArray(incoming) && incoming.length ? incoming : (cached || [])
        ),
        clearClassifyPrefetchFailure: () => {},
        _isClassifyItemLoadOverlayWaitActive: () => false,
        _isCurrentClassifyItemDisplayReady: () => true,
        setWarmOverlay: () => {},
        pushCropLabelUndo: () => {},
        drawCanvas: () => {},
        saveAndAdvance: () => {},
        advanceManualCursor: () => {},
        renderPredictions: () => {
            const cropPred = context.currentPredictions[context.currentCropIdx];
            const names = cropPred && Array.isArray(cropPred.predictions)
                ? cropPred.predictions.map((p) => p.name)
                : [];
            listEl.items = names.map((name) => ({
                querySelector: (sel) => (sel === '.pred-name' ? { textContent: name } : null),
            }));
            listEl.innerHTML = names.length ? names.join(',') : 'No predictions';
            renderSnapshots.push({
                serial: context.currentSerial,
                cropIdx: context.currentCropIdx,
                predCount: context.currentPredictions.length,
                names,
                innerHTML: listEl.innerHTML,
            });
        },
        postClassifyIdentify: async (item, boxes, opts) => {
            const gate = deferred();
            identifyRequests.push({
                serial: item ? item.serial : null,
                boxes: boxes.slice(),
                opts: { ...opts },
                gate,
            });
            return gate.promise;
        },
        ...overrides,
    };

    context.boxEditRevision ??= 0;
    context.scheduleCanvasDraw ??= () => context.drawCanvas?.();
    context.updateInfo ??= () => {};
    vm.createContext(context);
    vm.runInContext([
        extract('loadPredictions'),
        extract('selectPrediction'),
        extract('markNeedsReview'),
        extract('rejectCrop'),
        extract('advanceCrop'),
    ].join('\n'), context);

    return { context, identifyRequests, renderSnapshots, statuses, listEl };
}

async function flushMicrotasks(turns = 6) {
    for (let i = 0; i < turns; i++) {
        await Promise.resolve();
    }
}

async function testLoadPredictionsQueuedRerunAndForcePreservation() {
    // 1. Overlapping non-forced loadPredictions after a stale item switch.
    {
        const { context, identifyRequests, renderSnapshots } = createLoadPredictionsHarness();

        const firstRun = context.loadPredictions();
        assert.equal(context.loadPredictionsBusy, true);
        assert.equal(identifyRequests.length, 1);
        assert.equal(identifyRequests[0].serial, 101);

        // User advances to item 202 while item 101's request is still in flight.
        context.currentSerial = 202;
        context.currentItem = { serial: 202, url: '/img/202.jpg' };
        context.currentPredictions = [];
        await context.loadPredictions();
        assert.equal(context.loadPredictionsQueued, true);
        assert.equal(context.loadPredictionsQueuedForce, false);
        assert.equal(identifyRequests.length, 1, 'Queued call must wait for in-flight call');

        // Settle stale item 101 request -> must exit early and rerun for item 202.
        identifyRequests[0].gate.resolve({
            results: [{ predictions: [{ name: 'StaleCat' }] }],
        });
        await firstRun;
        await flushMicrotasks();

        assert.equal(identifyRequests.length, 2, 'Queued non-forced rerun must fire for item 202');
        assert.equal(identifyRequests[1].serial, 202);
        assert.equal(context.loadPredictionsQueued, false);
        assert.equal(context.loadPredictionsQueuedForce, false);
        assert.equal(renderSnapshots.length, 0, 'Stale item 101 predictions must not render');

        identifyRequests[1].gate.resolve({
            results: [{ predictions: [{ name: 'FreshCat' }] }],
        });
        await flushMicrotasks();

        assert.equal(context.loadPredictionsBusy, false);
        assert.equal(context.loadPredictionsQueued, false);
        assert.equal(context.loadPredictionsQueuedForce, false);
        assert.equal(renderSnapshots.length, 1);
        assert.equal(renderSnapshots[0].serial, 202);
        assert.deepEqual(renderSnapshots[0].names, ['FreshCat']);
    }

    // 2. Forced call followed by non-forced call while busy must preserve force=true.
    {
        const { context, identifyRequests, renderSnapshots } = createLoadPredictionsHarness();

        const firstRun = context.loadPredictions();
        assert.equal(identifyRequests.length, 1);

        await context.loadPredictions(true);
        await context.loadPredictions(false);
        assert.equal(context.loadPredictionsQueued, true);
        assert.equal(context.loadPredictionsQueuedForce, true);

        // Even though firstRun populates currentPredictions & predCache for item 101,
        // the queued rerun must preserve force=true and issue a fresh identify call.
        identifyRequests[0].gate.resolve({
            results: [{ predictions: [{ name: 'InitialCat' }] }],
        });
        await firstRun;
        await flushMicrotasks();

        assert.equal(identifyRequests.length, 2, 'Queued forced rerun must bypass cache');
        assert.equal(context.loadPredictionsQueued, false);
        assert.equal(context.loadPredictionsQueuedForce, false);

        identifyRequests[1].gate.resolve({
            results: [{ predictions: [{ name: 'RefreshedCat' }] }],
        });
        await flushMicrotasks();

        assert.equal(context.loadPredictionsBusy, false);
        assert.deepEqual(renderSnapshots.at(-1).names, ['RefreshedCat']);
    }

    // 3. Non-forced queued call for same photo serves from currentPredictions without a 2nd request.
    {
        const { context, identifyRequests, renderSnapshots } = createLoadPredictionsHarness();

        const firstRun = context.loadPredictions();
        assert.equal(identifyRequests.length, 1);

        // Simulate onImageLoad calling loadPredictions() without force while busy.
        await context.loadPredictions();
        assert.equal(context.loadPredictionsQueued, true);
        assert.equal(context.loadPredictionsQueuedForce, false);

        identifyRequests[0].gate.resolve({
            results: [{ predictions: [{ name: 'CachedCat' }] }],
        });
        await firstRun;
        await flushMicrotasks();

        assert.equal(identifyRequests.length, 1, 'Same-photo non-forced rerun should hit currentPredictions fast path');
        assert.equal(context.loadPredictionsBusy, false);
        assert.equal(context.loadPredictionsQueued, false);
        assert.equal(context.loadPredictionsQueuedForce, false);
        assert.equal(renderSnapshots.length, 2);
        assert.deepEqual(renderSnapshots.at(-1).names, ['CachedCat']);
    }
}

async function testLoadPredictionsModeSwitchCancelsQueuedRerun() {
    const { context, identifyRequests, renderSnapshots } = createLoadPredictionsHarness();

    const firstRun = context.loadPredictions();
    assert.equal(context.loadPredictionsBusy, true);
    assert.equal(identifyRequests.length, 1);

    await context.loadPredictions(true);
    assert.equal(context.loadPredictionsQueued, true);
    assert.equal(context.loadPredictionsQueuedForce, true);

    // Leave classify mode before the in-flight request settles.
    context.labelerMode = 'detect';
    identifyRequests[0].gate.reject(new Error('aborted'));
    await firstRun;
    await flushMicrotasks();

    assert.equal(identifyRequests.length, 1, 'Mode switch must cancel queued rerun');
    assert.equal(renderSnapshots.length, 0);
    assert.equal(context.loadPredictionsBusy, false);
    assert.equal(context.loadPredictionsQueued, false);
    assert.equal(context.loadPredictionsQueuedForce, false);
    assert.equal(context.classifierWarmItemKey, '');

    // Ensure teardownLabeler also resets loadPredictionsQueued.
    assert.match(extract('teardownLabeler'), /loadPredictionsQueued\s*=\s*false;/);
}

async function testCropAdvancementDoesNotBlankPredictionsList() {
    const actions = [
        {
            name: 'selectPrediction',
            run: (ctx) => ctx.selectPrediction(1),
            expectedLabel: 'Twix',
        },
        {
            name: 'markNeedsReview',
            run: (ctx) => ctx.markNeedsReview(),
            expectedLabel: 'NeedsReview',
        },
        {
            name: 'rejectCrop',
            run: (ctx) => ctx.rejectCrop(),
            expectedLabel: 'Rejected',
        },
    ];

    for (const action of actions) {
        const twoCropPreds = [
            { predictions: [{ name: 'Twix' }] },
            { predictions: [{ name: 'Mango' }] },
        ];
        const { context, identifyRequests, renderSnapshots, listEl } = createLoadPredictionsHarness({
            currentBoxes: [
                { cx: 0.25, cy: 0.5, w: 0.2, h: 0.2 },
                { cx: 0.75, cy: 0.5, w: 0.2, h: 0.2 },
            ],
            currentLabels: ['', ''],
            currentCropIdx: 0,
            currentPredictions: twoCropPreds,
        });

        // Initial render for crop 0 so selectPrediction can read .pred-name.
        context.renderPredictions();
        assert.equal(listEl.innerHTML, 'Twix');
        renderSnapshots.length = 0;

        action.run(context);
        await flushMicrotasks();

        assert.equal(context.currentLabels[0], action.expectedLabel, `${action.name} should record crop 0 label`);
        assert.equal(context.currentCropIdx, 1, `${action.name} should advance to crop 1`);
        assert.equal(context.currentPredictions.length, 2, `${action.name} must not clear currentPredictions`);
        assert.equal(identifyRequests.length, 0, `${action.name} should reuse currentPredictions for crop 1`);
        assert.equal(renderSnapshots.length, 1, `${action.name} should render once during advanceCrop`);
        assert.equal(renderSnapshots[0].cropIdx, 1);
        assert.equal(renderSnapshots[0].predCount, 2);
        assert.deepEqual(renderSnapshots[0].names, ['Mango']);
        assert.equal(listEl.innerHTML, 'Mango');
    }
}

async function main() {
    await testSaveSurvivesModeSwitchAndTeardown();
    await testPreclaimDeduplication();
    await testAuth401StopsRetriesAndTimers();
    await testLoadPredictionsQueuedRerunAndForcePreservation();
    await testLoadPredictionsModeSwitchCancelsQueuedRerun();
    await testCropAdvancementDoesNotBlankPredictionsList();
    console.log('labeler lifecycle guards: all checks passed');
}

main().catch((error) => {
    console.error(error);
    process.exitCode = 1;
});
