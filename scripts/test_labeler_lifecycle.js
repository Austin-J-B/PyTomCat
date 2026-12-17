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

async function main() {
    await testSaveSurvivesModeSwitchAndTeardown();
    await testPreclaimDeduplication();
    await testAuth401StopsRetriesAndTimers();
    console.log('labeler lifecycle guards: all checks passed');
}

main().catch((error) => {
    console.error(error);
    process.exitCode = 1;
});
