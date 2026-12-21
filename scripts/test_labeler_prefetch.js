'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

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

function extractConst(name) {
    const match = source.match(new RegExp(`^    const ${name} = ([^;]+);`, 'm'));
    assert(match, `Could not find const ${name}`);
    return match[0];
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

async function flushMicrotasks(turns = 6) {
    for (let i = 0; i < turns; i++) {
        await Promise.resolve();
    }
}

function testPrefetchConstantsDeclared() {
    const ctx = {};
    vm.createContext(ctx);
    vm.runInContext([
        extractConst('PREFETCH_AHEAD'),
        extractConst('PREFETCH_CONCURRENCY'),
        extractConst('DETECT_PREFETCH_AHEAD'),
        extractConst('DETECT_PREFETCH_CONCURRENCY'),
        extractConst('DETECT_PREFETCH_COOLDOWN_MS'),
        extractConst('DETECT_REFINE_PREFETCH_AHEAD'),
        'this.constants = { PREFETCH_AHEAD, PREFETCH_CONCURRENCY, DETECT_PREFETCH_AHEAD, DETECT_PREFETCH_CONCURRENCY, DETECT_PREFETCH_COOLDOWN_MS, DETECT_REFINE_PREFETCH_AHEAD };',
    ].join('\n'), ctx);

    assert.equal(ctx.constants.DETECT_PREFETCH_AHEAD, 6);
    assert.equal(ctx.constants.DETECT_PREFETCH_CONCURRENCY, 2);
    assert.equal(ctx.constants.PREFETCH_AHEAD, 6);
    assert.equal(ctx.constants.PREFETCH_CONCURRENCY, 2);
}

async function testPrefetchDetectionWindowConcurrencyAndCancellation() {
    let now = 5000;
    const inFlight = new Map();
    const dispatched = [];
    const readySerials = new Set();

    const queue = Array.from({ length: 10 }, (_, idx) => ({
        serial: 100 + idx,
        url: `/img/${100 + idx}`,
    }));

    const context = {
        Date: { now: () => now },
        Math,
        Number,
        String,
        Set,
        Map,
        Promise,
        labelerActive: true,
        labelerMode: 'detect',
        queue,
        queueIndex: 0,
        lastDetectPrefetch: 0,
        detectPrefetchEpoch: 1,
        detectPrefetchRunning: false,
        detectPrefetchRequested: false,
        detectPrefetchInFlight: new Set(),
        detectWarmInFlight: new Set(),
        detectPrimeInFlight: new Set(),
        isDetectItemWarmReady: (item) => readySerials.has(String(item.serial)),
        isDetectWarmBlocked: () => false,
        ensureDetectItemReady: (item) => {
            const key = String(item.serial);
            const gate = deferred();
            context.detectWarmInFlight.add(key);
            inFlight.set(key, gate);
            dispatched.push(key);
            return gate.promise.finally(() => {
                context.detectWarmInFlight.delete(key);
                inFlight.delete(key);
            });
        },
    };

    context.boxEditRevision ??= 0;
    context.scheduleCanvasDraw ??= () => context.drawCanvas?.();
    context.updateInfo ??= () => {};
    vm.createContext(context);
    vm.runInContext([
        extractConst('DETECT_PREFETCH_AHEAD'),
        extractConst('DETECT_PREFETCH_CONCURRENCY'),
        extractConst('DETECT_PREFETCH_COOLDOWN_MS'),
        extract('countActiveDetectInFlight'),
        extract('prefetchDetection'),
    ].join('\n'), context);

    // 1. Dispatches 2 items concurrently within DETECT_PREFETCH_AHEAD without throwing ReferenceError.
    context.prefetchDetection();
    await flushMicrotasks();
    assert.deepEqual(dispatched, ['101', '102']);
    assert.equal(inFlight.size, 2, 'Expected 2 concurrent detect requests');
    assert.equal(context.detectPrefetchInFlight.size, 2);
    assert.equal(context.countActiveDetectInFlight(), 2);

    // 2. Calling again after cooldown while 2 slots are full does not exceed cap.
    now += 2000;
    context.prefetchDetection();
    await flushMicrotasks();
    assert.deepEqual(dispatched, ['101', '102']);
    assert.equal(inFlight.size, 2);

    // 3. Completing 1 request frees a slot; next call dispatches 103 while 102 stays pending.
    readySerials.add('101');
    inFlight.get('101').resolve(true);
    await flushMicrotasks();
    assert.equal(inFlight.size, 1);
    assert.equal(context.countActiveDetectInFlight(), 1);

    now += 2000;
    context.prefetchDetection();
    await flushMicrotasks();
    assert.deepEqual(dispatched, ['101', '102', '103']);
    assert.equal(inFlight.size, 2);

    // Resolve remaining in-flight requests.
    readySerials.add('102');
    readySerials.add('103');
    inFlight.get('102').resolve(true);
    inFlight.get('103').resolve(true);
    await flushMicrotasks();
    assert.equal(context.detectPrefetchRunning, false);

    // 4. Items beyond DETECT_PREFETCH_AHEAD (index 7..9 when queueIndex=0) are NOT scheduled.
    for (const s of ['104', '105', '106']) readySerials.add(s);
    now += 2000;
    context.prefetchDetection();
    await flushMicrotasks();
    assert.deepEqual(dispatched, ['101', '102', '103'], 'Items beyond DETECT_PREFETCH_AHEAD must not be prefetched');

    // 5. Mode-switch epoch bump prevents stale cleanup from clobbering new state, and inactive labeler is a no-op.
    readySerials.delete('104');
    now += 2000;
    context.prefetchDetection();
    await flushMicrotasks();
    assert.deepEqual(dispatched, ['101', '102', '103', '104']);
    const staleGate = inFlight.get('104');
    context.detectPrefetchEpoch += 1;
    context.detectPrefetchInFlight.clear();
    context.detectPrefetchInFlight.add('104');
    staleGate.resolve(true);
    await flushMicrotasks();
    assert.equal(context.detectPrefetchInFlight.has('104'), true, 'Stale epoch completion must not delete newer epoch key');
    context.detectPrefetchInFlight.clear();

    context.labelerActive = false;
    readySerials.delete('105');
    now += 2000;
    context.prefetchDetection();
    await flushMicrotasks();
    assert.deepEqual(dispatched, ['101', '102', '103', '104'], 'Inactive labeler must not prefetch');
}

async function testLoadCurrentItemTimerAndLoadQueueGuard() {
    async function runFlow({ throwInPrefetch = false } = {}) {
        const calls = [];
        let timerCallback = null;

        const queue = [
            { serial: 200, url: '/img/200', boxes: '', box_cat_ids: '' },
            { serial: 201, url: '/img/201', boxes: '', box_cat_ids: '' },
            { serial: 202, url: '/img/202', boxes: '', box_cat_ids: '' },
        ];

        const queueErrors = [];
        const context = {
            Date,
            Math,
            Number,
            String,
            Array,
            Set,
            Map,
            Promise,
            console: {
                warn: () => {},
                error: (...args) => { queueErrors.push(args); },
            },
            document: { getElementById: () => null },
            setInterval: (fn) => { timerCallback = fn; return 1; },
            clearInterval: () => { timerCallback = null; },
            CLAIM_PRECLAIM_AHEAD_COUNT: 1,
            CLAIM_RETRY_REFRESH_COOLDOWN_MS: 15000,
            labelerActive: true,
            labelerMode: 'detect',
            sessionExpired: false,
            loadCurrentItemModeToken: 1,
            loadCurrentItemInFlight: false,
            loadCurrentItemQueued: false,
            queue,
            queueTotal: queue.length,
            queueIndex: 0,
            modePositions: { detect: 0 },
            queueAdvanceMeta: {},
            pendingUndoRestore: null,
            currentItem: null,
            currentSerial: null,
            currentImageUrl: '',
            imageReadyForCurrentItem: false,
            imageLoadRetryCount: 0,
            currentBoxes: [],
            currentSamMaskTiles: [],
            currentLabels: [],
            currentCropIdx: 0,
            currentPredictions: [],
            manualCandidates: [],
            manualCandidatesKey: '',
            manualReviewIndices: [],
            manualReviewCursor: 0,
            selectedBoxIdx: -1,
            boxesTouched: false,
            prefetchTimer: null,
            prunePrefetchedClaims: () => {},
            claimQueueItem: async () => 'granted',
            refreshQueueMode: async () => {},
            applyModeQueue: () => {},
            queueLocalMissingForMode: () => ({ excluded: 0 }),
            startWarmLoop: () => { calls.push('startWarmLoop'); },
            ensureInitialDetectWarmGate: async () => { calls.push('ensureInitialDetectWarmGate'); },
            ensureInitialClassifyWarmGate: async () => {},
            warmClassifierRefCache: async () => {},
            setStatus: () => {},
            setWarmOverlay: () => {},
            releaseCurrentClaim: async () => {},
            clearCanvas: () => {},
            resolveDisplayImageUrl: (serial) => ({ url: `/img/${serial}`, source: 'cache', intent: 'foreground', prefetch_ready: true }),
            buildCachedImageUrl: (serial) => `/img/${serial}`,
            _getDetectEntry: () => null,
            isDetectItemWarmReady: () => false,
            cloneSamMaskTiles: (tiles) => tiles.slice(),
            _normalizeAssignedCatKey: (val) => String(val || '').trim().toLowerCase(),
            parseYoloBoxes: () => [],
            prepareManualReviewState: () => {},
            startCurrentClassifyItemLoadOverlayWait: () => {},
            _cancelClassifyItemLoadOverlayWait: () => {},
            updateInfo: () => {},
            loadPredictions: async () => {},
            loadImage: () => { calls.push('loadImage'); },
            prefetchPredictions: () => {},
            prefetchImages: () => {},
            prefetchDetection: () => {
                calls.push('prefetchDetection');
                if (throwInPrefetch) {
                    throw new Error('simulated prefetch boom');
                }
            },
            prefetchDetectionRefine: () => { calls.push('prefetchDetectionRefine'); },
            primeHotNextDetectItem: () => { calls.push('primeHotNextDetectItem'); },
            primeHotNextClassifyItem: () => {},
            prefetchManualCandidates: () => { calls.push('prefetchManualCandidates'); },
            preclaimAhead: () => { calls.push('preclaimAhead'); },
            buildImageUrlForItem: (item) => item.url,
            ensureDetectItemReady: async () => true,
            getDetectEntry: () => null,
            isDetectEntryReady: () => false,
            isDetectEntryUsable: () => false,
            applyDetectEntryToCurrent: () => {},
            detectPrefetch: new Map(),
            detectExtraRefinedSerials: new Set(),
            predCache: new Map(),
            getPredCacheKey: () => '',
            _getPredCache: () => null,
            _targetCropIdxForItem: () => 0,
            waitForCurrentItemReady: async () => true,
            prefetchDisplayRefsForItem: () => {},
            _maybeStartNextCropPrefetch: () => {},
            renderPreds: () => {},
            renderManualCandidates: () => {},
            resetView: () => {},
            draw: () => {},
            postUiDiag: async () => {},
            waitMs: async () => {},
            removeQueueItemAtIndex: () => {},
            lastClaimErrorKind: '',
            lastClaimErrorMessage: '',
        };

        context.boxEditRevision ??= 0;
    context.scheduleCanvasDraw ??= () => context.drawCanvas?.();
    context.updateInfo ??= () => {};
    vm.createContext(context);
        vm.runInContext([
            extract('loadQueue'),
            extract('loadCurrentItem'),
            extract('togglePrefetchTimer'),
        ].join('\n'), context);

        await context.loadQueue();
        assert.equal(queueErrors.length, 0, `Unexpected loadQueue error: ${queueErrors.map(String).join('; ')}`);
        assert(calls.includes('prefetchDetection'), 'loadCurrentItem must call prefetchDetection');
        assert(calls.includes('primeHotNextDetectItem'), 'loadCurrentItem must reach primeHotNextDetectItem');
        assert(calls.includes('preclaimAhead'), 'loadCurrentItem must reach preclaimAhead');
        assert(calls.includes('ensureInitialDetectWarmGate'), 'loadQueue must reach ensureInitialDetectWarmGate');

        calls.length = 0;
        context.togglePrefetchTimer(true);
        assert.equal(typeof timerCallback, 'function');
        timerCallback();
        assert(calls.includes('prefetchDetection'), 'togglePrefetchTimer must call prefetchDetection');
        assert(calls.includes('primeHotNextDetectItem'), 'togglePrefetchTimer must still call primeHotNextDetectItem');
        context.togglePrefetchTimer(false);
    }

    await runFlow({ throwInPrefetch: false });
    await runFlow({ throwInPrefetch: true });
}

async function testNonBlockingWarmTickClassifyAndDetect() {
    // --- Classify mode: non-blocking slot refill behind slow sibling ---
    {
        const classifyInFlightGates = new Map();
        const classifyDispatched = [];
        const detectDispatched = [];
        const predCache = new Map();

        const classifyQueue = [
            { serial: 300, boxes: '0.5 0.5 0.2 0.2' },
            { serial: 301, boxes: '0.5 0.5 0.2 0.2' },
            { serial: 302, boxes: '0.5 0.5 0.2 0.2' },
            { serial: 303, boxes: '0.5 0.5 0.2 0.2' },
        ];

        const context = {
            Date: { now: () => 5000 },
            Math,
            Array,
            String,
            Set,
            Map,
            Promise,
            labelerActive: true,
            labelerMode: 'classify',
            warmLoopRunning: false,
            lastQueueRefreshTs: 5000,
            predCache,
            detectWarmInFlight: new Set(),
            detectPrefetchInFlight: new Set(),
            detectPrimeInFlight: new Set(),
            classifyWarmInFlight: new Set(),
            classifyPrimeInFlight: new Set(),
            refreshQueues: async () => {},
            warmWindowForMode: (mode) => (mode === 'classify' ? classifyQueue : [{ serial: 999 }]),
            queueImagePrefetchSerial: () => {},
            getPredCacheKey: (item) => `${item.serial}|${item.boxes}`,
            _classifyItemRefsReady: () => true,
            prefetchDisplayRefsForItem: () => {},
            prefetchWarmRefsForItem: () => {},
            isDetectItemWarmReady: () => false,
            isDetectWarmBlocked: () => false,
            isClassifyPrefetchBlocked: () => false,
            ensureDetectItemReady: async (item) => {
                detectDispatched.push(item.serial);
                return true;
            },
            ensureClassifyItemReady: (item) => {
                const key = context.getPredCacheKey(item);
                const gate = deferred();
                context.classifyWarmInFlight.add(key);
                classifyInFlightGates.set(item.serial, { key, gate });
                classifyDispatched.push(item.serial);
                return gate.promise.finally(() => {
                    context.classifyWarmInFlight.delete(key);
                    classifyInFlightGates.delete(item.serial);
                });
            },
        };

        context.boxEditRevision ??= 0;
    context.scheduleCanvasDraw ??= () => context.drawCanvas?.();
    context.updateInfo ??= () => {};
    vm.createContext(context);
        vm.runInContext([
            extractConst('PREFETCH_CONCURRENCY'),
            extractConst('DETECT_PREFETCH_CONCURRENCY'),
            extractConst('IMAGE_PREFETCH_AHEAD_CLASSIFY'),
            extract('countActiveDetectInFlight'),
            extract('countActiveClassifyInFlight'),
            extract('runWarmTick'),
        ].join('\n'), context);

        // Tick 1: starts 301 and 302 (300 is current item, sliced off), releases warmLoopRunning immediately.
        await context.runWarmTick();
        assert.equal(context.warmLoopRunning, false, 'warmLoopRunning must release before promises settle');
        assert.deepEqual(classifyDispatched, [301, 302]);
        assert.equal(classifyInFlightGates.size, 2);
        assert.equal(detectDispatched.length, 0, 'Detect inference must be skipped during classify mode');

        // Tick 2 while both are in flight: must not exceed cap of 2.
        await context.runWarmTick();
        assert.deepEqual(classifyDispatched, [301, 302]);
        assert.equal(classifyInFlightGates.size, 2);

        // Fast sibling (302) resolves while slow sibling (301) stays pending.
        const fast = classifyInFlightGates.get(302);
        predCache.set(fast.key, [{ candidates: [] }]);
        fast.gate.resolve(true);
        await flushMicrotasks();
        assert.equal(classifyInFlightGates.size, 1);

        // Tick 3: immediately refills freed slot with 303 without waiting for slow 301.
        await context.runWarmTick();
        assert.deepEqual(classifyDispatched, [301, 302, 303]);
        assert.equal(classifyInFlightGates.size, 2, 'Active classify requests must remain capped at 2');
        assert.equal(detectDispatched.length, 0);

        // Clean up pending gates.
        for (const entry of classifyInFlightGates.values()) entry.gate.resolve(true);
        await flushMicrotasks();
    }

    // --- Detect mode: non-blocking slot refill behind slow sibling ---
    {
        const detectInFlightGates = new Map();
        const detectDispatched = [];
        const readySerials = new Set();

        const detectQueue = [
            { serial: 400 },
            { serial: 401 },
            { serial: 402 },
            { serial: 403 },
        ];

        const context = {
            Date: { now: () => 5000 },
            Math,
            Array,
            String,
            Set,
            Map,
            Promise,
            labelerActive: true,
            labelerMode: 'detect',
            warmLoopRunning: false,
            lastQueueRefreshTs: 5000,
            predCache: new Map(),
            detectWarmInFlight: new Set(),
            detectPrefetchInFlight: new Set(),
            detectPrimeInFlight: new Set(),
            classifyWarmInFlight: new Set(),
            classifyPrimeInFlight: new Set(),
            refreshQueues: async () => {},
            warmWindowForMode: (mode) => (mode === 'detect' ? detectQueue : []),
            queueImagePrefetchSerial: () => {},
            getPredCacheKey: () => '',
            _classifyItemRefsReady: () => true,
            prefetchDisplayRefsForItem: () => {},
            prefetchWarmRefsForItem: () => {},
            isDetectItemWarmReady: (item) => readySerials.has(String(item.serial)),
            isDetectWarmBlocked: () => false,
            isClassifyPrefetchBlocked: () => false,
            ensureDetectItemReady: (item) => {
                const key = String(item.serial);
                const gate = deferred();
                context.detectWarmInFlight.add(key);
                detectInFlightGates.set(key, gate);
                detectDispatched.push(key);
                return gate.promise.finally(() => {
                    context.detectWarmInFlight.delete(key);
                    detectInFlightGates.delete(key);
                });
            },
            ensureClassifyItemReady: async () => true,
        };

        context.boxEditRevision ??= 0;
    context.scheduleCanvasDraw ??= () => context.drawCanvas?.();
    context.updateInfo ??= () => {};
    vm.createContext(context);
        vm.runInContext([
            extractConst('PREFETCH_CONCURRENCY'),
            extractConst('DETECT_PREFETCH_CONCURRENCY'),
            extractConst('IMAGE_PREFETCH_AHEAD_CLASSIFY'),
            extract('countActiveDetectInFlight'),
            extract('countActiveClassifyInFlight'),
            extract('runWarmTick'),
        ].join('\n'), context);

        // Tick 1: starts 400 and 401, releases warmLoopRunning immediately.
        await context.runWarmTick();
        assert.equal(context.warmLoopRunning, false);
        assert.deepEqual(detectDispatched, ['400', '401']);
        assert.equal(detectInFlightGates.size, 2);

        // Tick 2 while both pending: stays at 2.
        await context.runWarmTick();
        assert.deepEqual(detectDispatched, ['400', '401']);

        // Resolve 400 while 401 stays pending -> Tick 3 dispatches 402.
        readySerials.add('400');
        detectInFlightGates.get('400').resolve(true);
        await flushMicrotasks();
        assert.equal(detectInFlightGates.size, 1);

        await context.runWarmTick();
        assert.deepEqual(detectDispatched, ['400', '401', '402']);
        assert.equal(detectInFlightGates.size, 2);

        for (const gate of detectInFlightGates.values()) gate.resolve(true);
        await flushMicrotasks();
    }
}

async function testCombinedConcurrencyCapsAcrossAllSchedulers() {
    // --- Detect combined: prefetchDetection + primeHotNextDetectItem + runWarmTick <= 2 ---
    {
        let now = 5000;
        let maxConcurrent = 0;
        const activeGates = new Map();
        const readySerials = new Set();

        const queue = [
            { serial: 500 },
            { serial: 501 },
            { serial: 502 },
            { serial: 503 },
            { serial: 504 },
        ];

        const context = {
            Date: { now: () => now },
            Math,
            Array,
            Number,
            String,
            Set,
            Map,
            Promise,
            labelerActive: true,
            labelerMode: 'detect',
            warmLoopRunning: false,
            lastQueueRefreshTs: 5000,
            queue,
            queueIndex: 0,
            lastDetectPrefetch: 0,
            detectPrefetchEpoch: 1,
            detectPrefetchRunning: false,
            detectPrefetchRequested: false,
            detectPrefetch: new Map(),
            detectExtraRefinedSerials: new Set(),
            detectPrefetchInFlight: new Set(),
            detectWarmInFlight: new Set(),
            detectPrimeInFlight: new Set(),
            classifyWarmInFlight: new Set(),
            classifyPrimeInFlight: new Set(),
            predCache: new Map(),
            refreshQueues: async () => {},
            warmWindowForMode: () => queue,
            queueImagePrefetchSerial: () => {},
            prefetchImageSerial: () => {},
            getPredCacheKey: () => '',
            _classifyItemRefsReady: () => true,
            prefetchDisplayRefsForItem: () => {},
            prefetchWarmRefsForItem: () => {},
            isDetectItemWarmReady: (item) => readySerials.has(String(item.serial)),
            isDetectEntryReady: () => false,
            isDetectWarmBlocked: () => false,
            isClassifyPrefetchBlocked: () => false,
            postUiDiag: async () => {},
            ensureDetectItemReady: (item) => {
                const key = String(item.serial);
                assert(!activeGates.has(key), `Duplicate detect request for ${key}`);
                const gate = deferred();
                context.detectWarmInFlight.add(key);
                activeGates.set(key, gate);
                maxConcurrent = Math.max(maxConcurrent, activeGates.size);
                return gate.promise.finally(() => {
                    context.detectWarmInFlight.delete(key);
                    activeGates.delete(key);
                });
            },
            ensureDetectItemDisplayReady: async (item) => context.ensureDetectItemReady(item, true, true),
            ensureClassifyItemReady: async () => true,
        };

        context.boxEditRevision ??= 0;
    context.scheduleCanvasDraw ??= () => context.drawCanvas?.();
    context.updateInfo ??= () => {};
    vm.createContext(context);
        vm.runInContext([
            extractConst('PREFETCH_CONCURRENCY'),
            extractConst('DETECT_PREFETCH_AHEAD'),
            extractConst('DETECT_PREFETCH_CONCURRENCY'),
            extractConst('DETECT_PREFETCH_COOLDOWN_MS'),
            extractConst('DETECT_REFINE_PREFETCH_AHEAD'),
            extractConst('IMAGE_PREFETCH_AHEAD_CLASSIFY'),
            extract('countActiveDetectInFlight'),
            extract('countActiveClassifyInFlight'),
            extract('primeHotNextDetectItem'),
            extract('_primeDetectItemAtOffset'),
            extract('prefetchDetection'),
            extract('runWarmTick'),
        ].join('\n'), context);

        // Start 1 via primeHotNextDetectItem (offset 1 = serial 501).
        // Verify union counting: 501 is in BOTH detectPrimeInFlight and detectWarmInFlight,
        // so active count must be 1 (not 2!), leaving 1 open slot for prefetchDetection / runWarmTick.
        context.primeHotNextDetectItem();
        await flushMicrotasks();
        assert.equal(activeGates.size, 1);
        assert.equal(context.countActiveDetectInFlight(), 1, 'Same key in prime + warm must count as 1 slot');

        // prefetchDetection fills the 2nd slot (502), then runWarmTick sees 0 open slots.
        context.prefetchDetection();
        await context.runWarmTick();
        await flushMicrotasks();
        assert.equal(activeGates.size, 2);
        assert.equal(maxConcurrent, 2, 'Combined detect concurrency must never exceed 2');

        // Advance queueIndex and invoke all 3 schedulers again while 2 are still pending.
        context.queueIndex = 1;
        now += 2000;
        context.prefetchDetection();
        context.primeHotNextDetectItem();
        await context.runWarmTick();
        await flushMicrotasks();
        assert.equal(activeGates.size, 2);
        assert.equal(maxConcurrent, 2);

        for (const gate of activeGates.values()) gate.resolve(true);
        await flushMicrotasks();
    }

    // --- Classify combined: primeHotNextClassifyItem + runWarmTick <= 2 ---
    {
        let maxConcurrent = 0;
        const activeGates = new Map();

        const queue = [
            { serial: 600, boxes: '0.5 0.5 0.2 0.2' },
            { serial: 601, boxes: '0.5 0.5 0.2 0.2' },
            { serial: 602, boxes: '0.5 0.5 0.2 0.2' },
            { serial: 603, boxes: '0.5 0.5 0.2 0.2' },
        ];

        const context = {
            Date: { now: () => 5000 },
            Math,
            Array,
            Number,
            String,
            Set,
            Map,
            Promise,
            labelerActive: true,
            labelerMode: 'classify',
            warmLoopRunning: false,
            lastQueueRefreshTs: 5000,
            queue,
            queueIndex: 0,
            predCache: new Map(),
            detectWarmInFlight: new Set(),
            detectPrefetchInFlight: new Set(),
            detectPrimeInFlight: new Set(),
            classifyWarmInFlight: new Set(),
            classifyPrimeInFlight: new Set(),
            classifyForegroundInFlight: new Map(),
            refreshQueues: async () => {},
            warmWindowForMode: () => queue,
            queueImagePrefetchSerial: () => {},
            getPredCacheKey: (item) => `${item.serial}|${item.boxes}`,
            _classifyItemFullyReady: () => false,
            _classifyItemWarmReady: () => false,
            _classifyItemRefsReady: () => true,
            isPrefetchedImageReady: () => true,
            compactRefImageQueueDiag: () => ({}),
            prefetchDisplayRefsForItem: () => {},
            prefetchWarmRefsForItem: () => {},
            isDetectItemWarmReady: () => false,
            isDetectWarmBlocked: () => false,
            isClassifyPrefetchBlocked: () => false,
            postUiDiag: async () => {},
            ensureDetectItemReady: async () => true,
            ensureClassifyItemReady: (item) => {
                const key = context.getPredCacheKey(item);
                const gate = deferred();
                context.classifyWarmInFlight.add(key);
                activeGates.set(key, gate);
                maxConcurrent = Math.max(maxConcurrent, activeGates.size);
                return gate.promise.finally(() => {
                    context.classifyWarmInFlight.delete(key);
                    activeGates.delete(key);
                });
            },
        };

        context.boxEditRevision ??= 0;
    context.scheduleCanvasDraw ??= () => context.drawCanvas?.();
    context.updateInfo ??= () => {};
    vm.createContext(context);
        vm.runInContext([
            extractConst('PREFETCH_CONCURRENCY'),
            extractConst('DETECT_PREFETCH_CONCURRENCY'),
            extractConst('IMAGE_PREFETCH_AHEAD_CLASSIFY'),
            extract('countActiveDetectInFlight'),
            extract('countActiveClassifyInFlight'),
            extract('primeHotNextClassifyItem'),
            extract('_primeClassifyItemAtOffset'),
            extract('runWarmTick'),
        ].join('\n'), context);

        // Prime offset 1 (601): counts as 1 slot even though in both prime + warm sets.
        context.primeHotNextClassifyItem();
        await flushMicrotasks();
        assert.equal(activeGates.size, 1);
        assert.equal(context.countActiveClassifyInFlight(), 1);

        // runWarmTick fills the 2nd slot (602).
        await context.runWarmTick();
        await flushMicrotasks();
        assert.equal(activeGates.size, 2);
        assert.equal(maxConcurrent, 2);

        // Advance queueIndex and invoke both prime + runWarmTick while 2 are still pending: stays at 2.
        context.queueIndex = 1;
        context.primeHotNextClassifyItem();
        await context.runWarmTick();
        await flushMicrotasks();
        assert.equal(activeGates.size, 2);
        assert.equal(maxConcurrent, 2);

        for (const gate of activeGates.values()) gate.resolve(true);
        await flushMicrotasks();
    }
}

async function main() {
    testPrefetchConstantsDeclared();
    await testPrefetchDetectionWindowConcurrencyAndCancellation();
    await testLoadCurrentItemTimerAndLoadQueueGuard();
    await testNonBlockingWarmTickClassifyAndDetect();
    await testCombinedConcurrencyCapsAcrossAllSchedulers();
    console.log('labeler prefetch and slot-based warm scheduler: all checks passed');
}

main().catch((error) => {
    console.error(error);
    process.exitCode = 1;
});
