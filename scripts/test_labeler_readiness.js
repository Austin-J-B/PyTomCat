'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const source = fs.readFileSync(process.env.LABELER_TEST_SOURCE || path.join(__dirname, '..', 'labeler.js'), 'utf8');
function extract(name) {
    const start = source.search(new RegExp('    (?:async )?function ' + name + '\\('));
    assert(start >= 0, name);
    let depth = 0;
    const bodyStart = source.indexOf(') {', start) + 2;
    for (let i = bodyStart; i < source.length; i++) {
        if (source[i] === '{') depth++;
        if (source[i] === '}' && --depth === 0) return source.slice(start, i + 1);
    }
    throw new Error('Unbalanced function: ' + name);
}

async function readiness({ image = true, predictions = true, refs = false, relax = true, budget = 2400 } = {}) {
    let now = 0;
    const events = [];
    const rows = predictions ? [{ candidates: [] }] : [];
    const context = {
        Date: { now: () => now }, labelerMode: 'classify', labelerActive: true,
        CLASSIFY_READY_WAIT_TIMEOUT_MS: budget, ITEM_READY_WAIT_TIMEOUT_MS: budget,
        CLASSIFY_REF_DISPLAY_WAIT_MS: 1500, CLASSIFY_REFS_PER_CAT_TARGET: 5,
        READY_WAIT_DIAG_INTERVAL_MS: 1000, FLAG_CLASSIFY_READY_RELAX: relax,
        predCache: new Map(predictions ? [['key', rows]] : []),
        classifyWarmInFlight: new Set(), classifyForegroundInFlight: new Set(),
        getPredCacheKey: () => 'key', prefetchImageSerial: () => {},
        prefetchDisplayRefsForItem: () => {}, ensureClassifyItemReady: async () => {},
        _classifyItemWarmReady: () => predictions, isPrefetchedImageReady: () => image,
        _targetCropIdxForItem: () => 0,
        _predictionLoadedRefDepthForCrop: () => ({ targetCount: 9 }),
        _predictionLoadedRefCoverageForCrop: () => ({ targetCount: 9 }),
        _predictionLoadedRefCountsForCrop: () => [0, 0, 0, 1, 3, 1, 0, 0, 2],
        _predictionRefsSufficientForCrop: () => refs,
        _predictionLoadedRefsAtTargetForCrop: () => refs,
        isPrefetchedImageTerminalError: () => false, isPrefetchedImageStalled: () => false,
        compactCachedImagePathDiag: () => ({}), compactRefImageQueueDiag: () => ({ queued: 360 }),
        getPrefetchedImageState: () => ({}), setWarmOverlay: () => {}, initialClassifyWarmDone: true,
        postUiDiag: async (event, data) => events.push({ event, ...data }),
        waitMs: async ms => { now += ms; },
    };
    context._getActiveDisplayImage ??= () => context.imageElement;
    vm.createContext(context);
    vm.runInContext(extract('_shouldRelaxClassifyRefWait'), context);
    vm.runInContext(extract('waitForCurrentItemReady'), context);
    const ready = await context.waitForCurrentItemReady({ serial: 12741 });
    return { ready, now, events };
}

function runOverlayWait({
    image = true,
    predictions = true,
    refs = false,
    relax = true,
    waitStartedAt = 0,
    startNow = 10000,
    maxMs = 31000,
    onBeforeFirstTick = null,
    onTick = null,
} = {}) {
    let now = startNow;
    let intervalFn = null;
    let intervalMs = 50;
    let cleared = false;
    const overlayCalls = [];
    const context = {
        Date: { now: () => now },
        labelerMode: 'classify',
        currentItem: { serial: 12741 },
        currentSerial: 12741,
        currentBoxes: [{ x: 0, y: 0, w: 10, h: 10 }],
        currentPredictions: predictions ? [{ candidates: [{ name: 'Cat A', refs: [] }] }] : [],
        currentCropIdx: 0,
        imageReadyForCurrentItem: image,
        imageElement: { complete: image },
        initialClassifyWarmDone: true,
        classifyItemLoadOverlayToken: 0,
        classifyItemLoadOverlayActive: false,
        classifyItemLoadOverlayRelaxStartedAt: 0,
        FLAG_CLASSIFY_READY_RELAX: relax,
        CLASSIFY_REF_DISPLAY_WAIT_MS: 1500,
        CLASSIFY_ITEM_DISPLAY_READY_TIMEOUT_MS: 30000,
        getPredCacheKey: () => 'key',
        _predictionHasOptionsForCrop: () => predictions,
        _predictionLoadedRefsAtTargetForCrop: () => refs,
        _predictionLoadedRefCoverageForCrop: () => ({ candidatesWithRefs: 1, targetCount: 9, coverage: 1 / 9 }),
        setWarmOverlay: (visible, title, subtitle, pct) => {
            overlayCalls.push({ at: now - startNow, visible, title, subtitle, pct });
        },
        setInterval: (fn, ms) => {
            intervalFn = fn;
            intervalMs = ms;
            return 1;
        },
        clearInterval: () => {
            cleared = true;
            intervalFn = null;
        },
    };
    context._getActiveDisplayImage ??= () => context.imageElement;
    vm.createContext(context);
    vm.runInContext(extract('_cancelClassifyItemLoadOverlayWait'), context);
    vm.runInContext(extract('_shouldRelaxClassifyRefWait'), context);
    vm.runInContext(extract('_isCurrentClassifyItemDisplayReady'), context);
    vm.runInContext(extract('startCurrentClassifyItemLoadOverlayWait'), context);

    context.startCurrentClassifyItemLoadOverlayWait(waitStartedAt);
    if (onBeforeFirstTick) onBeforeFirstTick(context);

    let elapsed = 0;
    while (intervalFn && !cleared && elapsed < maxMs) {
        now += intervalMs;
        elapsed += intervalMs;
        if (onTick) onTick(elapsed, context);
        intervalFn();
    }

    return {
        elapsed,
        cleared,
        active: context.classifyItemLoadOverlayActive,
        overlayCalls,
        shownCalls: overlayCalls.filter(c => c.visible),
        hiddenCalls: overlayCalls.filter(c => !c.visible),
    };
}

(async () => {
    // 1. waitForCurrentItemReady relaxation behavior
    const stalled = await readiness();
    assert.equal(stalled.ready, true);
    assert(stalled.now >= 1500 && stalled.now < 1700);
    assert.equal(stalled.events.at(-1).ready_reason, 'preds_ready+image_ready+refs_loading');
    assert.equal((await readiness({ image: false })).ready, false);
    assert.equal((await readiness({ predictions: false })).ready, false);
    assert.equal((await readiness({ relax: false })).ready, false);
    assert.equal((await readiness({ refs: true })).now, 0);
    assert.equal((await readiness({ budget: 1000 })).ready, true);

    // 2. Real _getRefDisplaySources + prefetchRefsFromResults high-priority hqSrc routing
    const loads = [];
    const context = {
        CLASSIFY_REFS_PER_CAT_TARGET: 5,
        REF_DISPLAY_HQ_SIZE: 480,
        buildApiUrl: p => 'https://example.test' + p,
        prefetchRefImageSrc: (src, opts = {}) => loads.push({ src, priority: opts.priority || 'normal' }),
    };
    context._getActiveDisplayImage ??= () => context.imageElement;
    vm.createContext(context);
    vm.runInContext(extract('_extractRefSrc'), context);
    vm.runInContext(extract('_extractRefCropUrl'), context);
    vm.runInContext(extract('_getRefDisplaySources'), context);
    vm.runInContext(extract('prefetchRefsFromResults'), context);

    const metaRef = (serial, crop, slug) => ({ serial, crop, url: `/api/ref/${slug}` });
    const sampleSrcs = context._getRefDisplaySources(metaRef(101, 1, 'a1'));
    assert.equal(sampleSrcs.fastSrc, '');
    assert.equal(sampleSrcs.baseSrc, '');
    assert.equal(sampleSrcs.fallbackUrlSrc, '');
    assert.equal(sampleSrcs.hqSrc, 'https://example.test/api/ref/a1?size=480');

    context.prefetchRefsFromResults([{
        candidates: [
            { refs: [metaRef(101, 1, 'a1'), metaRef(102, 1, 'a2'), metaRef(103, 1, 'a3')] },
            { refs: [metaRef(201, 1, 'b1'), metaRef(202, 1, 'b2'), metaRef(203, 1, 'b3')] },
        ],
    }], { priority: 'high', maxRefsPerCandidate: 3 });

    assert.deepEqual(
        loads.filter(x => x.priority === 'high').map(x => x.src),
        [
            'https://example.test/api/ref/a1?size=480',
            'https://example.test/api/ref/b1?size=480',
            'https://example.test/api/ref/a2?size=480',
            'https://example.test/api/ref/b2?size=480',
            'https://example.test/api/ref/a3?size=480',
            'https://example.test/api/ref/b3?size=480',
        ]
    );
    assert.equal(loads.filter(x => x.priority === 'normal').length, 0);

    // 3. Distinct lower-tier primary source + hqSrc keeps hqSrc at normal priority
    const tieredLoads = [];
    const tieredCtx = {
        CLASSIFY_REFS_PER_CAT_TARGET: 5,
        _getRefDisplaySources: ref => ({
            fastSrc: '',
            baseSrc: ref.base || '',
            fallbackUrlSrc: ref.fallback || '',
            inlineSrc: '',
            hqSrc: ref.hq || '',
        }),
        prefetchRefImageSrc: (src, opts = {}) => tieredLoads.push({ src, priority: opts.priority || 'normal' }),
    };
    vm.createContext(tieredCtx);
    vm.runInContext(extract('prefetchRefsFromResults'), tieredCtx);
    tieredCtx.prefetchRefsFromResults([{
        candidates: [{
            refs: [
                { base: 'https://example.test/base1', hq: 'https://example.test/hq1' },
                { fallback: 'https://example.test/fb2', hq: 'https://example.test/hq2' },
            ],
        }],
    }], { priority: 'high', maxRefsPerCandidate: 2 });
    assert.deepEqual(tieredLoads, [
        { src: 'https://example.test/base1', priority: 'high' },
        { src: 'https://example.test/hq1', priority: 'normal' },
        { src: 'https://example.test/fb2', priority: 'high' },
        { src: 'https://example.test/hq2', priority: 'normal' },
    ]);

    // 4. End-to-end foreground hqSrc enters refImageFetchQueueHigh and triggers _preemptOneNormalLoad
    let preemptCalls = 0;
    const queueCtx = {
        Date: { now: () => 1000 },
        CLASSIFY_REFS_PER_CAT_TARGET: 5,
        REF_DISPLAY_HQ_SIZE: 480,
        REF_IMAGE_CONCURRENCY: 4,
        refImagesLoadingCount: 4,
        refImagePrefetch: new Map(),
        refImagePrefetchState: new Map(),
        refImagePrefetchRetry: new Map(),
        refImageLoadingPriority: new Map(),
        refImageFetchQueueHigh: [],
        refImageFetchQueueNormal: [],
        refImageFetchQueueHighHead: 0,
        refImageFetchQueueNormalHead: 0,
        refImageFetchQueued: new Set(),
        buildApiUrl: p => 'https://example.test' + p,
        _clearRefRetryTimer: () => {},
        _preemptOneNormalLoad: () => { preemptCalls += 1; },
        processRefImageQueue: () => {},
        _evictRefImageOverflow: () => {},
    };
    vm.createContext(queueCtx);
    vm.runInContext(extract('_extractRefSrc'), queueCtx);
    vm.runInContext(extract('_extractRefCropUrl'), queueCtx);
    vm.runInContext(extract('_getRefDisplaySources'), queueCtx);
    vm.runInContext(extract('_refQueuePush'), queueCtx);
    vm.runInContext(extract('prefetchRefImageSrc'), queueCtx);
    vm.runInContext(extract('prefetchRefsFromResults'), queueCtx);
    queueCtx.prefetchRefsFromResults([{
        candidates: [{ refs: [metaRef(301, 2, 'c1'), metaRef(302, 2, 'c2')] }],
    }], { priority: 'high', maxRefsPerCandidate: 2 });
    assert.deepEqual(queueCtx.refImageFetchQueueHigh, [
        'https://example.test/api/ref/c1?size=480',
        'https://example.test/api/ref/c2?size=480',
    ]);
    assert.equal(queueCtx.refImageFetchQueueNormal.length, 0);
    assert.equal(preemptCalls, 2);

    // 5. _renderPredictionsInner passes { priority: 'high' } for primary hqSrc and fallbackUrlSrc
    const renderLoads = [];
    const listEl = { innerHTML: '' };
    const renderCtx = {
        document: { getElementById: id => (id === 'predictions-list' ? listEl : null) },
        CLASSIFY_REFS_PER_CAT_TARGET: 5,
        REF_DISPLAY_HQ_SIZE: 480,
        renderedRefSources: new Map(),
        refImagePrefetchState: new Map(),
        renderedRefListKind: '',
        currentCropIdx: 0,
        currentPredictions: [{
            candidates: [{
                name: 'Mochi',
                desc: 'Orange tabby',
                conf: 0.91,
                refs: [
                    metaRef(401, 1, 'mochi-meta'),
                    { kind: 'fallback-only', url: '/api/ref/mochi-fallback' },
                    { kind: 'tiered', base: 'https://example.test/base', hq: 'https://example.test/hq' },
                ],
            }],
        }],
        buildApiUrl: p => 'https://example.test' + p,
        clampPredictionCropIdx: () => {},
        _visiblePredictionCandidatesForCrop: preds => preds[0].candidates,
        escapeHtml: s => String(s || ''),
        _getRefDisplaySources: ref => {
            if (ref && ref.kind === 'fallback-only') {
                return { baseSrc: '', inlineSrc: '', fastSrc: '', hqSrc: '', fallbackUrlSrc: 'https://example.test/api/ref/mochi-fallback' };
            }
            if (ref && ref.kind === 'tiered') {
                return { baseSrc: ref.base, inlineSrc: '', fastSrc: '', hqSrc: ref.hq, fallbackUrlSrc: '' };
            }
            return context._getRefDisplaySources(ref);
        },
        prefetchRefImageSrc: (src, opts = {}) => renderLoads.push({ src, priority: opts.priority || 'normal' }),
        isRefImageReady: () => false,
        isRefImageError: () => false,
        isRefSerialFlagged: () => false,
        isRefSerialFlagging: () => false,
        applyRefAspectClamp: () => {},
    };
    vm.createContext(renderCtx);
    vm.runInContext(extract('_refHasAnySource'), renderCtx);
    vm.runInContext(extract('_chooseRefDisplaySrc'), renderCtx);
    vm.runInContext(extract('_renderPredictionsInner'), renderCtx);
    renderCtx._renderPredictionsInner();
    assert.deepEqual(renderLoads, [
        { src: 'https://example.test/api/ref/mochi-meta?size=480', priority: 'high' },
        { src: 'https://example.test/api/ref/mochi-fallback', priority: 'high' },
        { src: 'https://example.test/base', priority: 'high' },
        { src: 'https://example.test/hq', priority: 'normal' },
    ]);

    // 6. startCurrentClassifyItemLoadOverlayWait relaxation tests
    // 6a. Relaxes at CLASSIFY_REF_DISPLAY_WAIT_MS (1500 ms) instead of 30000 ms
    const relaxedOverlay = runOverlayWait({ image: true, predictions: true, refs: false, relax: true });
    assert.equal(relaxedOverlay.cleared, true);
    assert.equal(relaxedOverlay.active, false);
    assert.equal(relaxedOverlay.elapsed, 1500);
    assert.equal(relaxedOverlay.hiddenCalls.at(-1).at, 1500);

    // 6b. Never re-shows blocking overlay when waitForCurrentItemReady already relaxed at 1500 ms
    const postRelaxImmediate = runOverlayWait({
        image: true,
        predictions: true,
        refs: false,
        relax: true,
        startNow: 10000,
        waitStartedAt: 8500,
    });
    assert.equal(postRelaxImmediate.active, false);
    assert.equal(postRelaxImmediate.elapsed, 0);
    assert.equal(postRelaxImmediate.shownCalls.length, 0);
    assert.equal(postRelaxImmediate.hiddenCalls.length, 1);

    // 6c. Even when image finishes loading just before first 50 ms poll after prior 1500 ms wait, overlay never re-shows
    const postRelaxAsyncImage = runOverlayWait({
        image: false,
        predictions: true,
        refs: false,
        relax: true,
        startNow: 10000,
        waitStartedAt: 8500,
        onBeforeFirstTick: ctx => {
            ctx.imageReadyForCurrentItem = true;
            ctx.imageElement = { complete: true };
        },
    });
    assert.equal(postRelaxAsyncImage.cleared, true);
    assert.equal(postRelaxAsyncImage.active, false);
    assert.equal(postRelaxAsyncImage.elapsed, 50);
    assert.equal(postRelaxAsyncImage.shownCalls.length, 0);
    assert.equal(postRelaxAsyncImage.hiddenCalls.length, 1);

    // 6d. When FLAG_CLASSIFY_READY_RELAX is false, keeps waiting for target refs until 30000 ms timeout
    const strictTimeout = runOverlayWait({ image: true, predictions: true, refs: false, relax: false });
    assert.equal(strictTimeout.cleared, true);
    assert.equal(strictTimeout.active, false);
    assert(strictTimeout.elapsed > 30000, `Expected >30000ms timeout, got ${strictTimeout.elapsed}`);

    // 6e. When FLAG_CLASSIFY_READY_RELAX is false, clears as soon as target refs finish loading
    let refsReady = false;
    const strictRefsFinish = runOverlayWait({
        image: true,
        predictions: true,
        refs: false,
        relax: false,
        onTick: (elapsed, ctx) => {
            if (elapsed === 4000) {
                refsReady = true;
                ctx._predictionLoadedRefsAtTargetForCrop = () => refsReady;
            }
        },
    });
    assert.equal(strictRefsFinish.cleared, true);
    assert.equal(strictRefsFinish.active, false);
    assert.equal(strictRefsFinish.elapsed, 4000);

    // 6f. Does not relax at 1500 ms when main image or predictions are not yet ready
    const missingImage = runOverlayWait({ image: false, predictions: true, refs: false, relax: true });
    assert(missingImage.elapsed > 30000);
    const missingPreds = runOverlayWait({ image: true, predictions: false, refs: false, relax: true });
    assert(missingPreds.elapsed > 30000);

    // 7. prefetchDisplayRefsForItem warm scheduling options
    let warmOptions;
    Object.assign(context, {
        _targetCropIdxForItem: () => 0, prefetchDisplayRefsForCrop: () => {},
        CLASSIFY_WARM_PREFETCH_MAX_CANDIDATES: 5, CLASSIFY_WARM_PREFETCH_MAX_REFS: 3,
        prefetchRefsFromResults: (rows, opts) => { warmOptions = opts; },
    });
    vm.runInContext(extract('prefetchDisplayRefsForItem'), context);
    context.prefetchDisplayRefsForItem({}, Array.from({ length: 25 }, () => ({})));
    assert.equal(warmOptions.maxCrops, 2);
    assert.equal(warmOptions.priority, 'normal');

    await testPrefetchCorsDecodeAndReuse();
    console.log('All classifier readiness and reference scheduling tests passed');
})().catch(error => { console.error(error); process.exitCode = 1; });

function deferred() {
    let resolve;
    let reject;
    const promise = new Promise((res, rej) => {
        resolve = res;
        reject = rej;
    });
    return { promise, resolve, reject };
}

function flushMicrotasks() {
    return new Promise((resolve) => setImmediate(resolve));
}

function createFakeImageClass(createdList, decodeFactory) {
    return class FakeImage {
        constructor() {
            this.decoding = '';
            this.loading = '';
            this.complete = false;
            this.naturalWidth = 0;
            this.naturalHeight = 0;
            this.onload = null;
            this.onerror = null;
            this.dataset = {};
            this.attrs = new Map();
            this.removedAttrs = [];
            this.srcAssignments = [];
            this._crossOrigin = null;
            this._src = '';
            if (decodeFactory) {
                this.decode = decodeFactory(this);
            }
            if (createdList) createdList.push(this);
        }
        get crossOrigin() {
            return this._crossOrigin;
        }
        set crossOrigin(val) {
            this._crossOrigin = val;
            if (val === null || val === undefined) {
                this.attrs.delete('crossorigin');
            } else {
                this.attrs.set('crossorigin', String(val));
            }
        }
        removeAttribute(name) {
            this.removedAttrs.push(name);
            this.attrs.delete(name);
            if (name === 'crossorigin') this._crossOrigin = null;
        }
        get src() {
            return this._src;
        }
        set src(val) {
            // Record crossOrigin at the exact moment src is assigned so tests verify ordering.
            this.srcAssignments.push({ src: val, crossOrigin: this._crossOrigin });
            this._src = val;
            this.currentSrc = val;
        }
    };
}

async function testPrefetchCorsDecodeAndReuse() {
    const createdImgs = [];
    const decodeGates = new Map();
    const retryCalls = [];
    const FakeImage = createFakeImageClass(createdImgs, (img) => () => {
        const gate = deferred();
        decodeGates.set(img, gate);
        return gate.promise;
    });

    const imageElement = new FakeImage();
    imageElement.srcAssignments.length = 0;

    const drawnCalls = [];
    const statuses = [];
    let resetViewCalls = 0;
    let resizeCalls = 0;
    let clearCanvasCalls = 0;

    const context = {
        URL,
        Date,
        Math,
        Number,
        String,
        Map,
        Set,
        Array,
        Promise,
        console,
        window: { location: { href: 'https://app.example.test/labeler', origin: 'https://app.example.test' } },
        document: { getElementById: () => ({ style: {}, innerHTML: '' }) },
        predictionsEl: { style: {} },
        predictionsTitleEl: { style: {}, textContent: '' },
        flagBtnEl: { style: {} },
        cropDisplayEl: { style: {} },
        actionCooldowns: new Map(),
        startWarmLoop: () => {},
        warmManualRefCache: () => {},
        setIncorrectFlagMode: () => {},
        Image: FakeImage,
        IMAGE_PREFETCH_MAX: 3,
        IMAGE_PREFETCH_RETRY_BASE_MS: 500,
        IMAGE_PREFETCH_RETRY_MAX_MS: 5000,
        CROP_PAD_PCT: 0.1,
        ZOOM_STEP: 0.12,
        ZOOM_MIN: 0.5,
        ZOOM_MAX: 4.0,
        imageElement,
        activeDisplayImage: imageElement,
        imagePrefetch: new Map(),
        imagePrefetchState: new Map(),
        imagePrefetchRetryTimers: new Map(),
        imagePrefetchQueue: [],
        imagePrefetchQueued: new Set(),
        imagePrefetchWorkerRunning: false,
        predCacheEpoch: 0,
        predCache: new Map(),
        classifyWarmInFlight: new Set(),
        classifyPrimeInFlight: new Set(),
        classifyForegroundInFlight: new Map(),
        classifyRefRefreshTs: new Map(),
        classifyRefRefreshInFlight: new Map(),
        classifyNextCropPrefetchTs: new Map(),
        classifyPrefetchFailures: new Map(),
        prefetchInFlight: new Set(),
        prefetchRunning: false,
        prefetchRequested: false,
        cachedImagePathByIntent: new Map(),
        cachedImagePathLatest: new Map(),
        cachedImagePathProbeInFlight: new Set(),
        cachedImagePathProbeTs: new Map(),
        refImagePrefetch: new Map(),
        refImagePrefetchState: new Map(),
        refImagePrefetchRetry: new Map(),
        refImagesLoadingCount: 0,
        refImageLoadingOrder: [],
        refImageLoadingPriority: new Map(),
        refImagePreempted: new Set(),
        refImageRetryTimers: new Map(),
        refRenderRefreshTimer: null,
        renderedRefSources: new Map(),
        renderedRefListKind: '',
        detectPrefetchEpoch: 0,
        detectPrefetch: new Map(),
        detectWarmFailures: new Map(),
        detectPrefetchInFlight: new Set(),
        detectPrefetchRunning: false,
        detectPrefetchRequested: false,
        detectWarmInFlight: new Set(),
        detectRefineInFlight: new Set(),
        detectAutoRefineInFlight: new Set(),
        detectPrimeInFlight: new Set(),
        detectExtraRefinedSerials: new Set(),
        manualCandidates: [],
        manualReviewIndices: [],
        manualReviewCursor: 0,
        manualCandidatesKey: '',
        manualCandidateCache: new Map(),
        manualPrefetchInFlight: new Set(),
        manualPrefetchRunning: false,
        manualPrefetchRequested: false,
        pendingUndoRestore: null,
        prefetchedClaims: new Map(),
        samMaskImageCache: new Map(),
        currentSamMaskTiles: [],
        itemContextCache: new Map(),
        itemContextInFlight: new Map(),
        itemContextFetchAttempted: new Set(),
        history: [],
        detectQueue: [],
        classifyQueue: [],
        manualQueue: [],
        detectQueueTotal: 0,
        classifyQueueTotal: 0,
        manualQueueTotal: 0,
        queue: [],
        queueTotal: 0,
        queueIndex: 0,
        initialDetectWarmDone: false,
        initialClassifyWarmDone: false,
        labelerActive: true,
        sessionExpired: false,
        labelerMode: 'detect',
        labelerRequestController: { abort() {} },
        loadCurrentItemModeToken: 0,
        imageLoadToken: 0,
        activeImageLoadToken: 0,
        imageReadyForCurrentItem: false,
        currentSerial: 101,
        currentImageUrl: '',
        currentItem: { serial: 101 },
        currentBoxes: [{ cx: 0.5, cy: 0.5, w: 0.4, h: 0.4 }],
        currentLabels: [''],
        currentCropIdx: 0,
        selectedBoxIdx: 0,
        currentPredictions: [{ candidates: [{ refs: ['r1'] }] }],
        queueAdvanceStartedAt: 0,
        queueAdvanceFromSerial: null,
        queueAdvanceMeta: null,
        isPanning: false,
        panMoved: false,
        suppressClick: false,
        lastPan: { x: 0, y: 0 },
        zoomLevel: 1.0,
        panX: 0,
        panY: 0,
        baseScale: 1.0,
        manualSearchDebounceTimer: null,
        classifierWarmDisplayPct: 0,
        classifierWarmItemKey: '',
        classifierWarmStartedAt: 0,
        loadPredictionsBusy: false,
        loadPredictionsQueuedForce: false,
        incorrectFlagMode: false,
        flagRequestsInFlight: new Set(),
        containerEl: {
            classList: { remove() {}, add() {} },
            querySelectorAll: () => [],
        },
        canvasEl: {
            width: 800,
            height: 600,
            getBoundingClientRect: () => ({ left: 0, top: 0 }),
        },
        ctxCanvas: {
            clearRect() {},
            fillRect() {},
            strokeRect() {},
            drawImage: (...args) => drawnCalls.push(args),
        },
        _imagePrefetchKey: (serial) => {
            const sn = Number.parseInt(String(serial || ''), 10);
            return Number.isInteger(sn) && sn > 0 ? String(sn) : '';
        },
        _clearImagePrefetchRetryTimer: () => {},
        _scheduleImagePrefetchRetry: (serial, key, attempts) => retryCalls.push({ serial, key, attempts }),
        buildCachedImageUrl: (serial, opts = {}) => {
            if (Number(serial) === 202) return `/api/labeler/image/${serial}?intent=${opts.intent || 'foreground'}`;
            return `https://cdn.example.test/api/labeler/image/${serial}?intent=${opts.intent || 'foreground'}`;
        },
        setStatus: (msg) => statuses.push(msg),
        clearCanvas: () => { clearCanvasCalls += 1; },
        resetAutoSkipStreak: () => {},
        resizeCanvasToContainer: () => { resizeCalls += 1; },
        resetView: () => { resetViewCalls += 1; },
        updateInfo: () => {},
        _getDetectEntry: () => null,
        isDetectItemWarmReady: () => false,
        runDetection: () => {},
        autoRefineCurrent: () => {},
        detectExtraRefinedSerials: new Set(),
        loadPredictions: () => {},
        loadManualCandidates: () => {},
        _predictionHasOptionsForCrop: () => true,
        _predictionLoadedRefsAtTargetForCrop: () => true,
        getSamMaskImage: () => null,
        _releaseImageHandle: (img) => {
            if (!img) return;
            img.onload = null;
            img.onerror = null;
            img.src = '';
        },
        _clearSamMaskImageCache: () => {},
        _refQueueReset: () => {},
        _cancelClassifyItemLoadOverlayWait: () => {},
        _maybeReportRenderPerf: () => {},
        releaseCurrentClaim: () => {},
        ensureLabelerRequestController: () => {},
        stopMovementLoop: () => {},
        stopRetrainStatusPoll: () => {},
        stopWarmLoop: () => {},
        togglePrefetchTimer: () => {},
        updateFlagButtonState: () => {},
        setWarmOverlay: () => {},
        loadQueue: () => {},
    };

    context._getActiveDisplayImage ??= () => context.imageElement;
    Object.assign(context, {
        setTimeout: () => 1, clearTimeout() {}, imagePrefetchWatchdogs: new Map(), imagePrefetchInFlight: new Set(), IMAGE_PREFETCH_LOAD_TIMEOUT_MS: 18000,
        updateZoomIndicator() {}, processImagePrefetchQueue() {}, boxEditRevision: 0, cancelScheduledCanvasDraw() {},
        scheduleCanvasDraw() { context.drawCanvas?.(); },
    });
    vm.createContext(context);
    vm.runInContext([
        extract('_clearImagePrefetchWatchdog'),
        extract('_applyImageCrossOrigin'),
        extract('_getActiveDisplayImage'),
        extract('prefetchImageSerial'),
        extract('_evictImagePrefetchOverflow'),
        extract('isPrefetchedImageReady'),
        extract('resolveDisplayImageUrl'),
        extract('loadImage'),
        extract('onImageLoad'),
        extract('clampPan'),
        extract('getDrawParams'),
        extract('drawCanvas'),
        extract('drawDetectorView'),
        extract('drawClassifierCrop'),
        extract('onCanvasWheel'),
        extract('onCanvasMouseMove'),
        extract('_isCurrentClassifyItemDisplayReady'),
        extract('resetPredCache'),
        extract('switchMode'),
        extract('teardownLabeler'),
    ].join('\n'), context);

    // 1. Cross-origin vs same-origin CORS alignment in _applyImageCrossOrigin & prefetchImageSerial
    const probeImg = new FakeImage();
    context._applyImageCrossOrigin(probeImg, 'https://cdn.example.test/photo.jpg', false);
    assert.equal(probeImg.crossOrigin, 'anonymous');
    context._applyImageCrossOrigin(probeImg, 'https://app.example.test/photo.jpg', false);
    assert.equal(probeImg.crossOrigin, null);
    assert(probeImg.removedAttrs.includes('crossorigin'));
    context._applyImageCrossOrigin(probeImg, 'https://cdn.example.test/photo.jpg', true);
    assert.equal(probeImg.crossOrigin, null);
    context._applyImageCrossOrigin(probeImg, 'http://[::1', false);
    assert.equal(probeImg.crossOrigin, null);

    // Cross-origin prefetch sets crossOrigin = 'anonymous' before assigning src
    context.prefetchImageSerial(101);
    const crossImg = context.imagePrefetch.get('101').img;
    assert.equal(crossImg.crossOrigin, 'anonymous');
    assert.equal(crossImg.srcAssignments.length, 1);
    assert.equal(crossImg.srcAssignments[0].crossOrigin, 'anonymous');

    // Same-origin prefetch removes crossorigin before assigning src
    context.prefetchImageSerial(202);
    const sameImg = context.imagePrefetch.get('202').img;
    assert.equal(sameImg.crossOrigin, null);
    assert.equal(sameImg.srcAssignments[0].crossOrigin, null);

    // 2. img.decode() stays loading until settled, then marks ready
    crossImg.complete = true;
    crossImg.naturalWidth = 1600;
    crossImg.naturalHeight = 1200;
    crossImg.onload();
    assert.equal(context.imagePrefetchState.get('101').state, 'loading');
    assert.equal(context.isPrefetchedImageReady(101), false);
    assert.equal(context.resolveDisplayImageUrl(101).source, 'foreground_fetch');
    assert.equal(context.resolveDisplayImageUrl(101).img, null);

    decodeGates.get(crossImg).resolve();
    await flushMicrotasks();
    assert.equal(context.imagePrefetchState.get('101').state, 'ready');
    assert.equal(context.isPrefetchedImageReady(101), true);

    // img.decode() rejection falls back to ready when complete + positive dimensions hold
    sameImg.complete = true;
    sameImg.naturalWidth = 800;
    sameImg.naturalHeight = 600;
    sameImg.onload();
    assert.equal(context.imagePrefetchState.get('202').state, 'loading');
    decodeGates.get(sameImg).reject(new Error('decode unsupported'));
    await flushMicrotasks();
    assert.equal(context.imagePrefetchState.get('202').state, 'ready');
    assert.equal(context.isPrefetchedImageReady(202), true);

    // img.decode() rejection marks error when dimensions are missing
    context.prefetchImageSerial(303);
    const brokenImg = context.imagePrefetch.get('303').img;
    brokenImg.complete = true;
    brokenImg.naturalWidth = 640;
    brokenImg.naturalHeight = 480;
    brokenImg.onload();
    brokenImg.naturalWidth = 0;
    decodeGates.get(brokenImg).reject(new Error('corrupt image'));
    await flushMicrotasks();
    assert.equal(context.imagePrefetchState.get('303').state, 'error');
    assert.equal(context.imagePrefetchState.get('303').error, 'decode_error');
    assert.equal(retryCalls.at(-1).serial, 303);

    // Missing img.decode marks ready synchronously in onload
    const NoDecodeImage = createFakeImageClass(null, null);
    context.Image = NoDecodeImage;
    context.prefetchImageSerial(404);
    const noDecodeImg = context.imagePrefetch.get('404').img;
    noDecodeImg.complete = true;
    noDecodeImg.naturalWidth = 1000;
    noDecodeImg.naturalHeight = 800;
    noDecodeImg.onload();
    assert.equal(context.imagePrefetchState.get('404').state, 'ready');
    context.Image = FakeImage;

    // Stale decode completion is ignored if entry was replaced
    context.prefetchImageSerial(505);
    const staleImg = context.imagePrefetch.get('505').img;
    staleImg.complete = true;
    staleImg.naturalWidth = 1000;
    staleImg.naturalHeight = 800;
    staleImg.onload();
    const staleGate = decodeGates.get(staleImg);
    context.prefetchImageSerial(505, { force: true });
    const freshImg = context.imagePrefetch.get('505').img;
    assert.notEqual(freshImg, staleImg);
    staleGate.resolve();
    await flushMicrotasks();
    assert.equal(context.imagePrefetchState.get('505').state, 'loading');

    // 3. Direct handle reuse via resolveDisplayImageUrl & loadImage without reassigning imageElement.src
    const choice = context.resolveDisplayImageUrl(101);
    assert.equal(choice.source, 'prefetch_ready_reuse');
    assert.equal(choice.prefetch_ready, true);
    assert.equal(choice.img, crossImg);

    const prevSrcAssignments = imageElement.srcAssignments.length;
    drawnCalls.length = 0;
    context.loadImage(choice.url, { prefetchedImg: choice.img });
    assert.equal(imageElement.srcAssignments.length, prevSrcAssignments, 'Must not reassign imageElement.src');
    assert.equal(context.activeDisplayImage, crossImg);
    assert.equal(context.imageReadyForCurrentItem, true);
    assert.equal(drawnCalls.length, 1);
    assert.equal(drawnCalls[0][0], crossImg, 'drawDetectorView must draw from prefetched handle');

    // Verify classify crop, readiness, zoom, and pan read from activeDisplayImage
    context.labelerMode = 'classify';
    assert.equal(context._isCurrentClassifyItemDisplayReady(), true);
    drawnCalls.length = 0;
    context.drawCanvas();
    assert.equal(drawnCalls.length, 1);
    assert.equal(drawnCalls[0][0], crossImg, 'drawClassifierCrop must draw from prefetched handle');

    context.labelerMode = 'detect';
    context.onCanvasWheel({ clientX: 400, clientY: 300, deltaY: -100, deltaMode: 0, preventDefault() {} });
    assert(context.zoomLevel > 1.0, 'onCanvasWheel should zoom using activeDisplayImage');
    context.isPanning = true;
    context.lastPan = { x: 100, y: 100 };
    context.onCanvasMouseMove({ clientX: 120, clientY: 110 });
    assert.equal(context.panMoved, true);

    // 4. Stale load token guards (both numeric override and late DOM load event on imageElement)
    const resizeBeforeStale = resizeCalls;
    context.onImageLoad(context.activeImageLoadToken - 1);
    assert.equal(resizeCalls, resizeBeforeStale, 'Stale numeric token must be ignored');
    context.onImageLoad({ type: 'load' });
    assert.equal(resizeCalls, resizeBeforeStale, 'Late imageElement DOM load event must be ignored after prefetched fast-path');

    // Foreground fallback with noCrossOrigin: true resets activeDisplayImage and uses imageElement
    context.loadImage('https://cdn.example.test/retry.jpg', { prefetchedImg: crossImg, noCrossOrigin: true });
    assert.equal(context.activeDisplayImage, imageElement);
    assert.equal(imageElement.crossOrigin, null);
    assert.equal(imageElement.src, 'https://cdn.example.test/retry.jpg');
    assert.equal(imageElement.dataset.loadToken, String(context.activeImageLoadToken));
    imageElement.complete = true;
    imageElement.naturalWidth = 900;
    imageElement.naturalHeight = 700;
    const resizeBeforeDomLoad = resizeCalls;
    context.onImageLoad({ type: 'load' });
    assert.equal(resizeCalls, resizeBeforeDomLoad + 1, 'Matching DOM load event must trigger onImageLoad');

    // 5. Eviction, resetPredCache, switchMode, and teardownLabeler safety
    // Re-activate crossImg as activeDisplayImage while currentItem points elsewhere
    context.loadImage(choice.url, { prefetchedImg: crossImg });
    assert.equal(context.activeDisplayImage, crossImg);
    context.currentItem = { serial: 999 };
    context.imagePrefetch.clear();
    context.imagePrefetchState.clear();
    const evictable1 = new FakeImage();
    evictable1.src = 'https://cdn.example.test/1';
    evictable1.onload = () => {};
    const evictable2 = new FakeImage();
    evictable2.src = 'https://cdn.example.test/2';
    evictable2.onload = () => {};
    const evictable3 = new FakeImage();
    evictable3.src = 'https://cdn.example.test/3';
    evictable3.onload = () => {};
    context.imagePrefetch.set('101', { img: crossImg, url: crossImg.src, startedAt: 1 });
    context.imagePrefetchState.set('101', { state: 'ready' });
    context.imagePrefetch.set('102', { img: evictable1, url: evictable1.src, startedAt: 2 });
    context.imagePrefetchState.set('102', { state: 'ready' });
    context.imagePrefetch.set('103', { img: evictable2, url: evictable2.src, startedAt: 3 });
    context.imagePrefetchState.set('103', { state: 'ready' });
    context.imagePrefetch.set('104', { img: evictable3, url: evictable3.src, startedAt: 4 });
    context.imagePrefetchState.set('104', { state: 'ready' });

    context._evictImagePrefetchOverflow();
    assert.equal(context.imagePrefetch.has('101'), true, 'Active display image must not be evicted');
    assert.notEqual(crossImg.src, '', 'Active display image src must remain intact');
    assert.equal(context.imagePrefetch.has('102'), false, 'Oldest inactive entry should be evicted');
    assert.equal(evictable1.src, '', 'Evicted entry src should be cleared');
    assert.equal(evictable1.onload, null, 'Evicted entry onload should be cleared');

    // resetPredCache clears handlers on entry.img (not wrapper) and skips src reset on activeDisplayImage
    const activeEntry = { img: crossImg, url: crossImg.src, startedAt: 1 };
    const inactiveImg = new FakeImage();
    inactiveImg.src = 'https://cdn.example.test/inactive';
    inactiveImg.onload = () => {};
    inactiveImg.onerror = () => {};
    const inactiveEntry = { img: inactiveImg, url: inactiveImg.src, startedAt: 2 };
    crossImg.onload = () => {};
    crossImg.onerror = () => {};
    context.imagePrefetch.set('101', activeEntry);
    context.imagePrefetch.set('105', inactiveEntry);

    context.resetPredCache();
    assert.equal(crossImg.onload, null);
    assert.equal(crossImg.onerror, null);
    assert.notEqual(crossImg.src, '', 'resetPredCache must skip src reset for activeDisplayImage');
    assert.equal(inactiveImg.onload, null);
    assert.equal(inactiveImg.onerror, null);
    assert.equal(inactiveImg.src, '', 'resetPredCache must clear src on inactive entry.img');
    assert.equal('onload' in inactiveEntry, false, 'resetPredCache must not mutate wrapper object');

    // switchMode resets activeDisplayImage to imageElement
    context.activeDisplayImage = crossImg;
    context.switchMode('classify');
    assert.equal(context.activeDisplayImage, imageElement);

    // teardownLabeler resets activeDisplayImage before resetPredCache so all handles are released
    const teardownImg = new FakeImage();
    teardownImg.src = 'https://cdn.example.test/teardown';
    teardownImg.onload = () => {};
    context.activeDisplayImage = teardownImg;
    context.imagePrefetch.set('777', { img: teardownImg, url: teardownImg.src, startedAt: 1 });
    context.teardownLabeler();
    assert.equal(context.activeDisplayImage, imageElement);
    assert.equal(teardownImg.onload, null);
    assert.equal(teardownImg.src, '', 'teardownLabeler must release previously active prefetched handle');
}
