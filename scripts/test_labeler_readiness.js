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
    console.log('All classifier readiness and reference scheduling tests passed');
})().catch(error => { console.error(error); process.exitCode = 1; });
