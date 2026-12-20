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

function deferred() {
    let resolve;
    let reject;
    const promise = new Promise((res, rej) => {
        resolve = res;
        reject = rej;
    });
    return { promise, resolve, reject };
}

function createManualContext(overrides = {}) {
    const apiPosts = [];
    const refPrefetches = [];
    const warmOverlays = [];
    const statuses = [];
    const events = [];
    let renderCount = 0;
    let drawCount = 0;
    let saveAndAdvanceCount = 0;

    const context = {
        Array,
        Map,
        Set,
        Number,
        String,
        Math,
        Promise,
        parseInt,
        parseFloat,
        console,
        MANUAL_PREFETCH_AHEAD: 6,
        MANUAL_PREFETCH_CONCURRENCY: 2,
        MANUAL_CANDIDATE_CACHE_MAX: 240,
        MANUAL_DISPLAY_PREFETCH_MAX_CANDIDATES: 18,
        MANUAL_DISPLAY_PREFETCH_MAX_REFS: 3,
        CLAIM_PRECLAIM_AHEAD_COUNT: 4,
        labelerMode: 'manual',
        queue: [],
        queueIndex: 0,
        currentItem: null,
        currentSerial: null,
        currentImageUrl: '',
        currentBoxes: [],
        currentLabels: [],
        currentCropIdx: 0,
        currentPredictions: [],
        currentSamMaskTiles: [],
        boxesTouched: false,
        selectedBoxIdx: 0,
        manualCandidates: [],
        manualCandidatesKey: '',
        manualReviewIndices: [],
        manualReviewCursor: 0,
        manualCandidateCache: new Map(),
        manualPrefetchInFlight: new Map(),
        manualPrefetchRunning: false,
        manualPrefetchRequested: false,
        pendingUndoRestore: null,
        sessionExpired: false,
        loadCurrentItemInFlight: false,
        loadCurrentItemQueued: false,
        loadCurrentItemModeToken: 0,
        document: {
            getElementById: () => ({ innerHTML: '' }),
        },
        _isNeedsReview: (lbl) => {
            const norm = String(lbl || '').trim().toLowerCase();
            return norm === 'needsreview' || norm === 'needs review';
        },
        getNeedsReviewIndices: () => {
            const out = [];
            for (let i = 0; i < context.currentBoxes.length; i++) {
                if (context._isNeedsReview(context.currentLabels[i])) out.push(i);
            }
            return out;
        },
        _getRefDisplaySources: (ref) => ({
            baseSrc: ref?.baseSrc || '',
            inlineSrc: ref?.inlineSrc || '',
            fastSrc: ref?.fastSrc || '',
            hqSrc: ref?.hqSrc || '',
            fallbackUrlSrc: ref?.fallbackUrlSrc || '',
        }),
        prefetchRefImageSrc: (src, opts) => {
            refPrefetches.push({ src, priority: opts?.priority || 'high' });
        },
        renderManualCandidates: () => {
            renderCount += 1;
            events.push('renderManualCandidates');
        },
        drawCanvas: () => {
            drawCount += 1;
        },
        saveAndAdvance: () => {
            saveAndAdvanceCount += 1;
        },
        setStatus: (msg) => {
            statuses.push(msg);
        },
        setWarmOverlay: (active, label, sub, pct) => {
            warmOverlays.push({ active, label, sub, pct });
        },
        updateInfo: () => {},
        loadImage: (url) => {
            events.push(`loadImage:${url}`);
        },
        prefetchPredictions: () => {},
        prefetchImages: () => {},
        preclaimAhead: () => {},
        _cancelClassifyItemLoadOverlayWait: () => {},
        apiPost: async (endpoint, body, opts) => {
            const gate = deferred();
            events.push(`apiPost:${endpoint}:${body.serial}:${body.box}`);
            apiPosts.push({ endpoint, body, opts, gate });
            return gate.promise;
        },
        ...overrides,
    };

    vm.createContext(context);
    vm.runInContext([
        extract('parseYoloBoxes'),
        extract('_fmtManualBoxNum'),
        extract('_manualBoxSig'),
        extract('_manualCandidateKey'),
        extract('_manualReviewIndicesForItem'),
        extract('_manualRequestsForItem'),
        extract('_manualRequestForItem'),
        extract('_setManualCandidateCache'),
        extract('_normalizeAssignedCatLabel'),
        extract('_normalizeAssignedCatKey'),
        extract('_assignedCatKeysExcludingCrop'),
        extract('_filterCandidatesByAssignedCats'),
        extract('_visibleManualCandidatesForCrop'),
        extract('prefetchDisplayManualRefs'),
        extract('_startManualCandidateRequest'),
        extract('_collectManualPrefetchTargets'),
        extract('prefetchManualCandidates'),
        extract('prepareManualReviewState'),
        extract('loadManualCandidates'),
        extract('advanceManualCursor'),
    ].join('\n'), context);

    return {
        context,
        apiPosts,
        refPrefetches,
        warmOverlays,
        statuses,
        events,
        getRenderCount: () => renderCount,
        getDrawCount: () => drawCount,
        getSaveAndAdvanceCount: () => saveAndAdvanceCount,
    };
}

async function testPromiseMapJoiningAndCleanup() {
    const env = createManualContext();
    const { context, apiPosts, warmOverlays } = env;

    const item0 = {
        serial: 100,
        url: 'https://example.com/100.jpg',
        boxes: '0.5 0.5 0.2 0.2',
        labels: 'NeedsReview',
    };
    const item1 = {
        serial: 101,
        url: 'https://example.com/101.jpg',
        boxes: '0.25 0.25 0.2 0.2',
        labels: 'NeedsReview',
    };
    context.queue = [item0, item1];
    context.queueIndex = 0;
    context.currentItem = item0;
    context.currentSerial = 100;
    context.currentBoxes = context.parseYoloBoxes(item0.boxes);
    context.currentLabels = ['NeedsReview'];
    context.prepareManualReviewState();

    // Prefetch queues item1 while user is on item0.
    context.prefetchManualCandidates();
    assert.equal(apiPosts.length, 1, 'prefetch should issue one POST for item1');
    assert.equal(apiPosts[0].body.serial, 101);
    assert.equal(context.manualPrefetchInFlight.size, 1);

    // User advances to item1 before prefetch resolves.
    context.queueIndex = 1;
    context.currentItem = item1;
    context.currentSerial = 101;
    context.currentBoxes = context.parseYoloBoxes(item1.boxes);
    context.currentLabels = ['NeedsReview'];
    context.prepareManualReviewState();

    // Foreground loadManualCandidates() and a subsequent onImageLoad() call both join the in-flight promise.
    const fg1 = context.loadManualCandidates();
    const fg2 = context.loadManualCandidates();
    assert.equal(apiPosts.length, 1, 'foreground calls must join in-flight prefetch with zero duplicate POSTs');

    apiPosts[0].gate.resolve({
        ready: true,
        candidates: [{ name: 'Miso', refs: [{ fastSrc: '/ref/miso-1' }] }],
    });
    await Promise.all([fg1, fg2]);

    assert.equal(context.manualPrefetchInFlight.size, 0, 'in-flight map must be cleaned up after resolve');
    assert.equal(context.manualCandidateCache.size, 1, 'resolved payload must be cached');
    assert.equal(context.manualCandidates.length, 1);
    assert.equal(warmOverlays.at(-1)?.active, false, 'warm overlay must clear in finally');

    // Error path: failed prefetch/foreground request must also clean up manualPrefetchInFlight.
    const item2 = {
        serial: 102,
        url: 'https://example.com/102.jpg',
        boxes: '0.6 0.6 0.2 0.2',
        labels: 'NeedsReview',
    };
    context.queue = [item0, item1, item2];
    context.queueIndex = 2;
    context.currentItem = item2;
    context.currentSerial = 102;
    context.currentBoxes = context.parseYoloBoxes(item2.boxes);
    context.currentLabels = ['NeedsReview'];
    context.manualCandidates = [];
    context.manualCandidatesKey = '';
    context.prepareManualReviewState();

    const failCall1 = context.loadManualCandidates();
    const failCall2 = context.loadManualCandidates();
    assert.equal(apiPosts.length, 2, 'concurrent foreground calls for item2 must share one POST');
    apiPosts[1].gate.reject(new Error('network timeout'));
    await Promise.all([failCall1, failCall2]);

    assert.equal(context.manualPrefetchInFlight.size, 0, 'in-flight map must be cleaned up after rejection');
    assert.equal(warmOverlays.at(-1)?.active, false, 'warm overlay must clear after rejection');

    // Retry after failure starts a fresh POST and succeeds.
    const retryCall = context.loadManualCandidates();
    assert.equal(apiPosts.length, 3, 'retry after failure must issue a fresh POST');
    apiPosts[2].gate.resolve({
        ready: true,
        candidates: [{ name: 'Twix', refs: [] }],
    });
    await retryCall;
    assert.equal(context.manualCandidates[0].name, 'Twix');
    assert.equal(context.manualPrefetchInFlight.size, 0);
}

async function testPrefetchWarmsRefsAtLowPriorityWithoutCurrentLabelsFilter() {
    const env = createManualContext();
    const { context, apiPosts, refPrefetches } = env;

    const item0 = {
        serial: 200,
        url: 'https://example.com/200.jpg',
        boxes: '0.2 0.2 0.2 0.2|0.7 0.7 0.2 0.2',
        labels: 'Miso|NeedsReview',
    };
    const item1 = {
        serial: 201,
        url: 'https://example.com/201.jpg',
        boxes: '0.5 0.5 0.2 0.2',
        labels: 'NeedsReview',
    };
    context.queue = [item0, item1];
    context.queueIndex = 0;
    context.currentItem = item0;
    context.currentSerial = 200;
    context.currentBoxes = context.parseYoloBoxes(item0.boxes);
    context.currentLabels = ['Miso', 'NeedsReview'];
    context.prepareManualReviewState();

    // Start prefetch for item1 while Miso is assigned on item0.
    context.prefetchManualCandidates();
    assert.equal(apiPosts.length, 1);

    // Build 22 candidates (first is Miso!), each with 5 refs.
    const candidates = [];
    for (let i = 0; i < 22; i++) {
        const name = i === 0 ? 'Miso' : `Cat${i}`;
        const refs = [];
        for (let r = 0; r < 5; r++) {
            refs.push({ fastSrc: `/ref/${name}-${r}` });
        }
        candidates.push({ name, refs });
    }
    apiPosts[0].gate.resolve({ ready: true, candidates });
    await new Promise((r) => setImmediate(r));

    // Must warm at 'low' priority, capped at 18 candidates * 3 refs = 54, and MUST include Miso!
    assert.equal(refPrefetches.length, 18 * 3, 'prefetch should warm 18 candidates * 3 refs');
    assert(refPrefetches.every((p) => p.priority === 'low'), 'background prefetch refs must use low priority');
    assert(refPrefetches.some((p) => p.src === '/ref/Miso-0'), 'prefetch must NOT filter out cats assigned on another photo');

    // Now advance to item1 (cache hit) and verify foreground warms at 'high' priority without POSTing.
    refPrefetches.length = 0;
    context.queueIndex = 1;
    context.currentItem = item1;
    context.currentSerial = 201;
    context.currentBoxes = context.parseYoloBoxes(item1.boxes);
    context.currentLabels = ['NeedsReview'];
    context.prepareManualReviewState();

    await context.loadManualCandidates();
    assert.equal(apiPosts.length, 1, 'cache hit must not issue a second POST');
    assert.equal(refPrefetches.length, 18 * 3);
    assert(refPrefetches.every((p) => p.priority === 'high'), 'foreground ref warming must use high priority');
}

async function testMultiCropEnumerationPrioritizationAndCursorAdvance() {
    const env = createManualContext();
    const { context, apiPosts, warmOverlays } = env;

    // Current photo has 3 boxes: crop 0 (NeedsReview), crop 1 (Miso), crop 2 (NeedsReview), crop 3 (NeedsReview)
    const item0 = {
        serial: 300,
        url: 'https://example.com/300.jpg',
        boxes: '0.1 0.1 0.1 0.1|0.3 0.3 0.1 0.1|0.5 0.5 0.1 0.1|0.7 0.7 0.1 0.1',
        labels: 'NeedsReview|Miso|NeedsReview|NeedsReview',
    };
    const item1 = {
        serial: 301,
        url: 'https://example.com/301.jpg',
        boxes: '0.2 0.2 0.1 0.1|0.8 0.8 0.1 0.1',
        labels: 'NeedsReview|NeedsReview',
    };
    const item2 = {
        serial: 302,
        url: 'https://example.com/302.jpg',
        boxes: '0.2 0.2 0.1 0.1|0.4 0.4 0.1 0.1|0.6 0.6 0.1 0.1',
        labels: 'NeedsReview|NeedsReview|NeedsReview',
    };

    const reqs0 = context._manualRequestsForItem(item0);
    assert.deepEqual(Array.from(reqs0, (r) => r.cropIdx), [0, 2, 3], '_manualRequestsForItem must enumerate all NeedsReview crops');

    context.queue = [item0, item1, item2];
    context.queueIndex = 0;
    context.currentItem = item0;
    context.currentSerial = 300;
    context.currentBoxes = context.parseYoloBoxes(item0.boxes);
    context.currentLabels = ['NeedsReview', 'Miso', 'NeedsReview', 'NeedsReview'];
    context.prepareManualReviewState();
    assert.equal(context.currentCropIdx, 0);

    const targets = context._collectManualPrefetchTargets();
    // Cap is MANUAL_PREFETCH_AHEAD = 6:
    // Current photo remaining NeedsReview crops: (300, crop 2), (300, crop 3)
    // Upcoming item1: (301, crop 0), (301, crop 1)
    // Upcoming item2: (302, crop 0), (302, crop 1)  (crop 2 capped out at 6)
    assert.equal(targets.length, 6, 'target list must be capped at MANUAL_PREFETCH_AHEAD');
    assert.deepEqual(
        Array.from(targets, (t) => `${t.serial}:${t.cropIdx}`),
        ['300:2', '300:3', '301:0', '301:1', '302:0', '302:1'],
        'remaining current-photo NeedsReview crops must be prioritized ahead of upcoming photos',
    );

    // Run prefetchManualCandidates() and resolve all 6 prefetches.
    context.prefetchManualCandidates();
    for (let i = 0; i < 6; i++) {
        while (apiPosts.length <= i) {
            await new Promise((r) => setImmediate(r));
        }
        apiPosts[i].gate.resolve({
            ready: true,
            candidates: [{ name: `Best-${apiPosts[i].body.serial}`, refs: [] }],
        });
        await new Promise((r) => setImmediate(r));
    }
    assert.equal(apiPosts.length, 6);

    // Label crop 0 and call advanceManualCursor() -> transitions to crop 2 from cache with no overlay
    // and no duplicate POST for 300:2 (prefetch window may slide forward to fetch 302:2).
    warmOverlays.length = 0;
    context.currentLabels[0] = 'Twix';
    const crop2BoxSig = context._manualBoxSig(context.currentBoxes[2]);
    context.advanceManualCursor();
    assert.equal(context.currentCropIdx, 2);
    assert.equal(warmOverlays.length, 0, 'cache hit on advanceManualCursor must not show blocking overlay');
    assert.equal(
        apiPosts.filter((p) => p.body.serial === 300 && p.body.box === crop2BoxSig).length,
        1,
        'advanceManualCursor must reuse cached prefetch for crop 2 without issuing a duplicate POST',
    );
    assert.equal(apiPosts.length, 7, 'prefetch window should slide forward to queue remaining crop 302:2');
    assert.equal(apiPosts[6].body.serial, 302);
}

async function testLoadCurrentItemStartsManualFetchBeforeLoadImage() {
    // Verify in source that loadCurrentItem() starts loadManualCandidates() before loadImage(currentImageUrl)
    // and that onImageLoad() remains idempotent.
    const loadCurrentItemSrc = extract('loadCurrentItem');
    const manualIdx = loadCurrentItemSrc.indexOf('void loadManualCandidates();');
    const loadImageIdx = loadCurrentItemSrc.indexOf('loadImage(currentImageUrl);');
    assert(manualIdx >= 0, 'loadCurrentItem must call loadManualCandidates() in manual mode');
    assert(loadImageIdx >= 0, 'loadCurrentItem must call loadImage(currentImageUrl)');
    assert(manualIdx < loadImageIdx, 'loadManualCandidates() must start before loadImage(currentImageUrl)');

    const onImageLoadSrc = extract('onImageLoad');
    assert(onImageLoadSrc.includes('loadManualCandidates();'), 'onImageLoad should retain idempotent loadManualCandidates() call');
}

async function main() {
    await testPromiseMapJoiningAndCleanup();
    await testPrefetchWarmsRefsAtLowPriorityWithoutCurrentLabelsFilter();
    await testMultiCropEnumerationPrioritizationAndCursorAdvance();
    await testLoadCurrentItemStartsManualFetchBeforeLoadImage();
    console.log('labeler manual prefetch parity: all checks passed');
}

main().catch((err) => {
    console.error(err);
    process.exit(1);
});
