/**
 * Regression tests for the labeler's sidebar render and ref-image loader.
 *
 * These cover the frontend counterparts to scripts/test_labeler_hot_paths.py --
 * the paths that made the labeler tab lock up or run out of memory:
 *
 *   1. Every ref image that finished loading re-rendered the whole sidebar
 *      through innerHTML. In manual review that is ~164 cards / ~820 <img>
 *      nodes rebuilt per completed load, so the list fought itself for the
 *      main thread and lost the scroll position and search highlight each time.
 *   2. The ref fetch queue was one array driven by shift()/indexOf()/unshift(),
 *      so the enqueue pass over a rendered list was quadratic in queue depth.
 *   3. Ref-image retries had no attempt ceiling, so a permanently missing crop
 *      retried forever and scheduled a re-render on every failure.
 *   4. The cat id was interpolated straight into a RegExp, so a metacharacter
 *      in it threw out of .map() and killed the render for the entire list.
 *
 * The tests pull the functions out of labeler.js by name and run them, so they
 * exercise the shipped source rather than a copy of it.
 *
 * Run:  node scripts/test_labeler_render.js
 */
'use strict';

const fs = require('fs');
const path = require('path');

const SRC_PATH = path.join(__dirname, '..', 'labeler.js');
const SRC = fs.readFileSync(SRC_PATH, 'utf8');

const FAILURES = [];
function check(name, ok, detail) {
    console.log('  %s %s%s', ok ? 'PASS' : 'FAIL', name, ok ? '' : '  -> ' + (detail || ''));
    if (!ok) FAILURES.push(name);
}

/** Slice out `function <name>(...) { ... }` by brace matching. */
function extractFunction(name) {
    const marker = '    function ' + name + '(';
    const start = SRC.indexOf(marker);
    if (start < 0) throw new Error('function not found in labeler.js: ' + name);
    let parenDepth = 0;
    let bodySearchStart = start;
    for (let i = start + marker.length - 1; i < SRC.length; i++) {
        if (SRC[i] === '(') parenDepth++;
        else if (SRC[i] === ')') {
            parenDepth--;
            if (parenDepth === 0) {
                bodySearchStart = i + 1;
                break;
            }
        }
    }
    let depth = 0;
    for (let j = SRC.indexOf('{', bodySearchStart); j < SRC.length; j++) {
        if (SRC[j] === '{') depth++;
        else if (SRC[j] === '}') {
            depth--;
            if (depth === 0) return SRC.slice(start, j + 1);
        }
    }
    throw new Error('unbalanced braces reading ' + name);
}

// ---------------------------------------------------------------- ref queue
function testRefFetchQueue() {
    console.log('ref fetch queue');
    const start = SRC.indexOf('    const refImageFetchQueueHigh = [];');
    const end = SRC.indexOf('    let refImagesLoadingCount = 0;');
    if (start < 0 || end < 0) throw new Error('ref queue block not found');
    const q = new Function(SRC.slice(start, end)
        + 'return { push: _refQueuePush, shift: _refQueueShift, pending: _refQueuePending,'
        + '         reset: _refQueueReset, normLen: () => refImageFetchQueueNormal.length };')();

    q.reset();
    ['a', 'b', 'c'].forEach((k) => q.push(k, false));
    check('normal lane is FIFO', [q.shift(), q.shift(), q.shift()].join('') === 'abc');

    q.reset();
    q.push('n1', false); q.push('h1', true); q.push('n2', false); q.push('h2', true);
    const order = [q.shift(), q.shift(), q.shift(), q.shift()].join(',');
    check('high priority drains before normal', order === 'h1,h2,n1,n2', order);

    q.reset();
    for (let i = 0; i < 50; i++) q.push('k' + i, i % 3 === 0);
    let seen = 0;
    while (q.pending() > 0 && seen <= 100) { q.shift(); seen++; }
    check('pending count drains to exactly zero', seen === 50 && q.pending() === 0, 'seen=' + seen);

    q.reset();
    check('shift on empty queue is safe', !q.shift() && q.pending() === 0);

    // The head pointer must not let the backing array grow without bound.
    q.reset();
    let maxLen = 0;
    for (let round = 0; round < 500; round++) {
        for (let i = 0; i < 40; i++) q.push('r' + round + 'k' + i, false);
        for (let i = 0; i < 40; i++) q.shift();
        maxLen = Math.max(maxLen, q.normLen());
    }
    check('backing array stays bounded across 20k enqueues', maxLen < 2000, 'max length ' + maxLen);
    check('queue is empty after churn', q.pending() === 0, String(q.pending()));
}

// ------------------------------------------------------- ref source choice
function makeChooser(states) {
    const isRefImageReady = (src) => String(states.get(String(src || '').trim()) || '') === 'ready';
    return new Function('refImagePrefetchState', 'isRefImageReady',
        extractFunction('_chooseRefDisplaySrc') + '\n'
        + extractFunction('_refHasAnySource') + '\n'
        + 'return { choose: _chooseRefDisplaySrc, hasAny: _refHasAnySource };'
    )(states, isRefImageReady);
}

const SRCS = (o) => Object.assign(
    { baseSrc: '', inlineSrc: '', fastSrc: '', hqSrc: '', fallbackUrlSrc: '' }, o);

function testRefSourceChoice() {
    console.log('ref source selection');
    const states = new Map();
    const { choose, hasAny } = makeChooser(states);

    states.clear();
    check('inline shows while hq is still loading',
        choose(SRCS({ hqSrc: 'HQ', inlineSrc: 'IN' })) === 'IN');

    states.set('HQ', 'ready');
    check('hq wins once ready', choose(SRCS({ hqSrc: 'HQ', inlineSrc: 'IN' })) === 'HQ');

    states.clear();
    states.set('HQ', 'error');
    check('errored hq falls back to inline',
        choose(SRCS({ hqSrc: 'HQ', inlineSrc: 'IN' })) === 'IN');

    states.clear();
    states.set('HQ', 'error');
    check('all-errored ref yields no src', choose(SRCS({ hqSrc: 'HQ' })) === '');
    check('  ...but still reports a source, so it renders hidden and can recover',
        hasAny(SRCS({ hqSrc: 'HQ' })) === true);
    check('a ref with no variants at all reports none', hasAny(SRCS({})) === false);

    states.clear();
    check('falls through to fallback url when nothing else exists',
        choose(SRCS({ fallbackUrlSrc: 'FB' })) === 'FB');
    check('null input is tolerated', choose(null) === '' && hasAny(null) === false);
}

// ------------------------------------------------------ incremental patcher
function makeFrame(key, initialSrc) {
    const classes = new Set(initialSrc ? [] : ['ref-unavailable']);
    const img = {
        _src: initialSrc || null,
        getAttribute: (n) => (n === 'src' ? img._src : null),
        setAttribute: (n, v) => { if (n === 'src') img._src = v; },
        complete: true,
        naturalWidth: 100,
        naturalHeight: 100,
        addEventListener() {},
    };
    return {
        img,
        style: { display: initialSrc ? '' : 'none' },
        classList: {
            contains: (c) => classes.has(c),
            add: (c) => classes.add(c),
            remove: (c) => classes.delete(c),
        },
        getAttribute: () => key,
        querySelector: () => img,
    };
}

function runPatcher(frames, sources, states, mode, kind) {
    const list = {
        querySelectorAll: () => ({ length: frames.length, forEach: (f) => frames.forEach(f) }),
    };
    const doc = { getElementById: (id) => (id === 'predictions-list' ? list : null) };
    const { choose } = makeChooser(states);
    // The last two are the temporary render-cost instrumentation; stubbed so
    // the patcher can be exercised on its own, and so removing the
    // instrumentation later does not break this test.
    return new Function(
        'document', 'renderedRefSources', 'renderedRefListKind', 'labelerMode',
        '_chooseRefDisplaySrc', '_applyRefAspectClampToImg', '_perfNow', '_perfRecordMs',
        'renderPerf',
        extractFunction('refreshRenderedRefImages') + '\nreturn refreshRenderedRefImages();'
    )(doc, sources, kind, mode, choose, () => {}, () => 0, () => {}, { patch: {} });
}

function testIncrementalPatcher() {
    console.log('incremental ref patcher');

    let states = new Map([['HQ', 'loading']]);
    let sources = new Map([['classify:0:0', SRCS({ hqSrc: 'HQ', inlineSrc: 'IN' })]]);
    let f = makeFrame('classify:0:0', 'IN');
    check('leaves the img alone while hq is loading',
        runPatcher([f], sources, states, 'classify', 'classify') === true && f.img._src === 'IN',
        f.img._src);
    states.set('HQ', 'ready');
    runPatcher([f], sources, states, 'classify', 'classify');
    check('upgrades the img in place once hq is ready', f.img._src === 'HQ', f.img._src);

    states = new Map([['HQ0', 'ready'], ['HQ1', 'loading']]);
    sources = new Map([
        ['classify:0:0', SRCS({ hqSrc: 'HQ0', inlineSrc: 'I0' })],
        ['classify:0:1', SRCS({ hqSrc: 'HQ1', inlineSrc: 'I1' })],
    ]);
    const a = makeFrame('classify:0:0', 'I0');
    const b = makeFrame('classify:0:1', 'I1');
    runPatcher([a, b], sources, states, 'classify', 'classify');
    check('touches only the frame that changed',
        a.img._src === 'HQ0' && b.img._src === 'I1', a.img._src + ' / ' + b.img._src);

    states = new Map([['HQ', 'error']]);
    sources = new Map([['classify:0:0', SRCS({ hqSrc: 'HQ' })]]);
    f = makeFrame('classify:0:0', 'HQ');
    runPatcher([f], sources, states, 'classify', 'classify');
    check('hides a frame whose every source failed',
        f.style.display === 'none' && f.classList.contains('ref-unavailable'));
    states.set('HQ', 'ready');
    runPatcher([f], sources, states, 'classify', 'classify');
    check('restores that frame when a retry succeeds',
        f.style.display === '' && !f.classList.contains('ref-unavailable') && f.img._src === 'HQ',
        f.img._src);

    // Anything that does not match what we last rendered must defer to a full render.
    sources = new Map([['classify:0:0', SRCS({ hqSrc: 'HQ', inlineSrc: 'IN' })]]);
    check('defers to a full render when the index is empty',
        runPatcher([], new Map(), new Map(), 'classify', 'classify') === false);
    check('defers to a full render when the rendered list is for another mode',
        runPatcher([makeFrame('classify:0:0', 'IN')], sources, new Map(), 'manual', 'classify') === false);
    check('defers to a full render when nothing is rendered yet',
        runPatcher([], sources, new Map(), 'classify', 'classify') === false);

    const stale = makeFrame('classify:9:9', 'OLD');
    check('skips a frame key it does not track',
        runPatcher([stale], sources, new Map(), 'classify', 'classify') === true
        && stale.img._src === 'OLD', stale.img._src);
}

// ------------------------------------------------------------ cat id prefix
function testCatIdPrefix() {
    console.log('cat id prefix stripping');
    const strip = new Function(extractFunction('_stripCatIdPrefix') + '\nreturn _stripCatIdPrefix;')();

    const cases = [
        ['12', '12. Whiskers', 'Whiskers'],
        ['12', '12) Whiskers', 'Whiskers'],
        ['12', '12- Whiskers', 'Whiskers'],
        ['12', '12: Whiskers', 'Whiskers'],
        ['12', '  12 .  Whiskers', 'Whiskers'],
        ['12', '123. Whiskers', '123. Whiskers'],
        ['12', '12Whiskers', '12Whiskers'],
        ['12', 'Whiskers', 'Whiskers'],
        ['7', ' 7:Tom', 'Tom'],
        ['7', '7 - Tom', 'Tom'],
        ['104', '104 . Mr. Bigglesworth', 'Mr. Bigglesworth'],
        ['3', '3.3. Tri', '3. Tri'],
        ['12', '12..Double', '.Double'],
        ['', 'Whiskers', 'Whiskers'],
    ];
    let bad = 0;
    let firstBad = '';
    for (const [id, input, want] of cases) {
        const got = strip(input, id);
        if (got !== want) {
            bad++;
            if (!firstBad) firstBad = JSON.stringify({ id, input, want, got });
        }
    }
    check('matches the documented prefix forms', bad === 0, firstBad);

    // The whole point: a cat id with a regex metacharacter must not throw.
    let threw = false;
    let got = '';
    try { got = strip('(9. Cat', '(9'); } catch (e) { threw = true; }
    check('a regex-metacharacter cat id does not throw', !threw && got === 'Cat', got);
}

// ------------------------------------------------- render-cost accounting
// TEMPORARY, paired with the render-cost instrumentation in labeler.js.
// Remove this test when that instrumentation comes out.
function testRenderPerfAccounting() {
    console.log('render cost accounting');
    const start = SRC.indexOf('    const RENDER_PERF_REPORT_MS = 60000;');
    const end = SRC.indexOf('    //Upgrade the already-rendered ref frames in place.');
    if (start < 0 || end < 0) {
        check('instrumentation block present', false, 'block markers not found');
        return;
    }
    const perf = new Function('FLAG_RENDER_PERF', 'document', 'labelerMode', 'postUiDiag', 'console',
        SRC.slice(start, end)
        + 'return { renderPerf, summary: renderPerfSummary, record: _perfRecordMs,'
        + '         reset: _resetRenderPerf, bucket: _perfBucket };'
    )(true, { getElementById: () => null }, 'manual', () => {}, { log() {} });

    perf.reset();
    // Three full rebuilds averaging 80ms over 800 ref frames each.
    perf.record(perf.renderPerf.full, 70, 800);
    perf.record(perf.renderPerf.full, 80, 800);
    perf.record(perf.renderPerf.full, 90, 800);
    // A thousand incremental patches at 0.5ms.
    for (let i = 0; i < 1000; i++) perf.record(perf.renderPerf.patch, 0.5, 1);
    // Each of those patches came from one coalesced ref-load event.
    perf.renderPerf.refreshRequests = 1000;

    const s = perf.summary();
    check('averages full-render cost', s.full_avg_ms === 80, String(s.full_avg_ms));
    check('reports worst full render', s.full_max_ms === 90, String(s.full_max_ms));
    check('reports ref frames per render', s.full_avg_ref_frames === 800, String(s.full_avg_ref_frames));
    check('averages patch cost', s.patch_avg_ms === 0.5, String(s.patch_avg_ms));
    // now = 240ms of rebuilds + 500ms of patches
    check('current main-thread cost is rebuilds plus patches',
        s.main_thread_ms_now === 740, String(s.main_thread_ms_now));
    // before = 1000 coalesced events x 80ms, plus the 240ms of real rebuilds
    check('prior main-thread cost prices each event as a full rebuild',
        s.main_thread_ms_before_est === 80240, String(s.main_thread_ms_before_est));
    check('speedup is the ratio of the two', s.speedup_x === Number((80240 / 740).toFixed(1)),
        String(s.speedup_x));

    // With no data the summary must not divide by zero.
    perf.reset();
    const empty = perf.summary();
    check('empty summary is all zeroes, no NaN',
        empty.full_avg_ms === 0 && empty.patch_avg_ms === 0
        && empty.speedup_x === 0 && empty.main_thread_ms_now === 0,
        JSON.stringify(empty));
}

// ----------------------------------------------------------------- ceilings
function testLoaderCeilings() {
    console.log('loader ceilings');
    const num = (name) => {
        const m = SRC.match(new RegExp('const ' + name + ' = (\\d+);'));
        return m ? Number(m[1]) : NaN;
    };
    // These bound resident decoded-bitmap memory. If someone raises them past
    // what a browser tab can hold, eviction stops running and the tab OOMs.
    check('full-photo cache cap stays small', num('IMAGE_PREFETCH_MAX') <= 256,
        String(num('IMAGE_PREFETCH_MAX')));
    check('ref-crop cache cap stays bounded', num('REF_IMAGE_PREFETCH_MAX') <= 480,
        String(num('REF_IMAGE_PREFETCH_MAX')));
    check('detect prefetch cache cap stays bounded', num('DETECT_PREFETCH_MAX') > 0 && num('DETECT_PREFETCH_MAX') <= 128,
        String(num('DETECT_PREFETCH_MAX')));
    check('pred cache cap stays bounded', num('PRED_CACHE_MAX') > 0 && num('PRED_CACHE_MAX') <= 256,
        String(num('PRED_CACHE_MAX')));
    check('sam mask image cache cap stays bounded', num('SAM_MASK_IMAGE_CACHE_MAX') > 0 && num('SAM_MASK_IMAGE_CACHE_MAX') <= 256,
        String(num('SAM_MASK_IMAGE_CACHE_MAX')));
    check('undo history cap stays bounded', num('HISTORY_MAX') > 0 && num('HISTORY_MAX') <= 100,
        String(num('HISTORY_MAX')));
    check('item context cache cap stays bounded', num('ITEM_CONTEXT_CACHE_MAX') > 0 && num('ITEM_CONTEXT_CACHE_MAX') <= 1000,
        String(num('ITEM_CONTEXT_CACHE_MAX')));
    check('item context attempted cap stays bounded', num('ITEM_CONTEXT_ATTEMPTED_MAX') > 0 && num('ITEM_CONTEXT_ATTEMPTED_MAX') <= 1000,
        String(num('ITEM_CONTEXT_ATTEMPTED_MAX')));
    check('in-flight ref loads have a timeout', num('REF_IMAGE_LOAD_TIMEOUT_MS') > 0,
        String(num('REF_IMAGE_LOAD_TIMEOUT_MS')));
    check('in-flight full-photo prefetches have a timeout', num('IMAGE_PREFETCH_LOAD_TIMEOUT_MS') > 0,
        String(num('IMAGE_PREFETCH_LOAD_TIMEOUT_MS')));

    // A dead ref must stop retrying; every retry schedules a sidebar refresh.
    const retry = extractFunction('_scheduleRefImageRetry');
    check('ref retries honour an attempt ceiling',
        retry.includes('REF_IMAGE_RETRY_MAX_ATTEMPTS') && /attempts/.test(retry),
        'no attempt ceiling in _scheduleRefImageRetry');
}

// --------------------------------------------------- cache caps & eviction
function readConst(name) {
    const m = SRC.match(new RegExp('const ' + name + ' = (\\d+);'));
    if (!m) throw new Error('const not found in labeler.js: ' + name);
    return Number(m[1]);
}

function testDetectAndPredCacheBounds() {
    console.log('detectPrefetch and predCache bounds');
    const DETECT_MAX = readConst('DETECT_PREFETCH_MAX');
    const PRED_MAX = readConst('PRED_CACHE_MAX');

    const detectPrefetch = new Map();
    const detectExtraRefinedSerials = new Set();
    const detectWarmFailures = new Map();
    const detectPrefetchInFlight = new Set(['2']);
    const detectWarmInFlight = new Set();
    const detectRefineInFlight = new Set();
    const detectAutoRefineInFlight = new Set();
    const detectPrimeInFlight = new Set();

    const predCache = new Map();
    const prefetchInFlight = new Set(['2|b']);
    const classifyWarmInFlight = new Set();
    const classifyPrimeInFlight = new Set();
    const classifyForegroundInFlight = new Map();

    const api = new Function(
        'DETECT_PREFETCH_MAX', 'PRED_CACHE_MAX',
        'detectPrefetch', 'detectExtraRefinedSerials', 'detectWarmFailures',
        'detectPrefetchInFlight', 'detectWarmInFlight', 'detectRefineInFlight',
        'detectAutoRefineInFlight', 'detectPrimeInFlight',
        'predCache', 'prefetchInFlight', 'classifyWarmInFlight',
        'classifyPrimeInFlight', 'classifyForegroundInFlight',
        'normalizeSamPolygons', 'normalizeSamMaskTiles', 'getPredCacheKey',
        'let currentSerial = 1; let currentItem = { serial: 1, boxes: "b" };\n'
        + extractFunction('_getDetectEntry') + '\n'
        + extractFunction('_evictDetectPrefetchOverflow') + '\n'
        + extractFunction('setDetectEntry') + '\n'
        + extractFunction('_getPredCache') + '\n'
        + extractFunction('_evictPredCacheOverflow') + '\n'
        + extractFunction('_setPredCache') + '\n'
        + 'return { setDetectEntry, getDetectEntry: _getDetectEntry, setPredCache: _setPredCache, getPredCache: _getPredCache };'
    )(
        DETECT_MAX, PRED_MAX,
        detectPrefetch, detectExtraRefinedSerials, detectWarmFailures,
        detectPrefetchInFlight, detectWarmInFlight, detectRefineInFlight,
        detectAutoRefineInFlight, detectPrimeInFlight,
        predCache, prefetchInFlight, classifyWarmInFlight,
        classifyPrimeInFlight, classifyForegroundInFlight,
        (v) => Array.isArray(v) ? v : [],
        (v) => Array.isArray(v) ? v : [],
        (item) => item ? `${item.serial}|${item.boxes}` : '',
    );

    let maxDetectSize = 0;
    for (let i = 1; i <= DETECT_MAX + 30; i++) {
        api.setDetectEntry(String(i), 'raw' + i, 'ref' + i, true, null, [], []);
        if (i === DETECT_MAX) {
            // Touch key 3 right before overflow so LRU keeps it over key 4.
            api.getDetectEntry('3');
        }
        maxDetectSize = Math.max(maxDetectSize, detectPrefetch.size);
    }
    check('detectPrefetch never exceeds DETECT_PREFETCH_MAX',
        maxDetectSize <= DETECT_MAX && detectPrefetch.size <= DETECT_MAX,
        `max=${maxDetectSize} final=${detectPrefetch.size} cap=${DETECT_MAX}`);
    check('detectPrefetch keeps active currentSerial', detectPrefetch.has('1'));
    check('detectPrefetch keeps in-flight entry', detectPrefetch.has('2'));
    check('detectPrefetch read refreshes recency', detectPrefetch.has('3') && !detectPrefetch.has('4'));

    let maxPredSize = 0;
    for (let i = 1; i <= PRED_MAX + 40; i++) {
        api.setPredCache(`${i}|b`, [{ crop: i }]);
        if (i === PRED_MAX) {
            api.getPredCache('3|b');
        }
        maxPredSize = Math.max(maxPredSize, predCache.size);
    }
    check('predCache never exceeds PRED_CACHE_MAX',
        maxPredSize <= PRED_MAX && predCache.size <= PRED_MAX,
        `max=${maxPredSize} final=${predCache.size} cap=${PRED_MAX}`);
    check('predCache keeps active currentItem key', predCache.has('1|b'));
    check('predCache keeps in-flight entry', predCache.has('2|b'));
    check('predCache read refreshes recency', predCache.has('3|b') && !predCache.has('4|b'));
}

function testItemContextCacheBounds() {
    console.log('itemContextCache and itemContextFetchAttempted bounds');
    const CTX_MAX = readConst('ITEM_CONTEXT_CACHE_MAX');
    const ATT_MAX = readConst('ITEM_CONTEXT_ATTEMPTED_MAX');
    const itemContextCache = new Map();
    const itemContextInFlight = new Map([['2', Promise.resolve()]]);
    const itemContextFetchAttempted = new Set();

    const api = new Function(
        'ITEM_CONTEXT_CACHE_MAX', 'ITEM_CONTEXT_ATTEMPTED_MAX',
        'itemContextCache', 'itemContextInFlight', 'itemContextFetchAttempted',
        'let currentSerial = 1;\n'
        + extractFunction('_getItemContextCache') + '\n'
        + extractFunction('_evictItemContextCacheOverflow') + '\n'
        + extractFunction('_setItemContextCache') + '\n'
        + extractFunction('_evictItemContextAttemptedOverflow') + '\n'
        + extractFunction('_markItemContextFetchAttempted') + '\n'
        + 'return { setCtx: _setItemContextCache, getCtx: _getItemContextCache, markAtt: _markItemContextFetchAttempted };'
    )(CTX_MAX, ATT_MAX, itemContextCache, itemContextInFlight, itemContextFetchAttempted);

    let maxCtx = 0;
    for (let i = 1; i <= CTX_MAX + 80; i++) {
        api.setCtx(String(i), { serial: i, author_display_name: 'u' + i });
        maxCtx = Math.max(maxCtx, itemContextCache.size);
    }
    check('itemContextCache never exceeds cap',
        maxCtx <= CTX_MAX && itemContextCache.size <= CTX_MAX,
        `max=${maxCtx} final=${itemContextCache.size} cap=${CTX_MAX}`);
    check('itemContextCache keeps active and in-flight serials',
        itemContextCache.has('1') && itemContextCache.has('2'));

    let maxAtt = 0;
    for (let i = 1; i <= ATT_MAX + 80; i++) {
        api.markAtt(String(i));
        maxAtt = Math.max(maxAtt, itemContextFetchAttempted.size);
    }
    check('itemContextFetchAttempted never exceeds cap',
        maxAtt <= ATT_MAX && itemContextFetchAttempted.size <= ATT_MAX,
        `max=${maxAtt} final=${itemContextFetchAttempted.size} cap=${ATT_MAX}`);
    check('itemContextFetchAttempted keeps active and in-flight serials',
        itemContextFetchAttempted.has('1') && itemContextFetchAttempted.has('2'));
}

function testSamMaskImageCacheAndRefEviction() {
    console.log('samMaskImageCache and refImagePrefetch handle cleanup');
    const SAM_MAX = readConst('SAM_MASK_IMAGE_CACHE_MAX');
    const REF_MAX = readConst('REF_IMAGE_PREFETCH_MAX');

    class FakeImage {
        constructor() {
            this.decoding = '';
            this.onload = null;
            this.onerror = null;
            this.src = '';
        }
    }

    const samMaskImageCache = new Map();
    const activePng = 'A'.repeat(2048) + '_active';
    const currentSamMaskTiles = [{ png_b64: activePng }];
    const createdSamImgs = [];
    class TrackedImage extends FakeImage {
        constructor() {
            super();
            createdSamImgs.push(this);
        }
    }

    const samApi = new Function(
        'SAM_MASK_IMAGE_CACHE_MAX', 'samMaskImageCache', 'currentSamMaskTiles', 'Image',
        'let labelerActive = false; let labelerMode = "detect"; function drawCanvas() {}\n'
        + extractFunction('_releaseImageHandle') + '\n'
        + extractFunction('_samMaskImageKey') + '\n'
        + extractFunction('_evictSamMaskImageOverflow') + '\n'
        + extractFunction('_clearSamMaskImageCache') + '\n'
        + extractFunction('getSamMaskImage') + '\n'
        + 'return { getSamMaskImage, keyOf: _samMaskImageKey, clear: _clearSamMaskImageCache };'
    )(SAM_MAX, samMaskImageCache, currentSamMaskTiles, TrackedImage);

    const activeImg = samApi.getSamMaskImage({ png_b64: activePng });
    const activeKey = samApi.keyOf(activePng);
    check('samMaskImageCache uses compact fingerprint key rather than raw png_b64',
        activeKey.length < 64 && samMaskImageCache.has(activeKey) && !samMaskImageCache.has(activePng),
        `keyLen=${activeKey.length}`);

    let maxSamSize = 0;
    const evictedCandidates = [];
    for (let i = 0; i < SAM_MAX + 30; i++) {
        const img = samApi.getSamMaskImage({ png_b64: 'B'.repeat(1024) + '_' + i });
        if (i < 10) evictedCandidates.push(img);
        maxSamSize = Math.max(maxSamSize, samMaskImageCache.size);
    }
    check('samMaskImageCache never exceeds SAM_MASK_IMAGE_CACHE_MAX',
        maxSamSize <= SAM_MAX && samMaskImageCache.size <= SAM_MAX,
        `max=${maxSamSize} final=${samMaskImageCache.size} cap=${SAM_MAX}`);
    check('samMaskImageCache preserves active tile image',
        samMaskImageCache.get(activeKey) === activeImg);
    check('evicted samMaskImageCache entries detach handlers and clear src',
        evictedCandidates.every((img) => img.onload === null && img.onerror === null && img.src === ''));

    // Test _evictRefImageOverflow clears img.src while keeping ready markers.
    const refImagePrefetch = new Map();
    const refImagePrefetchState = new Map();
    const refImagePrefetchRetry = new Map();
    const refImageFetchQueued = new Set();
    const refEvictApi = new Function(
        'REF_IMAGE_PREFETCH_MAX', 'REF_IMAGE_STATE_MAX',
        'refImagePrefetch', 'refImagePrefetchState', 'refImagePrefetchRetry', 'refImageFetchQueued',
        'Image', '_clearRefRetryTimer',
        extractFunction('_releaseImageHandle') + '\n'
        + extractFunction('_evictRefImageOverflow') + '\n'
        + 'return _evictRefImageOverflow;'
    )(REF_MAX, 20000, refImagePrefetch, refImagePrefetchState, refImagePrefetchRetry, refImageFetchQueued, FakeImage, () => {});

    const refImgs = [];
    for (let i = 0; i < REF_MAX + 25; i++) {
        const key = 'ref_' + i;
        const img = new FakeImage();
        img.onload = () => {};
        img.onerror = () => {};
        img.src = 'https://example.test/' + key;
        refImagePrefetch.set(key, img);
        refImagePrefetchState.set(key, i === 0 ? 'loading' : 'ready');
        refImgs.push({ key, img });
    }
    refEvictApi();
    check('refImagePrefetch trims below REF_IMAGE_PREFETCH_MAX',
        refImagePrefetch.size <= REF_MAX,
        `size=${refImagePrefetch.size} cap=${REF_MAX}`);
    check('refImagePrefetch skips loading entry', refImagePrefetch.has('ref_0'));
    const evictedReady = refImgs.slice(1).filter(({ key }) => !refImagePrefetch.has(key));
    check('evicted ref images detach handlers and clear src',
        evictedReady.length > 0 && evictedReady.every(({ img }) => img.onload === null && img.onerror === null && img.src === ''));
    check('evicted ready ref images keep ready state marker',
        evictedReady.every(({ key }) => refImagePrefetchState.get(key) === 'ready'));
}

function testUndoHistoryBounds() {
    console.log('undo history bounds and samMaskTiles pruning');
    const HIST_MAX = readConst('HISTORY_MAX');
    const MASK_KEEP = readConst('HISTORY_SAM_MASK_RETENTION');
    const history = [];
    const removedPending = [];
    let pendingUndoRestore = null;

    const api = new Function(
        'HISTORY_MAX', 'HISTORY_SAM_MASK_RETENTION', 'history', 'removedPending',
        'let saveInFlight = false; let labelerMode = "detect"; let currentSerial = 999; let queueIndex = 10;'
        + 'let queue = Array.from({ length: 120 }, (_, i) => ({ serial: i + 1 }));'
        + 'let modePositions = { detect: 10 };'
        + 'let pendingUndoRestore = null; let lastRestored = null;'
        + 'const pendingUpdates = { remove: (s) => removedPending.push(s) };'
        + 'function setStatus() {} function releaseCurrentClaim() {} function updateInfo() {}'
        + 'function loadCurrentItem() { lastRestored = pendingUndoRestore; pendingUndoRestore = null; }'
        + 'function findQueueIndexBySerial(sn) { return queue.findIndex((q) => q.serial === sn); }\n'
        + extractFunction('cloneSamMaskTiles') + '\n'
        + extractFunction('_pushHistoryEntry') + '\n'
        + extractFunction('undoLast') + '\n'
        + 'return { push: _pushHistoryEntry, undoLast, getPendingRestore: () => lastRestored };'
    )(HIST_MAX, MASK_KEEP, history, removedPending);

    for (let i = 1; i <= HIST_MAX + 25; i++) {
        api.push({
            type: 'detect',
            mode: 'detect',
            serial: i,
            queueIndex: i - 1,
            boxes: [{ cx: 0.5, cy: 0.5, w: 0.2, h: 0.2 }],
            samMaskTiles: [{ x1: 0, y1: 0, x2: 1, y2: 1, png_b64: 'mask_' + i }],
        });
    }
    check('history length stays capped at HISTORY_MAX',
        history.length === HIST_MAX,
        `len=${history.length} cap=${HIST_MAX}`);
    const recentSlice = history.slice(-MASK_KEEP);
    const olderSlice = history.slice(0, history.length - MASK_KEEP);
    check('newest detector entries retain samMaskTiles',
        recentSlice.every((e) => Array.isArray(e.samMaskTiles) && e.samMaskTiles.length === 1));
    check('older detector entries drop samMaskTiles while keeping boxes',
        olderSlice.every((e) => !('samMaskTiles' in e) && Array.isArray(e.boxes) && e.boxes.length === 1));

    // Undo newest entry (with mask tiles)
    api.undoLast();
    const recentRestore = api.getPendingRestore();
    check('undoLast restores boxes and mask tiles for recent detector entry',
        recentRestore && Array.isArray(recentRestore.boxes) && recentRestore.boxes.length === 1
        && Array.isArray(recentRestore.samMaskTiles) && recentRestore.samMaskTiles.length === 1);

    // Pop down to an older entry without samMaskTiles and undo it
    while (history.length > 1) history.pop();
    let threw = false;
    try { api.undoLast(); } catch (e) { threw = true; }
    const olderRestore = api.getPendingRestore();
    check('undoLast restores boxes safely when older entry omits samMaskTiles',
        !threw && olderRestore && Array.isArray(olderRestore.boxes) && olderRestore.boxes.length === 1
        && Array.isArray(olderRestore.samMaskTiles) && olderRestore.samMaskTiles.length === 0);
}

function testTeardownAndResetCleanup() {
    console.log('resetPredCache and teardownLabeler cleanup');
    const history = [{ type: 'detect', serial: 1 }];
    const samImg = { onload: () => {}, onerror: () => {}, src: 'data:image/png;base64,abc' };
    const samMaskImageCache = new Map([['k1', samImg]]);
    const itemContextCache = new Map([['1', { serial: 1 }]]);
    const itemContextInFlight = new Map([['1', Promise.resolve()]]);
    const itemContextFetchAttempted = new Set(['1']);
    const detectPrefetch = new Map([['1', { raw: '0.5 0.5 0.1 0.1' }]]);
    const predCache = new Map([['1|b', [{ crop: 0 }]]]);

    const api = new Function(
        'history', 'samMaskImageCache', 'itemContextCache', 'itemContextInFlight',
        'itemContextFetchAttempted', 'detectPrefetch', 'predCache',
        'let boxEditRevision = 0; let loadPredictionsQueued = false; let labelerActive = true; let labelerRequestController = { abort() {} };'
        + 'let loadCurrentItemModeToken = 0; let imageLoadToken = 0; let activeImageLoadToken = 0;'
        + 'let imageElement = null; let activeDisplayImage = null;'
        + 'let isPanning = false; let panMoved = false; let suppressClick = false;'
        + 'let manualSearchDebounceTimer = null; let classifierWarmDisplayPct = 0;'
        + 'let classifierWarmItemKey = ""; let classifierWarmStartedAt = 0;'
        + 'let queueAdvanceStartedAt = 0; let queueAdvanceFromSerial = null;'
        + 'let loadPredictionsBusy = false; let loadPredictionsQueuedForce = false;'
        + 'let incorrectFlagMode = false; let flagRequestsInFlight = new Set();'
        + 'let containerEl = null; let detectWarmInFlight = new Set();'
        + 'let classifyWarmInFlight = new Set(); let classifyPrimeInFlight = new Set();'
        + 'let classifyForegroundInFlight = new Map(); let classifyRefRefreshTs = new Map();'
        + 'let classifyRefRefreshInFlight = new Map(); let classifyNextCropPrefetchTs = new Map();'
        + 'let classifyPrefetchFailures = new Map(); let detectQueue = [1]; let classifyQueue = [1];'
        + 'let manualQueue = [1]; let detectQueueTotal = 1; let classifyQueueTotal = 1;'
        + 'let manualQueueTotal = 1; let queue = [1]; let queueTotal = 1;'
        + 'let initialDetectWarmDone = true; let initialClassifyWarmDone = true;'
        + 'let predCacheEpoch = 0; let prefetchInFlight = new Set(); let prefetchRunning = false;'
        + 'let prefetchRequested = false; let imagePrefetch = new Map(); let imagePrefetchState = new Map();'
        + 'let imagePrefetchQueue = []; let imagePrefetchQueued = new Set(); let imagePrefetchInFlight = new Set();'
        + 'let imagePrefetchWatchdogs = new Map(); let imagePrefetchWorkerRunning = false;'
        + 'let cachedImagePathByIntent = new Map(); let cachedImagePathLatest = new Map();'
        + 'let cachedImagePathProbeInFlight = new Set(); let cachedImagePathProbeTs = new Map();'
        + 'let imagePrefetchRetryTimers = new Map(); let refImagePrefetch = new Map();'
        + 'let refImagePrefetchState = new Map(); let refImagePrefetchRetry = new Map();'
        + 'let refImagesLoadingCount = 0; let refImageLoadingOrder = []; let refImageLoadingPriority = new Map();'
        + 'let refImagePreempted = new Set(); let refImageRetryTimers = new Map(); let refRenderRefreshTimer = null;'
        + 'let renderedRefSources = new Map(); let renderedRefListKind = ""; let detectPrefetchEpoch = 0;'
        + 'let detectWarmFailures = new Map(); let detectPrefetchInFlight = new Set();'
        + 'let detectPrefetchRunning = false; let detectPrefetchRequested = false;'
        + 'let detectRefineInFlight = new Set(); let detectAutoRefineInFlight = new Set();'
        + 'let detectPrimeInFlight = new Set(); let detectExtraRefinedSerials = new Set();'
        + 'let manualCandidates = []; let manualReviewIndices = []; let manualReviewCursor = 0;'
        + 'let manualCandidatesKey = ""; let manualCandidateCache = new Map();'
        + 'let manualPrefetchInFlight = new Set(); let manualPrefetchRunning = false;'
        + 'let manualPrefetchRequested = false; let pendingUndoRestore = null;'
        + 'let prefetchedClaims = new Map(); let currentSamMaskTiles = [{ png_b64: "abc" }];'
        + 'function _maybeReportRenderPerf() {} function releaseCurrentClaim() {} function stopMovementLoop() {}'
        + 'function cancelScheduledCanvasDraw() {}'
        + 'function stopRetrainStatusPoll() {} function stopWarmLoop() {} function togglePrefetchTimer() {}'
        + 'function resetAutoSkipStreak() {} function updateFlagButtonState() {} function setWarmOverlay() {}'
        + 'function _refQueueReset() {} function _cancelClassifyItemLoadOverlayWait() {}\n'
        + extractFunction('_releaseImageHandle') + '\n'
        + extractFunction('_clearSamMaskImageCache') + '\n'
        + extractFunction('resetPredCache') + '\n'
        + extractFunction('teardownLabeler') + '\n'
        + 'return { resetPredCache, teardownLabeler, imagePrefetchInFlight, imagePrefetchWatchdogs };'
    )(history, samMaskImageCache, itemContextCache, itemContextInFlight, itemContextFetchAttempted, detectPrefetch, predCache);

    api.teardownLabeler();
    check('teardownLabeler empties history', history.length === 0);
    check('teardownLabeler clears samMaskImageCache and releases Image handles',
        samMaskImageCache.size === 0 && samImg.onload === null && samImg.onerror === null && samImg.src === '');
    check('teardownLabeler clears itemContextCache and itemContextFetchAttempted',
        itemContextCache.size === 0 && itemContextInFlight.size === 0 && itemContextFetchAttempted.size === 0);
    check('teardownLabeler clears detectPrefetch and predCache',
        detectPrefetch.size === 0 && predCache.size === 0);

    // Also verify resetPredCache clears samMaskImageCache, imagePrefetchInFlight, and imagePrefetchWatchdogs directly.
    const samImg2 = { onload: () => {}, onerror: () => {}, src: 'data:image/png;base64,xyz' };
    samMaskImageCache.set('k2', samImg2);
    let staleWatchdogFired = false;
    api.imagePrefetchInFlight.add('101');
    api.imagePrefetchWatchdogs.set('101', setTimeout(() => { staleWatchdogFired = true; }, 60000));
    api.resetPredCache();
    check('resetPredCache clears samMaskImageCache and releases Image handles',
        samMaskImageCache.size === 0 && samImg2.onload === null && samImg2.onerror === null && samImg2.src === '');
    check('resetPredCache clears imagePrefetchInFlight and imagePrefetchWatchdogs',
        api.imagePrefetchInFlight.size === 0 && api.imagePrefetchWatchdogs.size === 0 && !staleWatchdogFired);
}

function testImagePrefetchSlidingSlotsAndTimeout() {
    console.log('image prefetch sliding slots and load timeout');
    const PARALLEL = readConst('IMAGE_PREFETCH_PARALLEL');
    const LOAD_TIMEOUT_MS = readConst('IMAGE_PREFETCH_LOAD_TIMEOUT_MS');
    const RETRY_BASE_MS = readConst('IMAGE_PREFETCH_RETRY_BASE_MS');
    const RETRY_MAX_MS = readConst('IMAGE_PREFETCH_RETRY_MAX_MS');
    const RETRY_MAX_ATTEMPTS = readConst('IMAGE_PREFETCH_RETRY_MAX_ATTEMPTS');
    const PREFETCH_MAX = readConst('IMAGE_PREFETCH_MAX');

    let nowMs = 100000;
    let nextTimerId = 1;
    const timers = new Map();
    const fakeSetTimeout = (fn, delay) => {
        const id = nextTimerId++;
        timers.set(id, { fn, runAt: nowMs + Math.max(0, Number(delay || 0)) });
        return id;
    };
    const fakeClearTimeout = (id) => {
        timers.delete(id);
    };
    const advanceTime = (ms) => {
        const target = nowMs + ms;
        while (true) {
            let earliestId = null;
            let earliest = null;
            for (const [id, entry] of timers.entries()) {
                if (entry.runAt <= target && (!earliest || entry.runAt < earliest.runAt)) {
                    earliest = entry;
                    earliestId = id;
                }
            }
            if (!earliest) break;
            timers.delete(earliestId);
            nowMs = earliest.runAt;
            earliest.fn();
        }
        nowMs = target;
    };

    const createdImages = [];
    class FakeImage {
        constructor() {
            this.onload = null;
            this.onerror = null;
            this.decoding = '';
            this.loading = '';
            this.naturalWidth = 0;
            this.naturalHeight = 0;
            this.complete = false;
            this._src = '';
            createdImages.push(this);
        }
        get src() { return this._src; }
        set src(v) { this._src = String(v || ''); }
    }

    const fakeDate = { now: () => nowMs };
    const env = new Function(
        'Image', 'setTimeout', 'clearTimeout', 'Date',
        'IMAGE_PREFETCH_PARALLEL', 'IMAGE_PREFETCH_LOAD_TIMEOUT_MS',
        'IMAGE_PREFETCH_RETRY_BASE_MS', 'IMAGE_PREFETCH_RETRY_MAX_MS',
        'IMAGE_PREFETCH_RETRY_MAX_ATTEMPTS', 'IMAGE_PREFETCH_MAX',
        'let boxEditRevision = 0; let loadPredictionsQueued = false; let labelerActive = true; let currentItem = null; const FLAG_PREFETCH_RETRY_FIX = true;'
        + 'let imagePrefetch = new Map(); let imagePrefetchState = new Map();'
        + 'let imagePrefetchRetryTimers = new Map(); let imagePrefetchQueue = [];'
        + 'let imagePrefetchQueued = new Set(); let imagePrefetchInFlight = new Set();'
        + 'let imagePrefetchWatchdogs = new Map(); let imagePrefetchWorkerRunning = false;'
        + 'const started = [];'
        + 'function buildCachedImageUrl(serial, opts) { started.push(Number(serial)); return "/img/" + serial + (opts && opts.cacheBust ? "?cb=" + opts.cacheBust : ""); }\n'
        + extractFunction('_imagePrefetchKey') + '\n'
        + extractFunction('_clearImagePrefetchRetryTimer') + '\n'
        + extractFunction('_clearImagePrefetchWatchdog') + '\n'
        + extractFunction('_scheduleImagePrefetchRetry') + '\n'
        + extractFunction('queueImagePrefetchSerial') + '\n'
        + extractFunction('processImagePrefetchQueue') + '\n'
        + extractFunction('_applyImageCrossOrigin') + '\n'
        + extractFunction('prefetchImageSerial') + '\n'
        + extractFunction('_evictImagePrefetchOverflow') + '\n'
        + 'return { queueImagePrefetchSerial, processImagePrefetchQueue, prefetchImageSerial,'
        + '  imagePrefetch, imagePrefetchState, imagePrefetchRetryTimers, imagePrefetchQueue,'
        + '  imagePrefetchQueued, imagePrefetchInFlight, imagePrefetchWatchdogs, started,'
        + '  setActive: (v) => { labelerActive = !!v; } };'
    )(
        FakeImage, fakeSetTimeout, fakeClearTimeout, fakeDate,
        PARALLEL, LOAD_TIMEOUT_MS, RETRY_BASE_MS, RETRY_MAX_MS, RETRY_MAX_ATTEMPTS, PREFETCH_MAX
    );

    // 1. Fill all parallel slots: 101 (will stall), 102, 103, plus 104 queued behind them.
    env.queueImagePrefetchSerial(101);
    env.queueImagePrefetchSerial(102);
    env.queueImagePrefetchSerial(103);
    env.queueImagePrefetchSerial(104);

    check('launches up to IMAGE_PREFETCH_PARALLEL loads immediately',
        env.started.join(',') === '101,102,103' && env.imagePrefetchInFlight.size === PARALLEL,
        'started=' + env.started.join(',') + ' inFlight=' + env.imagePrefetchInFlight.size);

    // 2. Enqueue high-priority serial 999 while 101 is stalled; settle 102 immediately.
    env.queueImagePrefetchSerial(999, { priority: 'high' });
    const img102 = env.imagePrefetch.get('102').img;
    img102.naturalWidth = 800;
    img102.naturalHeight = 600;
    img102.complete = true;
    img102.onload();

    check('stalled photo does not block high-priority serial when another slot settles',
        env.started.join(',') === '101,102,103,999'
        && env.imagePrefetchState.get('102').state === 'ready'
        && env.imagePrefetchState.get('999').state === 'loading'
        && env.imagePrefetchInFlight.size === PARALLEL,
        'started=' + env.started.join(','));

    // 3. Early-returning serials (already ready 102, already loading 103, backed-off 105) do not consume slots.
    env.imagePrefetchState.set('105', { state: 'error', attempts: 1, nextRetryTs: nowMs + 60000, error: 'load_error', updatedAt: nowMs });
    env.imagePrefetchQueue.unshift({ serial: 105, force: false, cacheBust: null });
    env.imagePrefetchQueue.unshift({ serial: 103, force: false, cacheBust: null });
    env.imagePrefetchQueue.unshift({ serial: 102, force: false, cacheBust: null });
    const img999 = env.imagePrefetch.get('999').img;
    img999.naturalWidth = 800;
    img999.naturalHeight = 600;
    img999.complete = true;
    img999.onload();

    check('early-returning serials are skipped without consuming a concurrency slot',
        env.started.join(',') === '101,102,103,999,104'
        && env.imagePrefetchInFlight.has('104')
        && !env.imagePrefetchInFlight.has('105'),
        'started=' + env.started.join(','));

    // Settle 103 and 104 so only stalled 101 remains in flight; queue 106 behind it.
    for (const k of ['103', '104']) {
        const im = env.imagePrefetch.get(k).img;
        im.naturalWidth = 640;
        im.naturalHeight = 480;
        im.complete = true;
        im.onload();
    }
    check('only stalled serial remains in flight with active watchdog',
        env.imagePrefetchInFlight.size === 1
        && env.imagePrefetchInFlight.has('101')
        && env.imagePrefetchWatchdogs.has('101'),
        'inFlight=' + env.imagePrefetchInFlight.size);

    // 4. Advance clock to IMAGE_PREFETCH_LOAD_TIMEOUT_MS so stalled 101 times out.
    const img101 = env.imagePrefetch.get('101').img;
    advanceTime(LOAD_TIMEOUT_MS);
    const st101 = env.imagePrefetchState.get('101');
    check('stalled photo transitions to error with load_timeout after timeout',
        st101 && st101.state === 'error' && st101.error === 'load_timeout'
        && st101.attempts === 1 && st101.nextRetryTs > nowMs,
        JSON.stringify(st101));
    check('timed-out image detaches handlers, clears src, frees slot, and schedules retry',
        img101.onload === null && img101.onerror === null && img101.src === ''
        && !env.imagePrefetchInFlight.has('101')
        && !env.imagePrefetchWatchdogs.has('101')
        && env.imagePrefetchRetryTimers.has('101'));

    // Clear scheduled retry timer for 101 before testing forced reload superseding an in-flight load.
    for (const id of env.imagePrefetchRetryTimers.values()) fakeClearTimeout(id);
    env.imagePrefetchRetryTimers.clear();

    // 5. Forced reload supersedes in-flight load: prior watchdog is cleared and stale callback is ignored.
    env.prefetchImageSerial(201);
    const firstImg201 = env.imagePrefetch.get('201').img;
    const firstWatchdog201 = env.imagePrefetchWatchdogs.get('201');
    const savedOnload = firstImg201.onload;

    env.prefetchImageSerial(201, { force: true, cacheBust: 12345 });
    const secondImg201 = env.imagePrefetch.get('201').img;
    const secondWatchdog201 = env.imagePrefetchWatchdogs.get('201');

    // Simulate a late callback from the superseded image.
    firstImg201.naturalWidth = 100;
    firstImg201.naturalHeight = 100;
    if (savedOnload) savedOnload();

    check('forced reload clears prior watchdog and ignores stale callback',
        firstWatchdog201 !== secondWatchdog201
        && !timers.has(firstWatchdog201)
        && timers.has(secondWatchdog201)
        && firstImg201.onload === null && firstImg201.src === ''
        && env.imagePrefetchInFlight.has('201')
        && env.imagePrefetchState.get('201').state === 'loading');

    // Now finish the superseding image cleanly.
    secondImg201.naturalWidth = 1024;
    secondImg201.naturalHeight = 768;
    secondImg201.onload();
    check('superseding forced reload completes cleanly and releases slot',
        env.imagePrefetchState.get('201').state === 'ready'
        && !env.imagePrefetchInFlight.has('201')
        && !env.imagePrefetchWatchdogs.has('201'));
}

console.log('labeler render/loader regression tests\n');
testRefFetchQueue();
testRefSourceChoice();
testIncrementalPatcher();
testCatIdPrefix();
testRenderPerfAccounting();
testLoaderCeilings();
testDetectAndPredCacheBounds();
testItemContextCacheBounds();
testSamMaskImageCacheAndRefEviction();
testUndoHistoryBounds();
testTeardownAndResetCleanup();
testImagePrefetchSlidingSlotsAndTimeout();

if (FAILURES.length) {
    console.log('\n%d FAILED: %s', FAILURES.length, FAILURES.join(', '));
    process.exit(1);
}
console.log('\nall labeler render tests passed');
