'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const SRC_PATH = path.join(__dirname, '..', 'labeler.js');
const SRC = fs.readFileSync(SRC_PATH, 'utf8');

function extractFunction(name) {
    const start = SRC.search(new RegExp('    (?:async )?function ' + name + '\\('));
    assert(start >= 0, `Could not find function ${name} in labeler.js`);
    let depth = 0;
    const bodyStart = SRC.indexOf('{', start);
    assert(bodyStart >= 0, `Could not find body for ${name}`);
    for (let i = bodyStart; i < SRC.length; i++) {
        if (SRC[i] === '{') depth++;
        else if (SRC[i] === '}') {
            depth--;
            if (depth === 0) return SRC.slice(start, i + 1);
        }
    }
    throw new Error(`Unbalanced braces for function ${name}`);
}

function makeFakeElement(id, parent = null) {
    const listeners = new Map();
    const classes = new Set();
    const attrs = new Map();
    return {
        id,
        parent,
        width: 800,
        height: 600,
        textContent: '',
        title: '',
        disabled: false,
        style: {},
        dataset: {},
        tabIndex: 0,
        classList: {
            add: (...names) => names.forEach((n) => classes.add(n)),
            remove: (...names) => names.forEach((n) => classes.delete(n)),
            toggle: (name, force) => {
                const on = force === undefined ? !classes.has(name) : !!force;
                if (on) classes.add(name);
                else classes.delete(name);
                return on;
            },
            contains: (name) => classes.has(name),
        },
        setAttribute: (k, v) => attrs.set(k, String(v)),
        getAttribute: (k) => attrs.get(k) ?? null,
        removeAttribute: (k) => attrs.delete(k),
        focus() {},
        getBoundingClientRect: () => ({ left: 0, top: 0, width: 800, height: 600 }),
        getContext: () => ({
            clearRect() {},
            fillRect() {},
            drawImage() {},
            strokeRect() {},
            fillStyle: '',
            strokeStyle: '',
            lineWidth: 1,
        }),
        addEventListener(type, fn, opts) {
            if (!listeners.has(type)) listeners.set(type, []);
            listeners.get(type).push({ fn, opts });
        },
        dispatchEvent(event) {
            const evt = Object.assign({
                type: '',
                bubbles: true,
                defaultPrevented: false,
                propagationStopped: false,
                preventDefault() { this.defaultPrevented = true; },
                stopPropagation() { this.propagationStopped = true; },
            }, event);
            if (!evt.target) evt.target = this;
            let node = this;
            while (node) {
                evt.currentTarget = node;
                const list = node._listeners.get(evt.type) || [];
                for (const { fn } of list) {
                    fn(evt);
                }
                if (!evt.bubbles || evt.propagationStopped) break;
                node = node.parent;
            }
            return evt;
        },
        querySelectorAll: () => [],
        querySelector: () => null,
        _listeners: listeners,
    };
}

function createFakeRaf() {
    let nextId = 1;
    const pending = new Map();
    const canceled = [];
    return {
        pending,
        canceled,
        requestAnimationFrame(cb) {
            const id = nextId++;
            pending.set(id, cb);
            return id;
        },
        cancelAnimationFrame(id) {
            if (pending.has(id)) {
                pending.delete(id);
                canceled.push(id);
            }
        },
        flush(ts = 16) {
            const entries = Array.from(pending.entries());
            pending.clear();
            for (const [, cb] of entries) {
                cb(ts);
            }
            return entries.length;
        },
    };
}

function testWheelSingleFireAndFallback() {
    // 1. Standard DOM: #labeler-canvas nested inside .labeler-canvas-area.
    function runInitWheelScenario(withCanvasArea) {
        const raf = createFakeRaf();
        const canvasAreaEl = withCanvasArea ? makeFakeElement('canvas-area') : null;
        const canvasEl = makeFakeElement('labeler-canvas', canvasAreaEl);
        const imageEl = makeFakeElement('labeler-image');
        imageEl.complete = true;
        imageEl.naturalWidth = 1600;
        imageEl.naturalHeight = 1200;

        const elements = new Map([
            ['labeler-container', Object.assign(makeFakeElement('labeler-container'), {
                innerHTML: '',
                querySelector: (sel) => (sel === '.labeler-canvas-area' ? canvasAreaEl : null),
                querySelectorAll: () => [],
            })],
            ['labeler-canvas', canvasEl],
            ['labeler-image', imageEl],
            ['labeler-status', makeFakeElement('labeler-status')],
            ['labeler-info', makeFakeElement('labeler-info')],
            ['info-serial', makeFakeElement('info-serial')],
            ['info-queue', makeFakeElement('info-queue')],
            ['info-datetime', makeFakeElement('info-datetime')],
            ['info-author', makeFakeElement('info-author')],
            ['info-channel', makeFakeElement('info-channel')],
            ['info-boxes', makeFakeElement('info-boxes')],
            ['info-crop', makeFakeElement('info-crop')],
            ['info-zoom', makeFakeElement('info-zoom')],
            ['pending-count', makeFakeElement('pending-count')],
            ['btn-save-all', makeFakeElement('btn-save-all')],
            ['btn-retrain-4am', makeFakeElement('btn-retrain-4am')],
            ['retrain-status', makeFakeElement('retrain-status')],
            ['labeler-predictions', makeFakeElement('labeler-predictions')],
            ['predictions-title', makeFakeElement('predictions-title')],
            ['predictions-list', makeFakeElement('predictions-list')],
            ['labeler-crop-display', makeFakeElement('labeler-crop-display')],
            ['manual-search-input', makeFakeElement('manual-search-input')],
            ['manual-search-btn', makeFakeElement('manual-search-btn')],
            ['manual-search-status', makeFakeElement('manual-search-status')],
            ['btn-flag-incorrect', makeFakeElement('btn-flag-incorrect')],
            ['labeler-flag-hint', makeFakeElement('labeler-flag-hint')],
            ['labeler-warm-overlay', makeFakeElement('labeler-warm-overlay')],
            ['labeler-warm-bar', makeFakeElement('labeler-warm-bar')],
            ['labeler-warm-label', makeFakeElement('labeler-warm-label')],
            ['labeler-warm-sub', makeFakeElement('labeler-warm-sub')],
        ]);

        let getByIdAfterInit = 0;
        let initialized = false;
        let detectorDraws = 0;
        let updateInfoCalls = 0;
        let wheelInvocations = 0;
        const resizeCallbacks = [];

        const windowListeners = new Map();
        const context = {
            Math,
            Number,
            String,
            Array,
            Set,
            Map,
            ZOOM_MIN: 0.5,
            ZOOM_MAX: 6.0,
            ZOOM_STEP: 0.12,
            requestAnimationFrame: raf.requestAnimationFrame,
            cancelAnimationFrame: raf.cancelAnimationFrame,
            ResizeObserver: class {
                constructor(cb) { resizeCallbacks.push(cb); }
                observe() {}
            },
            window: {
                addEventListener(type, fn) {
                    if (!windowListeners.has(type)) windowListeners.set(type, []);
                    windowListeners.get(type).push(fn);
                },
                removeEventListener() {},
            },
            document: {
                visibilityState: 'visible',
                getElementById(id) {
                    if (initialized) getByIdAfterInit++;
                    return elements.get(id) || null;
                },
                addEventListener() {},
            },
            console,
            sessionExpired: false,
            labelerInitialized: false,
            labelerActive: false,
            labelerMode: 'detect',
            restoredPendingNoticeCount: 0,
            incorrectFlagMode: false,
            manualSearchDebounceTimer: null,
            imageReadyForCurrentItem: true,
            zoomLevel: 1.0,
            panX: 0,
            panY: 0,
            baseScale: 1.0,
            isPanning: false,
            panMoved: false,
            suppressClick: false,
            lastPan: { x: 0, y: 0 },
            canvasDrawFrameId: null,
            containerEl: null,
            canvasEl: null,
            ctxCanvas: null,
            imageElement: null,
            statusEl: null,
            infoEl: null,
            infoSerialEl: null,
            infoQueueEl: null,
            infoDatetimeEl: null,
            infoAuthorEl: null,
            infoChannelEl: null,
            infoBoxesEl: null,
            infoCropEl: null,
            infoZoomEl: null,
            pendingCountEl: null,
            saveAllBtnEl: null,
            predictionsEl: null,
            predictionsTitleEl: null,
            cropDisplayEl: null,
            manualSearchInputEl: null,
            manualSearchBtnEl: null,
            manualSearchStatusEl: null,
            flagBtnEl: null,
            flagModeHintEl: null,
            canvasAreaEl: null,
            warmOverlayEl: null,
            warmBarEl: null,
            warmLabelEl: null,
            warmSubEl: null,
            ensureLabelerRequestController: () => {},
            attachPendingJournal: () => 0,
            loadFlaggedRefSerials: () => {},
            setWarmOverlay: () => {},
            setStatus: () => {},
            updateInfo: () => { updateInfoCalls++; },
            updateFlagButtonState: () => {},
            saveAllPending: () => {},
            runManualSearch: () => {},
            toggleIncorrectFlagMode: () => {},
            scheduleRetrain4am: () => {},
            onImageLoad: () => {},
            onImageError: () => {},
            onCanvasClick: () => {},
            onCanvasMouseDown: () => {},
            onCanvasMouseMove: () => {},
            onCanvasMouseUp: () => {},
            onKeyDown: () => {},
            onKeyUp: () => {},
            kickWarmOnResume: () => {},
            loadCatList: () => {},
            startRetrainStatusPoll: () => {},
            togglePrefetchTimer: () => {},
            startWarmLoop: () => {},
            loadQueue: () => {},
            clearCanvas: () => {},
            drawClassifierCrop: () => {},
            drawDetectorView: () => { detectorDraws++; },
        };

        context.imageElement ??= null;
    context.boxEditRevision ??= 0;
    context._getActiveDisplayImage ??= () => context.imageElement;
    vm.createContext(context);
        const onCanvasWheelSrc = extractFunction('onCanvasWheel').replace(
            'function onCanvasWheel(e) {',
            'function onCanvasWheel(e) { __onWheelCalled();',
        );
        context.__onWheelCalled = () => { wheelInvocations++; };

        vm.runInContext([
            extractFunction('resizeCanvasToContainer'),
            extractFunction('clampPan'),
            extractFunction('cancelScheduledCanvasDraw'),
            extractFunction('scheduleCanvasDraw'),
            extractFunction('drawCanvas'),
            extractFunction('updateZoomIndicator'),
            onCanvasWheelSrc,
            extractFunction('initLabeler'),
        ].join('\n'), context);

        context.initLabeler();
        initialized = true;
        updateInfoCalls = 0;

        // Dispatch wheel on canvasEl (which bubbles to canvasAreaEl when present).
        canvasEl.dispatchEvent({
            type: 'wheel',
            bubbles: true,
            clientX: 400,
            clientY: 300,
            deltaY: -100,
            deltaMode: 0,
        });

        assert.equal(wheelInvocations, 1, `wheel must fire once (withCanvasArea=${withCanvasArea})`);
        const expectedZoom = 1.0 * Math.pow(1 + 0.12, 1);
        assert.ok(Math.abs(context.zoomLevel - expectedZoom) < 1e-9, `expected single zoom step ${expectedZoom}, got ${context.zoomLevel}`);
        assert.equal(elements.get('info-zoom').textContent, `${Math.round(expectedZoom * 100)}%`);
        assert.equal(detectorDraws, 0, 'wheel should schedule redraw on rAF rather than drawing synchronously');
        assert.equal(raf.pending.size, 1, 'exactly one rAF should be queued');
        assert.equal(updateInfoCalls, 0, 'wheel must not invoke updateInfo');
        assert.equal(getByIdAfterInit, 0, 'wheel must perform zero document.getElementById lookups');

        // Dispatch 4 more wheel events before the frame flushes.
        for (let i = 0; i < 4; i++) {
            (canvasAreaEl || canvasEl).dispatchEvent({
                type: 'wheel',
                bubbles: true,
                clientX: 400,
                clientY: 300,
                deltaY: -100,
                deltaMode: 0,
            });
        }
        assert.equal(wheelInvocations, 5);
        assert.equal(raf.pending.size, 1, 'burst of wheel events must coalesce to one rAF');
        raf.flush();
        assert.equal(detectorDraws, 1, 'coalesced wheel burst must execute drawDetectorView once');
        assert.equal(updateInfoCalls, 0);
        assert.equal(getByIdAfterInit, 0);

        // Verify ResizeObserver burst also coalesces to one draw.
        if (withCanvasArea) {
            assert.equal(resizeCallbacks.length, 1);
            resizeCallbacks[0]();
            resizeCallbacks[0]();
            resizeCallbacks[0]();
            assert.equal(raf.pending.size, 1, 'resize burst must coalesce to one rAF');
            raf.flush();
            assert.equal(detectorDraws, 2, 'coalesced resize burst must execute drawDetectorView once');
        }
    }

    runInitWheelScenario(true);
    runInitWheelScenario(false);
}

function testPanAndDualCornerNudgeCoalescing() {
    const raf = createFakeRaf();
    let detectorDraws = 0;
    let updateInfoCalls = 0;
    let ensureContextCalls = 0;
    let getByIdCalls = 0;
    let intlConstructs = 0;

    const SpyIntl = {
        DateTimeFormat: class extends Intl.DateTimeFormat {
            constructor(...args) {
                intlConstructs++;
                super(...args);
            }
        },
    };

    const canvasEl = makeFakeElement('labeler-canvas');
    const imageEl = makeFakeElement('labeler-image');
    imageEl.complete = true;
    imageEl.naturalWidth = 1000;
    imageEl.naturalHeight = 800;

    const box = { cx: 0.5, cy: 0.5, w: 0.4, h: 0.4 };
    const context = {
        Math,
        Number,
        String,
        Array,
        Set,
        Map,
        Intl: SpyIntl,
        NUDGE_PX: 2,
        MOVE_REPEAT_DELAY_MS: 180,
        MOVE_BASE_SPEED_PX_PER_SEC: 40,
        MOVE_ACCEL_RAMP_MS: 1800,
        MOVE_MAX_SPEED_MULTIPLIER: 4.5,
        MOVE_ACCEL_EXPONENT: 1.6,
        requestAnimationFrame: raf.requestAnimationFrame,
        cancelAnimationFrame: raf.cancelAnimationFrame,
        document: {
            getElementById: () => {
                getByIdCalls++;
                return null;
            },
        },
        labelerActive: true,
        labelerMode: 'detect',
        imageReadyForCurrentItem: true,
        canvasEl,
        imageElement: imageEl,
        zoomLevel: 2.0,
        panX: 0,
        panY: 0,
        baseScale: 1.0,
        isPanning: true,
        panMoved: false,
        lastPan: { x: 100, y: 100 },
        canvasDrawFrameId: null,
        currentBoxes: [box],
        selectedBoxIdx: 0,
        boxesTouched: false,
        pressedKeys: new Set(['w', 'a', 'arrowdown', 'arrowright']),
        movementHoldStartByKey: new Map([
            ['w', 0],
            ['a', 0],
            ['arrowdown', 0],
            ['arrowright', 0],
        ]),
        movementRemainderPx: { tlx: 0, tly: 0, brx: 0, bry: 0 },
        clearCanvas: () => {},
        drawClassifierCrop: () => {},
        drawDetectorView: () => { detectorDraws++; },
        updateInfo: () => { updateInfoCalls++; },
        ensureCurrentItemContext: () => { ensureContextCalls++; },
    };

    context.imageElement ??= null;
    context.boxEditRevision ??= 0;
    context._getActiveDisplayImage ??= () => context.imageElement;
    vm.createContext(context);
    vm.runInContext([
        extractFunction('clampPan'),
        extractFunction('getDrawParams'),
        extractFunction('cancelScheduledCanvasDraw'),
        extractFunction('scheduleCanvasDraw'),
        extractFunction('drawCanvas'),
        extractFunction('nudgeBox'),
        extractFunction('onCanvasMouseMove'),
        extractFunction('_movementSpeedMultiplier'),
        extractFunction('_flushMovementChannel'),
        extractFunction('_movementVectorsForStep'),
        extractFunction('applyMovementStep'),
        extractFunction('applyHeldMovement'),
    ].join('\n'), context);

    // 1. Burst of 10 mousemove pan events before next rAF.
    for (let i = 1; i <= 10; i++) {
        context.onCanvasMouseMove({ clientX: 100 + i * 5, clientY: 100 + i * 3 });
    }
    assert.equal(detectorDraws, 0, 'mousemove must not draw synchronously');
    assert.equal(raf.pending.size, 1, 'mousemove burst must schedule one rAF');
    raf.flush();
    assert.equal(detectorDraws, 1, 'mousemove burst must execute drawDetectorView once');
    assert.equal(updateInfoCalls, 0);
    assert.equal(ensureContextCalls, 0);
    assert.equal(getByIdCalls, 0);
    assert.equal(intlConstructs, 0);

    // 2. Dual-corner applyMovementStep (WASD + Arrows together).
    const beforeX1 = box.cx - box.w / 2;
    const beforeY1 = box.cy - box.h / 2;
    const beforeX2 = box.cx + box.w / 2;
    const beforeY2 = box.cy + box.h / 2;

    context.applyMovementStep(2);
    const afterStepX1 = box.cx - box.w / 2;
    const afterStepY1 = box.cy - box.h / 2;
    const afterStepX2 = box.cx + box.w / 2;
    const afterStepY2 = box.cy + box.h / 2;
    assert.ok(afterStepX1 < beforeX1 && afterStepY1 < beforeY1, 'top-left corner must move up-left');
    assert.ok(afterStepX2 > beforeX2 && afterStepY2 > beforeY2, 'bottom-right corner must move down-right');
    assert.equal(raf.pending.size, 1, 'dual-corner applyMovementStep must coalesce to one rAF');
    raf.flush();
    assert.equal(detectorDraws, 2, 'dual-corner applyMovementStep must trigger one repaint');

    // 3. Dual-corner applyHeldMovement (held past repeat delay).
    const preHeldX1 = afterStepX1;
    const preHeldY1 = afterStepY1;
    const preHeldX2 = afterStepX2;
    const preHeldY2 = afterStepY2;

    context.applyHeldMovement(50, 500);
    const postHeldX1 = box.cx - box.w / 2;
    const postHeldY1 = box.cy - box.h / 2;
    const postHeldX2 = box.cx + box.w / 2;
    const postHeldY2 = box.cy + box.h / 2;
    assert.ok(postHeldX1 < preHeldX1 && postHeldY1 < preHeldY1, 'held movement must move top-left');
    assert.ok(postHeldX2 > preHeldX2 && postHeldY2 > preHeldY2, 'held movement must move bottom-right');
    assert.equal(raf.pending.size, 1, 'dual-corner applyHeldMovement must coalesce to one rAF');
    raf.flush();
    assert.equal(detectorDraws, 3, 'dual-corner applyHeldMovement must trigger one repaint');

    assert.equal(updateInfoCalls, 0, 'panning and nudging must never invoke updateInfo');
    assert.equal(ensureContextCalls, 0, 'panning and nudging must never invoke ensureCurrentItemContext');
    assert.equal(getByIdCalls, 0, 'panning and nudging must run zero document.getElementById lookups');
    assert.equal(intlConstructs, 0, 'panning and nudging must run zero Intl.DateTimeFormat allocations');
}

function testCachedDateTimeFormatter() {
    let constructCount = 0;
    const SpyIntl = {
        DateTimeFormat: class extends Intl.DateTimeFormat {
            constructor(...args) {
                constructCount++;
                super(...args);
            }
        },
    };

    const context = { Date, Number, String, Intl: SpyIntl };
    context.imageElement ??= null;
    context.boxEditRevision ??= 0;
    context._getActiveDisplayImage ??= () => context.imageElement;
    vm.createContext(context);
    vm.runInContext([
        'let centralTimestampFormatter = null;',
        extractFunction('getCentralTimestampFormatter'),
        extractFunction('formatTimestampCentral'),
    ].join('\n'), context);

    assert.equal(context.formatTimestampCentral(''), '-');
    assert.equal(context.formatTimestampCentral('not-a-date'), '-');
    assert.equal(constructCount, 0, 'invalid/empty timestamps should not construct formatter');

    const sampleSummer = context.formatTimestampCentral('2026-06-15T18:30:00Z');
    const sampleWinter = context.formatTimestampCentral('2026-01-15T18:30:00Z');
    assert.equal(sampleSummer, '6/15/26 1:30pm');
    assert.equal(sampleWinter, '1/15/26 12:30pm');

    for (let i = 0; i < 1000; i++) {
        const formatted = context.formatTimestampCentral('2026-06-15T18:30:00Z');
        assert.equal(formatted, '6/15/26 1:30pm');
    }
    assert.equal(constructCount, 1, 'formatTimestampCentral must reuse a single cached Intl.DateTimeFormat instance');
}

function testSidebarSyncAndCachedRefs() {
    const infoSerialEl = makeFakeElement('info-serial');
    const infoQueueEl = makeFakeElement('info-queue');
    const infoDatetimeEl = makeFakeElement('info-datetime');
    const infoAuthorEl = makeFakeElement('info-author');
    const infoChannelEl = makeFakeElement('info-channel');
    const infoBoxesEl = makeFakeElement('info-boxes');
    const infoCropEl = makeFakeElement('info-crop');
    const infoZoomEl = makeFakeElement('info-zoom');
    const pendingCountEl = makeFakeElement('pending-count');
    const saveAllBtnEl = makeFakeElement('btn-save-all');

    let getByIdCalls = 0;
    let ensureContextCalls = 0;
    let drawCalls = 0;
    let runDetectionCalls = 0;

    const imageEl = makeFakeElement('labeler-image');
    imageEl.complete = true;
    imageEl.naturalWidth = 1000;
    imageEl.naturalHeight = 800;
    imageEl.dataset.loadToken = '7';

    const context = {
        Math,
        Number,
        String,
        Array,
        Date,
        Intl,
        Set,
        document: {
            getElementById: () => {
                getByIdCalls++;
                return null;
            },
        },
        infoSerialEl,
        infoQueueEl,
        infoDatetimeEl,
        infoAuthorEl,
        infoChannelEl,
        infoBoxesEl,
        infoCropEl,
        infoZoomEl,
        pendingCountEl,
        saveAllBtnEl,
        imageElement: imageEl,
        activeImageLoadToken: 7,
        imageReadyForCurrentItem: false,
        labelerMode: 'detect',
        currentSerial: 42,
        currentItem: {
            serial: 42,
            timestamp: '2026-06-15T18:30:00Z',
            author_display_name: 'Alice',
            author_id: 'u1',
            channel_name: 'cats',
            channel_id: 'c1',
        },
        queue: [{ serial: 42 }, { serial: 43 }],
        queueIndex: 0,
        queueTotal: 2,
        currentBoxes: [],
        currentSamMaskTiles: [],
        currentLabels: [],
        selectedBoxIdx: 0,
        currentCropIdx: 0,
        manualReviewIndices: [0, 1],
        manualReviewCursor: 0,
        boxesTouched: false,
        zoomLevel: 2.5,
        panX: 10,
        panY: -10,
        pendingUpdates: { length: 1, lastPersistenceError: null },
        saveInFlight: false,
        queueAdvanceStartedAt: 0,
        queueAdvanceFromSerial: null,
        queueAdvanceMeta: null,
        detectExtraRefinedSerials: new Set(),
        resetAutoSkipStreak: () => {},
        resizeCanvasToContainer: () => {},
        drawCanvas: () => { drawCalls++; },
        _getDetectEntry: () => null,
        isDetectItemWarmReady: () => false,
        parseYoloBoxes: () => [],
        runDetection: () => { runDetectionCalls++; },
        autoRefineCurrent: () => {},
        loadPredictions: () => {},
        loadManualCandidates: () => {},
        saveAndAdvance: () => {},
        _isNeedsReview: () => true,
        setStatus: () => {},
        syncPendingUnloadWarning: () => {},
        ensureCurrentItemContext: () => { ensureContextCalls++; },
        console,
    };

    context.imageElement ??= null;
    context.boxEditRevision ??= 0;
    context._getActiveDisplayImage ??= () => context.imageElement;
    vm.createContext(context);
    vm.runInContext([
        'let centralTimestampFormatter = null;',
        extractFunction('getCentralTimestampFormatter'),
        extractFunction('formatTimestampCentral'),
        extractFunction('itemTimestampText'),
        extractFunction('itemAuthorText'),
        extractFunction('itemChannelText'),
        extractFunction('resetView'),
        extractFunction('updateZoomIndicator'),
        extractFunction('updateInfo'),
        extractFunction('addBox'),
        extractFunction('deleteSelectedBox'),
        extractFunction('onImageLoad'),
        extractFunction('advanceManualCursor'),
        extractFunction('advanceCrop'),
    ].join('\n'), context);

    // 1. onImageLoad (cold detect -> runDetection) resets zoom and syncs all sidebar fields.
    context.onImageLoad();
    assert.equal(runDetectionCalls, 1);
    assert.equal(infoSerialEl.textContent, 42);
    assert.equal(infoQueueEl.textContent, '1 / 2');
    assert.equal(infoDatetimeEl.textContent, '6/15/26 1:30pm');
    assert.equal(infoAuthorEl.textContent, 'Alice');
    assert.equal(infoChannelEl.textContent, 'cats');
    assert.equal(infoBoxesEl.textContent, 0);
    assert.equal(infoZoomEl.textContent, '100%');
    assert.equal(pendingCountEl.textContent, '1 pending');
    assert.equal(saveAllBtnEl.disabled, false);
    assert.equal(ensureContextCalls, 1);
    assert.equal(getByIdCalls, 0, 'cached sidebar refs must avoid document.getElementById');

    // 2. addBox updates #info-boxes immediately.
    context.addBox();
    assert.equal(context.currentBoxes.length, 1);
    assert.equal(infoBoxesEl.textContent, 1);

    context.addBox();
    assert.equal(context.currentBoxes.length, 2);
    assert.equal(infoBoxesEl.textContent, 2);

    // 3. deleteSelectedBox updates #info-boxes immediately.
    context.deleteSelectedBox();
    assert.equal(context.currentBoxes.length, 1);
    assert.equal(infoBoxesEl.textContent, 1);

    // 4. onImageLoad with existing boxes updates sidebar in else branch.
    context.currentSerial = 99;
    context.currentItem = { serial: 99, timestamp: '2026-01-15T18:30:00Z', author_display_name: 'Bob', channel_name: 'strays' };
    context.onImageLoad();
    assert.equal(infoSerialEl.textContent, 99);
    assert.equal(infoAuthorEl.textContent, 'Bob');
    assert.equal(infoChannelEl.textContent, 'strays');
    assert.equal(infoDatetimeEl.textContent, '1/15/26 12:30pm');

    // 5. advanceCrop & advanceManualCursor update #info-crop.
    context.labelerMode = 'classify';
    context.currentBoxes = [{ cx: 0.5, cy: 0.5, w: 0.2, h: 0.2 }, { cx: 0.3, cy: 0.3, w: 0.2, h: 0.2 }];
    context.currentCropIdx = 0;
    context.advanceCrop();
    assert.equal(infoCropEl.textContent, '2 / 2');

    context.labelerMode = 'manual';
    context.currentCropIdx = 0;
    context.manualReviewCursor = 0;
    context.manualReviewIndices = [0, 1];
    context.currentLabels = ['NeedsReview', 'NeedsReview'];
    context.advanceManualCursor();
    assert.equal(infoCropEl.textContent, '2 / 2');
    assert.equal(getByIdCalls, 0, 'all sidebar updates must use cached DOM references');
    assert.ok(drawCalls >= 5);
}

function testTeardownCancelsPendingCanvasDraw() {
    const raf = createFakeRaf();
    let drawCalls = 0;

    const context = {
        requestAnimationFrame: raf.requestAnimationFrame,
        cancelAnimationFrame: raf.cancelAnimationFrame,
        clearTimeout() {},
        Set,
        Map,
        labelerActive: true,
        canvasDrawFrameId: null,
        labelerRequestController: { abort() {} },
        loadCurrentItemModeToken: 0,
        imageLoadToken: 0,
        activeImageLoadToken: 0,
        isPanning: false,
        panMoved: false,
        suppressClick: false,
        manualSearchDebounceTimer: null,
        classifierWarmDisplayPct: 0,
        classifierWarmItemKey: '',
        classifierWarmStartedAt: 0,
        queueAdvanceStartedAt: 0,
        queueAdvanceFromSerial: null,
        loadPredictionsBusy: false,
        loadPredictionsQueuedForce: false,
        history: [],
        itemContextCache: new Map(),
        itemContextInFlight: new Map(),
        itemContextFetchAttempted: new Set(),
        currentSamMaskTiles: [],
        incorrectFlagMode: false,
        flagRequestsInFlight: new Set(),
        containerEl: null,
        detectWarmInFlight: new Set(),
        classifyWarmInFlight: new Set(),
        classifyPrimeInFlight: new Set(),
        classifyForegroundInFlight: new Map(),
        classifyRefRefreshTs: new Map(),
        classifyRefRefreshInFlight: new Map(),
        classifyNextCropPrefetchTs: new Map(),
        classifyPrefetchFailures: new Map(),
        detectQueue: [],
        classifyQueue: [],
        manualQueue: [],
        detectQueueTotal: 0,
        classifyQueueTotal: 0,
        manualQueueTotal: 0,
        queue: [],
        queueTotal: 0,
        initialDetectWarmDone: false,
        initialClassifyWarmDone: false,
        drawCanvas: () => { drawCalls++; },
        _maybeReportRenderPerf: () => {},
        releaseCurrentClaim: () => {},
        stopMovementLoop: () => {},
        stopRetrainStatusPoll: () => {},
        stopWarmLoop: () => {},
        togglePrefetchTimer: () => {},
        resetAutoSkipStreak: () => {},
        resetPredCache: () => {},
        _clearSamMaskImageCache: () => {},
        updateFlagButtonState: () => {},
        setWarmOverlay: () => {},
    };

    context.imageElement ??= null;
    context.boxEditRevision ??= 0;
    context._getActiveDisplayImage ??= () => context.imageElement;
    vm.createContext(context);
    vm.runInContext([
        extractFunction('cancelScheduledCanvasDraw'),
        extractFunction('scheduleCanvasDraw'),
        extractFunction('teardownLabeler'),
    ].join('\n'), context);

    context.scheduleCanvasDraw();
    assert.equal(raf.pending.size, 1);
    const scheduledId = context.canvasDrawFrameId;
    assert.ok(scheduledId !== null);
    const staleCb = raf.pending.get(scheduledId);

    context.teardownLabeler();
    assert.equal(context.labelerActive, false);
    assert.equal(context.canvasDrawFrameId, null);
    assert.equal(raf.pending.size, 0, 'teardownLabeler must cancel pending redraw frame');
    assert.deepEqual(raf.canceled, [scheduledId]);

    // Even if a stale callback is somehow invoked after teardown, it must not draw.
    staleCb(32);
    assert.equal(drawCalls, 0, 'stale rAF callback must be a no-op after teardown');
}

function main() {
    testWheelSingleFireAndFallback();
    testPanAndDualCornerNudgeCoalescing();
    testCachedDateTimeFormatter();
    testSidebarSyncAndCachedRefs();
    testTeardownCancelsPendingCanvasDraw();
    console.log('labeler canvas perf & sidebar decoupling: all checks passed');
}

main();
