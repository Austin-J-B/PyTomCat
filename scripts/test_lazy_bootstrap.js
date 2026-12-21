'use strict';

const fs = require('fs');
const path = require('path');

const root = path.resolve(__dirname, '..');
const source = ['index.html', 'app.js', 'app-auth.js'].map(file => fs.readFileSync(path.join(root, file), 'utf8')).join('\n');

function check(condition, message) {
    if (!condition) throw new Error(message);
}

// 1. Static contract checks on index.html bootstrap & view-scoped loaders
check(!source.includes('generateWeekRange("2024-12-29", "2035-12-28")'),
    'static 11-year week range should be replaced by a rolling window');
check(source.includes('function generateRollingWeekRange('),
    'generateRollingWeekRange helper is missing');
check(source.includes('async function finishAuthentication()'),
    'finishAuthentication helper is missing');
check(source.includes('await Promise.all([\n                    ensureMembersLoaded(),\n                    ensureScheduleLoaded(false, { render: false }),'),
    'schedule/sub loaders must fetch members and schedule in parallel via Promise.all');

const loadScheduleStart = source.indexOf('async function loadSchedule(');
const loadScheduleEnd = source.indexOf('async function fetchScopedSubs(');
check(loadScheduleStart > 0 && loadScheduleEnd > loadScheduleStart, 'loadSchedule block not found');
const loadScheduleBody = source.slice(loadScheduleStart, loadScheduleEnd);
check(!loadScheduleBody.includes('fetchStations('),
    'loadSchedule must not call fetchStations()');

const updateUiStart = source.indexOf('function updateUIForUser()');
const updateUiEnd = source.indexOf('window.renderOpenSubs = function');
check(updateUiStart > 0 && updateUiEnd > updateUiStart, 'updateUIForUser block not found');
const updateUiBody = source.slice(updateUiStart, updateUiEnd);
check(!updateUiBody.includes('renderStationManager('),
    'updateUIForUser must not prematurely call renderStationManager()');
check(!updateUiBody.includes('renderOpenSubs('),
    'updateUIForUser must not prematurely call renderOpenSubs()');

// 2. Runtime verification of bounded rolling week options + saved version dates
const helperStart = source.indexOf('function parseISODate(');
const helperEnd = source.indexOf('//Selection');
check(helperStart > 0 && helperEnd > helperStart, 'date helper block not found');

const renderWeekStart = source.indexOf('function renderWeekOptions()');
const renderWeekEnd = source.indexOf('//--- DISTINCT COLOR PALETTE ---');
check(renderWeekStart > 0 && renderWeekEnd > renderWeekStart, 'week option renderer block not found');

function makeSelectMock() {
    return {
        options: [],
        value: '',
        set innerHTML(_) { this.options = []; },
        appendChild(opt) { this.options.push(opt); },
    };
}

const weekSelect = makeSelectMock();
const stationSelect = makeSelectMock();

const factory = new Function('document', `
    let availableWeeks = ['2024-09-01'];
    let scheduleVersions = [{ effective_from: '2023-08-20', schedule: {} }];
    let selectedWeek = '2026-12-13';
    let stationVersions = [{ effective_from: '2023-05-14', stations: [] }];
    let stationEffectiveDate = '2026-12-13';
    let viewLoadState = { stationsLoaded: true };
    function loadSchedule() {}
    function updateDateButtonLabel() {}
    ${source.slice(helperStart, helperEnd)}
    ${source.slice(renderWeekStart, renderWeekEnd)}
    return {
        generateRollingWeekRange,
        renderWeekOptions,
        renderStationWeekOptions,
    };
`);

const mockDoc = {
    getElementById(id) {
        if (id === 'week-select') return weekSelect;
        if (id === 'station-effective-date') return stationSelect;
        return null;
    },
    createElement() {
        return { value: '', textContent: '' };
    },
};

const { renderWeekOptions, renderStationWeekOptions } = factory(mockDoc);
renderWeekOptions();
renderStationWeekOptions();

const weekValues = weekSelect.options.map(o => o.value);
const stationValues = stationSelect.options.map(o => o.value);

check(weekValues.length >= 20 && weekValues.length <= 80,
    `expected bounded schedule week options, got ${weekValues.length}`);
check(stationValues.length >= 20 && stationValues.length <= 80,
    `expected bounded station week options, got ${stationValues.length}`);
check(weekValues.includes('2023-08-20'),
    'renderWeekOptions must include historical saved schedule version date');
check(weekValues.includes('2024-09-01'),
    'renderWeekOptions must include availableWeeks entries');
check(stationValues.includes('2023-05-14'),
    'renderStationWeekOptions must include historical saved station version date');

// 3. Runtime verification of parallel labeler asset loader
const labelerLoaderStart = source.indexOf('//--- ON-DEMAND LABELER ASSET LOADER ---');
const labelerLoaderEnd = source.indexOf('function hasPendingLabelerJournal(');
check(labelerLoaderStart > 0 && labelerLoaderEnd > labelerLoaderStart, 'labeler asset loader block not found');
const labelerLoaderSource = source.slice(labelerLoaderStart, labelerLoaderEnd);

function createLabelerLoaderHarness() {
    const assetUrls = {
        'asset-labeler-base-css': '/labeler-base.css?v=1',
        'asset-labeler-theme-css': '/labeler-theme.css?v=1',
        'asset-labeler-api-js': '/labeler-api.js?v=1',
        'asset-labeler-save-queue-js': '/labeler-save-queue.js?v=1',
        'asset-labeler-js': '/labeler.js?v=1',
    };

    const headChildren = [];

    function makeElement(tagName) {
        const el = {
            tagName: tagName.toLowerCase(),
            rel: '',
            href: '',
            src: '',
            async: true,
            dataset: {},
            onload: null,
            onerror: null,
            remove() {
                const idx = headChildren.indexOf(el);
                if (idx >= 0) headChildren.splice(idx, 1);
            },
        };
        return el;
    }

    const head = {
        children: headChildren,
        appendChild(el) {
            el.remove();
            headChildren.push(el);
            return el;
        },
        insertBefore(el, referenceNode) {
            el.remove();
            if (!referenceNode) {
                headChildren.push(el);
                return el;
            }
            const refIdx = headChildren.indexOf(referenceNode);
            if (refIdx < 0) {
                throw new Error('Reference node is not a child of document.head');
            }
            headChildren.splice(refIdx, 0, el);
            return el;
        },
        querySelector(selector) {
            const match = /^(link|script)\[data-labeler-asset="([^"]+)"\]$/.exec(selector);
            if (!match) return null;
            const [, tag, assetId] = match;
            return headChildren.find((el) => el.tagName === tag && el.dataset.labelerAsset === assetId) || null;
        },
    };

    const mockDocument = {
        head,
        getElementById(id) {
            if (Object.prototype.hasOwnProperty.call(assetUrls, id)) {
                return { dataset: { asset: assetUrls[id] } };
            }
            return null;
        },
        createElement(tagName) {
            return makeElement(tagName);
        },
    };

    const mockWindow = {};

    const loaderFactory = new Function('document', 'window', `
        ${labelerLoaderSource}
        return {
            LABELER_STYLESHEETS,
            LABELER_SCRIPTS,
            loadLabelerStylesheet,
            loadLabelerScript,
            ensureLabelerAssets,
        };
    `);

    return {
        document: mockDocument,
        window: mockWindow,
        headChildren,
        ...loaderFactory(mockDocument, mockWindow),
    };
}

async function runLabelerAssetLoaderTests() {
    // 3a. Parallel tag insertion, ordered script.async === false, and deduplication
    {
        const { headChildren, window: win, ensureLabelerAssets } = createLabelerLoaderHarness();
        const firstPromise = ensureLabelerAssets();
        const secondPromise = ensureLabelerAssets();
        check(firstPromise === secondPromise, 'concurrent ensureLabelerAssets calls should share the same in-flight promise');

        // All 5 tags must be inserted synchronously before any onload fires
        const insertedIds = headChildren.map((el) => el.dataset.labelerAsset);
        check(
            JSON.stringify(insertedIds) === JSON.stringify([
                'labeler-base-css',
                'labeler-theme-css',
                'labeler-api-js',
                'labeler-save-queue-js',
                'labeler-js',
            ]),
            `expected all 5 assets inserted in parallel in declaration order, got ${JSON.stringify(insertedIds)}`
        );

        const scripts = headChildren.filter((el) => el.tagName === 'script');
        check(scripts.length === 3, `expected 3 script tags, got ${scripts.length}`);
        for (const script of scripts) {
            check(script.async === false, `expected script.async === false for ${script.dataset.labelerAsset}`);
        }

        // Complete loads (stylesheets out of order, scripts in execution order)
        headChildren.find((el) => el.dataset.labelerAsset === 'labeler-theme-css').onload();
        headChildren.find((el) => el.dataset.labelerAsset === 'labeler-base-css').onload();

        win.LabelerApi = { ok: true };
        headChildren.find((el) => el.dataset.labelerAsset === 'labeler-api-js').onload();
        win.LabelerSaveQueue = { ok: true };
        headChildren.find((el) => el.dataset.labelerAsset === 'labeler-save-queue-js').onload();
        win.initLabeler = () => {};
        headChildren.find((el) => el.dataset.labelerAsset === 'labeler-js').onload();

        await firstPromise;

        // Subsequent call resolves immediately without inserting new tags
        await ensureLabelerAssets();
        check(headChildren.length === 5, `expected no duplicate tags after load, got ${headChildren.length}`);
    }

    // 3b. Partial failure waits for all in-flight assets to settle before rejecting and recovers on retry
    {
        const { headChildren, window: win, ensureLabelerAssets } = createLabelerLoaderHarness();
        let settled = false;
        const attempt1 = ensureLabelerAssets().then(
            () => { settled = true; },
            (err) => { settled = true; return err; }
        );

        const baseCss = headChildren.find((el) => el.dataset.labelerAsset === 'labeler-base-css');
        const themeCss = headChildren.find((el) => el.dataset.labelerAsset === 'labeler-theme-css');
        const apiJs = headChildren.find((el) => el.dataset.labelerAsset === 'labeler-api-js');
        const queueJs = headChildren.find((el) => el.dataset.labelerAsset === 'labeler-save-queue-js');
        const labelerJs = headChildren.find((el) => el.dataset.labelerAsset === 'labeler-js');

        // Fail one script while others are still in-flight
        apiJs.onerror();
        await Promise.resolve();
        await Promise.resolve();
        check(!settled, 'ensureLabelerAssets must wait for all in-flight requests to settle before rejecting');

        // Settle remaining in-flight tags
        baseCss.onload();
        themeCss.onload();
        win.LabelerSaveQueue = { ok: true };
        queueJs.onload();
        win.initLabeler = () => {};
        labelerJs.onload();

        const err = await attempt1;
        check(err instanceof Error && err.message.includes('Failed to load script: /labeler-api.js?v=1'),
            `expected first rejection reason from failed script, got ${err}`);
        check(!headChildren.includes(apiJs), 'failed script element must be removed from document.head');

        // Retry should only re-insert the failed script and then resolve
        const attempt2 = ensureLabelerAssets();
        const retriedApiJs = headChildren.find((el) => el.dataset.labelerAsset === 'labeler-api-js');
        check(retriedApiJs && retriedApiJs !== apiJs, 'retry should create a new script element for failed asset');
        check(retriedApiJs.async === false, 'retried script must set script.async = false');
        check(headChildren.length === 5, `expected 5 total tags on retry, got ${headChildren.length}`);

        win.LabelerApi = { ok: true };
        retriedApiJs.onload();
        await attempt2;
    }

    // 3c. Stylesheet cascade order preserved on retry when labeler-base.css fails first
    {
        const { headChildren, window: win, ensureLabelerAssets } = createLabelerLoaderHarness();
        const attempt1 = ensureLabelerAssets();

        const baseCss = headChildren.find((el) => el.dataset.labelerAsset === 'labeler-base-css');
        const themeCss = headChildren.find((el) => el.dataset.labelerAsset === 'labeler-theme-css');
        const apiJs = headChildren.find((el) => el.dataset.labelerAsset === 'labeler-api-js');
        const queueJs = headChildren.find((el) => el.dataset.labelerAsset === 'labeler-save-queue-js');
        const labelerJs = headChildren.find((el) => el.dataset.labelerAsset === 'labeler-js');

        baseCss.onerror();
        themeCss.onload();
        win.LabelerApi = { ok: true };
        apiJs.onload();
        win.LabelerSaveQueue = { ok: true };
        queueJs.onload();
        win.initLabeler = () => {};
        labelerJs.onload();

        let caught = null;
        try {
            await attempt1;
        } catch (err) {
            caught = err;
        }
        check(caught && caught.message.includes('Failed to load stylesheet: /labeler-base.css?v=1'),
            `expected stylesheet failure error, got ${caught}`);
        check(
            JSON.stringify(headChildren.filter((el) => el.tagName === 'link').map((el) => el.dataset.labelerAsset)) ===
            JSON.stringify(['labeler-theme-css']),
            'only labeler-theme-css should remain in document.head after labeler-base-css fails'
        );

        // Retry should insert labeler-base-css before labeler-theme-css
        const attempt2 = ensureLabelerAssets();
        const linkOrder = headChildren
            .filter((el) => el.tagName === 'link')
            .map((el) => el.dataset.labelerAsset);
        check(
            JSON.stringify(linkOrder) === JSON.stringify(['labeler-base-css', 'labeler-theme-css']),
            `expected labeler-base-css ahead of labeler-theme-css on retry, got ${JSON.stringify(linkOrder)}`
        );

        const retriedBaseCss = headChildren.find((el) => el.dataset.labelerAsset === 'labeler-base-css');
        retriedBaseCss.onload();
        await attempt2;
    }

    // 3d. Direct unit checks for loadLabelerStylesheet and loadLabelerScript
    {
        const {
            headChildren,
            window: win,
            LABELER_STYLESHEETS,
            LABELER_SCRIPTS,
            loadLabelerStylesheet,
            loadLabelerScript,
        } = createLabelerLoaderHarness();

        // Load theme stylesheet first, then load base stylesheet -> base must be inserted before theme
        const themePromise = loadLabelerStylesheet(LABELER_STYLESHEETS[1]);
        headChildren.find((el) => el.dataset.labelerAsset === 'labeler-theme-css').onload();
        await themePromise;

        const basePromise = loadLabelerStylesheet(LABELER_STYLESHEETS[0]);
        const links = headChildren.filter((el) => el.tagName === 'link').map((el) => el.dataset.labelerAsset);
        check(
            JSON.stringify(links) === JSON.stringify(['labeler-base-css', 'labeler-theme-css']),
            `loadLabelerStylesheet must insert before later stylesheet, got ${JSON.stringify(links)}`
        );
        headChildren.find((el) => el.dataset.labelerAsset === 'labeler-base-css').onload();
        await basePromise;

        // Already-ready script resolves without appending a tag
        win.LabelerApi = { ready: true };
        await loadLabelerScript(LABELER_SCRIPTS[0]);
        check(
            !headChildren.some((el) => el.dataset.labelerAsset === 'labeler-api-js'),
            'loadLabelerScript should skip appending when isReady() is true'
        );
    }

    console.log(`lazy bootstrap checks: all checks passed (week options=${weekValues.length}, station options=${stationValues.length})`);
}

runLabelerAssetLoaderTests().catch((err) => {
    console.error(err);
    process.exit(1);
});
