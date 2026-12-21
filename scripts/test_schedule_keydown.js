'use strict';

const fs = require('fs');
const path = require('path');

const root = path.resolve(__dirname, '..');
const appSource = fs.readFileSync(path.join(root, 'app.js'), 'utf8');

function check(condition, message) {
    if (!condition) throw new Error(message);
}

const blockStart = appSource.indexOf('//--- KEYBOARD (Grid Actions) ---');
const blockEnd = appSource.indexOf('async function saveSchedule()');
check(blockStart > 0 && blockEnd > blockStart, 'schedule keyboard and applyValue block not found in app.js');
const keyboardBlock = appSource.slice(blockStart, blockEnd);

function createHarness(initialState = {}) {
    let keydownListener = null;
    const scrolledSelectors = [];

    const mockDoc = {
        addEventListener(type, fn) {
            if (type === 'keydown') keydownListener = fn;
        },
        querySelector(selector) {
            return {
                scrollIntoView(opts) {
                    scrolledSelectors.push({ selector, opts });
                },
            };
        },
    };

    const searchInput = {
        tagName: 'INPUT',
        blurred: 0,
        focused: 0,
        blur() { this.blurred += 1; },
        focus() { this.focused += 1; },
    };
    const resultsBox = { style: { display: 'block' } };

    let renderGridCalls = 0;
    let updateVisualsCalls = 0;

    const factory = new Function(
        'document',
        'searchInput',
        'resultsBox',
        'initState',
        'onRenderGrid',
        'onUpdateVisuals',
        `
        let activeView = initState.activeView ?? 'schedule';
        let scheduleReadOnly = Boolean(initState.scheduleReadOnly);
        let STATIONS = Array.isArray(initState.STATIONS) ? initState.STATIONS.slice() : [];
        let scheduleData = initState.scheduleData ? JSON.parse(JSON.stringify(initState.scheduleData)) : {};
        let selectedCells = new Set(initState.selectedCells || []);
        let anchor = initState.anchor ? { ...initState.anchor } : null;
        let currentVolunteer = initState.currentVolunteer ?? null;

        function renderGrid() { onRenderGrid(); }
        function updateVisualsOnly() { onUpdateVisuals(); }

        ${keyboardBlock}

        return {
            applyValue,
            getState() {
                return {
                    activeView,
                    scheduleReadOnly,
                    STATIONS,
                    scheduleData,
                    selectedCells: Array.from(selectedCells),
                    anchor,
                    currentVolunteer,
                };
            },
            setState(patch) {
                if ('activeView' in patch) activeView = patch.activeView;
                if ('scheduleReadOnly' in patch) scheduleReadOnly = patch.scheduleReadOnly;
                if ('STATIONS' in patch) STATIONS = patch.STATIONS;
                if ('scheduleData' in patch) scheduleData = patch.scheduleData;
                if ('selectedCells' in patch) selectedCells = new Set(patch.selectedCells);
                if ('anchor' in patch) anchor = patch.anchor;
                if ('currentVolunteer' in patch) currentVolunteer = patch.currentVolunteer;
            },
        };
    `
    );

    const api = factory(
        mockDoc,
        searchInput,
        resultsBox,
        initialState,
        () => { renderGridCalls += 1; },
        () => { updateVisualsCalls += 1; }
    );

    check(typeof keydownListener === 'function', 'keydown listener was not registered');

    function dispatchKey(key, opts = {}) {
        let defaultPrevented = false;
        const event = {
            key,
            target: opts.target ?? { tagName: 'BODY' },
            shiftKey: Boolean(opts.shiftKey),
            ctrlKey: Boolean(opts.ctrlKey),
            metaKey: Boolean(opts.metaKey),
            preventDefault() { defaultPrevented = true; },
        };
        keydownListener(event);
        return { defaultPrevented };
    }

    return {
        ...api,
        searchInput,
        resultsBox,
        scrolledSelectors,
        dispatchKey,
        getCounts() {
            return { renderGridCalls, updateVisualsCalls };
        },
    };
}

// 1. Non-schedule views ignore all schedule shortcuts (including direct #labeler with empty state)
for (const view of ['labeler', 'sub', 'claim', 'checklist']) {
    const h = createHarness({
        activeView: view,
        STATIONS: [],
        scheduleData: {},
        selectedCells: ['0|0'],
        currentVolunteer: { id: 'u1', name: 'Alice' },
    });

    for (const key of ['ArrowDown', 'ArrowUp', 'ArrowLeft', 'ArrowRight', 'Backspace', 'Delete', 'Enter', 'Escape']) {
        const res = h.dispatchKey(key);
        check(!res.defaultPrevented, `${view}: ${key} must not call preventDefault`);
    }
    h.applyValue('u2');

    const state = h.getState();
    const counts = h.getCounts();
    check(state.anchor === null, `${view}: anchor must stay null`);
    check(state.selectedCells.length === 1 && state.selectedCells[0] === '0|0', `${view}: selectedCells must remain unchanged`);
    check(counts.renderGridCalls === 0, `${view}: renderGrid must not be called`);
    check(counts.updateVisualsCalls === 0, `${view}: updateVisualsOnly must not be called`);
    check(h.searchInput.focused === 0 && h.searchInput.blurred === 0, `${view}: searchInput must not be focused or blurred`);
}

// 1b. Non-schedule view with previously loaded scheduleData must not mutate cells
{
    const h = createHarness({
        activeView: 'labeler',
        STATIONS: ['Station A'],
        scheduleData: { 'Station A': ['u1', '', '', '', '', '', ''] },
        selectedCells: ['0|0'],
        anchor: { r: 0, c: 0 },
        currentVolunteer: { id: 'u2', name: 'Bob' },
    });
    h.dispatchKey('Backspace');
    h.dispatchKey('Enter');
    h.applyValue('');
    check(h.getState().scheduleData['Station A'][0] === 'u1', 'labeler view must not mutate loaded scheduleData');
    check(h.getCounts().renderGridCalls === 0, 'labeler view must not call renderGrid');
}

// 2. Interactive targets in schedule view: searchInput, other INPUT, SELECT, TEXTAREA, contentEditable
{
    const h = createHarness({
        activeView: 'schedule',
        STATIONS: ['Station A', 'Station B'],
        scheduleData: {
            'Station A': ['u1', '', '', '', '', '', ''],
            'Station B': ['', '', '', '', '', '', ''],
        },
        selectedCells: ['0|0'],
        anchor: { r: 0, c: 0 },
        currentVolunteer: { id: 'u2', name: 'Bob' },
    });

    // Escape on searchInput blurs and hides resultsBox
    h.resultsBox.style.display = 'block';
    const escRes = h.dispatchKey('Escape', { target: h.searchInput });
    check(!escRes.defaultPrevented, 'Escape on searchInput should not preventDefault');
    check(h.searchInput.blurred === 1, 'Escape on searchInput must blur searchInput');
    check(h.resultsBox.style.display === 'none', 'Escape on searchInput must hide resultsBox');
    check(h.getState().selectedCells.length === 1, 'Escape on searchInput must not clear grid selection');

    // Backspace/ArrowDown on searchInput must not affect grid
    const bsSearch = h.dispatchKey('Backspace', { target: h.searchInput });
    const arrowSearch = h.dispatchKey('ArrowDown', { target: h.searchInput });
    check(!bsSearch.defaultPrevented && !arrowSearch.defaultPrevented, 'searchInput keys must not preventDefault');
    check(h.getState().scheduleData['Station A'][0] === 'u1', 'Backspace on searchInput must not clear cell');

    // SELECT (#week-select), TEXTAREA, other INPUT, and contentEditable targets must be ignored
    const interactiveTargets = [
        { tagName: 'SELECT', id: 'week-select' },
        { tagName: 'TEXTAREA' },
        { tagName: 'INPUT', id: 'other-input' },
        { tagName: 'DIV', isContentEditable: true },
    ];
    for (const target of interactiveTargets) {
        for (const key of ['ArrowDown', 'ArrowUp', 'Backspace', 'Delete', 'Enter', 'Escape']) {
            const res = h.dispatchKey(key, { target });
            check(!res.defaultPrevented, `${target.tagName}: ${key} must not preventDefault`);
        }
    }
    check(h.searchInput.blurred === 1, 'Escape on other interactive targets must not blur searchInput');
    check(h.getState().scheduleData['Station A'][0] === 'u1', 'interactive targets must not edit scheduleData');
    check(h.getCounts().renderGridCalls === 0, 'interactive targets must not call renderGrid');
    check(h.getCounts().updateVisualsCalls === 0, 'interactive targets must not call updateVisualsOnly');
}

// 3. Empty STATIONS in schedule view (e.g. before ensureScheduleLoaded completes)
{
    const h = createHarness({
        activeView: 'schedule',
        STATIONS: [],
        scheduleData: {},
        selectedCells: [],
        anchor: null,
    });

    for (const key of ['ArrowDown', 'ArrowUp', 'ArrowLeft', 'ArrowRight']) {
        const res = h.dispatchKey(key);
        check(!res.defaultPrevented, `empty STATIONS: ${key} must not preventDefault`);
    }
    h.dispatchKey('Backspace');
    h.dispatchKey('Delete');
    check(h.getState().anchor === null, 'empty STATIONS: anchor must remain null (never r=-1)');
    check(h.getState().selectedCells.length === 0, 'empty STATIONS: selectedCells must remain empty');
    check(h.getCounts().renderGridCalls === 0 && h.getCounts().updateVisualsCalls === 0,
        'empty STATIONS: no grid renders or visual updates should occur');
}

// 4. Out-of-bounds and invalid coordinates in applyValue
{
    const h = createHarness({
        activeView: 'schedule',
        STATIONS: ['Station A'],
        scheduleData: { 'Station A': ['u1', '', '', '', '', '', ''] },
        selectedCells: ['-1|0', '5|0', '0|-1', '0|7', 'bad|coord'],
    });
    h.applyValue('u2');
    check(h.getState().scheduleData['Station A'][0] === 'u1', 'out-of-bounds coords must not mutate valid cells');
    check(h.getCounts().renderGridCalls === 0, 'out-of-bounds coords must not call renderGrid');

    // Missing or non-array station row in scheduleData
    const hMissing = createHarness({
        activeView: 'schedule',
        STATIONS: ['Station A', 'Station B'],
        scheduleData: { 'Station A': null },
        selectedCells: ['0|0', '1|0'],
    });
    hMissing.applyValue('u2');
    check(hMissing.getCounts().renderGridCalls === 0, 'missing/non-array rows must not throw or call renderGrid');
}

// 5. Normal schedule navigation and editing in schedule view
{
    const h = createHarness({
        activeView: 'schedule',
        STATIONS: ['Station A', 'Station B', 'Station C'],
        scheduleData: {
            'Station A': ['', '', '', '', '', '', ''],
            'Station B': ['', '', '', '', '', '', ''],
            'Station C': ['', '', '', '', '', '', ''],
        },
        selectedCells: [],
        anchor: null,
        currentVolunteer: null,
    });

    // Enter with no volunteer focuses searchInput
    h.dispatchKey('Enter');
    check(h.searchInput.focused === 1, 'Enter without currentVolunteer must focus searchInput');

    // ArrowDown initializes anchor at (0,0) then moves to (1,0)
    const downRes = h.dispatchKey('ArrowDown');
    check(downRes.defaultPrevented, 'ArrowDown in schedule view must preventDefault');
    check(h.getState().anchor.r === 1 && h.getState().anchor.c === 0, 'ArrowDown must move anchor to (1,0)');
    check(h.getState().selectedCells.join(',') === '1|0', 'ArrowDown must select 1|0');
    check(h.scrolledSelectors.length === 1 && h.scrolledSelectors[0].selector === '.data-cell[data-coord="1|0"]',
        'ArrowDown must scroll active cell into view');

    // Shift+ArrowRight extends selection to (1,1)
    h.dispatchKey('ArrowRight', { shiftKey: true });
    check(h.getState().anchor.r === 1 && h.getState().anchor.c === 1, 'Shift+ArrowRight must move anchor to (1,1)');
    check(h.getState().selectedCells.includes('1|0') && h.getState().selectedCells.includes('1|1'),
        'Shift+ArrowRight must preserve prior selection and add 1|1');

    // Ctrl+ArrowDown jumps to last station row (2,1) and resets selection
    h.dispatchKey('ArrowDown', { ctrlKey: true });
    check(h.getState().anchor.r === 2 && h.getState().anchor.c === 1, 'Ctrl+ArrowDown must jump to last row');
    check(h.getState().selectedCells.join(',') === '2|1', 'Ctrl+ArrowDown without Shift must select only 2|1');

    // Enter with volunteer applies value and calls renderGrid once
    h.setState({ currentVolunteer: { id: 'u7', name: 'Carol' } });
    h.dispatchKey('Enter');
    check(h.getState().scheduleData['Station C'][1] === 'u7', 'Enter must apply currentVolunteer.id');
    check(h.getCounts().renderGridCalls === 1, 'Enter applying new value must call renderGrid once');

    // Repeating Enter with identical value does not redundantly call renderGrid
    h.dispatchKey('Enter');
    check(h.getCounts().renderGridCalls === 1, 'applyValue with unchanged value must not call renderGrid');

    // Backspace clears cell and calls renderGrid once
    h.dispatchKey('Backspace');
    check(h.getState().scheduleData['Station C'][1] === '', 'Backspace must clear selected cell');
    check(h.getCounts().renderGridCalls === 2, 'Backspace clearing non-empty cell must call renderGrid');

    // Repeating Delete on already-empty cell does not call renderGrid
    h.dispatchKey('Delete');
    check(h.getCounts().renderGridCalls === 2, 'Delete on already-empty cell must not call renderGrid');

    // Escape outside inputs clears selectedCells and updates visuals
    const visBefore = h.getCounts().updateVisualsCalls;
    h.dispatchKey('Escape');
    check(h.getState().selectedCells.length === 0, 'Escape must clear selectedCells');
    check(h.getCounts().updateVisualsCalls === visBefore + 1, 'Escape must call updateVisualsOnly');
}

// 6. scheduleReadOnly blocks grid actions while preserving Escape on searchInput
{
    const h = createHarness({
        activeView: 'schedule',
        scheduleReadOnly: true,
        STATIONS: ['Station A'],
        scheduleData: { 'Station A': ['u1', '', '', '', '', '', ''] },
        selectedCells: ['0|0'],
        anchor: { r: 0, c: 0 },
    });
    const res = h.dispatchKey('ArrowDown');
    h.dispatchKey('Backspace');
    check(!res.defaultPrevented, 'scheduleReadOnly must ignore ArrowDown');
    check(h.getState().scheduleData['Station A'][0] === 'u1', 'scheduleReadOnly must ignore Backspace');

    h.resultsBox.style.display = 'block';
    h.dispatchKey('Escape', { target: h.searchInput });
    check(h.searchInput.blurred === 1 && h.resultsBox.style.display === 'none',
        'scheduleReadOnly must still allow Escape on searchInput');
}

console.log('schedule keydown checks: all checks passed');
