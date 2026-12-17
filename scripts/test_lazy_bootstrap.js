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

console.log(`lazy bootstrap checks: all checks passed (week options=${weekValues.length}, station options=${stationValues.length})`);
