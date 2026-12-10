'use strict';

const fs = require('fs');
const path = require('path');

const root = path.resolve(__dirname, '..');
const source = fs.readFileSync(path.join(root, 'index.html'), 'utf8');

function check(condition, message) {
    if (!condition) throw new Error(message);
}

const start = source.indexOf('function dayOfWeekFromISO(');
const end = source.indexOf('function generateWeekRange(');
check(start > 0 && end > start, 'schedule date resolver is missing from index.html');

const factory = new Function(`
    let scheduleVersions = [];
    let scheduleData = {};
    ${source.slice(start, end)}
    return {
        replaceScheduleVersions,
        stationsForDate,
    };
`);
const { replaceScheduleVersions, stationsForDate } = factory();

// Sunday-first rows, matching the schedule grid.
// This week Diana is only on Thursday. Next week she is on Tuesday and Thursday.
replaceScheduleVersions([
    {
        effective_from: '2026-12-13',
        schedule: { Maintenance: ['', '', 'diana', '', 'diana', '', ''] },
    },
    {
        effective_from: '2026-12-06',
        schedule: { Maintenance: ['', '', '', '', 'diana', '', ''] },
    },
]);

function names(iso) {
    return stationsForDate(iso, 'diana').join(',');
}

check(names('2026-12-10') === 'Maintenance', 'Thursday of this week stays selectable');
check(names('2026-12-08') === '', 'Tuesday of this week stays closed');
check(names('2026-12-15') === 'Maintenance', 'Tuesday the 15th uses the next saved week');
check(names('2026-12-17') === 'Maintenance', 'Thursday the 17th uses the next saved week');
check(stationsForDate('2026-12-15', 'someone-else').length === 0, 'an unscheduled person gets no station');

console.log('sub calendar schedule checks: all checks passed');
