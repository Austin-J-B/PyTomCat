
        //--- CONFIG ---
        const DAYS = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"];
        let STATIONS = [];
        const VIEWS = ["schedule", "sub", "claim", "checklist", "labeler"];

        //--- STATE ---
        let scheduleData = {};
        //Saved rosters keyed by the Sunday they take effect, oldest first.
        //The substitute calendar resolves a date against this list. The grid
        //still edits whichever week is selected in scheduleData.
        let scheduleVersions = [];
        let members = [];
        let memberById = {};
        let currentVolunteer = null;
        let zoomLevel = 1.0;
        let currentSearchIndex = -1;
        let apiBase = '';
        let activeView = 'schedule';
        let subSelectedUser = null;
        let allowedDates = [];
        let selectedDates = new Set();
        let selectedStationsByDate = {};
        let allowedSubMembers = [];
        let calendarMonth = new Date();
        let claimUser = null;
        let openRequests = [];
        let openRequestsByDate = {};
        let prevRequests = [];
        let prevRequestsByDate = {};
        let requestTab = 'available';
        let appInitialized = false;
        let oauthNonce = null;
        let authState = { token: null, user: null, permissions: {}, csrf: null };
        let pendingAuthView = null;
        if (typeof window !== 'undefined') {
            window.__TC_CSRF_TOKEN = '';
            window.__TC_LABELER_USER_ID = '';
        }
        let scheduleReadOnly = false;
        let checklistDate = null;
        let checklistStatus = {};
        let checklistStations = STATIONS.slice();
        let stationDefinitions = [];
        let availableWeeks = [];
        let selectedWeek = null;
        let stationEffectiveDate = null;
        let stationVersions = [];
        const _legendBaseHeights = new WeakMap();
        let legendsObserved = false;

        function createViewLoadState() {
            return {
                membersLoaded: false,
                membersPromise: null,
                scheduleLoaded: false,
                schedulePromise: null,
                stationsLoaded: false,
                stationsPromise: null,
                stationsLoadedDate: null,
                upcomingSubsLoaded: false,
                upcomingSubsPromise: null,
                pastSubsLoaded: false,
                pastSubsPromise: null,
                gridRendered: false,
            };
        }
        let viewLoadState = createViewLoadState();

        //--- RESIZE OBSERVER FOR STICKY HEADER ---
        const resizeObserver = new ResizeObserver(entries => {
            for (let entry of entries) {
                //Ignore hidden legends so we don't apply stale heights
                if (!entry.target || entry.target.offsetParent === null) continue;
                //Use full box height (padding + border), then unscale for CSS zoom.
                const zoom = Math.max(0.01, Number(zoomLevel) || 1);
                const height = entry.target.getBoundingClientRect().height / zoom;
                document.documentElement.style.setProperty('--legend-height', `${height.toFixed(3)}px`);
            }
        });

        function displayName(id, fallback = "") {
            const byId = memberById[id];
            if (byId && byId.name) return byId.name;
            if (fallback) return fallback;
            return `User ${id}`;
        }

        function escapeHtml(value) {
            return String(value ?? "")
                .replace(/&/g, "&amp;")
                .replace(/</g, "&lt;")
                .replace(/>/g, "&gt;")
                .replace(/"/g, "&quot;")
                .replace(/'/g, "&#39;");
        }

        //--- ON-DEMAND LABELER ASSET LOADER ---
        const LABELER_STYLESHEETS = [
            { id: 'labeler-base-css', href: document.getElementById('asset-labeler-base-css').dataset.asset },
            { id: 'labeler-theme-css', href: document.getElementById('asset-labeler-theme-css').dataset.asset }
        ];
        const LABELER_SCRIPTS = [
            { id: 'labeler-api-js', src: document.getElementById('asset-labeler-api-js').dataset.asset, isReady: () => !!window.LabelerApi },
            { id: 'labeler-save-queue-js', src: document.getElementById('asset-labeler-save-queue-js').dataset.asset, isReady: () => !!window.LabelerSaveQueue },
            { id: 'labeler-js', src: document.getElementById('asset-labeler-js').dataset.asset, isReady: () => typeof window.initLabeler === 'function' }
        ];
        let labelerAssetsPromise = null;
        let labelerAssetsLoaded = false;
        let labelerLoadGeneration = 0;

        function loadLabelerStylesheet(asset) {
            const existing = document.head.querySelector(`link[data-labeler-asset="${asset.id}"]`);
            if (existing && existing.dataset.labelerLoaded === 'true') {
                return Promise.resolve();
            }
            if (existing) existing.remove();
            return new Promise((resolve, reject) => {
                const link = document.createElement('link');
                link.rel = 'stylesheet';
                link.dataset.labelerAsset = asset.id;
                link.onload = () => {
                    link.dataset.labelerLoaded = 'true';
                    resolve();
                };
                link.onerror = () => {
                    link.remove();
                    reject(new Error(`Failed to load stylesheet: ${asset.href}`));
                };
                link.href = asset.href;
                const assetIndex = LABELER_STYLESHEETS.findIndex((sheet) => sheet.id === asset.id);
                let nextLink = null;
                if (assetIndex >= 0) {
                    for (let i = assetIndex + 1; i < LABELER_STYLESHEETS.length; i += 1) {
                        const candidate = document.head.querySelector(`link[data-labeler-asset="${LABELER_STYLESHEETS[i].id}"]`);
                        if (candidate) {
                            nextLink = candidate;
                            break;
                        }
                    }
                }
                if (nextLink) {
                    document.head.insertBefore(link, nextLink);
                } else {
                    document.head.appendChild(link);
                }
            });
        }

        function loadLabelerScript(asset) {
            if (typeof asset.isReady === 'function' && asset.isReady()) {
                return Promise.resolve();
            }
            const existing = document.head.querySelector(`script[data-labeler-asset="${asset.id}"]`);
            if (existing && existing.dataset.labelerLoaded === 'true') {
                return Promise.resolve();
            }
            if (existing) existing.remove();
            return new Promise((resolve, reject) => {
                const script = document.createElement('script');
                script.async = false;
                script.dataset.labelerAsset = asset.id;
                script.onload = () => {
                    script.dataset.labelerLoaded = 'true';
                    resolve();
                };
                script.onerror = () => {
                    script.remove();
                    reject(new Error(`Failed to load script: ${asset.src}`));
                };
                script.src = asset.src;
                document.head.appendChild(script);
            });
        }

        function ensureLabelerAssets() {
            if (labelerAssetsLoaded && typeof window.initLabeler === 'function') {
                return Promise.resolve();
            }
            if (labelerAssetsPromise) {
                return labelerAssetsPromise;
            }
            labelerAssetsPromise = (async () => {
                const results = await Promise.allSettled([
                    ...LABELER_STYLESHEETS.map(loadLabelerStylesheet),
                    ...LABELER_SCRIPTS.map(loadLabelerScript)
                ]);
                const firstFailure = results.find((result) => result.status === 'rejected');
                if (firstFailure) {
                    throw firstFailure.reason;
                }
                if (typeof window.initLabeler !== 'function') {
                    throw new Error('Image Labeler failed to initialize.');
                }
                labelerAssetsLoaded = true;
            })().catch((err) => {
                labelerAssetsPromise = null;
                throw err;
            });
            return labelerAssetsPromise;
        }

        function hasPendingLabelerJournal(userId) {
            const uid = String(userId || '').trim();
            if (!uid) return false;
            try {
                const raw = window.sessionStorage.getItem(`tomcat.labeler.pending.v1:${uid}`);
                if (!raw || !raw.trim()) return false;
                const parsed = JSON.parse(raw);
                const updates = Array.isArray(parsed) ? parsed : parsed?.updates;
                return Array.isArray(updates) && updates.length > 0;
            } catch (_) {
                return false;
            }
        }

        function renderLabelerContainerState(title, message, options = {}) {
            const container = document.getElementById('labeler-container');
            if (!container) return;
            const showRetry = !!options.showRetry;
            container.innerHTML = `
                <div style="display:flex; flex-direction:column; align-items:center; justify-content:center; width:100%; height:100vh; padding:24px; box-sizing:border-box; background:#090b0f; color:#f0f3f7; font-family:Inter, 'Montserrat', ui-sans-serif, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; text-align:center;">
                    <div style="max-width:420px; width:100%; padding:28px 24px; border-radius:14px; background:#0f1218; border:1px solid rgba(255,255,255,0.1); box-shadow:0 18px 48px rgba(0,0,0,0.35);">
                        <div style="font-size:12px; letter-spacing:0.08em; text-transform:uppercase; color:#9ba5b3; margin-bottom:8px;">TomCat Photo Labeler</div>
                        <div style="font-size:20px; font-weight:700; margin-bottom:10px;">${escapeHtml(title)}</div>
                        <div style="font-size:14px; line-height:1.5; color:#9ba5b3; margin-bottom:20px;">${escapeHtml(message)}</div>
                        <div style="display:flex; gap:10px; justify-content:center; flex-wrap:wrap;">
                            ${showRetry ? '<button type="button" id="labeler-retry-load-btn" style="padding:9px 18px; border-radius:8px; border:1px solid #4f8ff7; background:#4f8ff7; color:#ffffff; font-weight:600; font-size:14px; cursor:pointer;">Retry</button>' : ''}
                            <button type="button" id="labeler-back-schedule-btn" style="padding:9px 18px; border-radius:8px; border:1px solid rgba(255,255,255,0.16); background:#151922; color:#f0f3f7; font-weight:600; font-size:14px; cursor:pointer;">Back to Schedule</button>
                        </div>
                    </div>
                </div>
            `;
            const retryBtn = container.querySelector('#labeler-retry-load-btn');
            if (retryBtn) {
                retryBtn.addEventListener('click', () => openLabelerView());
            }
            const backBtn = container.querySelector('#labeler-back-schedule-btn');
            if (backBtn) {
                backBtn.addEventListener('click', () => setView('schedule'));
            }
        }

        function openLabelerView() {
            const loadGen = ++labelerLoadGeneration;
            if (labelerAssetsLoaded && typeof window.initLabeler === 'function') {
                window.initLabeler();
                return;
            }
            renderLabelerContainerState(
                'Loading Image Labeler...',
                'Fetching labeler styles and scripts.'
            );
            ensureLabelerAssets()
                .then(() => {
                    if (activeView !== 'labeler' || loadGen !== labelerLoadGeneration) return;
                    if (typeof window.initLabeler === 'function') {
                        window.initLabeler();
                    }
                })
                .catch((err) => {
                    console.error('[Labeler] Asset load failed:', err);
                    if (activeView !== 'labeler' || loadGen !== labelerLoadGeneration) return;
                    renderLabelerContainerState(
                        'Could not load Image Labeler',
                        'A network error occurred while loading the labeler assets. Check your connection and try again.',
                        { showRetry: true }
                    );
                });
        }

        function syncAuthGlobals() {
            if (typeof window === 'undefined') return;
            window.__TC_CSRF_TOKEN = authState.csrf || '';
            window.__TC_LABELER_USER_ID = String(authState.user?.id || authState.user?.user_id || '');
            if (typeof window.labelerAttachPendingJournal === 'function') {
                window.labelerAttachPendingJournal();
            } else if (hasPendingLabelerJournal(window.__TC_LABELER_USER_ID)) {
                ensureLabelerAssets()
                    .then(() => {
                        if (typeof window.labelerAttachPendingJournal === 'function') {
                            window.labelerAttachPendingJournal();
                        }
                    })
                    .catch((err) => {
                        console.warn('[Labeler] Failed to load assets for pending journal:', err);
                    });
            }
        }

        function parseISODate(iso) {
            const [y, m, d] = iso.split('-').map(Number);
            return new Date(y, m - 1, d);
        }

        function parseISODateLocal(iso) {
            if (!iso) return null;
            const [y, m, d] = iso.split('-').map(Number);
            if (!y || !m || !d) return null;
            return new Date(y, m - 1, d, 0, 0, 0, 0); //local midnight, avoids UTC->local shift
        }

        function normalizeDateInput(val) {
            if (val instanceof Date) return new Date(val.getTime());
            if (typeof val === 'string') {
                const parsed = parseISODateLocal(val);
                if (parsed) return parsed;
            }
            const dt = new Date(val);
            if (Number.isNaN(dt.getTime())) return null;
            return dt;
        }

        function dayOfWeekFromISO(iso) {
            const [y, m, d] = iso.split('-').map(Number);
            const dt = new Date(y, m - 1, d);
            return dt.getDay(); //0=Sun
        }

        function idsMatch(a, b) {
            return String(a ?? '') === String(b ?? '');
        }

        function padScheduleRow(row) {
            const out = Array.isArray(row) ? row.slice(0, 7).map(v => v || "") : [];
            while (out.length < 7) out.push("");
            return out;
        }

        function storeScheduleVersion(effectiveFrom, schedule) {
            const eff = String(effectiveFrom || "").slice(0, 10);
            if (!eff) return;
            const stored = {};
            Object.entries(schedule || {}).forEach(([station, row]) => {
                const name = String(station || "").trim();
                if (!name) return;
                stored[name] = padScheduleRow(row);
            });
            scheduleVersions = scheduleVersions.filter(v => v.effective_from !== eff);
            scheduleVersions.push({ effective_from: eff, schedule: stored });
            scheduleVersions.sort((a, b) => a.effective_from < b.effective_from ? -1 : a.effective_from > b.effective_from ? 1 : 0);
        }

        function replaceScheduleVersions(versions) {
            scheduleVersions = [];
            (Array.isArray(versions) ? versions : []).forEach(v => {
                storeScheduleVersion(v && v.effective_from, v && v.schedule);
            });
        }

        function scheduleForDate(dateIso) {
            const iso = String(dateIso || "").slice(0, 10);
            if (!scheduleVersions.length) return scheduleData;
            let best = null;
            for (const version of scheduleVersions) {
                if (version.effective_from <= iso) best = version;
                else break;
            }
            //A date before every saved week still has a roster: the earliest one.
            if (!best) best = scheduleVersions[0];
            return (best && best.schedule) || scheduleData;
        }

        function stationsForDate(dateIso, userId) {
            if (!dateIso || !userId) return [];
            const dow = dayOfWeekFromISO(dateIso);
            const schedule = scheduleForDate(dateIso);
            return Object.keys(schedule || {}).filter(st => idsMatch((schedule[st] || [])[dow], userId));
        }

        function generateWeekRange(startIso, endIso) {
            const out = [];
            const start = normalizeDateInput(startIso);
            const end = normalizeDateInput(endIso);
            if (!start || !end) return out;
            start.setHours(0, 0, 0, 0);
            end.setHours(0, 0, 0, 0);
            //snap start to Sunday
            start.setDate(start.getDate() - start.getDay());
            while (start <= end) {
                out.push(start.toISOString().slice(0, 10));
                start.setDate(start.getDate() + 7);
            }
            return out;
        }

        function generateRollingWeekRange(weeksBefore = 8, weeksAfter = 24, anchorDate = new Date()) {
            const center = normalizeDateInput(weekStartIso(anchorDate)) || new Date();
            center.setHours(0, 0, 0, 0);
            const start = new Date(center);
            start.setDate(start.getDate() - weeksBefore * 7);
            const end = new Date(center);
            end.setDate(end.getDate() + weeksAfter * 7);
            return generateWeekRange(start, end);
        }

        function weekStartIso(d = new Date()) {
            const dt = normalizeDateInput(d) || new Date();
            dt.setHours(0, 0, 0, 0);
            dt.setDate(dt.getDate() - dt.getDay());
            return dt.toISOString().slice(0, 10);
        }

        function formatWeekLabel(iso) {
            try {
                const d = normalizeDateInput(iso);
                if (!d) return iso;
                d.setHours(0, 0, 0, 0);
                d.setDate(d.getDate() - d.getDay()); //snap to Sunday for display
                const opts = { month: 'short', day: 'numeric', year: 'numeric' };
                return `Week of ${d.toLocaleDateString(undefined, opts)}`;
            } catch (e) {
                return iso;
            }
        }

        function computeActiveWeek(weeks = [], fallback = weekStartIso()) {
            const normalized = weeks.map(w => weekStartIso(w)).filter(Boolean).sort();
            if (!normalized.length) return fallback;
            const today = weekStartIso();
            const notFuture = normalized.filter(w => w <= today);
            if (notFuture.length) return notFuture[notFuture.length - 1];
            return normalized[normalized.length - 1];
        }

        //Selection
        let selectedCells = new Set();
        let anchor = null;

        //--- INITIALIZATION ---
        function makeEmptySchedule() {
            const base = {};
            STATIONS.forEach(st => { base[st] = new Array(7).fill(""); });
            return base;
        }

        function normalizeSchedule(incoming) {
            const base = makeEmptySchedule();
            Object.entries(incoming || {}).forEach(([station, row]) => {
                if (!base[station]) return;
                base[station] = row.slice(0, 7).map(v => v || "");
                while (base[station].length < 7) base[station].push("");
            });
            return base;
        }

        function resetState() {
            scheduleData = makeEmptySchedule();
            scheduleVersions = [];
            members = [];
            memberById = {};
            currentVolunteer = null;
            zoomLevel = 1.0;
            currentSearchIndex = -1;
            subSelectedUser = null;
            allowedDates = [];
            selectedDates = new Set();
            selectedStationsByDate = {};
            allowedSubMembers = [];
            calendarMonth = new Date();
            claimUser = null;
            openRequests = [];
            openRequestsByDate = {};
            prevRequests = [];
            prevRequestsByDate = {};
            requestTab = 'available';
            selectedCells = new Set();
            anchor = null;
            checklistDate = null;
            checklistStatus = {};
            checklistStations = [];
            stationDefinitions = [];
            availableWeeks = [];
            selectedWeek = null;
            stationEffectiveDate = null;
            stationVersions = [];
            viewLoadState = createViewLoadState();
        }

        function initAppShell(force = false) {
            if (appInitialized && !force) return;
            appInitialized = true;
            if (force) {
                resetState();
            }

            const urlParams = new URLSearchParams(window.location.search);
            apiBase = normalizeApiBase(urlParams.get('api') || apiBase).replace(/\/$/, '');
            scheduleData = makeEmptySchedule();

            //Start observing legends for resize once
            if (!legendsObserved) {
                document.querySelectorAll('.controls-legend').forEach(el => resizeObserver.observe(el));
                legendsObserved = true;
            }

            updateStickyHeights();
        }

        function ensureMembersLoaded(force = false) {
            if (!force && viewLoadState.membersLoaded) return Promise.resolve();
            if (!force && viewLoadState.membersPromise) return viewLoadState.membersPromise;
            const promise = fetchMembers()
                .then(ok => {
                    if (ok) viewLoadState.membersLoaded = true;
                })
                .finally(() => {
                    if (viewLoadState.membersPromise === promise) {
                        viewLoadState.membersPromise = null;
                    }
                });
            viewLoadState.membersPromise = promise;
            return promise;
        }

        function ensureScheduleLoaded(force = false, opts = {}) {
            if (!force && viewLoadState.scheduleLoaded) return Promise.resolve();
            if (!force && viewLoadState.schedulePromise) return viewLoadState.schedulePromise;
            const promise = loadSchedule(opts)
                .then(ok => {
                    if (ok) viewLoadState.scheduleLoaded = true;
                })
                .finally(() => {
                    if (viewLoadState.schedulePromise === promise) {
                        viewLoadState.schedulePromise = null;
                    }
                });
            viewLoadState.schedulePromise = promise;
            return promise;
        }

        function ensureStationsLoaded(dateIso = null, force = false) {
            if (!authState.permissions?.is_officer) return Promise.resolve();
            const targetDate = dateIso ? weekStartIso(dateIso) : (stationEffectiveDate || selectedWeek || weekStartIso());
            if (!force && viewLoadState.stationsLoaded && viewLoadState.stationsLoadedDate === targetDate) {
                renderStationManager();
                renderStationWeekOptions();
                return Promise.resolve();
            }
            if (!force && viewLoadState.stationsPromise && viewLoadState.stationsLoadedDate === targetDate) {
                return viewLoadState.stationsPromise;
            }
            viewLoadState.stationsLoadedDate = targetDate;
            const promise = fetchStations(targetDate)
                .then(ok => {
                    if (ok) viewLoadState.stationsLoaded = true;
                    renderStationManager();
                })
                .finally(() => {
                    if (viewLoadState.stationsPromise === promise) {
                        viewLoadState.stationsPromise = null;
                    }
                });
            viewLoadState.stationsPromise = promise;
            return promise;
        }

        function ensureUpcomingSubsLoaded(force = false) {
            if (!force && viewLoadState.upcomingSubsLoaded) return Promise.resolve();
            if (!force && viewLoadState.upcomingSubsPromise) return viewLoadState.upcomingSubsPromise;
            const promise = fetchScopedSubs('upcoming')
                .then(data => {
                    if (!data) return;
                    openRequests = (data.available || []).concat(data.upcoming_filled || []);
                    viewLoadState.upcomingSubsLoaded = true;
                    if (activeView === 'claim' && requestTab === 'available') {
                        renderOpenSubs();
                    }
                })
                .finally(() => {
                    if (viewLoadState.upcomingSubsPromise === promise) {
                        viewLoadState.upcomingSubsPromise = null;
                    }
                });
            viewLoadState.upcomingSubsPromise = promise;
            return promise;
        }

        function ensurePastSubsLoaded(force = false) {
            if (!force && viewLoadState.pastSubsLoaded) return Promise.resolve();
            if (!force && viewLoadState.pastSubsPromise) return viewLoadState.pastSubsPromise;
            const promise = fetchScopedSubs('past')
                .then(data => {
                    if (!data) return;
                    prevRequests = data.past || [];
                    viewLoadState.pastSubsLoaded = true;
                    if (activeView === 'claim' && requestTab === 'previous') {
                        renderOpenSubs();
                    }
                })
                .finally(() => {
                    if (viewLoadState.pastSubsPromise === promise) {
                        viewLoadState.pastSubsPromise = null;
                    }
                });
            viewLoadState.pastSubsPromise = promise;
            return promise;
        }

        async function ensureViewData(view) {
            if (!authState.user) return;
            if (view === 'labeler') return;

            if (view === 'schedule') {
                const neededInitialLoad = !viewLoadState.scheduleLoaded || !viewLoadState.membersLoaded;
                await Promise.all([
                    ensureMembersLoaded(),
                    ensureScheduleLoaded(false, { render: false }),
                ]);
                if (neededInitialLoad || !viewLoadState.gridRendered) {
                    renderGrid();
                    viewLoadState.gridRendered = true;
                }
                updateSubUserOptions();
                return;
            }

            if (view === 'sub') {
                await Promise.all([
                    ensureMembersLoaded(),
                    ensureScheduleLoaded(false, { render: false }),
                ]);
                updateSubUserOptions();
                ensureOwnSubUserSelected();
                if (!subSelectedUser) {
                    renderCalendar();
                }
                return;
            }

            if (view === 'claim') {
                ensureOwnClaimUser();
                setRequestTab('available', { skipLoad: true });
                if (viewLoadState.upcomingSubsLoaded) {
                    renderOpenSubs();
                } else {
                    await ensureUpcomingSubsLoaded();
                }
                return;
            }

            if (view === 'checklist') {
                initChecklistDefaultDate();
                await ensureStationsLoaded(stationEffectiveDate || selectedWeek || weekStartIso());
            }
        }

        function updateStickyHeights() {
            const root = document.documentElement;
            const header = document.querySelector('header.site-header');
            const legends = Array.from(document.querySelectorAll('.controls-legend')).filter(el => el.offsetParent !== null);
            const headerH = header ? Math.ceil(header.getBoundingClientRect().height) : 0;

            //Fallback if observer hasn't fired yet
            if (legends.length > 0) {
                const zoom = Math.max(0.01, Number(zoomLevel) || 1);
                const legendH = legends[0].getBoundingClientRect().height / zoom;
                root.style.setProperty('--legend-height', `${legendH.toFixed(3)}px`);
            } else {
                //No visible legend (e.g., read-only view) so headers should pin to the top
                root.style.setProperty('--legend-height', `0px`);
            }

            root.style.setProperty('--site-header-height', `${headerH}px`);
        }

        function syncLegendZoom() {
            const legend = document.querySelector('.controls-legend');
            if (!legend || legend.offsetParent === null) return;
            const content = legend.querySelector('.legend-zoom') || legend;
            const rectH = content.getBoundingClientRect().height;
            const layoutH = content.offsetHeight;
            if (!rectH || !layoutH) return;
            if (zoomLevel === 1 || !_legendBaseHeights.has(content)) {
                _legendBaseHeights.set(content, rectH);
                content.style.zoom = '';
                return;
            }
            const appliedScale = rectH / layoutH;
            const correction = zoomLevel / (appliedScale || 1);
            if (Math.abs(correction - 1) <= 0.05) {
                content.style.zoom = '';
            } else {
                content.style.zoom = correction.toFixed(3);
            }

            const weekSelect = legend.querySelector('#week-select');
            if (weekSelect) {
                const selRectH = weekSelect.getBoundingClientRect().height;
                const selLayoutH = weekSelect.offsetHeight;
                const selApplied = selRectH && selLayoutH ? (selRectH / selLayoutH) : 1;
                const selCorrection = zoomLevel / (selApplied || 1);
                if (Math.abs(selCorrection - 1) <= 0.05) {
                    weekSelect.style.setProperty('--week-select-scale', '1');
                } else {
                    weekSelect.style.setProperty('--week-select-scale', selCorrection.toFixed(3));
                }
            }
        }

        window.addEventListener('resize', () => {
            updateStickyHeights();
            syncLegendZoom();
        });
        window.addEventListener('load', () => {
            updateStickyHeights();
            syncLegendZoom();
            setTimeout(() => {
                updateStickyHeights();
                syncLegendZoom();
            }, 60);
        });

        //--- API CALL ---
        async function fetchMembers() {
            let ok = false;
            try {
                const endpoint = apiBase ? `${apiBase}/api/members` : '/api/members';

                const res = await fetch(endpoint, { credentials: "include" });
                if (!res.ok) throw new Error("API Failed");
                members = await res.json();
                ok = true;
                console.log("Members loaded", members.length);
            } catch (e) {
                console.warn("API unavailable, using mock data.");
                members = [];
            }
            memberById = {};
            members.forEach(m => { if (m.id) memberById[m.id] = m; });
            return ok;
        }

        async function fetchStations(dateIso = null) {
            let ok = false;
            try {
                const qp = dateIso ? `?date=${encodeURIComponent(dateIso)}` : '';
                const endpoint = apiBase ? `${apiBase}/api/stations${qp}` : `/api/stations${qp}`;
                const res = await fetch(endpoint, { credentials: "include" });
                if (!res.ok) throw new Error("API Failed");
                const data = await res.json();
                stationDefinitions = data.stations || [];
                stationVersions = data.versions || [];
                stationEffectiveDate = dateIso ? weekStartIso(dateIso) : (stationEffectiveDate || weekStartIso());
                const inp = document.getElementById('station-effective-date');
                if (inp && !inp.value) inp.value = stationEffectiveDate;
                ok = true;
            } catch (e) {
                console.warn("Failed to load stations, using schedule keys if present.", e);
                if (!stationDefinitions.length && scheduleData && Object.keys(scheduleData).length) {
                    stationDefinitions = Object.keys(scheduleData).map(name => ({ name, aliases: [] }));
                }
            }
            STATIONS = stationDefinitions.map(s => s.name).filter(Boolean);
            checklistStations = STATIONS.slice();
            renderStationWeekOptions();
            return ok;
        }

        async function loadSchedule(opts = {}) {
            const shouldRender = opts.render !== false;
            try {
                const requestedWeek = selectedWeek ? weekStartIso(selectedWeek) : null;
                const qp = requestedWeek ? `?week=${encodeURIComponent(requestedWeek)}` : '';
                const endpoint = apiBase ? `${apiBase}/api/schedule${qp}` : `/api/schedule${qp}`;
                const res = await fetch(endpoint, { method: 'GET', credentials: "include" });
                if (res.status === 401) {
                    setSaveStatus("Login required", "warn");
                    throw new Error("Unauthorized");
                }
                if (!res.ok) throw new Error("Load failed");
                const data = await res.json();
                if ((data.stations || []).length) {
                    const incoming = data.stations.slice();
                    STATIONS = incoming.slice();
                    checklistStations = STATIONS.slice();
                }
                scheduleData = normalizeSchedule(data.schedule);
                if (Array.isArray(data.versions) && data.versions.length) {
                    replaceScheduleVersions(data.versions);
                } else {
                    replaceScheduleVersions([{
                        effective_from: data.effective_from || selectedWeek || weekStartIso(),
                        schedule: scheduleData,
                    }]);
                }
                const serverWeeks = (data.weeks || []).map(w => weekStartIso(w));
                if (data.effective_from) serverWeeks.push(weekStartIso(data.effective_from));
                const weekSet = new Set(serverWeeks);
                //include current and next few weeks
                const base = new Date(requestedWeek || weekStartIso());
                base.setHours(0, 0, 0, 0);
                base.setDate(base.getDate() - base.getDay());
                for (let i = -1; i < 8; i++) {
                    const d = new Date(base);
                    d.setDate(base.getDate() + i * 7);
                    weekSet.add(d.toISOString().slice(0, 10));
                }
                availableWeeks = Array.from(weekSet).sort().reverse();
                if (!selectedWeek && !requestedWeek) {
                    //Default to current week, even if the latest saved schedule is older
                    selectedWeek = weekStartIso();
                } else {
                    selectedWeek = requestedWeek || selectedWeek || weekStartIso();
                }
                renderWeekOptions();
                stationEffectiveDate = stationEffectiveDate || selectedWeek;
                if (shouldRender) {
                    renderGrid();
                    viewLoadState.gridRendered = true;
                    updateSubUserOptions();
                    if (subSelectedUser) {
                        computeAllowedDates();
                        renderCalendar();
                        renderStationsForSelected();
                    }
                }
                console.log("Schedule loaded", Object.keys(scheduleData));
                setSaveStatus("Loaded", "ok");
                return true;
            } catch (e) {
                console.warn("No saved schedule, starting fresh.", e);
                scheduleData = makeEmptySchedule();
                scheduleVersions = [];
                setSaveStatus("No saved data", "warn");
                return false;
            }
        }

        async function fetchScopedSubs(scope = 'upcoming') {
            try {
                const qp = scope ? `?scope=${encodeURIComponent(scope)}` : '';
                const endpoint = apiBase ? `${apiBase}/api/subs/open${qp}` : `/api/subs/open${qp}`;
                const res = await fetch(endpoint, { credentials: "include" });
                if (!res.ok) throw new Error(await res.text());
                return await res.json();
            } catch (e) {
                console.warn("Failed to load open subs", e);
                return null;
            }
        }

        async function loadOpenSubs(scope = 'upcoming', opts = {}) {
            if (scope === 'past') {
                return ensurePastSubsLoaded(opts.force !== false);
            }
            return ensureUpcomingSubsLoaded(opts.force !== false);
        }

        function setRequestTab(tab, opts = {}) {
            requestTab = tab;
            document.getElementById('tab-available').classList.toggle('active', tab === 'available');
            document.getElementById('tab-previous').classList.toggle('active', tab === 'previous');
            document.getElementById('available-block').style.display = tab === 'available' ? 'flex' : 'none';
            document.getElementById('previous-block').style.display = tab === 'previous' ? 'flex' : 'none';
            const actions = document.getElementById('claim-actions');
            if (actions) actions.style.display = tab === 'available' ? 'flex' : 'none';
            if (opts.skipLoad) return;
            if (tab === 'previous' && authState.user && !viewLoadState.pastSubsLoaded) {
                const wrap = document.getElementById('prev-requests-list');
                if (wrap) wrap.textContent = 'Loading...';
                ensurePastSubsLoaded();
                return;
            }
            if (tab === 'available' && authState.user && !viewLoadState.upcomingSubsLoaded) {
                const wrap = document.getElementById('open-requests-list');
                if (wrap) wrap.textContent = 'Loading...';
                ensureUpcomingSubsLoaded();
                return;
            }
            renderOpenSubs();
        }

        function renderWeekOptions() {
            const sel = document.getElementById('week-select');
            if (!sel) return;
            sel.innerHTML = '';
            const rollingRange = generateRollingWeekRange();
            const versionDates = (scheduleVersions || [])
                .map(v => v && v.effective_from)
                .filter(w => w && w !== '1970-01-01')
                .map(w => weekStartIso(w));
            const filtered = (availableWeeks.length ? availableWeeks : [selectedWeek || weekStartIso()])
                .filter(w => w && w !== '1970-01-01');
            if (selectedWeek && selectedWeek !== '1970-01-01') {
                filtered.push(weekStartIso(selectedWeek));
            }
            const weeks = Array.from(new Set([...filtered, ...versionDates, ...rollingRange, weekStartIso()])).sort().reverse();
            weeks.forEach(w => {
                const opt = document.createElement('option');
                opt.value = w;
                opt.textContent = formatWeekLabel(w);
                sel.appendChild(opt);
            });
            if (selectedWeek) sel.value = selectedWeek;
        }

        function handleWeekChange(val) {
            selectedWeek = val ? weekStartIso(val) : weekStartIso();
            loadSchedule();
            stationEffectiveDate = selectedWeek;
            if (viewLoadState.stationsLoaded) {
                renderStationWeekOptions();
            }
            updateDateButtonLabel();
        }

        function renderStationWeekOptions() {
            const sel = document.getElementById('station-effective-date');
            if (!sel) return;
            sel.innerHTML = '';
            const rollingRange = generateRollingWeekRange();
            const versionDates = (stationVersions || [])
                .map(v => v && v.effective_from)
                .filter(d => d && d !== '1970-01-01')
                .map(d => weekStartIso(d));
            const eff = stationEffectiveDate ? weekStartIso(stationEffectiveDate) : null;
            if (eff && eff !== '1970-01-01' && !versionDates.includes(eff)) versionDates.push(eff);
            const unique = Array.from(new Set([...versionDates, ...rollingRange, weekStartIso()])).sort().reverse();
            unique.forEach(d => {
                const opt = document.createElement('option');
                opt.value = d;
                opt.textContent = formatWeekLabel(d);
                sel.appendChild(opt);
            });
            sel.value = stationEffectiveDate || unique[0];
        }

        //--- DISTINCT COLOR PALETTE ---

        //Deterministic pastel colors with in-session collision avoidance.
        const colorAssignments = new Map();
        const usedColors = new Set();
        const usedHueBuckets = new Set(); //track hue buckets to avoid near-duplicates

        function hashId(str) {
            //FNV-1a 32-bit hash for consistent distribution
            let h = 0x811c9dc5;
            for (let i = 0; i < str.length; i++) {
                h ^= str.charCodeAt(i);
                h = Math.imul(h, 0x01000193);
            }
            return h >>> 0;
        }

        function getVolunteerColor(id) {
            if (!id) return 'white';
            if (colorAssignments.has(id)) return colorAssignments.get(id);

            const seed = hashId(String(id));
            //Xorshift PRNG based on seed
            let x = seed || 1;
            const rand = () => {
                x ^= x << 13; x ^= x >>> 17; x ^= x << 5;
                return (x >>> 0) / 4294967295;
            };

            let hue = rand() * 360;             //full hue wheel
            let sat = 55 + rand() * 30;         //55-85%
            let light = 65 + rand() * 15;       //65-80% (light enough for dark text)

            //Avoid exact duplicates/near-duplicates within this session by nudging hue and lightness
            const golden = 137.508; //golden angle
            let color = `hsl(${hue.toFixed(3)}, ${sat.toFixed(2)}%, ${light.toFixed(2)}%)`;
            let tries = 0;
            const bucket = () => Math.round(hue * 10) / 10; //0.1° buckets
            while ((usedColors.has(color) || usedHueBuckets.has(bucket())) && tries < 48) {
                hue = (hue + golden) % 360;
                light = Math.min(82, light + 1.2);
                sat = Math.min(85, sat + 0.8);
                color = `hsl(${hue.toFixed(3)}, ${sat.toFixed(2)}%, ${light.toFixed(2)}%)`;
                tries++;
            }
            usedColors.add(color);
            usedHueBuckets.add(bucket());
            colorAssignments.set(id, color);
            return color;
        }

        //--- MENU TOGGLE ---
        function toggleMenu() {
            const menu = document.getElementById('main-menu');
            const overlay = document.getElementById('sidebar-overlay');
            menu.classList.toggle('active');
            overlay.classList.toggle('active');
        }

        //--- RENDERING ---
        function renderGrid() {
            const tbody = document.querySelector('#schedule-table tbody');
            tbody.innerHTML = '';

            STATIONS.forEach((station, r) => {
                const tr = document.createElement('tr');

                const th = document.createElement('td');
                th.className = 'station-cell';
                th.textContent = station;
                tr.appendChild(th);

                scheduleData[station].forEach((userId, c) => {
                    const td = document.createElement('td');
                    td.className = 'data-cell';
                    td.dataset.coord = `${r}|${c}`;

                    if (userId) {
                        td.classList.add('assigned');
                        const member = memberById[userId];
                        const displayName = member ? member.name : "Unknown";
                        const colorKey = member ? member.id : userId;
                        td.style.backgroundColor = getVolunteerColor(colorKey);

                        const userHandle = member ? `@${member.user}` : '';
                        const safeDisplayName = escapeHtml(displayName);
                        const safeUserHandle = escapeHtml(userHandle);

                        td.innerHTML = `
                    <span class="cell-name">${safeDisplayName}</span>
                    ${safeUserHandle ? `<span class="cell-user">${safeUserHandle}</span>` : ''}
                `;
                    } else {
                        td.innerHTML = '';
                    }

                    if (selectedCells.has(`${r}|${c}`)) {
                        td.classList.add('selected');
                    }

                    td.onmousedown = (e) => handleMouseDown(e, r, c);
                    td.onmouseover = (e) => handleMouseOver(e, r, c);

                    tr.appendChild(td);
                });
                tbody.appendChild(tr);
            });
        }

        function updateVisualsOnly() {
            document.querySelectorAll('.data-cell').forEach(td => {
                const coord = td.dataset.coord;
                if (selectedCells.has(coord)) td.classList.add('selected');
                else td.classList.remove('selected');

                if (anchor && td.dataset.coord === `${anchor.r}|${anchor.c}`) {
                    td.classList.add('focus');
                } else {
                    td.classList.remove('focus');
                }
            });
        }

        //--- INTERACTIONS ---
        let isDragging = false;
        const saveBtn = document.getElementById('save-btn');
        let saveResetTimer = null;
        function triggerReturnAnimation() {
            if (!saveBtn) return;
            saveBtn.classList.add("returning");
            setTimeout(() => saveBtn.classList.remove("returning"), 1000);
        }

        function setSaveStatus(text, tone = "info") {
            if (!saveBtn) return;
            //Only surface warnings/errors briefly on the button; otherwise button states handle feedback.
            if (tone === "warn" || tone === "error") {
                if (saveResetTimer) {
                    clearTimeout(saveResetTimer);
                    saveResetTimer = null;
                }
                saveBtn.textContent = text || "Save";
                saveBtn.classList.remove("saving", "saved");
                saveBtn.disabled = false;
                saveResetTimer = setTimeout(() => setSaveButtonState("idle"), 1400);
            }
        }

        function setSaveButtonState(state) {
            if (!saveBtn) return;
            if (saveResetTimer) {
                clearTimeout(saveResetTimer);
                saveResetTimer = null;
            }
            saveBtn.classList.remove("returning");
            saveBtn.classList.remove("saving", "saved");
            if (state === "saving") {
                saveBtn.textContent = "Saving...";
                saveBtn.classList.add("saving");
                saveBtn.disabled = true;
            } else if (state === "saved") {
                saveBtn.textContent = "Saved";
                saveBtn.classList.add("saved");
                saveBtn.disabled = false;
                //Fade back to idle state
                saveResetTimer = setTimeout(() => {
                    saveBtn.textContent = "Save";
                    saveBtn.classList.remove("saved");
                    triggerReturnAnimation();
                }, 1600);
            } else {
                saveBtn.textContent = "Save";
                saveBtn.disabled = false;
                triggerReturnAnimation();
            }
        }

        //Timer storage for generic save buttons (indexed by button ID)
        const genericSaveTimers = {};

        function setGenericSaveButtonState(btnId, state, defaultLabel) {
            const btn = document.getElementById(btnId);
            if (!btn) return;

            //Clear any existing timer for this button
            if (genericSaveTimers[btnId]) {
                clearTimeout(genericSaveTimers[btnId]);
                genericSaveTimers[btnId] = null;
            }

            btn.classList.remove("saving", "saved");

            if (state === "saving") {
                btn.textContent = "Saving...";
                btn.classList.add("saving");
                btn.disabled = true;
            } else if (state === "saved") {
                btn.textContent = "Saved";
                btn.classList.add("saved");
                btn.disabled = false;
                //Fade back to default label after delay
                genericSaveTimers[btnId] = setTimeout(() => {
                    btn.textContent = defaultLabel;
                    btn.classList.remove("saved");
                }, 1600);
            } else if (state === "error") {
                btn.textContent = defaultLabel;
                btn.disabled = false;
            } else {
                btn.textContent = defaultLabel;
                btn.disabled = false;
            }
        }

        function handleMouseDown(e, r, c) {
            if (scheduleReadOnly) return;
            isDragging = true;
            const coord = `${r}|${c}`;

            if (e.shiftKey && anchor) {
                selectRange(anchor.r, anchor.c, r, c);
            } else if (e.ctrlKey || e.metaKey) {
                if (selectedCells.has(coord)) selectedCells.delete(coord);
                else selectedCells.add(coord);
                anchor = { r, c };
            } else {
                selectedCells.clear();
                selectedCells.add(coord);
                anchor = { r, c };
            }
            updateVisualsOnly();
        }

        function handleMouseOver(e, r, c) {
            if (scheduleReadOnly) return;
            if (isDragging && anchor) {
                selectedCells.clear();
                selectRange(anchor.r, anchor.c, r, c);
                updateVisualsOnly();
            }
        }

        function selectRange(r1, c1, r2, c2) {
            const rMin = Math.min(r1, r2);
            const rMax = Math.max(r1, r2);
            const cMin = Math.min(c1, c2);
            const cMax = Math.max(c1, c2);

            for (let i = rMin; i <= rMax; i++) {
                for (let j = cMin; j <= cMax; j++) {
                    selectedCells.add(`${i}|${j}`);
                }
            }
        }

        document.addEventListener('mouseup', () => isDragging = false);

        //--- SEARCH LOGIC & KEYBOARD NAV ---
        const searchInput = document.getElementById('member-search');
        const resultsBox = document.getElementById('search-results');
        const selectionBadge = document.getElementById('selection-display');
        let filteredMembers = [];

        searchInput.addEventListener('input', (e) => {
            if (scheduleReadOnly) { resultsBox.style.display = 'none'; return; }
            const q = e.target.value.toLowerCase();
            resultsBox.innerHTML = '';
            currentSearchIndex = -1;

            if (!q) { resultsBox.style.display = 'none'; return; }

            filteredMembers = members.filter(m =>
                m.name.toLowerCase().includes(q) ||
                m.user.toLowerCase().includes(q)
            );

            if (filteredMembers.length > 0) {
                resultsBox.style.display = 'block';
                filteredMembers.forEach((m, idx) => {
                    const div = document.createElement('div');
                    div.className = 'result-item';
                    div.dataset.index = idx;
                    div.innerHTML = `<span class="result-name">${escapeHtml(m.name)}</span> <span class="result-user">@${escapeHtml(m.user)}</span>`;
                    div.onmousedown = (ev) => {
                        ev.preventDefault();
                        setVolunteer(m);
                    };
                    resultsBox.appendChild(div);
                });
            } else {
                resultsBox.style.display = 'none';
            }
        });

        searchInput.addEventListener('keydown', (e) => {
            if (scheduleReadOnly) return;
            if (!filteredMembers.length) return;

            if (e.key === 'ArrowDown') {
                e.preventDefault();
                currentSearchIndex = Math.min(currentSearchIndex + 1, filteredMembers.length - 1);
                highlightResult();
            } else if (e.key === 'ArrowUp') {
                e.preventDefault();
                currentSearchIndex = Math.max(currentSearchIndex - 1, 0);
                highlightResult();
            } else if (e.key === 'Enter') {
                e.preventDefault();
                if (currentSearchIndex >= 0 && currentSearchIndex < filteredMembers.length) {
                    setVolunteer(filteredMembers[currentSearchIndex]);
                } else {
                    e.target.blur();
                }
            }
        });

        function highlightResult() {
            const items = resultsBox.querySelectorAll('.result-item');
            items.forEach(item => item.classList.remove('active'));
            if (currentSearchIndex >= 0 && items[currentSearchIndex]) {
                const activeItem = items[currentSearchIndex];
                activeItem.classList.add('active');
                activeItem.scrollIntoView({ block: 'nearest' });
            }
        }

        function setVolunteer(m) {
            if (scheduleReadOnly) return;
            currentVolunteer = m;
            selectionBadge.className = 'current-selection';
            selectionBadge.style.backgroundColor = getVolunteerColor(m.id || m.name);
            selectionBadge.style.color = '#2b3326';
            selectionBadge.textContent = m.name;

            searchInput.value = '';
            resultsBox.style.display = 'none';
            currentSearchIndex = -1;
            filteredMembers = [];
            searchInput.blur();
        }

        //--- KEYBOARD (Grid Actions) ---
        document.addEventListener('keydown', (e) => {
            if (activeView !== 'schedule') return;

            const target = e.target;
            if (target && target === searchInput) {
                if (e.key === 'Escape') {
                    searchInput.blur();
                    resultsBox.style.display = 'none';
                }
                return;
            }

            const tagName = target && target.tagName ? String(target.tagName).toUpperCase() : '';
            if (tagName === 'INPUT' || tagName === 'TEXTAREA' || tagName === 'SELECT' || Boolean(target && target.isContentEditable)) {
                return;
            }

            if (scheduleReadOnly) return;

            if (e.key === 'Backspace' || e.key === 'Delete') {
                applyValue("");
            } else if (e.key === 'Enter') {
                if (currentVolunteer) {
                    applyValue(currentVolunteer.id);
                } else {
                    searchInput.focus();
                }
            } else if (e.key === 'Escape') {
                selectedCells.clear();
                updateVisualsOnly();
            } else if (typeof e.key === 'string' && e.key.startsWith('Arrow')) {
                if (STATIONS.length === 0) return;

                e.preventDefault();
                if (!anchor) anchor = { r: 0, c: 0 };

                let { r, c } = anchor;
                if (e.key === 'ArrowUp') r = Math.max(0, r - 1);
                if (e.key === 'ArrowDown') r = Math.min(STATIONS.length - 1, r + 1);
                if (e.key === 'ArrowLeft') c = Math.max(0, c - 1);
                if (e.key === 'ArrowRight') c = Math.min(6, c + 1);

                if (e.ctrlKey || e.metaKey) {
                    if (e.key === 'ArrowUp') r = 0;
                    if (e.key === 'ArrowDown') r = STATIONS.length - 1;
                    if (e.key === 'ArrowLeft') c = 0;
                    if (e.key === 'ArrowRight') c = 6;
                }

                anchor = { r, c };

                if (e.shiftKey) {
                    selectedCells.add(`${r}|${c}`);
                } else {
                    selectedCells.clear();
                    selectedCells.add(`${r}|${c}`);
                }

                const cell = document.querySelector(`.data-cell[data-coord="${r}|${c}"]`);
                cell?.scrollIntoView({ block: 'nearest', inline: 'nearest' });

                updateVisualsOnly();
            }
        });

        function applyValue(val) {
            if (activeView !== 'schedule') return;
            if (scheduleReadOnly) return;
            if (selectedCells.size === 0) return;

            let changed = false;
            selectedCells.forEach(coord => {
                const [r, c] = coord.split('|').map(Number);
                if (!Number.isInteger(r) || !Number.isInteger(c)) return;
                if (r < 0 || r >= STATIONS.length) return;
                const station = STATIONS[r];
                const row = station !== undefined ? scheduleData[station] : null;
                if (!Array.isArray(row) || c < 0 || c >= row.length) return;
                if (row[c] !== val) {
                    row[c] = val;
                    changed = true;
                }
            });
            if (changed) {
                renderGrid();
            }
        }

        async function saveSchedule() {
            if (scheduleReadOnly) return;
            setSaveStatus("Saving...");
            setSaveButtonState("saving");
            try {
                const endpoint = apiBase ? `${apiBase}/api/schedule/save` : '/api/schedule/save';
                const res = await fetch(endpoint, {
                    method: 'POST',
                    headers: authHeaders({ 'Content-Type': 'application/json' }),
                    credentials: "include",
                    body: JSON.stringify({
                        schedule: scheduleData,
                        effective_from: selectedWeek || weekStartIso(),
                        meta: { source: 'ui' }
                    })
                });
                if (!res.ok) throw new Error(await res.text());
                setSaveStatus("", "info");
                setSaveButtonState("saved");
                if (selectedWeek) {
                    availableWeeks = Array.from(new Set([weekStartIso(selectedWeek), ...availableWeeks])).sort().reverse();
                    renderWeekOptions();
                }
                storeScheduleVersion(selectedWeek || weekStartIso(), scheduleData);
                computeAllowedDates();
                renderCalendar();
                renderStationsForSelected();
            } catch (e) {
                console.error(e);
                setSaveStatus("Save failed", "error");
                setSaveButtonState("idle");
            }
        }

        //--- VIEW SWITCHING ---
        function getViewFromLocation() {
            const hashView = (window.location.hash || '').replace('#', '').toLowerCase();
            if (VIEWS.includes(hashView)) return hashView;
            const params = new URLSearchParams(window.location.search);
            const queryView = (params.get('view') || '').toLowerCase();
            if (VIEWS.includes(queryView)) return queryView;
            return null;
        }

        function isRestrictedView(view) {
            return view === 'checklist' || view === 'labeler';
        }

        function updateUrlForView(view) {
            const url = new URL(window.location.href);
            url.hash = view;
            history.replaceState(null, "", url);
        }

        function syncViewFromLocation(fallbackView = null) {
            const locationView = getViewFromLocation();
            const nextView = locationView || (VIEWS.includes(fallbackView) ? fallbackView : null) || 'schedule';
            const shouldRestoreMissingUrl = !locationView && VIEWS.includes(fallbackView) && fallbackView !== 'schedule';
            return setView(nextView, { skipUrlUpdate: !shouldRestoreMissingUrl });
        }

        function highlightMenu(view) {
            document.querySelectorAll('.menu-item[data-view]').forEach(link => {
                link.classList.toggle('active', link.dataset.view === view);
            });
        }

        function setView(view, opts = {}) {
            const nextView = VIEWS.includes(view) ? view : 'schedule';
            const canLabeler = !!(authState.permissions?.is_officer || authState.permissions?.can_label_photos);
            if (nextView === 'checklist' && !(authState.permissions?.is_officer)) {
                //Non-officers are not allowed; redirect to schedule
                updateUrlForView('schedule');
                return setView('schedule', { skipUrlUpdate: true });
            }
            if (nextView === 'labeler' && !canLabeler) {
                //Non-labelers are not allowed; redirect to schedule
                updateUrlForView('schedule');
                return setView('schedule', { skipUrlUpdate: true });
            }
            if (activeView === 'labeler' && nextView !== 'labeler') {
                labelerLoadGeneration += 1;
                if (typeof window.teardownLabeler === 'function') {
                    window.teardownLabeler();
                }
            }
            activeView = nextView;
            document.getElementById('sheet-container').style.display = nextView === 'schedule' ? 'flex' : 'none';
            document.getElementById('sub-container').style.display = nextView === 'sub' ? 'flex' : 'none';
            document.getElementById('claim-container').style.display = nextView === 'claim' ? 'flex' : 'none';
            document.getElementById('checklist-container').style.display = nextView === 'checklist' ? 'flex' : 'none';
            document.getElementById('labeler-container').style.display = nextView === 'labeler' ? 'flex' : 'none';
            highlightMenu(nextView);
            if (!opts.skipUrlUpdate) updateUrlForView(nextView);
            const viewTitles = { schedule: "Feeding Schedule", sub: "Request a Substitute", claim: "Substitute Requests", checklist: "Feeding Settings", labeler: "Image Labeler" };
            document.title = `${viewTitles[nextView] || "TomCat"} | Campus Cat Coalition`;
            updateStickyHeights();
            applyZoom();
            if (nextView === 'labeler') {
                openLabelerView();
                return Promise.resolve();
            }
            if (authState.user && !opts.skipDataLoad) {
                return ensureViewData(nextView);
            }
            return Promise.resolve();
        }

        //--- SUB REQUEST FORM ---
        function updateSubUserOptions() {
            const scheduledIds = new Set();
            const rosters = scheduleVersions.length
                ? scheduleVersions.map(v => v.schedule)
                : [scheduleData];
            rosters.forEach(schedule => {
                Object.values(schedule || {}).forEach(row => {
                    (row || []).forEach(uid => {
                        if (uid !== undefined && uid !== null && uid !== '') scheduledIds.add(String(uid));
                    });
                });
            });
            allowedSubMembers = members.filter(m => m.id && scheduledIds.has(String(m.id)));
        }

        function ensureOwnSubUserSelected() {
            if (!authState.user || authState.permissions.is_officer) return;

            const alreadySelected = subSelectedUser && String(subSelectedUser.id) === String(authState.user.id);
            if (alreadySelected) {
                computeAllowedDates();
                renderCalendar();
                renderStationsForSelected();
                return;
            }

            const match = (members || []).find(m => String(m.id) === String(authState.user.id));
            const fallbackName = authState.user.global_name || authState.user.username || "Me";
            const fallbackUser = authState.user.username || authState.user.global_name || "";
            setSubUser(match || { id: String(authState.user.id), name: fallbackName, user: fallbackUser });
        }

        function ensureOwnClaimUser() {
            if (!authState.user || authState.permissions.is_officer) return;

            const alreadySelected = claimUser && idsMatch(claimUser.id, authState.user.id);
            if (alreadySelected) return;

            const match = (members || []).find(m => idsMatch(m.id, authState.user.id));
            const fallbackName = authState.user.global_name || authState.user.username || "Me";
            const fallbackUser = authState.user.username || authState.user.global_name || "";
            setClaimUser(match || { id: String(authState.user.id), name: fallbackName, user: fallbackUser });
        }

        const subUserInput = document.getElementById('sub-user');
        const subUserResults = document.getElementById('sub-user-results');
        let subFilteredMembers = [];
        let subSearchIndex = -1;

        subUserInput?.addEventListener('input', (e) => {
            const q = e.target.value.toLowerCase();
            subUserResults.innerHTML = '';
            subSearchIndex = -1;
            if (!q) { subUserResults.style.display = 'none'; return; }
            subFilteredMembers = (allowedSubMembers || []).filter(m =>
                m.name.toLowerCase().includes(q) || m.user.toLowerCase().includes(q)
            );
            if (subFilteredMembers.length) {
                subUserResults.style.display = 'block';
                subFilteredMembers.forEach((m, idx) => {
                    const div = document.createElement('div');
                    div.className = 'result-item';
                    div.dataset.index = idx;
                    div.innerHTML = `<span class="result-name">${escapeHtml(m.name)}</span> <span class="result-user">@${escapeHtml(m.user)}</span>`;
                    div.onmousedown = (ev) => { ev.preventDefault(); setSubUser(m); };
                    subUserResults.appendChild(div);
                });
            } else {
                subUserResults.style.display = 'none';
            }
        });

        //Close calendar when clicking outside
        document.addEventListener('click', (e) => {
            const panel = document.getElementById('date-panel');
            const btn = document.querySelector('.date-btn');
            if (!panel || !btn) return;
            if (!panel.contains(e.target) && !btn.contains(e.target)) {
                panel.style.display = 'none';
            }
        });

        function setSubUser(m) {
            subSelectedUser = m;
            subUserInput.value = m.name;
            subUserResults.style.display = 'none';
            selectedDates = new Set();
            selectedStationsByDate = {};
            updateDateButtonLabel();
            setDateWarning('');
            computeAllowedDates();
            renderCalendar();
            renderStationsForSelected();
        }

        //Claim user search (due members)
        const claimUserInput = document.getElementById('claim-user');
        const claimUserResults = document.getElementById('claim-user-results');
        let claimFiltered = [];
        let claimSearchIndex = -1;

        claimUserInput?.addEventListener('focus', () => {
            if (authState.user && !viewLoadState.membersLoaded) {
                ensureMembersLoaded();
            }
        });

        claimUserInput?.addEventListener('input', (e) => {
            const q = e.target.value.toLowerCase();
            claimUserResults.innerHTML = '';
            claimSearchIndex = -1;
            if (!q) { claimUserResults.style.display = 'none'; return; }
            claimFiltered = members.filter(m => m.name.toLowerCase().includes(q) || m.user.toLowerCase().includes(q));
            if (claimFiltered.length) {
                claimUserResults.style.display = 'block';
                claimFiltered.forEach((m, idx) => {
                    const div = document.createElement('div');
                    div.className = 'result-item';
                    div.dataset.index = idx;
                    div.innerHTML = `<span class="result-name">${escapeHtml(m.name)}</span> <span class="result-user">@${escapeHtml(m.user)}</span>`;
                    div.onmousedown = (ev) => { ev.preventDefault(); setClaimUser(m); };
                    claimUserResults.appendChild(div);
                });
            } else {
                claimUserResults.style.display = 'none';
            }
        });

        const checklistDateInput = document.getElementById('checklist-date');
        checklistDateInput?.addEventListener('change', (e) => {
            loadChecklist(e.target.value);
        });

        const stationEffectiveInput = document.getElementById('station-effective-date');
        stationEffectiveInput?.addEventListener('change', async (e) => {
            stationEffectiveDate = e.target.value ? weekStartIso(e.target.value) : weekStartIso();
            await ensureStationsLoaded(stationEffectiveDate, true);
        });

        function setClaimUser(m) {
            claimUser = m;
            claimUserInput.value = m.name;
            claimUserResults.style.display = 'none';
            const status = document.getElementById('claim-status');
            if (status) status.textContent = '';
        }

        //--- FEEDING CHECKLIST (Officer only) ---
        function initChecklistDefaultDate() {
            if (!authState.permissions?.is_officer) return;
            if (!checklistDate) {
                const today = new Date();
                checklistDate = today.toISOString().slice(0, 10);
                checklistCalendarMonth = new Date(today);
            }
            updateChecklistDateButton();
            loadChecklist(checklistDate);
        }

        function renderChecklistStations() {
            const wrap = document.getElementById('checklist-stations');
            const status = document.getElementById('checklist-load-status');
            if (!wrap) return;
            wrap.innerHTML = '';
            if (!checklistDate) {
                if (status) status.textContent = "Pick a date.";
                return;
            }
            if (status) status.textContent = "";
            checklistStations.forEach(st => {
                const label = document.createElement('label');
                const safeStation = escapeHtml(st);
                label.innerHTML = `<input type="checkbox" value="${safeStation}"> ${safeStation}`;
                const input = label.querySelector('input');
                input.checked = !!checklistStatus[st];
                input.onchange = (e) => {
                    checklistStatus[st] = !!e.target.checked;
                };
                wrap.appendChild(label);
            });
        }

        async function loadChecklist(dateIso) {
            const warn = document.getElementById('checklist-load-status');
            checklistDate = dateIso || null;
            checklistStatus = {};
            renderChecklistStations();
            if (!dateIso) {
                if (warn) warn.textContent = "Pick a date.";
                return;
            }
            if (warn) warn.textContent = "Loading...";
            try {
                const params = new URLSearchParams({ from: dateIso, to: dateIso });
                const endpoint = apiBase ? `${apiBase}/api/feeding/checklist?${params}` : `/api/feeding/checklist?${params}`;
                const res = await fetch(endpoint, { credentials: "include" });
                if (!res.ok) throw new Error(await res.text());
                const data = await res.json();
                checklistStations = (data.stations && data.stations.length) ? data.stations : STATIONS.slice();
                checklistStatus = (data.days && data.days[dateIso]) ? data.days[dateIso] : {};
                renderChecklistStations();
                if (warn) warn.textContent = "";
            } catch (e) {
                if (warn) warn.textContent = "Load failed";
            }
        }

        async function saveChecklist() {
            const statusEl = document.getElementById('checklist-save-status');
            if (!authState.permissions?.is_officer) { if (statusEl) statusEl.textContent = "Not allowed."; return; }
            if (!checklistDate) { if (statusEl) statusEl.textContent = "Pick a date first."; return; }
            if (statusEl) statusEl.textContent = "";
            setGenericSaveButtonState('save-checklist-btn', 'saving', 'Save Checklist');
            const payloadStatus = {};
            checklistStations.forEach(st => { payloadStatus[st] = !!checklistStatus[st]; });
            try {
                const endpoint = apiBase ? `${apiBase}/api/feeding/checklist` : `/api/feeding/checklist`;
                const res = await fetch(endpoint, {
                    method: 'POST',
                    headers: authHeaders({ 'Content-Type': 'application/json' }),
                    credentials: "include",
                    body: JSON.stringify({
                        date: checklistDate,
                        status: payloadStatus
                    })
                });
                if (!res.ok) throw new Error(await res.text());
                const data = await res.json();
                if (data.days && data.days[checklistDate]) {
                    checklistStatus = data.days[checklistDate];
                }
                renderChecklistStations();
                setGenericSaveButtonState('save-checklist-btn', 'saved', 'Save Checklist');
            } catch (e) {
                setGenericSaveButtonState('save-checklist-btn', 'error', 'Save Checklist');
                if (statusEl) statusEl.textContent = "Save failed";
            }
        }

        function renderStationManager() {
            const wrap = document.getElementById('station-manager-list');
            const statusEl = document.getElementById('station-save-status');
            const dateInput = document.getElementById('station-effective-date');
            if (dateInput && !dateInput.value) {
                dateInput.value = stationEffectiveDate || selectedWeek || weekStartIso();
            }
            if (!wrap) return;
            wrap.innerHTML = '';
            if (!authState.permissions?.is_officer) {
                if (statusEl) statusEl.textContent = "Officers only.";
                return;
            }
            (stationDefinitions || []).forEach((row, idx) => {
                const div = document.createElement('div');
                div.className = 'station-row';
                div.dataset.index = idx;
                const safeStationName = escapeHtml(row.name || '');
                const safeAliases = escapeHtml((row.aliases || []).join(', '));
                div.innerHTML = `
            <input type="text" class="station-name" value="${safeStationName}" placeholder="Display name">
            <input type="text" class="station-aliases" value="${safeAliases}" placeholder="Aliases (comma separated)">
            <button type="button" class="remove-btn">Remove</button>
        `;
                const btn = div.querySelector('.remove-btn');
                btn.onclick = () => {
                    stationDefinitions.splice(idx, 1);
                    renderStationManager();
                };
                wrap.appendChild(div);
            });
        }

        function addStationRow() {
            if (!authState.permissions?.is_officer) return;
            stationDefinitions.push({ name: "", aliases: [] });
            renderStationManager();
        }

        async function saveStations() {
            const statusEl = document.getElementById('station-save-status');
            if (!authState.permissions?.is_officer) { if (statusEl) statusEl.textContent = "Not allowed."; return; }
            const wrap = document.getElementById('station-manager-list');
            const rows = wrap ? Array.from(wrap.querySelectorAll('.station-row')) : [];
            const payload = [];
            rows.forEach(row => {
                const name = row.querySelector('.station-name')?.value?.trim() || "";
                const aliasesStr = row.querySelector('.station-aliases')?.value || "";
                const aliases = aliasesStr.split(',').map(a => a.trim()).filter(a => a);
                if (name) payload.push({ name, aliases });
            });
            const effective = stationEffectiveDate || weekStartIso();
            if (statusEl) statusEl.textContent = "";
            setGenericSaveButtonState('save-stations-btn', 'saving', 'Save Stations');
            try {
                const endpoint = apiBase ? `${apiBase}/api/stations` : '/api/stations';
                const res = await fetch(endpoint, {
                    method: 'POST',
                    headers: authHeaders({ 'Content-Type': 'application/json' }),
                    credentials: "include",
                    body: JSON.stringify({ stations: payload, effective_from: effective })
                });
                if (!res.ok) throw new Error(await res.text());
                const data = await res.json();
                stationDefinitions = data.stations || [];
                if (Array.isArray(data.versions)) {
                    stationVersions = data.versions;
                    renderStationWeekOptions();
                }
                STATIONS = stationDefinitions.map(s => s.name).filter(Boolean);
                checklistStations = STATIONS.slice();
                scheduleData = normalizeSchedule(scheduleData);
                if (viewLoadState.scheduleLoaded) {
                    renderGrid();
                    viewLoadState.gridRendered = true;
                } else {
                    viewLoadState.gridRendered = false;
                }
                renderStationManager();
                updateSubUserOptions();
                computeAllowedDates();
                renderCalendar();
                renderStationsForSelected();
                updateDateButtonLabel();
                setGenericSaveButtonState('save-stations-btn', 'saved', 'Save Stations');
            } catch (e) {
                setGenericSaveButtonState('save-stations-btn', 'error', 'Save Stations');
                if (statusEl) statusEl.textContent = "Save failed";
            }
        }

        function applyScheduleAccess(isOfficer, canEditSchedule) {
            scheduleReadOnly = !isOfficer;

            const legend = document.querySelector('.controls-legend');
            if (legend) legend.style.display = scheduleReadOnly ? 'none' : 'flex';
            const sheetWrapper = document.getElementById('sheet-container');
            if (sheetWrapper) sheetWrapper.classList.toggle('read-only', scheduleReadOnly);

            if (scheduleReadOnly) {
                currentVolunteer = null;
                selectedCells.clear();
                anchor = null;
                if (searchInput) {
                    searchInput.value = '';
                    searchInput.disabled = true;
                }
                if (resultsBox) resultsBox.style.display = 'none';
                if (selectionBadge) {
                    selectionBadge.className = 'current-selection empty';
                    selectionBadge.textContent = 'Read-only view';
                    selectionBadge.style.backgroundColor = '';
                    selectionBadge.style.color = '';
                }
            } else {
                if (searchInput) searchInput.disabled = false;
                if (selectionBadge) {
                    selectionBadge.className = 'current-selection empty';
                    selectionBadge.textContent = 'Select User';
                    selectionBadge.style.backgroundColor = '';
                    selectionBadge.style.color = '';
                }
            }

            const saveBtnEl = document.getElementById('save-btn');
            if (saveBtnEl) {
                const showSave = isOfficer && canEditSchedule;
                saveBtnEl.style.display = showSave ? 'block' : 'none';
                saveBtnEl.disabled = !showSave;
            }

            updateVisualsOnly();
            updateStickyHeights();
        }

        function computeAllowedDates() {
            allowedDates = [];
            if (!subSelectedUser) return;
            const today = new Date();
            today.setHours(0, 0, 0, 0);
            const horizon = 180; //days ahead
            for (let i = 0; i < horizon; i++) {
                const d = new Date(today);
                d.setDate(today.getDate() + i);
                const iso = d.toISOString().slice(0, 10);
                const hasSlot = stationsForDate(iso, subSelectedUser.id).length > 0;
                if (hasSlot) allowedDates.push(iso);
            }

            //Drop any selections that are no longer valid
            const stillValid = new Set();
            selectedDates.forEach(d => {
                if (allowedDates.includes(d)) stillValid.add(d);
            });
            selectedDates = stillValid;
            Object.keys(selectedStationsByDate).forEach(d => {
                if (!selectedDates.has(d)) delete selectedStationsByDate[d];
            });
            updateDateButtonLabel();
        }

        function updateDateButtonLabel() {
            const btn = document.querySelector('.date-btn');
            if (!btn) return;
            const count = selectedDates.size;
            if (count === 0) {
                btn.textContent = "Select";
                return;
            }
            if (count === 1) {
                const only = Array.from(selectedDates)[0];
                const dt = parseISODateLocal(only) || new Date(only);
                const weekday = dt.toLocaleDateString(undefined, { weekday: 'long', month: 'numeric', day: 'numeric', year: 'numeric' });
                btn.textContent = `Selected ${weekday}`;
                return;
            }
            btn.textContent = `${count} dates selected`;
        }

        function toggleCalendar() {
            const panel = document.getElementById('date-panel');
            if (!panel) return;
            const visible = panel.style.display === 'block';
            panel.style.display = visible ? 'none' : 'block';
            if (!visible) renderCalendar();
        }

        function shiftMonth(delta) {
            const minMonth = new Date();
            minMonth.setDate(1);
            const next = new Date(calendarMonth);
            next.setMonth(calendarMonth.getMonth() + delta, 1);
            if (next < minMonth) return;
            calendarMonth = next;
            renderCalendar();
        }

        function renderCalendar() {
            const grid = document.getElementById('cal-grid');
            const label = document.getElementById('cal-label');
            if (!grid || !label) return;
            grid.innerHTML = '';
            const year = calendarMonth.getFullYear();
            const month = calendarMonth.getMonth();
            const firstDay = new Date(year, month, 1);
            const startDow = firstDay.getDay(); //0=Sun
            const daysInMonth = new Date(year, month + 1, 0).getDate();
            label.textContent = firstDay.toLocaleDateString(undefined, { month: 'long', year: 'numeric' });

            //Weekday headers
            const weekdays = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];
            weekdays.forEach(w => {
                const div = document.createElement('div');
                div.className = 'cal-cell cal-weekday';
                div.textContent = w;
                grid.appendChild(div);
            });

            for (let i = 0; i < startDow; i++) {
                const blank = document.createElement('div');
                blank.className = 'cal-cell';
                grid.appendChild(blank);
            }

            const today = new Date();
            today.setHours(0, 0, 0, 0);

            for (let day = 1; day <= daysInMonth; day++) {
                const d = new Date(year, month, day);
                const iso = d.toISOString().slice(0, 10);
                const cell = document.createElement('div');
                const isFuture = d >= today;
                const isAllowed = allowedDates.includes(iso) && isFuture;
                cell.className = 'cal-cell day ' + (isAllowed ? 'allowed' : 'disabled');
                if (selectedDates.has(iso)) cell.classList.add('selected');
                cell.textContent = day;
                if (isAllowed) {
                    cell.onclick = () => {
                        if (selectedDates.has(iso)) {
                            selectedDates.delete(iso);
                            delete selectedStationsByDate[iso];
                        } else {
                            selectedDates.add(iso);
                            const stations = stationsForDate(iso, subSelectedUser?.id);
                            if (stations.length) {
                                selectedStationsByDate[iso] = new Set(stations);
                            }
                        }
                        updateDateButtonLabel();
                        renderCalendar();
                        renderStationsForSelected();
                        setDateWarning('');
                    };
                }
                grid.appendChild(cell);
            }
        }

        function setDateWarning(msg) {
            const el = document.getElementById('date-warning');
            if (el) el.textContent = msg || '';
        }

        //--- CHECKLIST DATE CALENDAR ---
        let checklistCalendarMonth = new Date();

        function toggleChecklistCalendar() {
            const panel = document.getElementById('checklist-date-panel');
            if (!panel) return;
            const visible = panel.style.display === 'block';
            panel.style.display = visible ? 'none' : 'block';
            if (!visible) renderChecklistCalendar();
        }

        function shiftChecklistMonth(delta) {
            const next = new Date(checklistCalendarMonth);
            next.setMonth(checklistCalendarMonth.getMonth() + delta, 1);
            checklistCalendarMonth = next;
            renderChecklistCalendar();
        }

        function renderChecklistCalendar() {
            const grid = document.getElementById('checklist-cal-grid');
            const label = document.getElementById('checklist-cal-label');
            if (!grid || !label) return;

            const year = checklistCalendarMonth.getFullYear();
            const month = checklistCalendarMonth.getMonth();
            label.textContent = checklistCalendarMonth.toLocaleDateString(undefined, { month: 'long', year: 'numeric' });

            grid.innerHTML = '';
            //Day headers
            ['Su', 'Mo', 'Tu', 'We', 'Th', 'Fr', 'Sa'].forEach(d => {
                const cell = document.createElement('div');
                cell.className = 'cal-cell header';
                cell.textContent = d;
                grid.appendChild(cell);
            });

            const first = new Date(year, month, 1);
            const lastDay = new Date(year, month + 1, 0).getDate();
            const startDow = first.getDay();

            //Empty cells for days before month starts
            for (let i = 0; i < startDow; i++) {
                const cell = document.createElement('div');
                cell.className = 'cal-cell empty';
                grid.appendChild(cell);
            }

            const today = new Date();
            today.setHours(0, 0, 0, 0);

            //Day cells
            for (let day = 1; day <= lastDay; day++) {
                const d = new Date(year, month, day);
                const iso = d.toISOString().slice(0, 10);
                const cell = document.createElement('div');
                const isSelected = checklistDate === iso;
                cell.className = 'cal-cell day allowed' + (isSelected ? ' selected' : '');
                cell.textContent = day;
                cell.onclick = () => {
                    checklistDate = iso;
                    updateChecklistDateButton();
                    loadChecklist(iso);
                    document.getElementById('checklist-date-panel').style.display = 'none';
                };
                grid.appendChild(cell);
            }
        }

        function updateChecklistDateButton() {
            const btn = document.getElementById('checklist-date-btn');
            if (!btn) return;
            if (!checklistDate) {
                btn.textContent = 'Select';
                return;
            }
            const dt = parseISODateLocal(checklistDate) || new Date(checklistDate);
            const weekday = dt.toLocaleDateString(undefined, { weekday: 'long', month: 'numeric', day: 'numeric', year: 'numeric' });
            btn.textContent = weekday;
        }

        //Close checklist calendar when clicking outside
        document.addEventListener('click', (e) => {
            const panel = document.getElementById('checklist-date-panel');
            const btn = document.getElementById('checklist-date-btn');
            if (!panel || !btn) return;
            if (!panel.contains(e.target) && !btn.contains(e.target)) {
                panel.style.display = 'none';
            }
        });

        function renderStationsForSelected() {
            const wrap = document.getElementById('station-checklist');
            if (!wrap) return;
            wrap.innerHTML = '';
            if (!subSelectedUser) {
                setDateWarning("Select your account first.");
                return;
            }
            if (!selectedDates.size) {
                setDateWarning("Select one or more dates you're scheduled for.");
                return;
            }

            setDateWarning('');
            const sortedDates = Array.from(selectedDates).sort();
            sortedDates.forEach(dateIso => {
                const stations = stationsForDate(dateIso, subSelectedUser.id);
                if (!stations.length) return;

                //Normalize stored selections to a Set for this date
                const saved = selectedStationsByDate[dateIso];
                const selectionSet = saved instanceof Set ? saved : new Set(saved || []);
                selectedStationsByDate[dateIso] = selectionSet;

                const block = document.createElement('div');
                block.className = 'date-block';

                const heading = document.createElement('div');
                heading.className = 'date-label';
                const labelDate = parseISODateLocal(dateIso) || new Date(dateIso);
                heading.textContent = labelDate.toLocaleDateString(undefined, { weekday: 'long', month: 'numeric', day: 'numeric', year: 'numeric' });
                block.appendChild(heading);

                const list = document.createElement('div');
                list.className = 'date-station-list checklist';

                stations.forEach(st => {
                    const id = `station-${dateIso}-${st.replace(/\s+/g, '-')}`;
                    const label = document.createElement('label');
                    const safeStation = escapeHtml(st);
                    const safeId = escapeHtml(id);
                    label.innerHTML = `<input type="checkbox" value="${safeStation}" id="${safeId}"> ${safeStation}`;
                    const input = label.querySelector('input');
                    input.checked = selectionSet.has(st);
                    input.onchange = (e) => {
                        if (e.target.checked) selectionSet.add(st);
                        else selectionSet.delete(st);
                    };
                    list.appendChild(label);
                });

                block.appendChild(list);
                wrap.appendChild(block);
            });

            if (!wrap.children.length) {
                setDateWarning("No stations available on the selected dates.");
            }
        }

        async function submitSubRequest() {
            const status = document.getElementById('sub-status');
            if (!subSelectedUser) { if (status) status.textContent = "Select your account."; return; }
            if (!selectedDates.size) { if (status) status.textContent = "Select at least one date."; return; }

            const requests = [];
            Array.from(selectedDates).sort().forEach(dateIso => {
                const selections = selectedStationsByDate[dateIso] instanceof Set
                    ? Array.from(selectedStationsByDate[dateIso])
                    : Array.from(new Set(selectedStationsByDate[dateIso] || []));
                if (selections.length) {
                    requests.push({ date: dateIso, stations: selections });
                }
            });

            if (!requests.length) { if (status) status.textContent = "Select at least one station."; return; }
            //A second click while the first is in flight used to file the same
            //request twice, and both copies could then be claimed.
            const submitBtn = document.getElementById('sub-submit-btn');
            if (submitBtn && submitBtn.disabled) return;
            if (submitBtn) submitBtn.disabled = true;
            status.textContent = "Submitting...";
            try {
                const endpoint = apiBase ? `${apiBase}/api/subrequest` : '/api/subrequest';
                const res = await fetch(endpoint, {
                    method: 'POST',
                    headers: authHeaders({ 'Content-Type': 'application/json' }),
                    credentials: "include",
                    body: JSON.stringify({
                        user_id: subSelectedUser.id,
                        user_name: subSelectedUser.name,
                        requests
                    })
                });
                if (res.status === 409) { status.textContent = await res.text(); return; }
                if (!res.ok) throw new Error(await res.text());
                const result = await res.json().catch(() => ({}));
                const skipped = Array.isArray(result.skipped) ? result.skipped.length : 0;
                status.textContent = skipped
                    ? "Submitted (some shifts were already requested and were skipped)"
                    : "Submitted";
                await ensureUpcomingSubsLoaded(true);
                selectedDates = new Set();
                selectedStationsByDate = {};
                updateDateButtonLabel();
                renderCalendar();
                renderStationsForSelected();
                setDateWarning('');
                setRequestTab('available', { skipLoad: true });
            } catch (e) {
                status.textContent = "Submit failed";
            } finally {
                if (submitBtn) submitBtn.disabled = false;
            }
        }

        async function submitClaim() {
            const status = document.getElementById('claim-status');
            if (!claimUser) { if (status) status.textContent = "Select your account."; return; }
            const picks = Array.from(document.querySelectorAll('#open-requests-list input:checked')).map(i => JSON.parse(i.value));
            if (!picks.length) { if (status) status.textContent = "Select at least one request."; return; }
            status.textContent = "Submitting...";
            try {
                const endpoint = apiBase ? `${apiBase}/api/subs/claim` : '/api/subs/claim';
                const res = await fetch(endpoint, {
                    method: 'POST',
                    headers: authHeaders({ 'Content-Type': 'application/json' }),
                    credentials: "include",
                    body: JSON.stringify({
                        user_id: String(claimUser.id || ""),
                        picks: picks.map(p => ({
                            id: p.id,
                            station: p.station,
                            date: p.date,
                            requester_id: p.requester_id ? String(p.requester_id) : "",
                            requester_name: p.requester_name
                        }))
                    })
                });
                //Somebody else got there first: say so, and refresh the list so
                //the shift they took stops showing as open.
                if (res.status === 409) {
                    status.textContent = await res.text();
                    await ensureUpcomingSubsLoaded(true);
                    return;
                }
                if (!res.ok) throw new Error(await res.text());
                status.textContent = "Submitted";
                await ensureUpcomingSubsLoaded(true);
            } catch (e) {
                if (status) status.textContent = "Submit failed";
            }
        }

        //--- ZOOM ---
        function adjustZoom(delta) {
            zoomLevel = Math.max(0.5, Math.min(1.5, zoomLevel + delta));
            applyZoom();
        }

        function resetZoom() {
            const workspace = document.getElementById('workspace');
            const containerW = workspace ? workspace.clientWidth : window.innerWidth;

            let contentW = 960;

            if (activeView === 'schedule') {
                const table = document.getElementById('schedule-table');
                contentW = table ? table.offsetWidth : contentW;
            } else {
                const targetId = activeView === 'sub' ? 'sub-container' : 'claim-container';
                const target = document.getElementById(targetId);
                contentW = target ? target.scrollWidth : contentW;
            }

            zoomLevel = (containerW - 60) / contentW;
            zoomLevel = Math.max(0.5, Math.min(1.0, zoomLevel));
            applyZoom();
        }

        function applyZoom() {
            document.getElementById('zoom-display').textContent = Math.round(zoomLevel * 100) + '%';
            document.documentElement.style.setProperty('--zoom', zoomLevel.toFixed(3));

            updateStickyHeights();
            syncLegendZoom();
        }

        const initialView = getViewFromLocation() || 'schedule';
        pendingAuthView = initialView;
        if (!isRestrictedView(initialView)) {
            setView(initialView, { skipUrlUpdate: true });
        }
        window.addEventListener('hashchange', () => {
            const hashView = getViewFromLocation();
            if (!hashView) return;
            pendingAuthView = hashView;
            if (isRestrictedView(hashView) && !authState.user) return;
            if (hashView !== activeView) {
                setView(hashView, { skipUrlUpdate: true });
            }
        });

    