
        //--- CONFIGURATION ---
        const CLIENT_ID = "1341667150066225192";
        const DEFAULT_API = "";
        const STATE_STORAGE_KEY = 'tc_ui_oauth_nonce';
        const TRUSTED_API_ORIGINS = new Set([
            window.location.origin,
            "https://ui.catsofuta.org"
        ]);

        //Strip search/hash to ensure this matches Discord Portal exactly
        const REDIRECT_URI = window.location.origin + window.location.pathname;

        function rememberNonce(nonce) {
            oauthNonce = nonce;
            try {
                if (nonce) {
                    sessionStorage.setItem(STATE_STORAGE_KEY, nonce);
                } else {
                    sessionStorage.removeItem(STATE_STORAGE_KEY);
                }
            } catch (e) {
                console.warn('Unable to persist OAuth nonce', e);
            }
        }

        function readStoredNonce() {
            try {
                return sessionStorage.getItem(STATE_STORAGE_KEY);
            } catch (e) {
                return oauthNonce;
            }
        }

        function buildState() {
            const nonce = crypto.randomUUID();
            rememberNonce(nonce);
            return btoa(JSON.stringify({
                api: apiBase,
                nonce,
                view: getViewFromLocation() || activeView || 'schedule'
            }));
        }

        function parseState(stateStr) {
            try {
                return JSON.parse(atob(stateStr));
            } catch (e) {
                console.warn('Invalid state payload', e);
                return null;
            }
        }

        function normalizeApiBase(raw) {
            if (!raw) return DEFAULT_API;
            try {
                const parsed = new URL(raw, window.location.origin);
                const isLocalHttp = parsed.protocol === 'http:'
                    && ['localhost', '127.0.0.1', '[::1]'].includes(parsed.hostname);
                if (parsed.protocol !== 'https:' && !isLocalHttp) return DEFAULT_API;
                if (!TRUSTED_API_ORIGINS.has(parsed.origin)) return DEFAULT_API;
                return parsed.origin === window.location.origin ? DEFAULT_API : parsed.origin;
            } catch (e) {
                return DEFAULT_API;
            }
        }

        //--- AUTH FLOW ---
        const DISCORD_SDK_URL = "https://cdn.jsdelivr.net/npm/@discord/embedded-app-sdk@1.1.1/+esm";
        const DISCORD_SDK_TIMEOUT_MS = 5000;
        let discordSdk = null;

        async function loadDiscordSdk(timeoutMs = DISCORD_SDK_TIMEOUT_MS, importer = (url) => import(url)) {
            if (window.Discord && window.Discord.DiscordSDK) {
                return window.Discord.DiscordSDK;
            }
            let timeoutId = null;
            const importPromise = Promise.resolve().then(() => importer(DISCORD_SDK_URL));
            //Prevent unhandled rejection if the import fails after the timeout wins the race
            importPromise.catch(() => {});
            const timeoutPromise = new Promise((_, reject) => {
                timeoutId = setTimeout(() => {
                    const err = new Error("Discord SDK timed out. Check your connection and reload.");
                    err.code = "DISCORD_SDK_TIMEOUT";
                    reject(err);
                }, timeoutMs);
            });
            try {
                const mod = await Promise.race([importPromise, timeoutPromise]);
                if (!mod || !mod.DiscordSDK) {
                    throw new Error("Discord SDK module loaded without DiscordSDK export.");
                }
                window.Discord = { DiscordSDK: mod.DiscordSDK };
                return mod.DiscordSDK;
            } finally {
                if (timeoutId !== null) clearTimeout(timeoutId);
            }
        }

        async function initAuth() {
            const urlParams = new URLSearchParams(window.location.search);
            //FIX: Robustly detect Activity mode by checking for Discord's injected params
            const isEmbedded = urlParams.has("frame_id") || urlParams.has("instance_id");

            const code = urlParams.get('code');
            const state = urlParams.get('state');

            //Determine API Base
            let currentApi = urlParams.get('api');
            if (state) {
                const stateObj = parseState(state);
                const storedNonce = readStoredNonce();
                if (!stateObj || !stateObj.nonce || !storedNonce || stateObj.nonce !== storedNonce) {
                    console.error('State mismatch; aborting login');
                    alert('Login failed: security check did not pass. Please try again.');
                    showLoginButton();
                    return;
                }
                if (stateObj.api) currentApi = stateObj.api;
                if (VIEWS.includes((stateObj.view || '').toLowerCase())) {
                    pendingAuthView = String(stateObj.view).toLowerCase();
                }
            }

            //Set global apiBase
            apiBase = normalizeApiBase(currentApi).replace(/\/$/, '');
            console.log("Using Backend:", apiBase);
            console.log("Environment: ", isEmbedded ? "Discord Activity" : "Web Browser");

            //1. DISCORD ACTIVITY FLOW
            if (isEmbedded) {
                document.body.classList.add('is-activity');

                let DiscordSDK;
                try {
                    DiscordSDK = await loadDiscordSdk();
                } catch (e) {
                    console.error("Failed to load Discord SDK:", e);
                    const loadingEl = document.getElementById('loading');
                    if (loadingEl) {
                        const isTimeout = e && e.code === 'DISCORD_SDK_TIMEOUT';
                        const msg = isTimeout
                            ? "Error: Discord SDK timed out. Check your connection and reload."
                            : "Error: Failed to load Discord SDK. Check your connection and reload.";
                        loadingEl.innerHTML = `<div>${msg}</div>`;
                    }
                    return;
                }

                //Show the LEAVE button
                const leaveBtn = document.getElementById('leave-activity-btn');
                if (leaveBtn) leaveBtn.style.display = 'flex';

                try {
                    discordSdk = new DiscordSDK(CLIENT_ID);
                    await discordSdk.ready();

                    //Try "Silent" Auth first
                    const { code: activityCode } = await discordSdk.commands.authorize({
                        client_id: CLIENT_ID,
                        response_type: "code",
                        state: "",
                        prompt: "none",
                        scope: ["identify", "guilds.members.read"]
                    });

                    //If successful, swap code for token
                    await exchangeCode(activityCode, null);

                } catch (e) {
                    console.warn("Silent auth failed, showing manual activity login button", e);
                    //CRITICAL: Do NOT fall back to web flow. Show the SDK-compatible button.
                    showActivityLoginButton();
                }
                return;
            }

            //2. STANDARD WEB FLOW
            if (!code) {
                const resumed = await resumeSession();
                if (resumed) return;
            }

            if (code) {
                //Returning from Discord Login Redirect
                const cleanedUrl = new URL(window.location.href);
                cleanedUrl.searchParams.delete('code');
                cleanedUrl.searchParams.delete('state');

                if (apiBase !== DEFAULT_API.replace(/\/$/, '')) {
                    cleanedUrl.searchParams.set('api', apiBase);
                }
                window.history.replaceState({}, document.title, cleanedUrl.pathname + cleanedUrl.search + cleanedUrl.hash);

                await exchangeCode(code, REDIRECT_URI);
                return;
            }

            //Not logged in, not in activity -> Show Web Button
            showLoginButton();
        }

        async function finishAuthentication() {
            updateUIForUser();
            initAppShell(true);
            const viewLoadPromise = syncViewFromLocation(pendingAuthView);
            pendingAuthView = null;
            if (activeView === 'labeler') {
                const loading = document.getElementById('loading');
                if (loading) loading.style.display = 'none';
                return;
            }
            await viewLoadPromise;
            const loading = document.getElementById('loading');
            if (loading) loading.style.display = 'none';
        }

        async function resumeSession() {
            try {
                const endpoint = `${apiBase}/api/auth/session`;
                const res = await fetch(endpoint, {
                    method: "GET",
                    credentials: "include"
                });
                if (!res.ok) return false;
                const data = await res.json();
                authState.user = data.user;
                authState.permissions = data.permissions;
                authState.csrf = data.csrf_token || null;
                syncAuthGlobals();
                await finishAuthentication();
                return true;
            } catch (e) {
                console.warn('Session resume failed', e);
                return false;
            }
        }

        function authHeaders(extra = {}) {
            const headers = { ...extra };
            if (authState.csrf) {
                headers["X-CSRF-Token"] = authState.csrf;
            }
            return headers;
        }

        async function exchangeCode(code, redirectUri) {
            try {
                const body = { code };
                if (redirectUri) body.redirect_uri = redirectUri;

                const endpoint = `${apiBase}/api/auth/token`;

                const res = await fetch(endpoint, {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    credentials: "include",
                    body: JSON.stringify(body)
                });

                if (!res.ok) {
                    const errText = await res.text();
                    throw new Error(`Server error (${res.status}): ${errText}`);
                }

                const data = await res.json();
                authState.user = data.user;
                authState.permissions = data.permissions;
                authState.csrf = data.csrf_token || null;
                syncAuthGlobals();
                rememberNonce(null);

                await finishAuthentication();

            } catch (e) {
                console.error("Login Error:", e);
                alert("Login failed: " + (e && e.message ? e.message : e));
                //Show the correct button for the context
                if (discordSdk) showActivityLoginButton();
                else showLoginButton();
            }
        }

        //NEW: "Seamless" Leave Function
        async function leaveActivity() {
            if (!discordSdk) {
                alert("This only works inside Discord!");
                return;
            }

            //1. Tell backend to kick us from voice
            try {
                const endpoint = `${apiBase}/api/activity/leave`;
                await fetch(endpoint, {
                    method: 'POST',
                    credentials: "include",
                    headers: authHeaders()
                });
            } catch (e) {
                console.error("Failed to signal leave", e);
            }

            //2. Disconnect client-side
            discordSdk.commands.disconnect();
        }

        //NEW: Manual Button for Activities (Calls SDK, does not navigate)
        function showActivityLoginButton() {
            const loading = document.getElementById('loading');
            if (loading) loading.style.display = 'none';

            if (document.getElementById('web-login-overlay')) return;

            const div = document.createElement('div');
            div.id = 'web-login-overlay';
            div.style.cssText = "position:fixed; inset:0; background:var(--site-bg); display:flex; flex-direction:column; justify-content:center; align-items:center; z-index:9999; text-align:center;";

            div.innerHTML = `
            <h1 style="font-family:'Merriweather', serif; font-weight:900; font-size:2rem; margin: 0 0 20px 0; color:var(--site-text);">
                TomCat-VI
            </h1>
            <p style="margin-bottom: 20px; color: var(--site-text);">Authorize to access the schedule.</p>
            <button id="manual-auth-btn" style="
                background: #5865F2; color: white; border: none; padding: 12px 32px;
                border-radius: 4px; font-weight: 600; font-size: 1.1rem; cursor: pointer;
                box-shadow: 0 4px 15px rgba(114, 137, 218, 0.4);
                display: flex; align-items: center; gap: 12px;
            ">
                Authorize with Discord
            </button>
        `;
            document.body.appendChild(div);

            document.getElementById('manual-auth-btn').onclick = async () => {
                try {
                    //Using the SDK command, NOT a redirect
                    const { code } = await discordSdk.commands.authorize({
                        client_id: CLIENT_ID,
                        response_type: "code",
                        state: "",
                        prompt: "consent",
                        scope: ["identify", "guilds.members.read"]
                    });
                    await exchangeCode(code, null);
                } catch (e) {
                    alert("Auth failed: " + e.message);
                }
            };
        }

        function showLoginButton() {
            const loading = document.getElementById('loading');
            if (loading) loading.style.display = 'none';

            if (document.getElementById('web-login-overlay')) return;

            const stateStr = buildState();
            const loginUrl = `https://discord.com/oauth2/authorize?client_id=${CLIENT_ID}&response_type=code&redirect_uri=${encodeURIComponent(REDIRECT_URI)}&scope=identify+guilds.members.read&state=${stateStr}`;

            const div = document.createElement('div');
            div.id = 'web-login-overlay';
            div.style.cssText = "position:fixed; inset:0; background:var(--site-bg); display:flex; flex-direction:column; justify-content:center; align-items:center; z-index:9999; text-align:center; overflow-y:auto; padding:32px 0;";

            //Reuse the static #app-info block rather than restating it here, so
            //the description a Google reviewer reads cannot drift from the one
            //served to a crawler that never runs this script.
            const infoEl = document.getElementById('app-info');
            let infoHtml = '';
            if (infoEl) {
                const clone = infoEl.cloneNode(true);
                clone.removeAttribute('id');   //avoid a duplicate id in the DOM
                clone.className = 'app-info';
                const dupeHeading = clone.querySelector('h1');
                if (dupeHeading) dupeHeading.remove();  //overlay already shows the name
                infoHtml = clone.outerHTML;
            }

            div.innerHTML = `
            <h3 style="font-family:'Montserrat', sans-serif; font-weight:500; font-size:1rem; margin:0; color:var(--site-text); opacity:0.8; text-transform: uppercase; letter-spacing: 1px;">
                Campus Cat Coalition
            </h3>

            <h1 style="font-family:'Merriweather', serif; font-weight:900; font-size:3rem; margin: 10px 0 40px 0; color:var(--site-text);">
                TomCatBot
            </h1>

            <a href="${loginUrl}" style="
                background: #5865F2;
                color: white;
                padding: 12px 32px;
                border-radius: 4px;
                text-decoration: none;
                font-family: 'Montserrat', sans-serif;
                font-weight: 600;
                font-size: 1.1rem;
                box-shadow: 0 4px 15px rgba(114, 137, 218, 0.4);
                transition: transform 0.2s;
                display: flex;
                align-items: center;
                gap: 12px;
            ">
                <svg width="24" height="24" viewBox="0 0 24 24" fill="white" xmlns="http://www.w3.org/2000/svg">
                    <path d="M20.317 4.3698a19.7913 19.7913 0 00-4.8851-1.5152.0741.0741 0 00-.0785.0371c-.211.3753-.4447.8648-.6083 1.2495-1.8447-.2762-3.68-.2762-5.4868 0-.1636-.3933-.4058-.8742-.6177-1.2495a.077.077 0 00-.0785-.037 19.7363 19.7363 0 00-4.8852 1.515.0699.0699 0 00-.0321.0277C.5334 9.0458-.319 13.5799.0992 18.0578a.0824.0824 0 00.0312.0561c2.0528 1.5076 4.0413 2.4228 5.9929 3.0294a.0777.0777 0 00.0842-.0276c.4616-.6304.8731-1.2952 1.226-1.9942a.076.076 0 00-.0416-.1057c-.6528-.2476-1.2743-.5495-1.8722-.8923a.077.077 0 01-.0076-.1277c.1258-.0943.2517-.1923.3718-.2914a.0743.0743 0 01.0776-.0105c3.9278 1.7933 8.18 1.7933 12.0614 0a.0739.0739 0 01.0785.0095c.1202.099.246.1981.3728.2924a.077.077 0 01-.0066.1276 12.2986 12.2986 0 01-1.873.8914.0766.0766 0 00-.0407.1067c.3604.698.7719 1.3628 1.225 1.9932a.076.076 0 00.0842.0286c1.961-.6067 3.9495-1.5219 6.0023-3.0294a.077.077 0 00.0313-.0552c.5004-5.177-.8382-9.6739-3.5485-13.6604a.061.061 0 00-.0312-.0286zM8.02 15.3312c-1.1825 0-2.1569-1.0857-2.1569-2.419 0-1.3332.9555-2.4189 2.157-2.4189 1.2108 0 2.1757 1.0952 2.1568 2.419 0 1.3332-.946 2.419-2.1569 2.419zm7.9748 0c-1.1825 0-2.1569-1.0857-2.1569-2.419 0-1.3332.9554-2.4189 2.1569-2.4189 1.2108 0 2.1757 1.0952 2.1568 2.419 0 1.3332-.946 2.419-2.1568 2.419z"/>
                </svg>
                Log in with Discord
            </a>
            ${infoHtml}
        `;
            document.body.appendChild(div);
        }













        //... (Keep updateUIForUser, renderOpenSubs, and deleteRequest functions EXACTLY as they were in the previous step) ...
        //You MUST include them here for the script to work.

        //Paste updateUIForUser here...
        function updateUIForUser() {
            //Remove login overlay
            const overlay = document.getElementById('web-login-overlay');
            if (overlay) overlay.remove();

            //Define Line-Art Icons
            //1. Crown: Geometric, sharp lines to match Montserrat
            const ICON_CROWN = `
    <svg viewBox="0 0 24 24">
        <path d="M2 4l3 12h14l3-12-6 7-4-7-4 7-6-7z"></path>
    </svg>`;

            //2. User: Simple silhouette, matching stroke weight
            const ICON_USER = `
    <svg viewBox="0 0 24 24">
        <path d="M20 21v-2a4 4 0 0 0-4-4H8a4 4 0 0 0-4 4v2"></path>
        <circle cx="12" cy="7" r="4"></circle>
    </svg>`;

            const isOfficer = authState.permissions.is_officer;
            const canEditSchedule = !!authState.permissions.can_edit_schedule;
            const canLabelPhotos = !!authState.permissions.can_label_photos;

            //3. Camera: TomCat helper
            const ICON_CAMERA = `
    <svg viewBox="0 0 24 24">
        <path d="M4 7h4l2-2h4l2 2h4a2 2 0 0 1 2 2v9a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V9a2 2 0 0 1 2-2z"></path>
        <circle cx="12" cy="13" r="4"></circle>
    </svg>`;

            //1. Update Header Profile
            const pDisplay = document.getElementById('profile-display');
            const pIcon = document.getElementById('profile-icon');
            const pName = document.getElementById('profile-name');

            if (pDisplay) {
                pDisplay.style.display = 'flex';
                pName.textContent = authState.user.username;

                //Use innerHTML to inject SVG instead of textContent for emoji
                if (isOfficer) {
                    pIcon.innerHTML = ICON_CROWN;
                    pIcon.className = "profile-icon role-officer";
                    pDisplay.title = "Officer Account";
                } else if (canLabelPhotos) {
                    pIcon.innerHTML = ICON_CAMERA;
                    pIcon.className = "profile-icon role-labeler";
                    pDisplay.title = "TomCat Helper";
                } else {
                    pIcon.innerHTML = ICON_USER;
                    pIcon.className = "profile-icon role-user";
                    pDisplay.title = "Volunteer Account";
                }
            }

            //2b. Officer-only menu item for checklist
            const checklistLink = document.getElementById('menu-checklist');
            if (checklistLink) {
                checklistLink.style.display = isOfficer ? 'block' : 'none';
            }
            //2c. Officer-only menu item for labeler
            const labelerLink = document.getElementById('menu-labeler');
            if (labelerLink) {
                labelerLink.style.display = (isOfficer || canLabelPhotos) ? 'block' : 'none';
            }

            //2. Show/Hide Impersonation Controls
            const displayMode = isOfficer ? 'flex' : 'none';
            const subWrapper = document.getElementById('sub-user-wrapper');
            const claimWrapper = document.getElementById('claim-user-wrapper');

            if (subWrapper) subWrapper.style.display = displayMode;
            if (claimWrapper) claimWrapper.style.display = displayMode;

            //3. Schedule controls (officers only)
            applyScheduleAccess(isOfficer, canEditSchedule);
        }

        //Override renderOpenSubs to support Delete button
        window.renderOpenSubs = function () {
            const isPrev = requestTab === 'previous';
            const wrap = isPrev ? document.getElementById('prev-requests-list') : document.getElementById('open-requests-list');
            if (!wrap) return;
            wrap.innerHTML = '';

            const source = isPrev ? prevRequests : openRequests.filter(item => {
                if (!item.date) return false;
                const d = new Date(item.date);
                const today = new Date(); today.setHours(0, 0, 0, 0);
                d.setHours(0, 0, 0, 0);
                return d >= today;
            });

            if (!source.length) {
                wrap.textContent = "No requests.";
                return;
            }

            const grouped = {};
            source.forEach(item => {
                const date = item.date || 'Unknown date';
                grouped[date] = grouped[date] || [];
                grouped[date].push(item);
            });

            const dateKeys = Object.keys(grouped).sort((a, b) => {
                const da = new Date(a); const db = new Date(b);
                return requestTab === 'previous' ? db - da : da - db;
            });

            dateKeys.forEach(date => {
                grouped[date].forEach(item => {
                    const div = document.createElement('div');
                    div.className = 'open-item';

                    const meta = document.createElement('div');
                    meta.className = 'open-meta';
                    const dayStr = new Date(item.date).toLocaleDateString(undefined, { weekday: 'long', month: 'numeric', day: 'numeric', year: 'numeric' });
                    const requesterName = displayName(item.requester_id, item.requester_name);

                    const line = document.createElement('div');
                    line.innerHTML = `<strong>${escapeHtml(item.station)}</strong> on ${escapeHtml(dayStr)} for ${escapeHtml(requesterName)}`;
                    meta.appendChild(line);

                    const status = document.createElement('div');
                    status.className = 'open-status';

                    const badge = document.createElement('span');
                    const hasAssignee = !!item.assignee_id;
                    const assigneeName = displayName(item.assignee_id, item.assignee_name);

                    if (isPrev) {
                        if (hasAssignee) {
                            badge.className = 'status-badge status-grey';
                            badge.textContent = '✓';
                            status.textContent = `Fulfilled by ${assigneeName}`;
                        } else {
                            badge.className = 'status-badge status-grey';
                            badge.textContent = '✕';
                            status.textContent = "Expired";
                        }
                    } else {
                        if (hasAssignee) {
                            badge.className = 'status-badge status-green';
                            badge.textContent = '✓';
                            status.textContent = `Filled by ${assigneeName}`;
                        } else {
                            const checkbox = document.createElement('input');
                            checkbox.type = 'checkbox';
                            checkbox.value = JSON.stringify(item);
                            div.appendChild(checkbox);
                        }
                    }
                    div.appendChild(badge);
                    meta.appendChild(status);
                    div.appendChild(meta);

                    //Delete Logic
                    const isOfficer = authState.permissions.is_officer;

                    //Fix: Robust string comparison for delete permission
                    const reqId = String(item.requester_id || "");
                    const assId = String(item.assignee_id || "");
                    const myId = String(authState.user?.id || "");

                    const isOwner = (reqId === myId) || (assId === myId);

                    if (isOfficer || isOwner) {
                        const trash = document.createElement('button');
                        trash.className = 'trash-btn';
                        trash.innerHTML = '🗑'; //Simple trash can
                        trash.title = "Delete Request";
                        trash.onclick = (e) => {
                            e.preventDefault();
                            e.stopPropagation();
                            if (confirm(`Delete this request for ${item.station}?`)) {
                                deleteRequest(item.id, item.date);
                            }
                        };
                        div.appendChild(trash);
                    }

                    wrap.appendChild(div);
                });
                const sep = document.createElement('div');
                sep.className = 'open-day-sep';
                wrap.appendChild(sep);
            });
        };

        async function deleteRequest(id, date) {
            try {
                const endpoint = apiBase ? `${apiBase}/api/subrequest/delete` : '/api/subrequest/delete';
                const res = await fetch(endpoint, {
                    method: 'POST',
                    headers: authHeaders({ 'Content-Type': 'application/json' }),
                    credentials: "include",
                    body: JSON.stringify({ id, date })
                });
                if (res.ok) {
                    if (requestTab === 'previous') {
                        viewLoadState.upcomingSubsLoaded = false;
                        await ensurePastSubsLoaded(true);
                    } else {
                        viewLoadState.pastSubsLoaded = false;
                        await ensureUpcomingSubsLoaded(true);
                    }
                } else {
                    alert("Failed to delete: " + await res.text());
                }
            } catch (e) {
                console.error(e);
                alert("Error deleting request");
            }
        }

        initAuth();
    