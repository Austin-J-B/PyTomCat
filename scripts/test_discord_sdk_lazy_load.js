'use strict';

const fs = require('fs');
const path = require('path');

const root = path.resolve(__dirname, '..');
const source = ['index.html', 'app.js', 'app-auth.js'].map(file => fs.readFileSync(path.join(root, file), 'utf8')).join('\n');

function check(condition, message) {
    if (!condition) throw new Error(message);
}

// Static checks: no unconditional top-level SDK import or startup wait gate
check(
    !source.includes('<script type="module">'),
    'index.html must not contain an unconditional top-level module script for the Discord SDK'
);
check(
    !source.includes('discord-sdk-ready'),
    'index.html must not wait on a discord-sdk-ready event'
);
check(
    !source.includes('if (window.Discord) {\n            initAuth();'),
    'index.html must not gate initAuth() on window.Discord'
);
check(
    source.trimEnd().endsWith('initAuth();'),
    'index.html must invoke initAuth() directly at startup'
);
check(
    source.includes('const isEmbedded = urlParams.has("frame_id") || urlParams.has("instance_id");'),
    'index.html must keep synchronous embedded Activity detection via frame_id / instance_id'
);

// Extract loadDiscordSdk from index.html and test its runtime behavior
const start = source.indexOf('const DISCORD_SDK_URL = ');
const end = source.indexOf('async function initAuth()');
check(start > 0 && end > start, 'loadDiscordSdk helper is missing from index.html');

function createLoaderHarness(initialWindow = {}) {
    const windowObj = { ...initialWindow };
    const factory = new Function('window', `
        ${source.slice(start, end)}
        return { DISCORD_SDK_URL, DISCORD_SDK_TIMEOUT_MS, loadDiscordSdk };
    `);
    return { windowObj, ...factory(windowObj) };
}

async function runTests() {
    // 1. Successful dynamic import resolves DiscordSDK and caches window.Discord
    {
        const { windowObj, DISCORD_SDK_URL, DISCORD_SDK_TIMEOUT_MS, loadDiscordSdk } = createLoaderHarness();
        check(
            DISCORD_SDK_URL === 'https://cdn.jsdelivr.net/npm/@discord/embedded-app-sdk@1.1.1/+esm',
            'unexpected DISCORD_SDK_URL'
        );
        check(DISCORD_SDK_TIMEOUT_MS === 5000, 'timeout default should be 5000 ms');

        class FakeDiscordSDK {}
        let importedUrl = null;
        const result = await loadDiscordSdk(200, async (url) => {
            importedUrl = url;
            return { DiscordSDK: FakeDiscordSDK };
        });
        check(importedUrl === DISCORD_SDK_URL, 'importer should receive DISCORD_SDK_URL');
        check(result === FakeDiscordSDK, 'loadDiscordSdk should return DiscordSDK constructor');
        check(windowObj.Discord && windowObj.Discord.DiscordSDK === FakeDiscordSDK, 'window.Discord should be cached');

        // Second call uses cached window.Discord without invoking importer again
        let secondImportCalled = false;
        const cached = await loadDiscordSdk(200, async () => {
            secondImportCalled = true;
            return {};
        });
        check(!secondImportCalled, 'cached DiscordSDK should not re-import');
        check(cached === FakeDiscordSDK, 'cached DiscordSDK should match');
    }

    // 2. Network/import failure rejects cleanly
    {
        const { loadDiscordSdk } = createLoaderHarness();
        let caught = null;
        try {
            await loadDiscordSdk(200, async () => {
                throw new Error('network blocked');
            });
        } catch (err) {
            caught = err;
        }
        check(caught && caught.message === 'network blocked', 'import failure should propagate');
    }

    // 3. Stalled import times out cleanly with DISCORD_SDK_TIMEOUT
    {
        const { loadDiscordSdk } = createLoaderHarness();
        let rejectLater;
        let caught = null;
        try {
            await loadDiscordSdk(30, () => new Promise((_, reject) => {
                rejectLater = reject;
            }));
        } catch (err) {
            caught = err;
        }
        check(caught && caught.code === 'DISCORD_SDK_TIMEOUT', 'stalled import should reject with DISCORD_SDK_TIMEOUT');
        // Rejecting the underlying import after timeout must not cause an unhandled rejection
        rejectLater(new Error('late failure'));
        await new Promise((r) => setTimeout(r, 10));
    }

    // 4. Module without DiscordSDK export fails cleanly
    {
        const { loadDiscordSdk } = createLoaderHarness();
        let caught = null;
        try {
            await loadDiscordSdk(200, async () => ({}));
        } catch (err) {
            caught = err;
        }
        check(caught !== null, 'missing DiscordSDK export should throw');
    }

    console.log('discord SDK lazy-load checks: all checks passed');
}

runTests().catch((err) => {
    console.error(err);
    process.exit(1);
});
