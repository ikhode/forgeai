import assert from 'node:assert/strict';
import { readFileSync, existsSync, writeFileSync, readdirSync } from 'node:fs';
import { translations } from './i18n.js';
import { onRequest } from './functions/mcp-server/[[path]].js';

const read = path => readFileSync(new URL(path, import.meta.url), 'utf8');
const version = read('../ForgeAI.mqh').match(/#define FORGEAI_VERSION_STRING\s+"([^"]+)"/)[1];
const html = read('index.html');
// Suite count comes from the files on disk, not from a recorded check total.
const suiteCount = readdirSync(new URL('../Scripts/ForgeAI_Audit/', import.meta.url)).filter(f => /^Audit\d{2}_.*\.mq5$/.test(f)).length;
assert.equal(JSON.parse(read('package.json')).version, version);
assert.ok(html.includes(`class="badge-v">v${version}<`));

// Keep the static page useful to crawlers and visitors without JavaScript.
const synced = html.replace(/<(\w+)([^>]* data-i18n="([\w]+)"[^>]*)>[\s\S]*?<\/\1>/g,
  (original, tag, attrs, key) => translations.en[key] ? `<${tag}${attrs}>${translations.en[key]}</${tag}>` : original);
if (process.argv.includes('--sync')) writeFileSync('index.html', synced);
else assert.equal(html === synced, true, 'Run npm run sync to refresh English HTML');
for (const [lang, copy] of Object.entries(translations)) {
  // Exact numeric tokens only: "113 suites" must not satisfy a suite count of 13.
  const badgeNumbers = copy.hero_badge.match(/(?<!\d)\d+(?!\d)/g) ?? [];
  assert.deepEqual(badgeNumbers, [String(suiteCount)], lang + ' badge must state exactly the suite count');
  assert.ok(!/\d+\s*(checks|pruebas|testes|Prüfungen|проверки|项检查)/.test(copy.hero_badge), lang + ' badge must not state a check count');
  assert.ok(copy.summary_ready.includes(version), lang);
  for (const key of Object.keys(translations.en)) {
    // Detailed API cards fall back to English outside the two translated editions.
    if (key.match(/^api_\w+_(desc|m\d)$/) && !['en','es'].includes(lang)) continue;
    assert.ok(copy[key], lang + '.' + key);
  }
}
for (const [, path] of html.matchAll(/github\.com\/ikhode\/forgeai\/(?:blob|tree)\/main\/([^"']+)/g)) {
  assert.ok(existsSync('../' + path), path);
}
for (const [, anchor] of html.matchAll(/href="#([^"]+)"/g)) assert.ok(html.includes(`id="${anchor}"`), anchor);
for (const [, range] of read('../docs/benchmarks.md').matchAll(/\*\*([\d.]+ – [\d.]+)\*\* \| \d+%/g)) {
  assert.ok(html.includes(range + ' µs'), range);
}
const endpoint = 'https://forgeai-blc.pages.dev/mcp-server';
const dashboard = await onRequest({ request: new Request(endpoint, { headers: { accept: 'text/html' } }) });
assert.equal(dashboard.status, 200);
assert.ok((await dashboard.text()).includes('v' + version));
const response = await onRequest({ request: new Request(endpoint, {
  method: 'POST', headers: { 'content-type': 'application/json' },
  body: JSON.stringify({ jsonrpc: '2.0', id: 1, method: 'resources/read', params: { uri: 'forgeai://fss/schema' } }),
}) });
assert.deepEqual(JSON.parse((await response.json()).result.contents[0].text), JSON.parse(read('../schemas/fss_schema.json')));
console.log('Verified website content, links, benchmarks, MCP dashboard and FSS schema.');
