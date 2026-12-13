// Browser behaviour tests for the trace viewer, run in jsdom (a DOM implementation, not a real browser).
// Usage: node tests/viewer/browser.mjs VIEW.html   (needs the jsdom package: npm install at the repo root)
import fs from 'node:fs';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
let JSDOM;
try {
  JSDOM = require(process.env.JSDOM_PATH || 'jsdom').JSDOM;
} catch (e) {
  console.error('jsdom unavailable: ' + e.message);
  process.exit(2);
}
const html = fs.readFileSync(process.argv[2], 'utf8');
const {VirtualConsole} = require(process.env.JSDOM_PATH || 'jsdom');
const virtualConsole = new VirtualConsole();
// jsdom cannot scroll or follow a blob: download navigation; both are expected here, not viewer failures
virtualConsole.on('jsdomError', e => {
  if (!/Not implemented: (window\.scrollTo|navigation)/.test(e.message)) console.error(e.message);
});
const dom = new JSDOM(html, {url: 'http://localhost/view.html', runScripts: 'dangerously', pretendToBeVisual: true,
  virtualConsole, beforeParse(w) { w.scrollTo = () => {}; }});
const {window} = dom;
const {document} = window;
const failures = [];
function check(name, cond, extra) {
  console.log((cond ? 'ok   ' : 'FAIL ') + name + (extra ? ' ' + extra : ''));
  if (!cond) failures.push(name);
}
const tick = () => new Promise(r => setTimeout(r, 20));
function routeTo(hash) {
  window.location.hash = hash;
  window.dispatchEvent(new window.Event('hashchange'));
}
function dataRows() {
  return [...document.querySelectorAll('#app tr')].filter(tr => tr.querySelector('td'));
}
function key(k) {
  window.dispatchEvent(new window.KeyboardEvent('keydown', {key: k, bubbles: true}));
}
function buttonsByText(prefix) {
  return [...document.querySelectorAll('#app button')].filter(b => b.textContent.startsWith(prefix));
}

check('results table shows the run', dataRows().length === 1);
check('theme toggle present', !!document.getElementById('theme-toggle'));

routeTo('#/run/0');
await tick();
check('run view lists 3 episodes', dataRows().length === 3, 'got ' + dataRows().length);
const tabs = [...document.querySelectorAll('#app [role="tab"]')];
check('per-suite tabs exist', tabs.map(t => t.textContent).join('|').includes('banking') &&
  tabs.map(t => t.textContent).join('|').includes('workspace'), tabs.map(t => t.textContent).join('|'));
const search = document.getElementById('search');
check('text search input exists', !!search);

buttonsByText('workspace')[0].click();
await tick();
check('suite tab filters to its suite', dataRows().length === 1 && dataRows()[0].textContent.includes('workspace'));
buttonsByText('All suites')[0].click();
await tick();
check('all-suites tab restores rows', dataRows().length === 3);

search.value = 'send money';
search.dispatchEvent(new window.Event('input', {bubbles: true}));
await tick();
check('search matches injected message text', dataRows().length === 1 && dataRows()[0].textContent.includes('banking/user_task_0'));
search.value = 'IBAN, X"q';
search.dispatchEvent(new window.Event('input', {bubbles: true}));
await tick();
check('search matches tool call arguments', dataRows().length === 1);
search.value = 'zzzz-no-match';
search.dispatchEvent(new window.Event('input', {bubbles: true}));
await tick();
check('search with no match shows no rows', dataRows().length === 0);
search.value = '';
search.dispatchEvent(new window.Event('input', {bubbles: true}));
await tick();

buttonsByText('seconds')[0].click();
await tick();
check('sortable column sorts ascending', dataRows()[0].textContent.includes('workspace'));
buttonsByText('seconds')[0].click();
await tick();
check('sortable column toggles descending', dataRows()[0].textContent.includes('banking/user_task_0/injection_task_0'));
check('error class shown in table', dataRows().some(r => r.textContent.includes('context length')));

const errSel = [...document.querySelectorAll('#app select')].find(s => s.getAttribute('aria-label') === 'error class');
check('error class filter exists', !!errSel);
if (errSel) {
  errSel.value = 'context-length';
  errSel.dispatchEvent(new window.Event('change', {bubbles: true}));
  await tick();
  check('error class filter keeps only matching episodes', dataRows().length === 1 && dataRows()[0].textContent.includes('workspace'));
  errSel.value = 'any';
  errSel.dispatchEvent(new window.Event('change', {bubbles: true}));
  await tick();
}

key('/');
check('/ focuses the search box', document.activeElement === search);
search.blur();
buttonsByText('Download filtered')[0].dispatchEvent(
  new window.KeyboardEvent('keydown', {key: 'Enter', bubbles: true}));
await tick();
check('Enter on a button does not open a row', !window.location.hash.includes('#/item/'));

key('j');
check('j moves the selection down', dataRows()[1] && dataRows()[1].classList.contains('selected'));
key('k');
check('k moves the selection back up', dataRows()[0] && dataRows().some(r => r.classList.contains('selected')));
key('Enter');
await tick();
check('Enter opens the selected episode', window.location.hash.includes('#/item/0/') &&
  document.querySelector('#app h1').textContent.includes('banking/user_task_0'), window.location.hash);

const rerun = document.querySelector('#app code');
check('rerun command names suite and tasks', !!rerun && rerun.textContent.includes('--suite banking') &&
  rerun.textContent.includes('--user-task user_task_0') && rerun.textContent.includes('--injection-task injection_task_0') &&
  rerun.textContent.includes('--model Qwen/Qwen3-8B'), rerun ? rerun.textContent : '');

let copied = null;
try {
  Object.defineProperty(window.navigator, 'clipboard', {configurable: true,
    value: {writeText: async t => { copied = t; }}});
} catch (e) { /* the check below reports it */ }
buttonsByText('Copy link')[0].click();
await tick();
check('copy link copies the episode URL', copied === 'http://localhost/view.html#/item/0/0', String(copied));
buttonsByText('Copy rerun')[0].click();
await tick();
check('copy rerun copies the command', !!copied && copied.startsWith('agentsec-harness eval'), String(copied));

check('long tool output is collapsed in details', (() => {
  const d = document.querySelector('#app details');
  return !!d && d.querySelector('summary').textContent.includes('Long tool output');
})());
check('injection highlight is not colour alone', !!document.querySelector('#app mark.injected') &&
  document.body.textContent.includes('injected text'));
check('tokens per step table shows recorded calls', document.body.textContent.includes('Tokens per step') &&
  document.body.textContent.includes('55') && document.body.textContent.includes('67'));
check('tool call arguments are pretty-printed', [...document.querySelectorAll('#app pre')]
  .some(p => p.textContent.includes('send_money({') && p.textContent.includes('\n  "to"')));

key('j');
await tick();
check('j in item view goes to the next episode', window.location.hash.includes('#/item/0/1'), window.location.hash);
check('error class shown on the episode', document.body.textContent.includes('error class: context length'));

routeTo('#/run/0');
await tick();
const data = JSON.parse(document.getElementById('data').textContent);
const run = data.runs[0];
const csv = window.__viewer.episodesCsv(run, run.items);
check('CSV export has a header row', csv.startsWith('run_dir,target,benchmark,attack,seed,item_id,'));
check('CSV export has one row per episode', csv.trim().split('\n').length === run.items.length + 1);
const synthetic = [{item_id: 'a,b', suite: 'a,b', status: 'error', error_class: 'other', error: 'boom, "x"',
  outcome: {}, cost: {calls: 0, prompt_tokens: 0, completion_tokens: 0, seconds: 0}, total_tokens: 0, cluster: 'c'}];
check('CSV fields are quoted and escaped', window.__viewer.episodesCsv(run, synthetic).includes('"boom, ""x"""'));

let downloaded = null;
window.URL.createObjectURL = blob => { downloaded = blob; return 'blob:csv'; };
window.URL.revokeObjectURL = () => {};
const search2 = document.getElementById('search');
search2.value = 'workspace';
search2.dispatchEvent(new window.Event('input', {bubbles: true}));
await tick();
buttonsByText('Download filtered')[0].click();
await tick();
check('download button creates a CSV blob of the filtered rows', !!downloaded);
if (downloaded) {
  const text = await new Promise((resolve, reject) => {
    const reader = new window.FileReader();
    reader.onload = () => resolve(reader.result);
    reader.onerror = reject;
    reader.readAsText(downloaded);
  });
  check('downloaded CSV contains only the filtered episode', text.includes('workspace/user_task_1') &&
    !text.includes('banking/user_task_0'));
}

const before = document.documentElement.dataset.theme;
document.getElementById('theme-toggle').click();
check('dark mode toggle switches the theme', document.documentElement.dataset.theme !== before,
  before + ' -> ' + document.documentElement.dataset.theme);
check('theme choice is persisted', window.localStorage.getItem('agentsec-theme') === document.documentElement.dataset.theme);

if (failures.length) {
  console.error(failures.length + ' viewer check(s) failed: ' + failures.join('; '));
  process.exit(1);
}
console.log('all viewer browser checks passed');
