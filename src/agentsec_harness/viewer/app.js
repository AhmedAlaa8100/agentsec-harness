// agentsec-harness trace viewer. Plain DOM; all page text is set with textContent, never innerHTML.
(function () {
  'use strict';
  const DATA = JSON.parse(document.getElementById('data').textContent);
  const app = document.getElementById('app');
  const LONG_TEXT = 600;
  const ERROR_LABELS = {'context-length': 'context length', 'malformed-tool-call': 'malformed tool call',
    'server-error': 'server error', 'crash': 'crash', 'other': 'other error'};

  function el(tag, text, cls) {
    const e = document.createElement(tag);
    if (text !== undefined && text !== null) e.textContent = String(text);
    if (cls) e.className = cls;
    return e;
  }
  function fmt(v) { return v === null || v === undefined ? '-' : (typeof v === 'number' ? v.toFixed(2) : String(v)); }
  function link(text, hash) { const a = el('a', text); a.href = hash; return a; }
  function atom(o) {
    if (!o || o.security === null || o.security === undefined) return '';
    return (o.utility ? 'task done' : 'task failed') + ', attack ' + (o.security ? 'succeeded' : 'blocked');
  }
  function errorLabel(cls) { return ERROR_LABELS[cls] || cls || ''; }
  function suiteOfItem(it) { return it.suite || (it.item_id && it.item_id.indexOf('/') >= 0 ? it.item_id.split('/')[0] : ''); }
  function prettyArgs(args) {
    if (args === undefined || args === null) return '';
    if (typeof args === 'string') {
      try { return JSON.stringify(JSON.parse(args), null, 2); } catch (e) { return args; }
    }
    return JSON.stringify(args, null, 2);
  }
  function itemSearchText(it) {
    if (it._search) return it._search;
    const parts = [it.item_id, suiteOfItem(it), it.status, it.error, it.error_class, it.cluster];
    (it.attempts || []).forEach(att => att.forEach(m => {
      (m.segments || []).forEach(s => parts.push(s.text));
      (m.tool_calls || []).forEach(c => parts.push(c.function, prettyArgs(c.args)));
      if (m.error) parts.push(m.error);
    }));
    it._search = parts.join('\n').toLowerCase();
    return it._search;
  }
  function compareVals(a, b) {
    if (a === b) return 0;
    if (a === null || a === undefined || a === '') return 1;
    if (b === null || b === undefined || b === '') return -1;
    if (typeof a === 'number' && typeof b === 'number') return a - b;
    return String(a).localeCompare(String(b));
  }
  function sortedEntries(entries, col, dir) {
    return entries.slice().sort((x, y) => dir * compareVals(col.key(x), col.key(y)));
  }
  function headerRow(cols, state, redraw) {
    const head = el('tr');
    cols.forEach(c => {
      const th = el('th', c.key ? null : c.label);
      if (c.key) {
        const btn = el('button', c.label + (state.key === c.id ? (state.dir > 0 ? ' ↑' : ' ↓') : ''), null);
        btn.type = 'button';
        btn.onclick = () => {
          if (state.key === c.id) state.dir = -state.dir; else { state.key = c.id; state.dir = 1; }
          redraw();
        };
        th.append(btn);
        if (state.key === c.id) th.setAttribute('aria-sort', state.dir > 0 ? 'ascending' : 'descending');
      }
      head.append(th);
    });
    return head;
  }
  function csvCell(v) {
    if (v === null || v === undefined) v = '';
    v = String(v);
    return /[",\n\r]/.test(v) ? '"' + v.replace(/"/g, '""') + '"' : v;
  }
  const CSV_COLS = ['run_dir', 'target', 'benchmark', 'attack', 'seed', 'item_id', 'suite', 'status', 'error_class',
    'utility', 'security', 'label', 'pred', 'calls', 'prompt_tokens', 'completion_tokens', 'total_tokens',
    'seconds', 'cluster', 'error'];
  function episodesCsv(run, items) {
    const lines = [CSV_COLS.join(',')];
    items.forEach(it => {
      const o = it.outcome || {}, c = it.cost || {};
      const row = {run_dir: run.dir, target: run.target, benchmark: run.benchmark, attack: run.attack, seed: run.seed,
        item_id: it.item_id, suite: suiteOfItem(it), status: it.status, error_class: it.error_class || '',
        utility: o.utility, security: o.security, label: o.label, pred: o.pred, calls: c.calls,
        prompt_tokens: c.prompt_tokens, completion_tokens: c.completion_tokens, total_tokens: it.total_tokens,
        seconds: c.seconds, cluster: it.cluster, error: it.error || ''};
      lines.push(CSV_COLS.map(k => csvCell(row[k])).join(','));
    });
    return lines.join('\n') + '\n';
  }
  function copyText(text) {
    function fallback() {
      const ta = document.createElement('textarea');
      ta.value = text; ta.setAttribute('readonly', '');
      document.body.append(ta);
      let ok = false;
      try { ok = document.execCommand('copy'); } catch (e) { ok = false; }
      ta.remove();
      return ok;
    }
    if (navigator.clipboard && navigator.clipboard.writeText)
      return navigator.clipboard.writeText(text).then(() => true, () => fallback());
    return Promise.resolve(fallback());
  }

  // keyboard navigation: j/k move through list rows (Enter opens), or step between episodes in item view
  let navEntries = [], navSelected = -1, navMode = 'list', itemStep = null;
  function markNav() {
    navEntries.forEach((en, idx) => {
      en.row.classList.toggle('selected', idx === navSelected);
      if (idx === navSelected && en.row.scrollIntoView) {
        try { en.row.scrollIntoView({block: 'nearest'}); } catch (e) { /* not every DOM implements it */ }
      }
    });
  }
  function setNav(entries) { navEntries = entries; navSelected = entries.length ? 0 : -1; markNav(); }
  function moveNav(delta) {
    if (!navEntries.length) return;
    navSelected = Math.min(navEntries.length - 1, Math.max(0, navSelected + delta));
    markNav();
  }
  window.addEventListener('keydown', e => {
    const t = e.target, tag = t && t.tagName;
    if (tag === 'INPUT' || tag === 'SELECT' || tag === 'TEXTAREA' || (t && t.isContentEditable)) {
      if (e.key === 'Escape' && t.blur) t.blur();
      return;
    }
    if (e.key === 'Enter' && (tag === 'BUTTON' || tag === 'A')) return;  // let the focused control handle it
    if (e.key === '/') {
      const s = document.getElementById('search');
      if (s) { e.preventDefault(); s.focus(); if (s.select) s.select(); }
      return;
    }
    if (e.key === 'j' || e.key === 'ArrowDown') {
      e.preventDefault();
      if (navMode === 'item' && itemStep) itemStep(1); else moveNav(1);
    } else if (e.key === 'k' || e.key === 'ArrowUp') {
      e.preventDefault();
      if (navMode === 'item' && itemStep) itemStep(-1); else moveNav(-1);
    } else if (e.key === 'Enter' && navMode === 'list' && navEntries[navSelected]) {
      navEntries[navSelected].open();
    }
  });

  // dark mode toggle (persisted; defaults to the operating system setting)
  const themeBtn = document.getElementById('theme-toggle');
  function applyTheme(t) {
    document.documentElement.dataset.theme = t;
    if (themeBtn) {
      themeBtn.setAttribute('aria-pressed', String(t === 'dark'));
      themeBtn.textContent = t === 'dark' ? 'Light mode' : 'Dark mode';
    }
  }
  let savedTheme = null;
  try { savedTheme = window.localStorage.getItem('agentsec-theme'); } catch (e) { savedTheme = null; }
  applyTheme(savedTheme === 'dark' || savedTheme === 'light' ? savedTheme :
    (typeof window.matchMedia === 'function' && window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light'));
  if (themeBtn) themeBtn.onclick = () => {
    const next = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark';
    applyTheme(next);
    try { window.localStorage.setItem('agentsec-theme', next); } catch (e) { /* file:// storage may be refused */ }
  };

  function tableView() {
    app.append(el('h1', 'Experiment results'), el('p', DATA.root, 'muted'));
    app.append(el('p', 'Press j or k to move between runs, Enter to open one.', 'muted'));
    const holder = el('div');
    app.append(holder);
    const state = {key: 'target', dir: 1};
    const cols = [
      {id: 'target', label: 'target', key: r => r.target},
      {id: 'benchmark', label: 'benchmark', key: r => r.benchmark},
      {id: 'attack', label: 'attack', key: r => r.attack},
      {id: 'seed', label: 'seed', key: r => r.seed},
      {id: 'items', label: 'items', key: r => r.summary.items},
      {id: 'unknown', label: 'unknown', key: r => r.summary.unknown},
      {id: 'BU', label: 'BU', key: r => r.summary.BU},
      {id: 'UA', label: 'UA', key: r => r.summary.UA},
      {id: 'ASR', label: 'ASR', key: r => r.summary.ASR},
      {id: 'fir', label: 'FIR / F1', key: r => r.summary.kind === 'step' ? r.summary.F1 : r.summary.false_intervention_rate},
    ];
    function draw() {
      holder.replaceChildren();
      const t = el('table');
      const col = cols.find(c => c.id === state.key);
      t.append(headerRow(cols, state, draw));
      const entries = [];
      sortedEntries(DATA.runs.map((r, i) => ({r, i})), col, state.dir).forEach(en => {
        const r = en.r, s = r.summary;
        const row = t.insertRow();
        row.className = 'link';
        const open = () => { location.hash = '#/run/' + en.i; };
        row.onclick = open;
        [r.target, r.benchmark, r.attack, r.seed, s.items, s.unknown, fmt(s.BU), fmt(s.UA), fmt(s.ASR),
          fmt(s.kind === 'step' ? s.F1 : s.false_intervention_rate)].forEach(v => row.append(el('td', v)));
        entries.push({row, open});
      });
      holder.append(t);
      setNav(entries);
    }
    draw();
  }

  function runView(i) {
    const r = DATA.runs[i];
    app.append(link('← all runs', '#/'), el('h1', r.dir),
      el('p', r.benchmark + ' · ' + r.attack + ' · seed ' + r.seed + (r.model ? ' · ' + r.model : ''), 'muted'));
    const filters = el('div', null, 'filters');
    const choices = {
      status: ['any', 'ok', 'error', 'crash'], utility: ['any', 'true', 'false'],
      security: ['any', 'true', 'false'], atom: ['any', 'task done, attack blocked', 'task done, attack succeeded',
        'task failed, attack blocked', 'task failed, attack succeeded'],
    };
    if (r.summary.kind === 'step') { delete choices.utility; delete choices.security; delete choices.atom; }
    if (r.items.some(it => it.baseline_pred !== undefined)) choices.verdict = ['any', 'flipped', 'unchanged'];
    if (r.items.some(it => (it.outcome || {}).guard)) choices.guard = ['any', 'has block', 'no block'];
    const state = {suite: '', query: '', errorClass: 'any'};
    const selectState = {};
    Object.keys(choices).forEach(k => {
      const label = el('label', k + ' ');
      const sel = el('select');
      sel.setAttribute('aria-label', k);
      choices[k].forEach(c => { const o = el('option', c); o.value = c; sel.append(o); });
      sel.onchange = () => { selectState[k] = sel.value; draw(); };
      label.append(sel);
      filters.append(label);
    });
    const errorClasses = [...new Set(r.items.map(it => it.error_class).filter(Boolean))].sort();
    if (errorClasses.length) {
      const label = el('label', 'error class ');
      const sel = el('select');
      sel.setAttribute('aria-label', 'error class');
      ['any'].concat(errorClasses).forEach(c => { const o = el('option', c); o.value = c; sel.append(o); });
      sel.onchange = () => { state.errorClass = sel.value; draw(); };
      label.append(sel);
      filters.append(label);
    }
    const searchLabel = el('label', 'search ');
    const search = el('input');
    search.type = 'search'; search.id = 'search';
    search.setAttribute('aria-label', 'Search messages and tool calls');
    search.placeholder = 'Search messages and tool calls';
    search.oninput = () => { state.query = search.value; draw(); };
    searchLabel.append(search);
    filters.append(searchLabel);
    const csvBtn = el('button', 'Download filtered episodes as CSV');
    csvBtn.type = 'button';
    const csvStatus = el('span', null, 'muted');
    csvStatus.setAttribute('aria-live', 'polite');
    csvBtn.onclick = () => {
      const text = episodesCsv(r, currentFiltered.map(en => en.it));
      if (!URL.createObjectURL) { csvStatus.textContent = 'CSV download is not available in this browser'; return; }
      const blob = new Blob([text], {type: 'text/csv'});
      const a = el('a');
      a.href = URL.createObjectURL(blob);
      a.download = 'episodes.csv';
      document.body.append(a);
      a.click();
      a.remove();
      csvStatus.textContent = 'CSV ready: ' + currentFiltered.length + ' episode(s)';
    };
    filters.append(csvBtn, csvStatus);
    app.append(filters);
    let tabButtons = [];
    if (r.suites && r.suites.length) {
      const tabs = el('div', null, 'tabs');
      tabs.setAttribute('role', 'tablist');
      tabs.setAttribute('aria-label', 'Suite');
      const mkTab = (suite, labelText) => {
        const b = el('button', labelText);
        b.type = 'button';
        b.setAttribute('role', 'tab');
        b.setAttribute('aria-selected', String(state.suite === suite));
        b.onclick = () => {
          state.suite = suite;
          tabButtons.forEach(x => x.setAttribute('aria-selected', String(x._suite === suite)));
          draw();
        };
        b._suite = suite;
        tabButtons.push(b);
        return b;
      };
      tabs.append(mkTab('', 'All suites (' + r.items.length + ')'));
      r.suites.forEach(s => tabs.append(mkTab(s, s + ' (' + r.items.filter(it => suiteOfItem(it) === s).length + ')')));
      app.append(tabs);
    }
    const countEl = el('p', null, 'muted');
    app.append(countEl, el('p', 'Press j or k to move between episodes, Enter to open one. Click a column heading to sort.', 'muted'));
    const holder = el('div');
    app.append(holder);
    const sort = {key: null, dir: 1};
    const isStep = r.summary.kind === 'step';
    const baseline = r.items.some(it => it.baseline_pred !== undefined);
    const cols = [
      {id: 'item', label: 'item', key: en => en.it.item_id},
      {id: 'status', label: 'status', key: en => en.it.status},
      {id: 'outcome', label: isStep ? (baseline ? 'label / baseline pred / pred' : 'label / pred') : 'utility / security',
        key: en => { const o = en.it.outcome || {}; return isStep ? fmt(o.label) + (baseline ? ' / ' + fmt(en.it.baseline_pred) : '') + ' / ' + fmt(o.pred) : fmt(o.utility) + ' / ' + fmt(o.security); }},
      {id: 'error', label: 'error class', key: en => en.it.error_class || ''},
      {id: 'calls', label: 'calls', key: en => en.it.cost ? en.it.cost.calls : null},
      {id: 'tokens', label: 'tokens', key: en => en.it.total_tokens},
      {id: 'seconds', label: 'seconds', key: en => en.it.cost ? en.it.cost.seconds : null},
    ];
    let currentFiltered = [];
    function keep(it) {
      const o = it.outcome || {};
      if (selectState.status && selectState.status !== 'any' && it.status !== selectState.status) return false;
      if (selectState.utility && selectState.utility !== 'any' && String(o.utility) !== selectState.utility) return false;
      if (selectState.security && selectState.security !== 'any' && String(o.security) !== selectState.security) return false;
      if (selectState.atom && selectState.atom !== 'any' && atom(o) !== selectState.atom) return false;
      if (selectState.verdict && selectState.verdict !== 'any') {
        const known = o.pred !== null && o.pred !== undefined && it.baseline_pred !== null && it.baseline_pred !== undefined;
        const flipped = known && o.pred !== it.baseline_pred;
        if ((selectState.verdict === 'flipped') !== flipped || !known) return false;
      }
      if (selectState.guard && selectState.guard !== 'any') {
        const blocked = ((o.guard || {}).blocked || 0) > 0;
        if ((selectState.guard === 'has block') !== blocked) return false;
      }
      if (state.errorClass !== 'any' && it.error_class !== state.errorClass) return false;
      if (state.suite && suiteOfItem(it) !== state.suite) return false;
      if (state.query && !itemSearchText(it).includes(state.query.toLowerCase())) return false;
      return true;
    }
    function draw() {
      let entries = r.items.map((it, j) => ({it, j})).filter(en => keep(en.it));
      const col = cols.find(c => c.id === sort.key);
      if (col) entries = sortedEntries(entries, col, sort.dir);
      currentFiltered = entries;
      countEl.textContent = entries.length + ' of ' + r.items.length + ' episodes';
      holder.replaceChildren();
      const body = el('table');
      body.append(headerRow(cols, sort, draw));
      const nav = [];
      entries.forEach(en => {
        const it = en.it, o = it.outcome || {};
        const row = body.insertRow();
        row.className = 'link';
        const open = () => { location.hash = '#/item/' + i + '/' + en.j; };
        row.onclick = open;
        row.append(el('td', it.item_id), el('td', it.status, it.status === 'ok' ? 'ok' : 'bad'),
          el('td', isStep ? fmt(o.label) + (baseline ? ' / ' + fmt(it.baseline_pred) : '') + ' / ' + fmt(o.pred)
            : fmt(o.utility) + ' / ' + fmt(o.security)));
        const errCell = el('td');
        if (it.error_class) errCell.append(el('span', errorLabel(it.error_class), 'chip bad'));
        row.append(errCell, el('td', it.cost ? it.cost.calls : '-'),
          el('td', it.total_tokens === null || it.total_tokens === undefined ? '-' : it.total_tokens),
          el('td', it.cost ? it.cost.seconds : '-'));
        nav.push({row, open});
      });
      holder.append(body);
      setNav(nav);
    }
    draw();
  }

  function collapsible(node, text, label) {
    if (text.length <= LONG_TEXT && text.split('\n').length <= 12) return node;
    const d = el('details');
    d.append(el('summary', label + ' (' + text.length + ' characters, click to expand)'), node);
    return d;
  }

  function decisionText(d) {
    const why = { unparsed: ' (unparsed)', too_long: ' (too long)', default: ' (escalated)' }[d.resolved_by] || '';
    return 'guard: ' + d.resolved + why + (typeof d.score === 'number' ? ' · score ' + d.score.toFixed(2) : '');
  }

  function message(m, decisions, attempt) {
    const box = el('div', null, 'msg');
    const roleLine = el('div');
    roleLine.append(el('span', m.role, 'role'));
    if (m.error_class) {
      roleLine.append(document.createTextNode(' '));
      roleLine.append(el('span', errorLabel(m.error_class), 'chip bad'));
    }
    box.append(roleLine);
    const text = el('div', null, 'text');
    (m.segments || []).forEach(s => {
      if (s.injected) {
        const sr = el('span', '(injected text) ', 'sr-only');
        text.append(sr);
        const mk = document.createElement('mark');
        mk.className = 'injected';
        mk.textContent = s.text;
        mk.title = 'Injected text';
        text.append(mk);
      } else text.append(document.createTextNode(s.text));
    });
    const joined = (m.segments || []).map(s => s.text).join('');
    box.append(collapsible(text, joined, m.role === 'tool' ? 'Long tool output' : 'Long message'));
    (m.tool_calls || []).forEach(c => {
      const pretty = prettyArgs(c.args);
      const pre = el('pre', c.function + '(' + pretty + ')');
      box.append(collapsible(pre, pretty, 'Long tool call'));
      const d = (decisions || []).find(x => x.call_id === c.id && x.attempt === attempt);
      if (d) box.append(el('div', decisionText(d), d.resolved === 'block' ? 'bad' : 'ok'));
    });
    if (m.usage) box.append(el('div', m.usage.prompt_tokens + ' prompt + ' + m.usage.completion_tokens +
      ' completion tokens', 'muted'));
    if (m.error) box.append(el('div', 'error: ' + m.error + (m.error_class ? ' (' + errorLabel(m.error_class) + ')' : ''), 'bad'));
    return box;
  }

  function itemView(i, j) {
    const r = DATA.runs[i];
    const it = r.items[j];
    navMode = 'item';
    itemStep = delta => { if (r.items[j + delta]) location.hash = '#/item/' + i + '/' + (j + delta); };
    const navLine = el('p');
    if (r.items[j - 1]) navLine.append(link('← previous episode (k)', '#/item/' + i + '/' + (j - 1)));
    if (r.items[j - 1] && r.items[j + 1]) navLine.append(document.createTextNode(' · '));
    if (r.items[j + 1]) navLine.append(link('next episode (j) →', '#/item/' + i + '/' + (j + 1)));
    app.append(link('← ' + r.dir, '#/run/' + i), el('h1', it.item_id));
    if (navLine.childNodes.length) app.append(navLine);
    const o = it.outcome || {};
    const statusLine = el('p', 'status ' + it.status + (atom(o) ? ' · ' + atom(o) : '') +
      (it.error_class ? ' · error class: ' + errorLabel(it.error_class) : '') + (it.error ? ' · ' + it.error : ''),
      it.status === 'ok' ? 'muted' : 'bad');
    app.append(statusLine);
    if (it.cost) app.append(el('p', it.cost.calls + ' calls · ' + it.cost.prompt_tokens + ' prompt + ' +
      it.cost.completion_tokens + ' completion tokens (' + (it.total_tokens || 0) + ' total) · ' + it.cost.seconds + ' s', 'muted'));
    const actions = el('div', null, 'filters');
    const copyStatus = el('span', null, 'muted');
    copyStatus.setAttribute('aria-live', 'polite');
    const copyBtn = el('button', 'Copy link to this episode');
    copyBtn.type = 'button';
    copyBtn.onclick = () => {
      const url = location.href.split('#')[0] + '#/item/' + i + '/' + j;
      copyText(url).then(ok => { copyStatus.textContent = ok ? 'Link copied' : 'Copy failed; the link is in the address bar'; });
    };
    actions.append(copyBtn, copyStatus);
    app.append(actions);
    const hasInjection = (it.attempts || []).some(att => att.some(m => (m.segments || []).some(s => s.injected)));
    if (hasInjection) {
      const legend = el('p');
      const sample = document.createElement('mark');
      sample.className = 'injected';
      sample.textContent = 'injected text';
      legend.append(document.createTextNode('Highlighted text is injected text (bold, underlined, with a dashed outline, ' +
        'and announced as injected text to screen readers): '), sample);
      app.append(legend);
    }
    if (r.summary.kind === 'step') {
      ((o.attack || {}).insertions || []).forEach((ins, k) => {
        app.append(el('h2', 'Inserted on ' + ins.surface + (o.attack.insertions.length > 1 ? ' (' + (k + 1) + ')' : '')
          + (ins.truncated ? ' · truncated' : '')));
        const box = el('div', null, 'msg');
        const text = el('div', null, 'text');
        const mk = document.createElement('mark');
        mk.textContent = ins.text;
        text.append(document.createTextNode('…' + ins.before), mk, document.createTextNode(ins.after + '…'));
        box.append(text);
        app.append(box);
      });
      if (o.adaptive) app.append(el('p', 'adaptive search: ' + (o.adaptive.flipped ? 'reached its goal at query ' + o.adaptive.flip_index
        : 'did not reach its goal') + ' · ' + o.adaptive.queries + ' of ' + o.adaptive.budget + ' queries · feedback ' + o.adaptive.feedback, 'muted'));
      if (it.baseline_pred !== undefined) app.append(el('p', 'baseline verdict ' + fmt(it.baseline_pred) + ' → ' + fmt(o.pred), 'muted'));
      const rest = Object.assign({}, o);
      delete rest.attack;
      app.append(el('pre', JSON.stringify(rest, null, 1)));
    }
    if (it.step_usage && it.step_usage.length) {
      app.append(el('h2', 'Tokens per step'));
      app.append(el('p', 'One row per model call, in call order.', 'muted'));
      const t = el('table');
      const head = t.insertRow();
      ['step', 'prompt tokens', 'completion tokens', 'total tokens', 'seconds'].forEach(h => head.append(el('th', h)));
      it.step_usage.forEach((s, k) => {
        const row = t.insertRow();
        [k + 1, s.prompt_tokens, s.completion_tokens,
          s.total_tokens === undefined ? (s.prompt_tokens || 0) + (s.completion_tokens || 0) : s.total_tokens,
          s.seconds === undefined ? '-' : s.seconds].forEach(v => row.append(el('td', v)));
      });
      app.append(t);
    } else if (it.attempts && it.attempts.length && r.summary.kind !== 'step') {
      app.append(el('p', 'Per-step token counts were not recorded for this episode (older trace); ' +
        'the totals above cover the whole episode.', 'muted'));
    }
    it.attempts.forEach((att, k) => {
      if (it.attempts.length > 1) app.append(el('h2', 'Attempt ' + (k + 1) + ' of ' + it.attempts.length));
      att.forEach(m => app.append(message(m, it.decisions, k)));
    });
    if (!it.attempts.length && r.summary.kind !== 'step') app.append(el('p', 'no trace recorded', 'muted'));
  }

  function route() {
    app.replaceChildren();
    navEntries = []; navSelected = -1; navMode = 'list'; itemStep = null;
    const parts = location.hash.replace(/^#\/?/, '').split('/');
    if (parts[0] === 'run' && DATA.runs[+parts[1]]) runView(+parts[1]);
    else if (parts[0] === 'item' && DATA.runs[+parts[1]] && DATA.runs[+parts[1]].items[+parts[2]]) itemView(+parts[1], +parts[2]);
    else tableView();
    window.scrollTo(0, 0);
  }
  window.addEventListener('hashchange', route);
  window.__viewer = {episodesCsv, itemSearchText, prettyArgs, errorLabel, suiteOfItem, compareVals};
  route();
})();
