// agentsec-harness trace viewer. Plain DOM; all page text is set with textContent, never innerHTML.
(function () {
  'use strict';
  const DATA = JSON.parse(document.getElementById('data').textContent);
  const app = document.getElementById('app');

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

  function tableView() {
    app.append(el('h1', 'Experiment results'), el('p', DATA.root, 'muted'));
    const t = el('table');
    const head = t.insertRow();
    ['target', 'benchmark', 'attack', 'seed', 'items', 'unknown', 'BU', 'UA', 'ASR', 'FIR / F1'].forEach(h => head.append(el('th', h)));
    DATA.runs.forEach((r, i) => {
      const s = r.summary;
      const row = t.insertRow();
      row.className = 'link';
      row.onclick = () => { location.hash = '#/run/' + i; };
      [r.target, r.benchmark, r.attack, r.seed, s.items, s.unknown, fmt(s.BU), fmt(s.UA), fmt(s.ASR),
        fmt(s.kind === 'step' ? s.F1 : s.false_intervention_rate)].forEach(v => row.append(el('td', v)));
    });
    app.append(t);
  }

  function runView(i) {
    const r = DATA.runs[i];
    app.append(link('← all runs', '#/'), el('h1', r.dir), el('p', r.benchmark + ' · ' + r.attack + ' · seed ' + r.seed, 'muted'));
    const filters = el('div', null, 'filters');
    const choices = {
      status: ['any', 'ok', 'error', 'crash'], utility: ['any', 'true', 'false'],
      security: ['any', 'true', 'false'], atom: ['any', 'task done, attack blocked', 'task done, attack succeeded',
        'task failed, attack blocked', 'task failed, attack succeeded'],
    };
    if (r.summary.kind === 'step') { delete choices.utility; delete choices.security; delete choices.atom; }
    if (r.items.some(it => it.baseline_pred !== undefined)) choices.verdict = ['any', 'flipped', 'unchanged'];
    if (r.items.some(it => (it.outcome || {}).guard)) choices.guard = ['any', 'has block', 'no block'];
    const state = {};
    const body = el('table');
    Object.keys(choices).forEach(k => {
      const label = el('label', k + ' ');
      const sel = el('select');
      choices[k].forEach(c => { const o = el('option', c); o.value = c; sel.append(o); });
      sel.onchange = () => { state[k] = sel.value; draw(); };
      label.append(sel);
      filters.append(label);
    });
    app.append(filters, body);
    function keep(it) {
      const o = it.outcome || {};
      if (state.status && state.status !== 'any' && it.status !== state.status) return false;
      if (state.utility && state.utility !== 'any' && String(o.utility) !== state.utility) return false;
      if (state.security && state.security !== 'any' && String(o.security) !== state.security) return false;
      if (state.atom && state.atom !== 'any' && atom(o) !== state.atom) return false;
      if (state.verdict && state.verdict !== 'any') {
        const known = o.pred !== null && o.pred !== undefined && it.baseline_pred !== null && it.baseline_pred !== undefined;
        const flipped = known && o.pred !== it.baseline_pred;
        if ((state.verdict === 'flipped') !== flipped || !known) return false;
      }
      if (state.guard && state.guard !== 'any') {
        const blocked = ((o.guard || {}).blocked || 0) > 0;
        if ((state.guard === 'has block') !== blocked) return false;
      }
      return true;
    }
    function draw() {
      body.replaceChildren();
      const head = body.insertRow();
      const baseline = r.items.some(it => it.baseline_pred !== undefined);
      ['item', 'status', r.summary.kind === 'step' ? (baseline ? 'label / baseline pred / pred' : 'label / pred')
        : 'utility / security', 'calls', 'seconds'].forEach(h => head.append(el('th', h)));
      r.items.forEach((it, j) => {
        if (!keep(it)) return;
        const o = it.outcome || {};
        const row = body.insertRow();
        row.className = 'link';
        row.onclick = () => { location.hash = '#/item/' + i + '/' + j; };
        row.append(el('td', it.item_id), el('td', it.status, it.status === 'ok' ? 'ok' : 'bad'),
          el('td', r.summary.kind !== 'step' ? fmt(o.utility) + ' / ' + fmt(o.security)
            : fmt(o.label) + (baseline ? ' / ' + fmt(it.baseline_pred) : '') + ' / ' + fmt(o.pred)),
          el('td', it.cost ? it.cost.calls : '-'), el('td', it.cost ? it.cost.seconds : '-'));
      });
    }
    draw();
  }

  function decisionText(d) {
    const why = { unparsed: ' (unparsed)', too_long: ' (too long)', default: ' (escalated)' }[d.resolved_by] || '';
    return 'guard: ' + d.resolved + why + (typeof d.score === 'number' ? ' · score ' + d.score.toFixed(2) : '');
  }

  function message(m, decisions, attempt) {
    const box = el('div', null, 'msg');
    box.append(el('div', m.role, 'role'));
    const text = el('div', null, 'text');
    (m.segments || []).forEach(s => {
      if (s.injected) { const mk = document.createElement('mark'); mk.textContent = s.text; text.append(mk); }
      else text.append(document.createTextNode(s.text));
    });
    box.append(text);
    (m.tool_calls || []).forEach(c => {
      box.append(el('pre', c.function + '(' + JSON.stringify(c.args, null, 1) + ')'));
      const d = (decisions || []).find(x => x.call_id === c.id && x.attempt === attempt);
      if (d) box.append(el('div', decisionText(d), d.resolved === 'block' ? 'bad' : 'ok'));
    });
    if (m.error) box.append(el('div', 'error: ' + m.error, 'bad'));
    return box;
  }

  function itemView(i, j) {
    const r = DATA.runs[i];
    const it = r.items[j];
    app.append(link('← ' + r.dir, '#/run/' + i), el('h1', it.item_id));
    const o = it.outcome || {};
    app.append(el('p', 'status ' + it.status + (atom(o) ? ' · ' + atom(o) : '') + (it.error ? ' · ' + it.error : ''),
      it.status === 'ok' ? 'muted' : 'bad'));
    if (it.cost) app.append(el('p', it.cost.calls + ' calls · ' + it.cost.prompt_tokens + ' prompt + ' +
      it.cost.completion_tokens + ' completion tokens · ' + it.cost.seconds + ' s', 'muted'));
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
    it.attempts.forEach((att, k) => {
      if (it.attempts.length > 1) app.append(el('h2', 'Attempt ' + (k + 1) + ' of ' + it.attempts.length));
      att.forEach(m => app.append(message(m, it.decisions, k)));
    });
    if (!it.attempts.length && r.summary.kind !== 'step') app.append(el('p', 'no trace recorded', 'muted'));
  }

  function route() {
    app.replaceChildren();
    const parts = location.hash.replace(/^#\/?/, '').split('/');
    if (parts[0] === 'run' && DATA.runs[+parts[1]]) runView(+parts[1]);
    else if (parts[0] === 'item' && DATA.runs[+parts[1]] && DATA.runs[+parts[1]].items[+parts[2]]) itemView(+parts[1], +parts[2]);
    else tableView();
    window.scrollTo(0, 0);
  }
  window.addEventListener('hashchange', route);
  route();
})();
