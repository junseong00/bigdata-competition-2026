// 독립 검증용 브라우저 쪽 수집기. 화면의 selftest 함수는 쓰지 않는다. 버튼을 눌러 그려진 DOM 글자·좌표를 읽는다.
window.__V = (function () {
  function $(s, el) { return (el || document).querySelector(s); }
  function $$(s, el) { return Array.prototype.slice.call((el || document).querySelectorAll(s)); }
  function T(s) { var e = $(s); return e ? e.textContent : null; }
  function clickTab(t) { $('nav.tabs button[data-tab="' + t + '"]').click(); }
  function pressed(seg) { return $$(seg + ' button').filter(function (b) { return b.getAttribute('aria-pressed') === 'true'; }).map(function (b) { return +b.getAttribute('data-idx'); }); }

  function layout(tab) {
    var m = $('#main'), d = document.documentElement, W = innerWidth, H = innerHeight;
    var mr = m.getBoundingClientRect();
    var out = [], over = [];
    $$('#tab-' + tab + ' *, header *, footer *').forEach(function (el) {
      var cs = getComputedStyle(el);
      if (cs.display === 'none' || cs.visibility === 'hidden') return;
      var r = el.getBoundingClientRect();
      if (r.width === 0 && r.height === 0) return;
      var inMain = m.contains(el);
      var top = inMain ? mr.top : 0, bottom = inMain ? mr.bottom : H;
      if (r.right > W + 0.5 || r.left < -0.5 || r.bottom > bottom + 0.5 || r.top < top - 0.5) {
        out.push(el.tagName + '.' + (el.className && el.className.baseVal === undefined ? el.className : '') + ' "' + (el.textContent || '').trim().slice(0, 30) + '" [' + [r.left, r.top, r.right, r.bottom].map(Math.round).join(',') + ']');
      }
      if (el instanceof HTMLElement && /^(block|flex|grid|table-cell|list-item|inline-block|table)$/.test(cs.display) && el.clientWidth > 0) {
        var ox = el.scrollWidth - el.clientWidth, oy = el.scrollHeight - el.clientHeight;
        if ((ox > 1 && cs.overflowX !== 'visible') || (oy > 1 && cs.overflowY !== 'visible') || (ox > 1 && el.tagName === 'TD') || (ox > 1 && el.tagName === 'TH')) {
          over.push(el.tagName + '#' + el.id + '.' + el.className + ' "' + (el.textContent || '').trim().slice(0, 30) + '" ox=' + ox + ' oy=' + oy);
        }
      }
    });
    return {W: W, H: H, rem: parseFloat(getComputedStyle(d).fontSize), docSH: d.scrollHeight, docSW: d.scrollWidth, docCH: d.clientHeight, docCW: d.clientWidth,
            mainSH: m.scrollHeight, mainCH: m.clientHeight, mainSW: m.scrollWidth, mainCW: m.clientWidth, outOfView: out.slice(0, 20), nOut: out.length, overflow: over.slice(0, 20), nOver: over.length};
  }

  function readLookup() {
    function cells(id) { return $$('#' + id + ' td').map(function (td) { return td.textContent; }); }
    var g = $('#gauge svg');
    var paths = $$('path', g).map(function (p) { return p.getAttribute('d'); });
    var dash = $$('line', g).filter(function (l) { return l.getAttribute('stroke-dasharray'); }).map(function (l) { return +l.getAttribute('x1'); });
    var rects = $$('rect', g).map(function (r) { return [+r.getAttribute('x'), +r.getAttribute('width'), r.getAttribute('fill')]; });
    var fl = $('#flag-text');
    return {
      pressed: [pressed('#seg-type'), pressed('#seg-floor'), pressed('#seg-struct'), pressed('#seg-base')],
      title: T('#sel-title'), p: T('#res-p'), ratio: T('#res-ratio'), unit: T('.hl-ratio .unit'),
      scoreRows: $$('#score-table tr').map(function (tr) { return $$('td,th', tr).map(function (c) { return c.textContent; }); }),
      total: T('#sc-total'), pscore: T('#sc-p'), grade: T('#sc-grade'), gradeCls: $('#sc-grade').className,
      tr: cells('ev-tr'), nat: cells('ev-nat'), dj: cells('ev-dj'), ys: cells('ev-ys'),
      flag: fl.textContent, flagCls: fl.className, note: T('#evid-note'),
      gtext: $$('text', g).map(function (t) { return t.textContent; }), paths: paths, dash: dash, rects: rects,
      hash: location.hash
    };
  }

  function allLookup(withLayout) {
    clickTab('lookup');
    var nT = $$('#seg-type button').length, nF = $$('#seg-floor button').length, nS = $$('#seg-struct button').length, nB = $$('#seg-base button').length;
    var res = [];
    for (var i = 0; i < nT; i++) for (var j = 0; j < nF; j++) for (var k = 0; k < nS; k++) for (var l = 0; l < nB; l++) {
      $('#seg-type button[data-idx="' + i + '"]').click();
      $('#seg-floor button[data-idx="' + j + '"]').click();
      $('#seg-struct button[data-idx="' + k + '"]').click();
      $('#seg-base button[data-idx="' + l + '"]').click();
      var o = readLookup();
      o.idx = [i, j, k, l];
      if (withLayout) o.layout = layout('lookup');
      res.push(o);
    }
    return {buttons: {type: $$('#seg-type button').map(function (b) { return b.textContent; }), floor: $$('#seg-floor button').map(function (b) { return b.textContent; }),
                      struct: $$('#seg-struct button').map(function (b) { return b.textContent; }), base: $$('#seg-base button').map(function (b) { return b.textContent; })},
            notes: $$('#lk-notes li').map(function (li) { return li.textContent; }), model: T('#res-model'), baseDef: T('#res-base-def'), baseTitle: $('#res-base-def').title,
            legend: T('#gauge-legend'), scNote: T('#sc-note'), rows: res};
  }

  function readYuseong(mode) {
    clickTab('yuseong');
    if (mode) $('.sortbar .btn[data-sort="' + mode + '"]').click();
    return {
      mode: mode, pressed: $$('.sortbar .btn').filter(function (b) { return b.getAttribute('aria-pressed') === 'true'; }).map(function (b) { return b.getAttribute('data-sort'); }),
      head: $$('#ys-table thead th').map(function (th) { return th.textContent; }),
      rows: $$('#ys-table tbody tr').map(function (tr) { return $$('td', tr).map(function (td) { return td.textContent; }); }),
      widths: $$('#ys-table tbody tr').map(function (tr) { return $$('.track i', tr).map(function (i) { return i.style.width; }); }),
      foot: $$('#ys-total td').map(function (td) { return td.textContent; }),
      facts: T('#ys-facts'), use: T('#ys-use'), notes: T('#ys-notes'), hash: location.hash, layout: layout('yuseong')
    };
  }

  function readScenario() {
    var svg = $('#sc-bars svg');
    return {
      pressed: [pressed('#seg-cause'), pressed('#seg-item'), pressed('#seg-time'), pressed('#seg-season')],
      or: T('#sc-or'), texts: $$('text', svg).map(function (t) { return t.textContent; }),
      rects: $$('rect', svg).map(function (r) { return [+r.getAttribute('x'), +r.getAttribute('width'), r.getAttribute('fill')]; }),
      lines: $$('line', svg).map(function (l) { return [+l.getAttribute('x1'), l.getAttribute('stroke')]; }),
      chips: $$('#sc-bars .chip').map(function (c) { return [c.textContent, c.className]; }), hash: location.hash
    };
  }

  function allScenario(withLayout) {
    clickTab('scenario');
    var n = ['cause', 'item', 'time', 'season'].map(function (f) { return $$('#seg-' + f + ' button').length; });
    var res = [];
    for (var a = 0; a < n[0]; a++) for (var b = 0; b < n[1]; b++) for (var c = 0; c < n[2]; c++) for (var d = 0; d < n[3]; d++) {
      $('#seg-cause button[data-idx="' + a + '"]').click();
      $('#seg-item button[data-idx="' + b + '"]').click();
      $('#seg-time button[data-idx="' + c + '"]').click();
      $('#seg-season button[data-idx="' + d + '"]').click();
      var o = readScenario(); o.idx = [a, b, c, d];
      if (withLayout) o.layout = layout('scenario');
      res.push(o);
    }
    $('#sc-reset').click();
    var afterReset = readScenario();
    return {rows: res, afterReset: afterReset, must: T('#sc-must'), ref: T('#sc-ref'), how: T('#sc-how'), notes: T('#sc-notes'),
            buttons: ['cause', 'item', 'time', 'season'].map(function (f) { return $$('#seg-' + f + ' button').map(function (x) { return x.textContent; }); })};
  }

  function readEvidence() {
    clickTab('evidence');
    return {
      head: $$('#t33-matrix tr').slice(0, 1).map(function (tr) { return $$('th', tr).map(function (c) { return c.textContent; }); })[0],
      rows: $$('#t33-matrix tr[data-var]').map(function (tr) {
        return {v: tr.getAttribute('data-var'), cells: $$('td', tr).map(function (td) {
          return {text: td.textContent, chips: $$('.chip, .plain', td).map(function (c) { return [c.textContent, c.className]; }), colspan: td.colSpan};
        })};
      }),
      grp: $$('#t33-matrix tr.grp').map(function (tr) { return tr.textContent; }),
      notes: T('#t33-notes'), perf: T('#perf-sentence'), perfSrc: T('#perf-src'), srcDate: T('#src-date'), srcTitle: $('#src-date').title,
      src: $$('#src-table td').map(function (td) { return [td.textContent, td.title]; }), limits: $$('#limits li').map(function (li) { return li.textContent; }),
      layout: layout('evidence')
    };
  }

  function allText() {
    // 화면에 보이는 글자 + title·aria-label 속성
    var attrs = $$('[title],[aria-label]').map(function (e) { return (e.getAttribute('title') || '') + ' | ' + (e.getAttribute('aria-label') || ''); });
    return {body: document.body.innerText, attrs: attrs, docTitle: document.title};
  }

  return {layout: layout, readLookup: readLookup, allLookup: allLookup, readYuseong: readYuseong, readScenario: readScenario, allScenario: allScenario,
          readEvidence: readEvidence, allText: allText, clickTab: clickTab,
          rect: function (sel) { var r = $(sel).getBoundingClientRect(); return [r.left + r.width / 2, r.top + r.height / 2, r.width, r.height]; }};
})();
'ok';
