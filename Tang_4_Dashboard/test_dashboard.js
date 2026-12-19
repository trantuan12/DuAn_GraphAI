// Browserless smoke: node Tang_4_Dashboard/test_dashboard.js
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

class Element {
  constructor() {
    this.textContent = ''; this.innerHTML = ''; this.value = ''; this.children = [];
    this.style = {}; this.listeners = {}; this.classList = {add() {}, remove() {}};
    this.parentElement = this;
  }
  addEventListener(name, callback) { this.listeners[name] = callback; }
  appendChild(child) { this.children.push(child); }
  querySelector() { return new Element(); }
  getBoundingClientRect() { return {width: 900, height: 600}; }
  getContext() { return {scale() {}}; }
  remove() {}
}

async function main() {
  const html = fs.readFileSync(path.join(__dirname, 'static/index.html'), 'utf8');
  const source = fs.readFileSync(path.join(__dirname, 'static/js/app.js'), 'utf8');
  const elements = new Map([...html.matchAll(/id="([^"]+)"/g)].map(match => [match[1], new Element()]));
  let onReady;
  const errors = [];
  const storageBacking = new Map();
  const localStorageStub = {
    getItem(key) { return storageBacking.has(String(key)) ? storageBacking.get(String(key)) : null; },
    setItem(key, value) { storageBacking.set(String(key), String(value)); },
    removeItem(key) { storageBacking.delete(String(key)); },
    clear() { storageBacking.clear(); }
  };
  let lastCopilotBody = null;
  const context = vm.createContext({
    console: {error: (...args) => errors.push(args)}, Intl,
    localStorage: localStorageStub,
    document: {
      addEventListener(name, callback) { if (name === 'DOMContentLoaded') onReady = callback; },
      getElementById(id) { assert(elements.has(id), `Missing DOM element: ${id}`); return elements.get(id); },
      querySelectorAll() { return []; }, querySelector() { return null; },
      createElement() { return new Element(); }
    },
    window: {
      devicePixelRatio: 1,
      localStorage: localStorageStub,
      addEventListener() {},
      matchMedia() { return {matches: false}; }
    },
    setTimeout(callback) { callback(); }, requestAnimationFrame() { return 1; },
    fetch: async (url, options = {}) => {
      if (url === '/api/workflow/investigate' && options.body) {
        const parsedReq = JSON.parse(options.body);
        if (parsedReq.question) {
          lastCopilotBody = parsedReq;
          const copilotPayload = {
            status: 'COPILOT_ANSWERED',
            copilot_answer: 'Neo4j hiện chưa kết nối (0 nút).',
            answer_source: 'deterministic_fallback',
            model_used: 'deterministic_grounded',
            legal_grounds: ['Nghị định 123/2020/NĐ-CP'],
            suggested_next_steps: ['Chọn cảnh báo ở Bước 2.'],
            gnn_audit: {
              model_status: 'loaded',
              max_gnn_risk: 86.5,
              top_explanation_path: ['Company:A', 'e1', 'Invoice:I1'],
              company_scores: {'A': 86.5},
              hl_pointer_trace: [{step: 1, halt_prob: 0.92}],
              latency_ms: 4.2
            }
          };
          return {ok: true, json: async () => copilotPayload};
        }
      }
      const body = url === '/api/status'
        ? {neo4j: {connected: false, nodes: null}, counts: {monitored_invoices: null, tax_risk_vnd: null}}
        : url === '/api/graph/subgraph?tax_ids='
          ? {nodes: [], edges: [], meta: {data_source: 'unavailable'}}
          : ['/api/rules/run', '/api/workflow/investigate'].includes(url)
            ? {detail: 'Neo4j unavailable'} : [];
      return {ok: !body.detail, json: async () => body};
    }
  });
  localStorageStub.setItem('graphai_bearer_token', 'stale-token');
  vm.runInContext(source, context);
  assert.equal(localStorageStub.getItem('graphai_bearer_token'), null);
  onReady();
  await new Promise(setImmediate);
  assert.deepEqual(errors, []);
  assert.equal(elements.get('kpi-invoices-val').textContent, '--');
  assert.equal(elements.get('kpi-exposure-val').textContent, '--');
  assert.equal(context.formatTaxRiskVnd(452506490292), '452.5 Tỷ');
  assert.equal(context.formatTaxRiskVnd(null), '--');
  vm.runInContext("state.config = { ollama_remote_enabled: true, ollama_primary_model: 'graphai-qwen38-27b', ollama_endpoint_host: 'modal.run' }; state.lastAiSuccessAt = 0;", context);
  assert.match(context.getAiPendingCaption('Đang xử lý'), /đánh thức GPU đám mây/i);
  vm.runInContext('state.lastAiSuccessAt = Date.now();', context);
  assert.match(context.getAiPendingCaption('Đang xử lý'), /GPU đám mây sẵn sàng/i);
  vm.runInContext('state.config = null; state.lastAiSuccessAt = 0;', context);
  assert.match(elements.get('neo4j-status-text').textContent, /Chưa kết nối/);
  assert.match(elements.get('data-source-notice').textContent, /bản lưu/);
  assert.equal(vm.runInContext('state.graph.edges.length', context), 0);
  assert.equal(context.escapeHTML('<img src=x onerror="x">'), '&lt;img src=x onerror=&quot;x&quot;&gt;');
  context.loadSyntheticCycleSample();
  assert.equal(elements.get('tab-ingest-badge').textContent, 'DEMO');

  // Conversational Copilot works even when no finding is selected (finding_id === null)
  vm.runInContext('state.currentFindingId = null; state.currentFinding = null;', context);
  await context.submitCopilotQuery('Trên web hiện có bao nhiêu nút Neo4j?');
  assert.equal(lastCopilotBody.finding_id, null);
  assert.equal(lastCopilotBody.web_context.active_tab, 'tab-ingest');
  assert.equal(vm.runInContext('state.copilotHistory.length', context), 2);
  assert.equal(elements.get('gnn-max-risk-val').textContent, '86.5/100');
  assert.match(elements.get('gnn-model-status-badge').textContent, /Đã nạp/);

  vm.runInContext("state.findings = [{finding_id:'F-1'}]", context);
  await context.reRunDetectors();
  assert.equal(vm.runInContext('state.findings.length', context), 1);
  await context.runAgentInvestigation('F-1');
  assert.equal(elements.get('cro-final-score-badge').textContent, 'Chưa có đánh giá');
  assert.match(elements.get('cro-executive-content').textContent, /chưa hoàn tất/);
  assert(!html.includes('148.52 Tỷ'));
  const report = elements.get('report-summary-tbody');
  report.children = [];
  vm.runInContext("state.findings = Array.from({length: 9}, (_, i) => ({finding_id: 'DEMO-' + i, rule_id:'R006'})); state.tickets = []; populateReportTable()", context);
  assert.equal(report.children.length, 9);
  const cards = elements.get('findings-cards-container');
  cards.children = [];
  vm.runInContext("state.findings = [{rule_id:'GNN',risk_score:90,priority_path:['<svg>','e1','i']}]; state.activeRuleFilter='GNN'; applyFindingsFilter()", context);
  assert.match(cards.children[0].innerHTML, /GNN độc lập/);
  assert.match(cards.children[0].innerHTML, /&lt;svg&gt;/);
  assert.match(cards.children[0].innerHTML, /REVIEW/);
  let dossier;
  context.Blob = class { constructor(parts) { dossier = JSON.parse(parts[0]); } };
  context.URL = { createObjectURL() { return 'blob:test'; }, revokeObjectURL() {} };
  Element.prototype.click = () => {};
  vm.runInContext("state.lastInvestigation={rule_id:'GNN',priority:'REVIEW',final_risk_score:89,priority_gnn:89,assessment:{decision:'REVIEW'},steps:[{},{},{},{source_mode:'ollama_live'}]}; downloadJsonDossier()", context);
  assert.equal(dossier.last_investigation.deterministic_risk_score, null);
  assert.equal(dossier.last_investigation.priority_gnn, 89);
  assert.equal(dossier.last_investigation.ai_source, 'ollama_live');
  assert.equal(dossier.last_investigation.assessment_decision, 'REVIEW');
  assert.match(report.children[8].innerHTML, /Chưa tạo Ticket/);
  console.log('Dashboard smoke PASS: localStorage stub, offline metrics, grounded Copilot, GNN audit card, HTML escaping.');
}

main().catch(error => { console.error(error); process.exitCode = 1; });
