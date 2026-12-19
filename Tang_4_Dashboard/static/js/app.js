// Lucian UX/UI Prompt #417 · MIT License (c) 2026 Seokwoooo · https://lucianlabs.dev/uxui-prompt/#417
// Lucian UX/UI Prompt #039 · MIT License (c) 2026 Seokwoooo · https://lucianlabs.dev/uxui-prompt/#039
/**
 * GraphAI Enterprise - Tier 4 Client Application Logic
 * Pure ES6+ JavaScript, zero external dependencies required.
 * Implements interactive canvas force-directed graph, end-to-end testing,
 * XML parsing, rule filtering, multi-agent AI execution, and ticket governance.
 */

try {
  localStorage.removeItem('graphai_bearer_token');
  localStorage.removeItem('graphai_rbac_role');
} catch (_) {
  // Ignore storage restrictions
}

// Application State
const state = {
  activeTab: 'tab-ingest',
  ingestMode: 'xml',
  aiPanelOpen: true,
  aiPanelExpanded: false,
  sidebarAutoCollapsedByAi: false,
  role: 'Đã được duyệt',
  authToken: '',
  currentRbacRole: 'admin',
  status: null,
  config: null,
  configSynced: false,
  lastAiSuccessAt: 0,
  findings: [],
  filteredFindings: [],
  activeRuleFilter: 'ALL',
  minScore: 60,
  currentFinding: null,
  currentFindingId: null,
  tickets: [],
  currentTicket: null,
  parsedInvoice: null,
  singleInvoiceFile: null,
  realUpload: {
    file: null,
    preview: null,
    sampleCompanyIds: []
  },
  aiEvidence: {
    nodes: [],
    edges: []
  },
  gnnAudit: {
    modelStatus: 'unavailable',
    maxRisk: 0,
    explanationPath: [],
    nodeScores: {},
    companyScores: {},
    hlTrace: [],
    latencyMs: 0
  },
  copilotHistory: [],
  workingKg: null,
  graph: {
    nodes: [],
    edges: [],
    derivedLinks: [],
    partyRelationships: [],
    displayNodes: [],
    displayEdges: [],
    layoutMode: 'ego',
    hopDepth: 2,
    nodeCap: 200,
    egoCenterId: null,
    egoRings: null,
    activeColumns: [],
    breadcrumbs: [],
    expandedClusters: new Set(),
    expandAllClusters: false,
    hiddenTypes: new Set(),
    isOverviewMode: false,
    isFullscreen: false,
    dockCollapsed: false,
    activeDockTab: 'inspector',
    hoveredNodeId: null,
    forceTicksRemaining: 0,
    needsRender: true,
    lastMeta: null,
    bundleEdges: true,
    showDerivedLinks: true,
    isLoading: false,
    findingCursor: 0,
    activeRelFilter: 'ALL',
    focusedRel: null,
    highlightCycles: false,
    highlightAiEvidence: false,
    highlightGnnPath: false,
    selectedNode: null,
    lastWidth: 0,
    lastHeight: 0,
    transform: { x: 0, y: 0, k: 1 },
    dragNode: null,
    isPanning: false,
    panStart: { x: 0, y: 0 },
    mouseDownPos: null
  }
};

const EDGE_META_VI = {
  ISSUED: { shortVi: 'Xuất HĐ', fullVi: 'Xuất hóa đơn', color: '#0284c7', dashed: false },
  RECEIVED_BY: { shortVi: 'Nhận HĐ', fullVi: 'Nhận hóa đơn', color: '#0369a1', dashed: false },
  USES_BANK: { shortVi: 'Dùng TK NH', fullVi: 'Sử dụng tài khoản ngân hàng', color: '#15803d', dashed: false },
  REGISTERED_AT: { shortVi: 'ĐK Địa chỉ', fullVi: 'Đăng ký tại địa chỉ', color: '#0f766e', dashed: false },
  DIRECTS: { shortVi: 'Giám đốc', fullVi: 'Đại diện pháp luật / Giám đốc', color: '#b45309', dashed: false },
  SELLER_IN: { shortVi: 'Bên Bán (GD)', fullVi: 'Tham gia giao dịch (Bán)', color: '#0284c7', dashed: false },
  BUYER_IN: { shortVi: 'Bên Mua (GD)', fullVi: 'Tham gia giao dịch (Mua)', color: '#0369a1', dashed: false },
  DOCUMENTED_BY: { shortVi: 'Chứng từ HĐ', fullVi: 'Lập chứng từ bằng hóa đơn', color: '#0ea5e9', dashed: false },
  SETTLES: { shortVi: 'Thanh toán GD', fullVi: 'Thanh toán cho giao dịch', color: '#dc2626', dashed: false },
  HAS_ALLOCATION: { shortVi: 'Phân bổ tiền', fullVi: 'Phân bổ dòng tiền', color: '#dc2626', dashed: false },
  ALLOCATED_TO: { shortVi: 'Khớp Hóa đơn', fullVi: 'Thanh toán vào hóa đơn', color: '#b91c1c', dashed: false },
  INDIRECT_TRADE_LINK: { shortVi: 'Mua-Bán (HĐ)', fullVi: 'Mua - Bán qua Hóa đơn', color: '#ea580c', dashed: true },
  SHARED_BANK_LINK: { shortVi: 'Chung TK NH', fullVi: 'Dùng chung Tài khoản NH', color: '#0f766e', dashed: true },
  SHARED_ADDRESS_LINK: { shortVi: 'Chung Địa chỉ', fullVi: 'Cùng Địa chỉ ĐKKD', color: '#0d9488', dashed: true },
  SHARED_DIRECTOR_LINK: { shortVi: 'Chung Giám đốc', fullVi: 'Cùng Giám đốc / ĐDPL', color: '#115e59', dashed: true },
  TRANSITIVE_TRADE_CHAIN: { shortVi: 'Chuỗi bắc cầu', fullVi: 'Chuỗi mua - bán bắc cầu', color: '#d97706', dashed: true },
  SYNDICATE_LINK: { shortVi: 'Cụm liên kết', fullVi: 'Cụm liên kết định danh', color: '#0f766e', dashed: true },
  CLUSTER_BRIDGE: { shortVi: 'Liên kết cụm', fullVi: 'Liên kết bắc cầu giữa các siêu cụm', color: '#6366f1', dashed: true },
  SHARED_ADDRESS: { shortVi: 'Chung địa chỉ', fullVi: 'Dùng chung địa chỉ ĐKKD', color: '#0f766e', dashed: true },
  SHARED_DIRECTOR: { shortVi: 'Chung giám đốc', fullVi: 'Chung giám đốc / đại diện', color: '#b45309', dashed: true },
  SHARED_BANK: { shortVi: 'Chung TK NH', fullVi: 'Dùng chung tài khoản NH', color: '#15803d', dashed: true },
  CLUSTER_GROUP: { shortVi: 'Cụm thực thể', fullVi: 'Nhóm thực thể đang thu gọn', color: '#1d5fbf', dashed: true },
  OWNS_STAKE: { shortVi: 'Sở hữu vốn', fullVi: 'Sở hữu cổ phần / vốn góp', color: '#7c3aed', dashed: false },
  SUBSIDIARY_OF: { shortVi: 'Công ty con', fullVi: 'Là công ty con / đơn vị thành viên', color: '#2563eb', dashed: false },
  RELATED_PARTY: { shortVi: 'Bên liên quan', fullVi: 'Giao dịch / quan hệ bên liên quan', color: '#d97706', dashed: false },
  CONTRACTED_WITH: { shortVi: 'Ký hợp đồng', fullVi: 'Ký kết hợp đồng kinh tế', color: '#0284c7', dashed: false },
  SUPPLIES_TO: { shortVi: 'Cung ứng', fullVi: 'Cung ứng hàng hóa / dịch vụ', color: '#0369a1', dashed: false },
  PAID_TO: { shortVi: 'Thanh toán', fullVi: 'Thanh toán cho đối tác', color: '#dc2626', dashed: false },
  GUARANTEES: { shortVi: 'Bảo lãnh', fullVi: 'Bảo lãnh nghĩa vụ tài chính', color: '#0f766e', dashed: false },
  SUBJECT_TO: { shortVi: 'Tuân thủ / Quy định', fullVi: 'Thuộc phạm vi điều chỉnh pháp lý', color: '#475569', dashed: false },
  HAS_EVENT: { shortVi: 'Sự kiện GD', fullVi: 'Sự kiện nghiệp vụ của giao dịch', color: '#64748b', dashed: false },
  SETTLED_BY: { shortVi: 'Thanh toán bởi', fullVi: 'Được thanh toán bằng chứng từ', color: '#dc2626', dashed: false },
  FROM_ACCOUNT: { shortVi: 'Từ TK NH', fullVi: 'Chuyển tiền từ tài khoản', color: '#15803d', dashed: false },
  TO_ACCOUNT: { shortVi: 'Đến TK NH', fullVi: 'Chuyển tiền đến tài khoản', color: '#16a34a', dashed: false },
  TRADED_WITH: { shortVi: 'Giao dịch với', fullVi: 'Quan hệ giao dịch thương mại', color: '#0284c7', dashed: false },
  CONTAINS: { shortVi: 'Gồm hàng hóa', fullVi: 'Hóa đơn gồm dòng hàng hóa', color: '#64748b', dashed: false },
  HAS_VERSION: { shortVi: 'Phiên bản HĐ', fullVi: 'Phiên bản điều chỉnh hóa đơn', color: '#475569', dashed: false },
  OPERATES_IN: { shortVi: 'Ngành nghề', fullVi: 'Hoạt động trong lĩnh vực', color: '#6366f1', dashed: false },
  SHARED_BANK_ACCOUNT: { shortVi: 'Chung TK NH', fullVi: 'Dùng chung tài khoản ngân hàng', color: '#15803d', dashed: true },
  LISTED_IN: { shortVi: 'DS rủi ro', fullVi: 'Nằm trong danh sách rủi ro thuế', color: '#b91c1c', dashed: true },
  SUPPORTED_BY: { shortVi: 'Hỗ trợ bởi', fullVi: 'Bằng chứng bổ trợ', color: '#64748b', dashed: true },
  INVOLVES: { shortVi: 'Liên quan CB', fullVi: 'Thực thể liên quan cảnh báo', color: '#dc2626', dashed: true }
};

function getEdgeMetaVi(type) {
  return EDGE_META_VI[type] || { shortVi: type || '', fullVi: type || '', color: '#64748b', dashed: false };
}

function formatTicketStatusVi(statusOrAction) {
  const raw = String(statusOrAction || '').toUpperCase().replace(/^STATUS:/, '');
  if (raw === 'APPROVED' || raw === 'APPROVE') return 'Đã được duyệt';
  if (raw === 'REJECTED' || raw === 'REJECT') return 'Từ chối';
  if (raw === 'INVESTIGATING') return 'Đang thẩm tra';
  if (raw === 'CREATED') return 'Khởi tạo';
  if (raw === 'NEW') return 'Mới phát hiện';
  return statusOrAction || 'Mới phát hiện';
}

const RISK_TYPE_VI = {
  CIRCULAR_INVOICING: 'Hóa đơn xoay vòng',
  CIRCULAR_INVOICE: 'Hóa đơn xoay vòng',
  SHELL_COMPANY: 'Doanh nghiệp vỏ bọc',
  PAYMENT_SUPPORTED_CYCLE: 'Chu trình dòng tiền khép kín',
  BLACKLISTED_COMPANY: 'Danh sách rủi ro thuế',
  SHARED_DIRECTOR: 'Đồng đại diện pháp luật',
  SHARED_BANK_COLLUSION: 'Dùng chung tài khoản ngân hàng',
  SHARED_BANK: 'Dùng chung tài khoản ngân hàng',
  SPLIT_INVOICING: 'Chia nhỏ hóa đơn né ngưỡng',
  THREE_WAY_MISMATCH: 'Sai lệch đối chiếu 3 bên',
  DUPLICATE_INVOICE: 'Trùng lặp chứng từ hóa đơn',
  REVENUE_SPIKE: 'Đột biến doanh thu bất thường',
  MISSING_PAYMENT_EVENT: 'Thiếu chứng từ thanh toán',
  INDUSTRY_MISMATCH: 'Giao dịch trái ngành nghề',
  POS_DUPLICATE_TIMESTAMP: 'Trùng thời điểm xuất HĐ POS',
  RETAIL_AMOUNT_MISMATCH: 'Chênh lệch giá trị bán lẻ',
  POS_DAILY_BURST: 'Xuất dồn hóa đơn máy tính tiền',
  SHARED_POS_DEVICE: 'Dùng chung thiết bị POS',
  UNCODED_POS_INVOICE: 'Hóa đơn POS thiếu mã CQT',
  ACCEPTANCE_AMOUNT_MISMATCH: 'Lệch giá trị biên bản nghiệm thu',
  INVOICE_BEFORE_ACCEPTANCE: 'Xuất hóa đơn trước nghiệm thu',
  DUPLICATE_PROGRESS_BILLING: 'Trùng đợt thanh toán tiến độ',
  CONSTRUCTION_OVERBILLING: 'Xuất vượt khối lượng xây lắp',
  MISSING_ACCEPTANCE: 'Thiếu hồ sơ nghiệm thu',
  CROSS_PROJECT_INVOICE: 'Hóa đơn chéo công trình'
};

function formatRiskTypeVi(rawRiskType) {
  const raw = String(rawRiskType || '').trim();
  if (!raw) return 'Cảnh báo rủi ro';
  return RISK_TYPE_VI[raw.toUpperCase()] || raw;
}

const STEP_META = {
  'tab-ingest': [1, 'Hóa đơn & Nạp tệp'],
  'tab-rules': [2, 'Cảnh báo rủi ro'],
  'tab-graph': [3, 'Đồ thị tri thức'],
  'tab-agent': [4, 'Thẩm định tác tử'],
  'tab-tickets': [5, 'Phê duyệt Ticket'],
  'tab-report': [6, 'Báo cáo kiểm toán']
};

function updateAiContextBar(customDetail = '') {
  const labelEl = document.getElementById('ai-context-label');
  if (!labelEl) return;

  if (customDetail) {
    labelEl.textContent = customDetail.startsWith('Ngữ cảnh:') ? customDetail : `Ngữ cảnh: ${customDetail}`;
    return;
  }

  const [stepNo, defaultDesc] = STEP_META[state.activeTab] || [1, 'Hóa đơn & Nạp tệp'];
  let desc = defaultDesc;
  if (state.activeTab === 'tab-ingest') {
    if (state.ingestMode === 'dataset' && state.realUpload.file) {
      desc = `Tập dữ liệu ${state.realUpload.file.name}`;
    } else if (state.ingestMode === 'dataset') {
      desc = 'Tập dữ liệu CSV · ZIP · Parquet';
    } else if (state.parsedInvoice?.invoice_number) {
      desc = `HĐ #${state.parsedInvoice.invoice_number}`;
    }
  } else if (state.activeTab === 'tab-rules' && state.currentFinding) {
    desc = `Cảnh báo ${state.currentFinding.rule_id || 'R001'} (${state.currentFinding.finding_id || ''})`.trim();
  } else if (state.activeTab === 'tab-graph' && state.graph.selectedNode) {
    const nodeRef = state.graph.selectedNode.properties?.tax_id || state.graph.selectedNode.label || state.graph.selectedNode.id;
    desc = `Thực thể ${nodeRef}`;
  } else if (state.activeTab === 'tab-agent' && (state.currentFindingId || state.currentFinding?.finding_id)) {
    desc = `Hồ sơ ${state.currentFindingId || state.currentFinding.finding_id}`;
  } else if (state.activeTab === 'tab-tickets' && state.currentTicket) {
    desc = `Ticket ${state.currentTicket.ticket_id} (${formatTicketStatusVi(state.currentTicket.status)})`;
  }

  labelEl.textContent = `Ngữ cảnh: Bước ${stepNo} — ${desc}`;
}

// ==========================================================================
// API Wrapper (Full-Access Mode)
// ==========================================================================
async function authFetch(url, options = {}) {
  let headers;
  if (typeof Headers !== 'undefined') {
    headers = new Headers(options.headers || {});
    if (state.authToken) {
      headers.set('Authorization', `Bearer ${state.authToken}`);
    }
  } else {
    headers = { ...(options.headers || {}) };
    if (state.authToken) {
      headers.Authorization = `Bearer ${state.authToken}`;
    }
  }
  const mergedOptions = { ...options, headers };

  const res = await fetch(url, mergedOptions);
  if (res.status === 401) {
    showToast('Yêu cầu xác thực Bearer Token (401 Unauthorized)', 'danger');
  } else if (res.status === 403) {
    showToast('Từ chối truy cập (403 Forbidden) từ máy chủ.', 'danger');
  }
  return res;
}

// ==========================================================================
// Initialization
// ==========================================================================
document.addEventListener('DOMContentLoaded', () => {
  initTabs();
  initSidebarRail();
  initAiSidePanel();
  initHeader();
  initRbac();
  initIngestion();
  initRulesEngine();
  initGraphExplorer();
  initMultiAgent();
  initCopilot();
  initTickets();
  initReport();
  updateAiContextBar();

  // Load initial backend status and findings
  fetchSystemStatus();
  fetchFindings();
  fetchTickets();
});

// Toast Notifications (capped at 2 visible toasts)
function showToast(message, type = 'info') {
  const container = document.getElementById('toast-container');
  if (!container) return;
  while (container.children.length >= 2) {
    if (container.firstElementChild) {
      container.firstElementChild.remove();
    } else {
      container.children.shift();
    }
  }
  const toast = document.createElement('div');
  toast.className = `toast ${type}`;
  const prefix = type === 'success' ? '[Hoàn tất]' : type === 'danger' ? '[Cảnh báo]' : '[Thông tin]';
  toast.textContent = `${prefix} ${message}`;
  container.appendChild(toast);
  setTimeout(() => {
    toast.style.opacity = '0';
    toast.style.transform = 'translateX(20px)';
    setTimeout(() => toast.remove(), 300);
  }, 3500);
}

function escapeHTML(value) {
  return String(value ?? '').replace(/[&<>"']/g, ch => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[ch]));
}

// Format Currency VNĐ
function formatVND(amount) {
  if (amount == null || isNaN(amount)) return '--';
  return new Intl.NumberFormat('vi-VN', { style: 'currency', currency: 'VND' }).format(amount);
}

// ==========================================================================
// 1. Header, Lucian #417 Sidebar Navigation & Persistent Right AI Panel
// ==========================================================================
function syncSidebarPill(activeBtn, animate = true) {
  const nav = document.querySelector('#app-sidebar .u417-nav') || document.querySelector('.u417-nav');
  const pill = nav?.querySelector('.u417-pl');
  if (!nav || !pill || !activeBtn) return;

  const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const useAnim = animate && !reducedMotion;
  if (!useAnim) pill.style.transition = 'none';

  let offsetY = 0;
  if (activeBtn.offsetParent === nav) {
    offsetY = activeBtn.offsetTop;
  } else if (activeBtn.parentElement && activeBtn.parentElement.offsetParent === nav) {
    offsetY = activeBtn.parentElement.offsetTop;
  } else {
    const navRect = nav.getBoundingClientRect();
    const btnRect = activeBtn.getBoundingClientRect();
    offsetY = btnRect.top - navRect.top;
  }

  pill.style.setProperty('--py', `${offsetY}px`);
  if (activeBtn.offsetHeight > 0) {
    pill.style.height = `${activeBtn.offsetHeight}px`;
  }

  if (!useAnim) {
    void pill.offsetWidth;
    pill.style.transition = '';
  }
}

function initTabs() {
  const buttons = Array.from(document.querySelectorAll('.tab-btn'));
  const panes = document.querySelectorAll('.tab-pane');
  const nav = document.querySelector('#app-sidebar .u417-nav') || document.querySelector('.u417-nav');

  buttons.forEach((btn, index) => {
    const isActive = btn.classList.contains('active');
    btn.setAttribute('tabindex', isActive ? '0' : '-1');
    if (isActive) {
      btn.setAttribute('aria-current', 'page');
    } else {
      btn.removeAttribute('aria-current');
    }
    const lb = btn.querySelector('.u417-lb');
    if (lb && !btn.getAttribute('title')) {
      btn.setAttribute('title', lb.textContent.trim());
    }

    btn.addEventListener('click', (e) => {
      if (btn.tagName === 'A') e.preventDefault();
      const targetId = btn.getAttribute('data-tab');
      buttons.forEach(b => {
        b.classList.remove('active');
        b.setAttribute('aria-selected', 'false');
        b.removeAttribute('aria-current');
        b.setAttribute('tabindex', '-1');
      });
      panes.forEach(p => p.classList.remove('active'));

      btn.classList.add('active');
      btn.setAttribute('aria-selected', 'true');
      btn.setAttribute('aria-current', 'page');
      btn.setAttribute('tabindex', '0');
      const targetPane = document.getElementById(targetId);
      if (targetPane) targetPane.classList.add('active');
      state.activeTab = targetId;

      syncSidebarPill(btn, true);
      updateAiContextBar();
      if (targetId === 'tab-rules') {
        requestAnimationFrame(() => syncRuleFilterPill(false));
      }

      const workspaceEl = document.getElementById('app-workspace');
      if (workspaceEl) {
        if (typeof workspaceEl.scrollTo === 'function') {
          workspaceEl.scrollTo({ top: 0, behavior: 'instant' });
        } else {
          workspaceEl.scrollTop = 0;
        }
      }
      if (typeof window.scrollTo === 'function') {
        window.scrollTo(0, 0);
      }

      if (targetId === 'tab-graph') {
        resizeGraphCanvas(true);
        if (state.graph.nodes.length === 0 && !state.graph.isLoading) {
          if (state.findings.length > 0) {
            loadSubgraphForCompanies(state.findings[0]?.companies || [], { silent: true });
          } else if (state.status?.neo4j?.connected && (state.status?.neo4j?.nodes || 0) > 0) {
            loadGraphOverview({ silent: true });
          }
        } else if (state.graph.nodes.length > 0) {
          applyGraphLayout();
          fitGraphToScreen();
          state.graph.needsRender = true;
        }
      }
    });

    btn.addEventListener('keydown', (e) => {
      let targetBtn = null;
      if (e.key === 'ArrowDown' || e.key === 'ArrowRight') {
        targetBtn = buttons[(index + 1) % buttons.length];
      } else if (e.key === 'ArrowUp' || e.key === 'ArrowLeft') {
        targetBtn = buttons[(index - 1 + buttons.length) % buttons.length];
      } else if (e.key === 'Home') {
        targetBtn = buttons[0];
      } else if (e.key === 'End') {
        targetBtn = buttons[buttons.length - 1];
      }
      if (targetBtn) {
        e.preventDefault();
        targetBtn.focus();
        targetBtn.click();
      }
    });
  });

  const initialBtn = buttons.find(b => b.classList.contains('active')) || buttons[0];
  if (initialBtn) {
    syncSidebarPill(initialBtn, false);
  }
  if (typeof ResizeObserver !== 'undefined' && nav) {
    const ro = new ResizeObserver(() => {
      const cur = buttons.find(b => b.classList.contains('active')) || buttons[0];
      if (cur) syncSidebarPill(cur, false);
    });
    ro.observe(nav);
  }
}

function initSidebarRail() {
  const sidebar = document.getElementById('app-sidebar') || document.querySelector('.u417');
  const collapseBtn = document.getElementById('btn-collapse-sidebar') || sidebar?.querySelector('.u417-tg');
  if (!sidebar || !collapseBtn) return;

  const sbInner = sidebar.querySelector('.u417-sb');
  if (sbInner) {
    if (!sbInner.id) sbInner.id = 'app-sidebar-inner';
    collapseBtn.setAttribute?.('aria-controls', sbInner.id);
  }

  const refreshGraphIfOpen = () => {
    if (state.activeTab === 'tab-graph') {
      resizeGraphCanvas();
    }
  };

  collapseBtn.addEventListener('click', () => {
    state.sidebarAutoCollapsedByAi = false;
    const isRail = sidebar.classList.toggle('is-rail');
    collapseBtn.setAttribute('aria-expanded', String(!isRail));
    collapseBtn.setAttribute('aria-label', isRail ? 'Mở rộng thanh điều hướng' : 'Thu gọn thanh điều hướng');
    const cur = document.querySelector('.tab-btn.active');
    if (cur) syncSidebarPill(cur, false);
    requestAnimationFrame(refreshGraphIfOpen);
    setTimeout(refreshGraphIfOpen, 620);
  });

  sidebar.addEventListener('transitionend', (e) => {
    if (e.propertyName === 'width' || e.propertyName === 'flex-basis') {
      refreshGraphIfOpen();
    }
  });
}

let syncAiSidePanelUi = () => {};

function initAiSidePanel() {
  const shell = document.getElementById('app-shell') || document.querySelector('.app-layout-shell');
  const panel = document.getElementById('ai-side-panel');
  const btnToggle = document.getElementById('btn-toggle-ai-panel');
  const btnClose = document.getElementById('btn-close-ai-panel');
  const btnOpenRail = document.getElementById('btn-open-ai-rail');
  const btnEdgeToggle = document.getElementById('btn-ai-edge-toggle');
  const btnExpand = document.getElementById('btn-expand-ai-panel');

  state.aiPanelOpen = shell ? !shell.classList?.contains?.('ai-panel-closed') : true;
  state.aiPanelExpanded = shell ? Boolean(shell.classList?.contains?.('ai-panel-expanded')) : false;

  const refreshGraphIfOpen = () => {
    if (state.activeTab === 'tab-graph') {
      resizeGraphCanvas();
    }
  };

  syncAiSidePanelUi = () => {
    if (!state.aiPanelOpen) {
      state.aiPanelExpanded = false;
    }
    const isExpanded = Boolean(state.aiPanelOpen && state.aiPanelExpanded);
    const sidebar = document.getElementById('app-sidebar');
    const collapseSidebarBtn = document.getElementById('btn-collapse-sidebar');
    const isDesktopViewport = typeof window !== 'undefined' ? (window.innerWidth || 1200) > 1100 : false;

    if (sidebar && isDesktopViewport) {
      if (isExpanded) {
        if (!sidebar.classList?.contains?.('is-rail')) {
          sidebar.classList?.add?.('is-rail');
          state.sidebarAutoCollapsedByAi = true;
          collapseSidebarBtn?.setAttribute?.('aria-expanded', 'false');
          collapseSidebarBtn?.setAttribute?.('aria-label', 'Mở rộng thanh điều hướng');
        }
      } else if (state.sidebarAutoCollapsedByAi) {
        sidebar.classList?.remove?.('is-rail');
        state.sidebarAutoCollapsedByAi = false;
        collapseSidebarBtn?.setAttribute?.('aria-expanded', 'true');
        collapseSidebarBtn?.setAttribute?.('aria-label', 'Thu gọn thanh điều hướng');
        const curTab = document.querySelector('.tab-btn.active');
        if (curTab) syncSidebarPill(curTab, false);
      }
    }

    if (shell) {
      shell.classList?.toggle?.('ai-panel-closed', !state.aiPanelOpen);
      shell.classList?.toggle?.('ai-panel-expanded', isExpanded);
    }
    if (btnToggle) {
      btnToggle.setAttribute?.('aria-expanded', String(state.aiPanelOpen));
      btnToggle.classList?.toggle?.('active', state.aiPanelOpen);
      const span = btnToggle.querySelector?.('span');
      if (span) {
        span.textContent = state.aiPanelOpen ? 'GraphAI' : 'Mở GraphAI';
      } else if (!btnToggle.querySelector?.('svg')) {
        btnToggle.textContent = state.aiPanelOpen ? 'GraphAI' : 'Mở GraphAI';
      }
    }
    if (btnClose) btnClose.setAttribute?.('aria-expanded', String(state.aiPanelOpen));
    if (btnOpenRail) btnOpenRail.setAttribute?.('aria-expanded', String(state.aiPanelOpen));
    if (btnEdgeToggle) {
      btnEdgeToggle.setAttribute?.('aria-expanded', String(state.aiPanelOpen));
      btnEdgeToggle.setAttribute?.('aria-label', state.aiPanelOpen ? 'Thu gọn GraphAI' : 'Mở rộng GraphAI');
    }
    if (btnExpand) {
      btnExpand.setAttribute?.('aria-expanded', String(isExpanded));
      btnExpand.classList?.toggle?.('active', isExpanded);
      btnExpand.setAttribute?.('title', isExpanded ? 'Thu nhỏ khung trò chuyện' : 'Mở rộng khung Web Chat');
    }

    if (state.activeTab === 'tab-graph') {
      requestAnimationFrame(refreshGraphIfOpen);
      setTimeout(refreshGraphIfOpen, 450);
    }
  };

  btnToggle?.addEventListener?.('click', () => {
    state.aiPanelOpen = !state.aiPanelOpen;
    syncAiSidePanelUi();
  });
  btnClose?.addEventListener?.('click', () => {
    state.aiPanelOpen = false;
    syncAiSidePanelUi();
  });
  btnOpenRail?.addEventListener?.('click', () => {
    state.aiPanelOpen = true;
    syncAiSidePanelUi();
  });
  btnEdgeToggle?.addEventListener?.('click', () => {
    state.aiPanelOpen = !state.aiPanelOpen;
    syncAiSidePanelUi();
  });
  btnExpand?.addEventListener?.('click', () => {
    if (!state.aiPanelOpen) {
      state.aiPanelOpen = true;
      state.aiPanelExpanded = true;
    } else {
      state.aiPanelExpanded = !state.aiPanelExpanded;
    }
    syncAiSidePanelUi();
  });

  const onTransitionEnd = (e) => {
    if (e?.propertyName === 'width' || e?.propertyName === 'grid-template-columns') {
      refreshGraphIfOpen();
    }
  };
  shell?.addEventListener?.('transitionend', onTransitionEnd);
  panel?.addEventListener?.('transitionend', onTransitionEnd);

  syncAiSidePanelUi();
}

function switchTab(tabId) {
  const btn = document.querySelector(`.tab-btn[data-tab="${tabId}"]`);
  if (btn) btn.click();
}

function initHeader() {
  const btnQuickRules = document.getElementById('btn-quick-run-rules');
  if (btnQuickRules) {
    btnQuickRules.addEventListener('click', () => {
      switchTab('tab-rules');
      reRunDetectors();
    });
  }

  const btnExport = document.getElementById('btn-export-dossier');
  if (btnExport) {
    btnExport.addEventListener('click', () => {
      switchTab('tab-report');
      showToast('Đã chuyển sang Hồ sơ Kiểm toán Toàn diện', 'info');
    });
  }
}

// Safe full-access no-ops (RBAC & Persona UI removed)
function initRbac() {
  state.role = 'Đã được duyệt';
  state.authToken = '';
  state.currentRbacRole = 'admin';
  applyRbacPermissions();
}

function updateRbacBadge() {
  // No-op: RBAC UI removed
}

function applyRbacPermissions() {
  [
    'btn-quick-run-rules',
    'btn-re-run-detectors',
    'btn-trigger-agent-run',
    'btn-real-ingest-commit',
    'btn-modal-approve',
    'btn-modal-reject'
  ].forEach(id => {
    const btn = document.getElementById(id);
    if (btn) btn.disabled = false;
  });
}

function formatTaxRiskVnd(val) {
  if (val == null || val === '') return '--';
  const num = Number(val);
  if (!Number.isFinite(num) || num < 0) return '--';
  if (num >= 1e9) return (num / 1e9).toFixed(1) + ' Tỷ';
  if (num >= 1e6) return (num / 1e6).toFixed(1) + ' Tr';
  return Math.round(num).toLocaleString('vi-VN') + ' đ';
}

function getAiPendingCaption(baseActionText) {
  const model = String(state.config?.ollama_primary_model || 'graphai-qwen38-27b');
  const host = String(state.config?.ollama_endpoint_host || 'Modal GPU');
  const isRemote = Boolean(state.config?.ollama_remote_enabled);
  const isWarm = Boolean(state.lastAiSuccessAt && (Date.now() - state.lastAiSuccessAt) <= 170000);
  if (isRemote && !isWarm) {
    return `Đang đánh thức GPU đám mây (${host}) cho ${model} — lần gọi đầu sau >3 phút nghỉ có thể mất 1–2 phút, các lượt tiếp theo ~5–18 giây`;
  }
  if (isRemote && isWarm) {
    return `${baseActionText} với ${model} (GPU đám mây sẵn sàng)`;
  }
  return `${baseActionText} với ${model}`;
}

async function fetchSystemStatus() {
  const pill = document.getElementById('neo4j-status-pill');
  const dot = document.getElementById('neo4j-status-dot');
  const text = document.getElementById('neo4j-status-text');

  try {
    const res = await authFetch('/api/status');
    const data = await res.json();
    state.status = data;
    if (data.config && typeof data.config === 'object') {
      state.config = data.config;
      const modelPill = document.querySelector('.gem-model-pill');
      if (modelPill && data.config.ollama_primary_model) {
        modelPill.textContent = String(data.config.ollama_primary_model);
        const host = data.config.ollama_endpoint_host || 'HTTPS';
        modelPill.title = data.config.ollama_remote_enabled
          ? `Mô hình AI đám mây (${host}) · Scale-to-Zero: lượt đầu sau >3 phút nghỉ có thể cần 1–2 phút khởi động GPU, các lượt sau ~5–18 giây`
          : 'Mô hình AI cục bộ mặc định';
      }
      const agent4Title = document.getElementById('agent-4-title');
      if (agent4Title && data.config.ollama_primary_model) {
        agent4Title.textContent = `Tác tử Suy luận AI (${String(data.config.ollama_primary_model)})`;
      }
      const compareAiPill = document.getElementById('compare-ai-pill');
      if (compareAiPill && data.config.ollama_primary_model && !state.lastInvestigation) {
        compareAiPill.textContent = `Giải trình mô hình AI (${String(data.config.ollama_primary_model)})`;
      }
      const dropDesc = document.getElementById('real-dataset-dropzone-desc');
      if (dropDesc && data.config.max_upload_mb) {
        dropDesc.textContent = `Đọc dạng luồng theo lô, an toàn tới ${Number(data.config.max_upload_mb).toLocaleString('vi-VN')} MB`;
      }
      if (!state.configSynced) {
        const stratEl = document.getElementById('real-dataset-shared-strategy');
        const cfgStrat = data.config.loader?.shared_edge_strategy;
        if (stratEl && cfgStrat && Array.from(stratEl.options).some(o => o.value === cfgStrat)) {
          stratEl.value = cfgStrat;
        }
        const batchEl = document.getElementById('real-dataset-batch-size');
        const cfgBatch = data.config.loader?.batch_size != null ? String(data.config.loader.batch_size) : '';
        if (batchEl && cfgBatch && Array.from(batchEl.options).some(o => o.value === cfgBatch)) {
          batchEl.value = cfgBatch;
        }
        state.configSynced = true;
      }
    }

    if (data.neo4j && data.neo4j.connected) {
      const nodesStr = data.neo4j.nodes == null ? '--' : data.neo4j.nodes.toLocaleString('vi-VN');
      const edgesStr = data.neo4j.edges == null ? '--' : data.neo4j.edges.toLocaleString('vi-VN');
      const latencyStr = data.neo4j.latency_ms == null ? '--' : `${data.neo4j.latency_ms}ms`;
      dot.className = 'status-dot';
      text.textContent = `Neo4j: Sẵn sàng (${nodesStr} nút)`;
      if (pill) {
        pill.title = `Neo4j trực tuyến · ${nodesStr} nút · ${edgesStr} cạnh · Độ trễ ${latencyStr}`;
      }
      updateGraphStatsHud();
      if (state.activeTab === 'tab-graph' && state.graph.nodes.length === 0 && !state.graph.isLoading && state.findings.length === 0 && (data.neo4j.nodes || 0) > 0) {
        loadGraphOverview({ silent: true });
      }
    } else {
      dot.className = 'status-dot danger';
      text.textContent = 'Neo4j: Chưa kết nối';
      if (pill) {
        pill.title = 'Neo4j chưa kết nối; đang hiển thị dữ liệu lưu cục bộ';
      }
    }

    document.getElementById('data-source-notice').textContent = 'Findings/tickets: bản lưu, có thể gồm dữ liệu kiểm thử. ' + (data.neo4j?.connected ? 'Neo4j đã kết nối; chạy lại luật để làm mới.' : 'Neo4j chưa kết nối; không có kết quả quét hoặc điều tra mới.');
    if (data.counts) {
      document.getElementById('kpi-invoices-val').textContent = (data.counts.monitored_invoices ?? '--').toLocaleString();
      const exposureEl = document.getElementById('kpi-exposure-val');
      if (exposureEl) {
        exposureEl.textContent = formatTaxRiskVnd(data.counts.tax_risk_vnd);
        exposureEl.title = data.counts.tax_risk_vnd == null
          ? 'Chưa có tổng giá trị hóa đơn cảnh báo trực tiếp'
          : `${Math.round(Number(data.counts.tax_risk_vnd)).toLocaleString('vi-VN')} VNĐ — Tổng giá trị hóa đơn trong các cảnh báo`;
      }
    }
  } catch (err) {
    dot.className = 'status-dot danger';
    text.textContent = 'Backend: Chưa kết nối';
    if (pill) {
      pill.title = 'Không kết nối được máy chủ API Backend';
    }
  }
}

// ==========================================================================
// 2. Tab 1: Ingestion, Lucian #039 Segmented Switcher & XML/Dataset Parsing
// ==========================================================================
let setIngestMode = (mode) => {
  state.ingestMode = mode === 'dataset' ? 'dataset' : 'xml';
};

function initIngestModeTabs() {
  const root = document.getElementById('ingest-mode-tabs') || document.querySelector('.ingest-mode-bar.u039');
  const xmlPane = document.getElementById('ingest-xml-pane');
  const datasetPane = document.getElementById('real-dataset-section');
  if (!root) return;

  const tabsWrap = root.querySelector('.u039-tabs') || root;
  const tabs = Array.from(root.querySelectorAll?.('.u039-tab[data-ingest-mode]') || []);
  const pill = root.querySelector('.u039-pill');
  if (!tabs.length) return;

  tabs.forEach(t => {
    const m = t.getAttribute('data-ingest-mode');
    t.setAttribute('role', 'tab');
    t.setAttribute('aria-controls', m === 'dataset' ? 'real-dataset-section' : 'ingest-xml-pane');
  });

  const moveIngestPill = (animate) => {
    const activeTabEl = tabs.find(t => t.getAttribute('data-ingest-mode') === state.ingestMode) || tabs[0];
    if (!pill || !activeTabEl) return;
    const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    const useAnim = animate && !reducedMotion;
    if (!useAnim) pill.style.transition = 'none';
    pill.style.setProperty('--x', `${activeTabEl.offsetLeft}px`);
    pill.style.setProperty('--w', `${activeTabEl.offsetWidth}px`);
    if (!useAnim) {
      void pill.offsetWidth;
      pill.style.transition = '';
    }
  };

  setIngestMode = (mode, options = {}) => {
    const { focus = false, animate = true } = options;
    const nextMode = mode === 'dataset' ? 'dataset' : 'xml';
    state.ingestMode = nextMode;

    tabs.forEach(t => {
      const isSelected = t.getAttribute('data-ingest-mode') === nextMode;
      t.setAttribute('aria-selected', String(isSelected));
      t.classList.toggle('active', isSelected);
      t.tabIndex = isSelected ? 0 : -1;
      if (focus && isSelected) t.focus();
    });

    const isDataset = nextMode === 'dataset';
    if (xmlPane) {
      xmlPane.hidden = isDataset;
      xmlPane.classList?.remove?.('is-entering');
      if (!isDataset && animate) {
        void xmlPane.offsetWidth;
        xmlPane.classList?.add?.('is-entering');
      }
    }
    if (datasetPane) {
      datasetPane.hidden = !isDataset;
      datasetPane.classList?.remove?.('is-entering');
      if (isDataset && animate) {
        void datasetPane.offsetWidth;
        datasetPane.classList?.add?.('is-entering');
      }
    }

    requestAnimationFrame(() => moveIngestPill(animate));
    updateAiContextBar();
  };

  tabs.forEach((t, i) => {
    t.addEventListener('click', () => {
      setIngestMode(t.getAttribute('data-ingest-mode'), { focus: false, animate: true });
    });
    t.addEventListener('keydown', (e) => {
      let nextIdx = null;
      if (e.key === 'ArrowRight') nextIdx = (i + 1) % tabs.length;
      else if (e.key === 'ArrowLeft') nextIdx = (i - 1 + tabs.length) % tabs.length;
      else if (e.key === 'Home') nextIdx = 0;
      else if (e.key === 'End') nextIdx = tabs.length - 1;
      if (nextIdx !== null) {
        e.preventDefault();
        setIngestMode(tabs[nextIdx].getAttribute('data-ingest-mode'), { focus: true, animate: true });
      }
    });
  });

  if (typeof ResizeObserver !== 'undefined' && tabsWrap) {
    const ro = new ResizeObserver(() => moveIngestPill(false));
    ro.observe(tabsWrap);
  }

  setIngestMode('xml', { focus: false, animate: false });
}

function initIngestion() {
  initIngestModeTabs();

  const dropzone = document.getElementById('xml-dropzone');
  const fileInput = document.getElementById('xml-file-input');
  const btnBrowse = document.getElementById('btn-browse-xml');
  const btnSample1 = document.getElementById('btn-load-sample-1');
  const btnSample2 = document.getElementById('btn-load-sample-2');
  const btnInject = document.getElementById('btn-inject-to-graph');
  const btnCommitSingle = document.getElementById('btn-commit-single-invoice');

  if (btnBrowse && fileInput) {
    btnBrowse.addEventListener('click', () => fileInput.click());
  }

  if (fileInput) {
    fileInput.addEventListener('change', (e) => {
      if (e.target.files && e.target.files[0]) {
        uploadXmlFile(e.target.files[0]);
      }
    });
  }

  if (dropzone) {
    dropzone.addEventListener('dragover', (e) => {
      e.preventDefault();
      dropzone.classList.add('dragover');
    });
    dropzone.addEventListener('dragleave', () => dropzone.classList.remove('dragover'));
    dropzone.addEventListener('drop', (e) => {
      e.preventDefault();
      dropzone.classList.remove('dragover');
      if (e.dataTransfer.files && e.dataTransfer.files[0]) {
        uploadXmlFile(e.dataTransfer.files[0]);
      }
    });
  }

  if (btnSample1) {
    btnSample1.addEventListener('click', loadSampleInvoice);
  }

  if (btnSample2) {
    btnSample2.addEventListener('click', loadSyntheticCycleSample);
  }

  if (btnInject) {
    btnInject.addEventListener('click', () => {
      if (!state.parsedInvoice) {
        showToast('Vui lòng nạp hóa đơn trước khi đẩy vào đồ thị', 'danger');
        return;
      }
      showToast('Chỉ xem quan hệ đã có; hóa đơn chưa được ghi vào Neo4j.', 'info');
      switchTab('tab-graph');
      loadSubgraphForCompanies([
        state.parsedInvoice.seller?.tax_id || state.parsedInvoice.seller?.tax_code,
        state.parsedInvoice.buyer?.tax_id || state.parsedInvoice.buyer?.tax_code
      ].filter(Boolean));
    });
  }

  if (btnCommitSingle) {
    btnCommitSingle.addEventListener('click', commitSingleInvoiceToNeo4j);
  }

  // Samples load only on explicit selection.
  initRealDatasetUpload();
}

const REAL_MAPPING_LABELS = [
  ['seller_name', 'Tên Bên Bán / NCC'],
  ['seller_tax_id', 'MST / Mã Bên Bán'],
  ['seller_address', 'Địa chỉ Bên Bán'],
  ['buyer_name', 'Tên Bên Mua / Đơn vị chi'],
  ['buyer_tax_id', 'MST / Mã Bên Mua'],
  ['invoice_number', 'Số Hóa Đơn / Chứng Từ'],
  ['issue_date', 'Ngày Lập / Thanh Toán'],
  ['total_amount', 'Tổng Tiền Thanh Toán'],
  ['currency', 'Tiền tệ'],
  ['item_description', 'Mô tả Hàng Hóa / Khoản Chi'],
  ['contract_number', 'Số Hợp Đồng / PO'],
  ['director_name', 'Giám Đốc / Người Đại Diện'],
  ['bank_account', 'Số Tài Khoản Ngân Hàng'],
  ['country', 'Quốc gia / Khu vực']
];

function initRealDatasetUpload() {
  const section = document.getElementById('real-dataset-section');
  const dropzone = document.getElementById('real-dataset-dropzone');
  const fileInput = document.getElementById('real-dataset-file-input');
  const btnBrowse = document.getElementById('btn-real-browse');
  const btnPreview = document.getElementById('btn-real-preview');
  const btnCommit = document.getElementById('btn-real-ingest-commit');
  const zipSelect = document.getElementById('real-dataset-zip-member');
  const btnViewGraph = document.getElementById('btn-real-view-graph');
  const btnRunRules = document.getElementById('btn-real-run-rules');

  if (!dropzone || !fileInput) return;

  const setSelectedFile = (file) => {
    setIngestMode('dataset', { focus: false, animate: true });
    state.realUpload.file = file;
    state.realUpload.preview = null;
    const lbl = document.getElementById('real-dataset-file-label');
    if (lbl) lbl.textContent = `${file.name} (${(file.size / (1024 * 1024)).toFixed(2)} MB)`;
    if (btnPreview) btnPreview.disabled = false;
    const badge = document.getElementById('real-dataset-status-badge');
    if (badge) badge.textContent = 'Đã chọn tệp · bấm Phân tích';
    updateAiContextBar();
  };

  btnBrowse?.addEventListener('click', () => fileInput.click());
  fileInput.addEventListener('change', (e) => {
    if (e.target.files?.[0]) setSelectedFile(e.target.files[0]);
  });
  dropzone.addEventListener('dragover', (e) => { e.preventDefault(); dropzone.classList.add('dragover'); });
  dropzone.addEventListener('dragleave', () => dropzone.classList.remove('dragover'));
  dropzone.addEventListener('drop', (e) => {
    e.preventDefault();
    e.stopPropagation();
    dropzone.classList.remove('dragover');
    if (e.dataTransfer.files?.[0]) setSelectedFile(e.dataTransfer.files[0]);
  });

  section?.addEventListener('dragover', (e) => e.preventDefault());
  section?.addEventListener('drop', (e) => {
    e.preventDefault();
    if (e.dataTransfer.files?.[0]) setSelectedFile(e.dataTransfer.files[0]);
  });

  btnPreview?.addEventListener('click', () => runRealDatasetPreview());
  zipSelect?.addEventListener('change', () => runRealDatasetPreview(zipSelect.value));
  btnCommit?.addEventListener('click', () => commitRealDatasetIngest());

  btnViewGraph?.addEventListener('click', () => {
    const ids = state.realUpload.sampleCompanyIds || [];
    switchTab('tab-graph');
    if (ids.length) loadSubgraphForCompanies(ids);
  });
  btnRunRules?.addEventListener('click', () => {
    switchTab('tab-rules');
    reRunDetectors();
  });
}

async function runRealDatasetPreview(overrideZipMember = '') {
  const file = state.realUpload.file;
  if (!file) {
    showToast('Vui lòng chọn tệp CSV, ZIP, Parquet hoặc XML trước.', 'danger');
    return;
  }
  const btnPreview = document.getElementById('btn-real-preview');
  const badge = document.getElementById('real-dataset-status-badge');
  if (btnPreview) btnPreview.disabled = true;
  if (badge) badge.textContent = 'Đang phân tích cấu trúc...';

  const form = new FormData();
  form.append('file', file);
  form.append('mode', 'preview');
  form.append('filter_country', document.getElementById('real-dataset-filter-country')?.value.trim() || '');
  form.append('use_ai_mapper', document.getElementById('real-dataset-use-ai')?.checked ? 'true' : 'false');
  if (overrideZipMember) form.append('zip_member', overrideZipMember);

  try {
    const res = await authFetch('/api/invoices/parse-xml', { method: 'POST', body: form });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'Không phân tích được tệp dữ liệu');
    state.realUpload.preview = data;
    renderRealDatasetPreview(data);
    if (badge) badge.textContent = 'Chờ duyệt ánh xạ';
    showToast(`Đã nhận diện: ${data.dataset_kind_label_vi}`, 'success');
  } catch (err) {
    if (badge) badge.textContent = 'Lỗi phân tích';
    showToast(`Lỗi phân tích: ${err.message}`, 'danger');
  } finally {
    if (btnPreview) btnPreview.disabled = false;
  }
}

function renderTaxReview(review) {
  const box = document.getElementById('tax-review');
  if (!box) return;
  box.hidden = !review;
  if (!review) return;
  const {valid, missing, invalid, verify} = review.counts;
  const held = missing + invalid + verify;
  const labels = {missing: 'Thiếu MST', invalid: 'Sai định dạng', verify: 'Cần xác minh'};
  box.innerHTML = `
    <strong>Kiểm tra MST · ${valid + held} dòng VN</strong>
    <p>${valid} đủ điều kiện nạp · ${held} giữ lại</p>
    <p>Thiếu ${missing} · Sai định dạng ${invalid} · Cần xác minh ${verify}</p>
    <details ${held ? '' : 'hidden'}>
      <summary>Rà soát ${review.rows.length} / ${held} dòng</summary>
      <select class="role-select" aria-label="Lọc lỗi MST">
        <option value="">Tất cả lỗi MST</option>
        <option value="missing">Thiếu MST</option>
        <option value="invalid">Sai định dạng</option>
        <option value="verify">Cần xác minh</option>
      </select>
      <div style="max-height:180px;overflow:auto"></div>
      <p role="status"></p>
    </details>`;
  const filter = box.querySelector('select');
  const list = box.querySelector('div');
  const status = box.querySelector('[role="status"]');
  const lookups = new Map();
  function draw() {
    list.innerHTML = review.rows.filter(r => !filter.value || r.reason === filter.value).map(r =>
      `<p>#${r.row} · HĐ ${escapeHTML(r.invoice)} · Bên ${r.side === 'seller' ? 'bán' : 'mua'} ·
      ${labels[r.reason]} ${escapeHTML(r.tax_id)}
      ${r.reason === 'verify' ? `<button type="button" class="btn btn-sm" data-tax="${escapeHTML(r.tax_id)}">Tra cứu</button>` : ''}</p>`
    ).join('');
  }
  filter.onchange = draw;
  draw();
  list.onclick = async event => {
    const id = event.target.dataset.tax;
    if (!id) return;
    status.textContent = 'Đang tra cứu MST…';
    try {
      if (!lookups.has(id)) {
        lookups.set(id, authFetch('/api/workflow/investigate', {
          method: 'POST', headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({question: 'Tra cứu MST ' + id})
        }).then(async res => {
          if (!res.ok) throw new Error();
          return res.json();
        }));
      }
      const data = await lookups.get(id);
      if (data.registry_lookup?.status === 'UNAVAILABLE') lookups.delete(id);
      status.textContent = data.copilot_answer;
    } catch {
      lookups.delete(id);
      status.textContent = 'Chưa thể tra cứu. Hãy thử lại.';
    }
  };
}

function renderRealDatasetPreview(preview) {
  renderTaxReview(preview.tax_review);
  const emptyHint = document.getElementById('real-dataset-empty-hint');
  if (emptyHint) {
    emptyHint.hidden = true;
    emptyHint.style.display = 'none';
  }
  const panel = document.getElementById('real-dataset-preview-panel');
  if (!panel) return;
  panel.hidden = false;
  panel.style.display = 'flex';

  document.getElementById('real-dataset-kind-badge').textContent = preview.dataset_kind_label_vi || preview.dataset_kind;
  const sourceLabels = {
    preset_detector: 'Nhận diện chuẩn hóa: Tự động chính xác',
    ollama_ai_mapper: 'Ánh xạ: Mô hình AI [SCHEMA_MAP] (graphai-qwen38-27b)',
    heuristic_alias: 'Ánh xạ: Suy luận tên cột',
    native_xml: 'Parser XML Việt Nam chuẩn'
  };
  document.getElementById('real-dataset-map-source-badge').textContent = sourceLabels[preview.mapping_source] || preview.mapping_source;

  const aiNoteEl = document.getElementById('real-dataset-ai-note');
  if (aiNoteEl) {
    if (preview.ai_mapper_note) {
      aiNoteEl.textContent = preview.ai_mapper_note;
      aiNoteEl.style.display = 'block';
    } else {
      aiNoteEl.style.display = 'none';
    }
  }

  const zipWrap = document.getElementById('real-dataset-zip-wrap');
  const zipSel = document.getElementById('real-dataset-zip-member');
  if (zipWrap && zipSel) {
    const csvMembers = (preview.zip_members || []).filter(m => m.toLowerCase().endsWith('.csv'));
    if (csvMembers.length > 1 && preview.dataset_kind !== 'icij_offshore_leaks') {
      zipWrap.style.display = 'flex';
      zipSel.innerHTML = csvMembers.map(m =>
        `<option value="${escapeHTML(m)}" ${m === preview.selected_zip_member ? 'selected' : ''}>${escapeHTML(m)}</option>`
      ).join('');
    } else {
      zipWrap.style.display = 'none';
    }
  }

  const grid = document.getElementById('real-dataset-mapping-grid');
  const headers = preview.headers || [];
  const curMap = preview.mapping || {};
  if (grid) {
    if (preview.dataset_kind === 'einvoice_xml' || preview.dataset_kind === 'icij_offshore_leaks') {
      grid.innerHTML = `<div class="real-map-item"><label>Chế độ chuyên biệt</label><span>${escapeHTML(preview.dataset_kind_label_vi)} (tự động ánh xạ đầy đủ các bảng liên kết)</span></div>`;
    } else {
      grid.innerHTML = REAL_MAPPING_LABELS.map(([field, label]) => {
        const selectedVal = curMap[field] || '';
        const options = [`<option value="">-- Không ánh xạ --</option>`]
          .concat(headers.map(h => `<option value="${escapeHTML(h)}" ${h === selectedVal ? 'selected' : ''}>${escapeHTML(h)}</option>`))
          .join('');
        return `<div class="real-map-item"><label for="map-sel-${field}">${escapeHTML(label)}</label><select id="map-sel-${field}" data-map-field="${field}" class="role-select">${options}</select></div>`;
      }).join('');
    }
  }

  const table = document.getElementById('real-dataset-preview-table');
  if (table) {
    const showHeaders = headers.slice(0, 8);
    const colSpan = Math.max(1, showHeaders.length || 8);
    const thead = table.querySelector('thead');
    const tbody = table.querySelector('tbody');
    thead.innerHTML = `<tr>${showHeaders.map(h => `<th title="${escapeHTML(h)}">${escapeHTML(h)}</th>`).join('')}</tr>`;
    const rows = preview.sample_rows || [];
    tbody.innerHTML = rows.length
      ? rows.map(r => `<tr>${showHeaders.map(h => {
          const fullVal = String(r[h] ?? '');
          return `<td title="${escapeHTML(fullVal)}">${escapeHTML(fullVal.slice(0, 80))}</td>`;
        }).join('')}</tr>`).join('')
      : `<tr><td colspan="${colSpan}" class="table-empty-cell">Không có dòng dữ liệu mẫu</td></tr>`;
  }
}

async function commitRealDatasetIngest() {
  const file = state.realUpload.file;
  if (!file) return;
  const clearExisting = Boolean(document.getElementById('real-dataset-clear-existing')?.checked);
  if (clearExisting && !window.confirm('CẢNH BÁO: Bạn đang chọn XÓA toàn bộ đồ thị Neo4j cũ trước khi nạp bộ mới. Tiếp tục?')) {
    return;
  }

  const btnCommit = document.getElementById('btn-real-ingest-commit');
  const badge = document.getElementById('real-dataset-status-badge');
  if (btnCommit) btnCommit.disabled = true;
  if (badge) badge.textContent = 'Đang nạp Neo4j...';

  const mappingPayload = {};
  document.querySelectorAll('#real-dataset-mapping-grid select[data-map-field]').forEach(sel => {
    if (sel.value) mappingPayload[sel.getAttribute('data-map-field')] = sel.value;
  });

  const form = new FormData();
  form.append('file', file);
  form.append('mode', 'ingest');
  form.append('max_rows', document.getElementById('real-dataset-max-rows')?.value || '500');
  form.append('filter_country', document.getElementById('real-dataset-filter-country')?.value.trim() || '');
  form.append('clear_existing', clearExisting ? 'true' : 'false');
  const sharedStrategy = document.getElementById('real-dataset-shared-strategy')?.value;
  if (sharedStrategy) form.append('shared_edge_strategy', sharedStrategy);
  const loaderBatchSize = document.getElementById('real-dataset-batch-size')?.value;
  if (loaderBatchSize) form.append('loader_batch_size', loaderBatchSize);
  const zipMember = document.getElementById('real-dataset-zip-member')?.value;
  if (zipMember) form.append('zip_member', zipMember);
  if (Object.keys(mappingPayload).length) form.append('mapping_json', JSON.stringify(mappingPayload));

  try {
    const res = await authFetch('/api/invoices/parse-xml', { method: 'POST', body: form });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'Lỗi nạp dữ liệu vào Neo4j');

    state.realUpload.sampleCompanyIds = data.sample_company_ids || [];
    const resCard = document.getElementById('real-dataset-result-card');
    const resText = document.getElementById('real-dataset-result-text');
    if (resCard && resText) {
      resCard.hidden = false;
      resCard.style.display = 'flex';
      resText.textContent =
        `Nạp thành công [${data.dataset_kind}]: ${data.companies_merged} Doanh nghiệp, ` +
        `${data.invoices_merged} Hóa đơn, ${data.items_merged} Dòng hàng, ` +
        `${data.payments_merged} Thanh toán, ${data.persons_merged} Giám đốc, ${data.blacklist_merged} Blacklist.`;
    }
    if (badge) badge.textContent = 'Đã nạp vào Neo4j';
    showToast(`Đã nạp xong ${data.companies_merged} thực thể vào Neo4j!`, 'success');
    fetchSystemStatus();
  } catch (err) {
    if (badge) badge.textContent = 'Nạp thất bại';
    showToast(`Lỗi nạp Neo4j: ${err.message}`, 'danger');
  } finally {
    if (btnCommit) btnCommit.disabled = false;
    applyRbacPermissions();
  }
}

async function uploadXmlFile(file) {
  showToast(`Đang phân tích hóa đơn: ${file.name}...`, 'info');
  state.singleInvoiceFile = file;
  const formData = new FormData();
  formData.append('file', file);

  try {
    const res = await authFetch('/api/invoices/parse-xml', {
      method: 'POST',
      body: formData
    });
    if (!res.ok) {
      const err = await res.json();
      throw new Error(err.detail || 'Lỗi bóc tách hóa đơn');
    }
    const data = await res.json();
    renderInvoicePreview(data.parsed, data.gdt_risk_screening || null);
    showToast(`Bóc tách thành công hóa đơn: ${data.parsed.invoice_number || file.name}`, 'success');
  } catch (err) {
    showToast(`Lỗi: ${err.message}`, 'danger');
  }
}

async function commitSingleInvoiceToNeo4j() {
  if (!state.singleInvoiceFile) {
    showToast('Chỉ tệp XML/PDF tải từ máy mới ghi thẳng vào Neo4j; hãy chọn tệp hoặc dùng nút Đối chiếu.', 'warning');
    return;
  }
  const btn = document.getElementById('btn-commit-single-invoice');
  if (btn) btn.disabled = true;
  const formData = new FormData();
  formData.append('file', state.singleInvoiceFile);
  formData.append('mode', 'ingest');
  try {
    const res = await authFetch('/api/invoices/parse-xml', { method: 'POST', body: formData });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'Không ghi được hóa đơn vào Neo4j');
    showToast(`Đã ghi hóa đơn vào Neo4j (${data.invoices_merged || 1} hóa đơn).`, 'success');
    await fetchSystemStatus();
    const companyIds = data.sample_company_ids || [
      state.parsedInvoice?.seller?.tax_id || state.parsedInvoice?.seller?.tax_code,
      state.parsedInvoice?.buyer?.tax_id || state.parsedInvoice?.buyer?.tax_code
    ].filter(Boolean);
    switchTab('tab-graph');
    if (companyIds.length) {
      loadSubgraphForCompanies(companyIds);
    }
  } catch (err) {
    showToast(`Lỗi ghi Neo4j: ${err.message}`, 'danger');
  } finally {
    if (btn) btn.disabled = false;
    applyRbacPermissions();
  }
}

async function loadSampleInvoice() {
  try {
    const res = await authFetch('/api/invoices/sample');
    if (!res.ok) throw new Error('Không tải được mẫu hóa đơn');
    const data = await res.json();
    state.singleInvoiceFile = null;
    renderInvoicePreview({ ...data.parsed, is_demo: true });
    showToast('Đã nạp XML mẫu; chưa ghi vào đồ thị.', 'info');
  } catch (err) {
    console.error(err);
  }
}

function loadSyntheticCycleSample() {
  state.singleInvoiceFile = null;
  const mockCycleInvoice = {
    is_demo: true,
    invoice_number: "0045812",
    invoice_series: "1C26COT",
    issue_date: "2026-03-15",
    tax_authority_code: "DE000000000000000000000000000001",
    total_amount: 4500000000,
    seller: {
      tax_code: "3398780157-083",
      legal_name: "Công ty Cổ phần Xây Dựng Nam Phát",
      address: "Số 45 Lê Duẩn, Phường Bến Nghé, Quận 1, TP. Hồ Chí Minh"
    },
    buyer: {
      tax_code: "3859710725",
      legal_name: "Công ty TNHH Vận Tải & Dịch Vụ Á Châu",
      address: "Tầng 5 Tòa nhà Landmark, Ba Đình, Hà Nội"
    },
    items: [
      { name: "Dịch vụ vận chuyển cấu kiện bê tông đúc sẵn", unit: "Chuyến", quantity: 15, unit_price: 250000000, tax_rate: "10%", amount: 3750000000 },
      { name: "Chi phí cầu đường & bến bãi chuyên dùng", unit: "Gói", quantity: 1, unit_price: 750000000, tax_rate: "10%", amount: 750000000 }
    ],
    signatures: [{ signer_name: "NGUYỄN VĂN AN", signed_at: "2026-03-15T10:30:00Z" }]
  };
  renderInvoicePreview(mockCycleInvoice);
  showToast('DEMO: hóa đơn giả lập, không phải bằng chứng giao dịch.', 'info');
}

function renderInvoiceTaxBadgeHtml(taxId, screeningEntry) {
  const safeTax = escapeHTML(taxId || '--');
  if (!screeningEntry || !screeningEntry.matched) {
    return `MST: ${safeTax}`;
  }
  const count = Number(screeningEntry.notice_count || 0);
  const provs = escapeHTML((screeningEntry.provinces || []).join(', ') || 'GDT');
  const latestDate = escapeHTML(screeningEntry.latest_notice_date || '--');
  const tip = escapeHTML(
    `Tín hiệu sàng lọc lịch sử GDT (${count} công bố tại ${provs}, gần nhất ${latestDate}). ${screeningEntry.disclaimer_vi || ''}`
  );
  return `MST: ${safeTax} <span class="tab-badge" style="margin-left:4px; background:rgba(245,158,11,0.14); color:#b45309; border-color:rgba(245,158,11,0.35);" title="${tip}">GDT lịch sử: ${escapeHTML(String(count))}</span>`;
}

function renderInvoicePreview(inv, gdtScreening = null) {
  if (!inv) return;
  state.parsedInvoice = inv;
  const ingestBadge = document.getElementById('tab-ingest-badge');
  if (ingestBadge) ingestBadge.textContent = inv.is_demo ? 'DEMO' : 'Đã phân tích';

  document.getElementById('inv-header-number').textContent = `HĐ #${inv.invoice_number || '000000'}`;
  document.getElementById('inv-header-meta').textContent = `Ký hiệu: ${inv.invoice_series || '--'} | Ngày lập: ${inv.issue_date || '--'}`;

  // Seller
  const seller = inv.seller || {};
  const sellerTax = seller.tax_id || seller.tax_code || '';
  document.getElementById('inv-seller-name').textContent = seller.name || seller.legal_name || '--';
  document.getElementById('inv-seller-tax').innerHTML = renderInvoiceTaxBadgeHtml(sellerTax, gdtScreening?.seller);
  document.getElementById('inv-seller-addr').textContent = seller.address || '--';

  // Buyer
  const buyer = inv.buyer || {};
  const buyerTax = buyer.tax_id || buyer.tax_code || '';
  document.getElementById('inv-buyer-name').textContent = buyer.name || buyer.legal_name || '--';
  document.getElementById('inv-buyer-tax').innerHTML = renderInvoiceTaxBadgeHtml(buyerTax, gdtScreening?.buyer);
  document.getElementById('inv-buyer-addr').textContent = buyer.address || '--';

  // Items Table
  const tbody = document.getElementById('inv-items-tbody');
  tbody.innerHTML = '';
  const items = inv.items || [];
  if (items.length === 0) {
    tbody.innerHTML = '<tr><td colspan="6" class="table-empty-cell">Không có chi tiết hàng hóa</td></tr>';
  } else {
    items.forEach(it => {
      const itemName = it.name || it.item_name || '--';
      const unitLabel = it.unit || 'Lần';
      const row = document.createElement('tr');
      row.innerHTML = `
        <td class="col-item-name" title="${escapeHTML(itemName)}">${escapeHTML(itemName)}</td>
        <td class="col-unit" title="${escapeHTML(unitLabel)}">${escapeHTML(unitLabel)}</td>
        <td class="col-qty col-num">${escapeHTML(it.quantity ?? 1)}</td>
        <td class="col-price col-num">${formatVND(it.unit_price)}</td>
        <td class="col-vat col-num">${escapeHTML(it.tax_rate || '10%')}</td>
        <td class="col-amount col-num" style="font-weight: 600;">${formatVND(it.amount ?? it.total_amount)}</td>
      `;
      tbody.appendChild(row);
    });
  }

  // Summary
  document.getElementById('inv-cqt-code').textContent = inv.tax_authority_code || 'Chưa cấp mã';
  document.getElementById('inv-total-amount').textContent = formatVND(inv.total_amount);

  // Signature status badge
  const sigBadge = document.getElementById('inv-signature-badge');
  if (sigBadge) {
    const status = inv.signature_verification_status;
    if (inv.is_demo) {
      sigBadge.className = 'invoice-badge-verified badge-demo';
      sigBadge.textContent = 'Mẫu thử nghiệm (Demo)';
    } else if (status === 'VALID_TRUSTED') {
      sigBadge.className = 'invoice-badge-verified badge-valid';
      sigBadge.textContent = 'Chữ ký hợp lệ & Đã tin cậy (CA)';
    } else if (status === 'VALID_UNTRUSTED') {
      sigBadge.className = 'invoice-badge-verified badge-untrusted';
      sigBadge.textContent = 'Toàn vẹn mật mã (Chưa xác minh CA)';
    } else if (status === 'INVALID') {
      sigBadge.className = 'invoice-badge-verified badge-invalid';
      sigBadge.textContent = 'Chữ ký không hợp lệ';
    } else {
      sigBadge.className = 'invoice-badge-verified';
      sigBadge.textContent = 'Chưa xác minh chữ ký số';
    }
  }

  updateAiContextBar();
}

// ==========================================================================
// 3. Tab 2: Rule Engine (R001 - R008)
// ==========================================================================
let syncRuleFilterPill = () => {};

function initRulesEngine() {
  const filterWrap = document.getElementById('rule-badges-filter');
  const rulePill = filterWrap?.querySelector?.('.rule-filter-pill');
  const filterChips = Array.from(
    document.querySelectorAll('#rule-badges-filter .rule-filter-chip, #tab-rules .rule-filter-chip[data-rule]')
  );

  syncRuleFilterPill = (animate = true) => {
    if (!filterWrap || !rulePill || !filterChips.length) return;
    const activeChip = filterChips.find(c => c.classList?.contains?.('active')) || filterChips[0];
    if (!activeChip || !activeChip.offsetWidth || !activeChip.offsetHeight) return;

    const reducedMotion = window.matchMedia?.('(prefers-reduced-motion: reduce)')?.matches;
    const useAnim = animate && !reducedMotion;
    if (!useAnim) rulePill.style.transition = 'none';

    rulePill.style?.setProperty?.('--rx', `${activeChip.offsetLeft}px`);
    rulePill.style?.setProperty?.('--ry', `${activeChip.offsetTop}px`);
    rulePill.style?.setProperty?.('--rw', `${activeChip.offsetWidth}px`);
    rulePill.style?.setProperty?.('--rh', `${activeChip.offsetHeight}px`);
    filterWrap.classList?.add?.('has-pill');

    if (!useAnim) {
      void rulePill.offsetWidth;
      rulePill.style.transition = '';
    }
  };

  filterChips.forEach(chip => {
    chip.addEventListener?.('click', () => {
      filterChips.forEach(c => c.classList?.remove?.('active'));
      chip.classList?.add?.('active');
      state.activeRuleFilter = chip.getAttribute?.('data-rule');
      syncRuleFilterPill(true);
      applyFindingsFilter();
    });
  });

  if (typeof ResizeObserver !== 'undefined' && filterWrap) {
    const ro = new ResizeObserver(() => syncRuleFilterPill(false));
    ro.observe(filterWrap);
  }
  requestAnimationFrame(() => syncRuleFilterPill(false));

  const slider = document.getElementById('min-score-slider');
  const scoreVal = document.getElementById('min-score-val');
  if (slider && scoreVal) {
    slider.addEventListener('input', (e) => {
      state.minScore = Number(e.target.value);
      scoreVal.textContent = state.minScore;
      applyFindingsFilter();
    });
  }

  const btnReRun = document.getElementById('btn-re-run-detectors');
  if (btnReRun) {
    btnReRun.addEventListener('click', reRunDetectors);
  }
}

async function fetchFindings() {
  try {
    const res = await authFetch('/api/rules/findings');
    const data = await res.json();
    state.findings = Array.isArray(data) ? data : [];
    document.getElementById('tab-rules-badge').textContent = state.findings.length;
    applyFindingsFilter();
    populateReportTable();
    document.getElementById('kpi-cycles-val').textContent = state.findings.filter(f => ['R001', 'R008'].includes(f.rule_id)).length;
    document.getElementById('kpi-shells-val').textContent = state.findings.filter(f => f.rule_id === 'R002').length;
    if (state.graph.nodes.length === 0 && !state.graph.isLoading && state.findings.length > 0) {
      loadSubgraphForCompanies(state.findings[0]?.companies || [], { silent: state.activeTab !== 'tab-graph' });
    }
  } catch (err) {
    console.error('Failed to fetch findings:', err);
  }
}

function applyFindingsFilter() {
  state.filteredFindings = state.findings.filter(item => {
    const score = Number(item.risk_score || 0);
    if (score < state.minScore) return false;
    if (state.activeRuleFilter !== 'ALL' && item.rule_id !== state.activeRuleFilter) return false;
    return true;
  });
  renderFindingsGrid();
}

function renderFindingsGrid() {
  const container = document.getElementById('findings-cards-container');
  if (!container) return;
  container.innerHTML = '';

  if (state.filteredFindings.length === 0) {
    container.innerHTML = `
      <div style="grid-column: 1 / -1; text-align: center; padding: 3rem 1.5rem; background: var(--bg-surface); border-radius: var(--radius-md); border: 1px dashed var(--border-subtle);">
        <div style="font-weight: 600; font-size: 1rem; color: var(--text-main);">Không có cảnh báo nào phù hợp với bộ lọc</div>
        <div style="color: var(--text-muted); font-size: 0.82rem; margin-top: 0.35rem;">Thử hạ thấp điểm rủi ro tối thiểu hoặc chọn "Tất Cả" luật.</div>
      </div>
    `;
    return;
  }

  state.filteredFindings.forEach(f => {
    const card = document.createElement('div');
    card.className = 'finding-card';
    const independent = f.rule_id === 'GNN';
    const isCritical = !independent && (f.risk_score || 0) >= 85;

    const companies = f.companies || [];
    const compChips = companies.slice(0, 4).map(c => `<span class="company-chip">MST: ${escapeHTML(c)}</span>`).join('');

    const riskTypeVi = independent ? 'GNN phát hiện cụm giao dịch cần xác minh' : formatRiskTypeVi(f.risk_type);
    const priorityText = independent ? 'REVIEW · Chưa có cảnh báo quy tắc'
      : f.priority_rank ? `Ưu tiên #${f.priority_rank} · ${f.priority} · Điểm xếp hạng ${f.priority_score} · GNN ${f.priority_gnn}` : '';

    card.innerHTML = `
      <div class="finding-card-header">
        <span class="rule-tag ${isCritical ? 'critical' : ''}" title="${escapeHTML(f.risk_type || '')}">${independent ? 'GNN độc lập' : 'Quy tắc ' + escapeHTML(f.rule_id || 'R001')}</span>
        <span class="risk-score-badge ${isCritical ? 'critical' : 'high'}">
          ${Number(f.risk_score || 0).toFixed(1)} / 100
        </span>
      </div>

      <div class="finding-title" title="${escapeHTML(riskTypeVi)}">${escapeHTML(riskTypeVi)}</div>
      ${priorityText ? `<strong>${escapeHTML(priorityText)}</strong>` : ''}
      ${f.priority_path?.length ? `<details><summary>Đường dẫn GNN</summary><small style="overflow-wrap:anywhere">${escapeHTML(f.priority_path.join(' → '))}</small></details>` : ''}
      <div class="finding-explanation">${escapeHTML(f.explanation || 'Không có mô tả chi tiết')}</div>

      <div style="font-size: 0.75rem; color: var(--text-dim); margin-bottom: 0.35rem;">Doanh nghiệp liên đới:</div>
      <div class="finding-companies-row">
        ${compChips || '<span style="color: var(--text-dim); font-size: 0.75rem;">Không có MST trực tiếp</span>'}
        ${companies.length > 4 ? `<span class="company-chip">+${companies.length - 4} khác</span>` : ''}
      </div>

      <div class="finding-actions-row">
        <button class="btn btn-sm btn-outline-primary" data-action="graph" data-id="${escapeHTML(f.finding_id)}">
          Xem Đồ Thị
        </button>
        <button class="btn btn-sm btn-outline-primary" data-action="agent" data-id="${escapeHTML(f.finding_id)}">
          Điều Tra AI
        </button>
        <button class="btn btn-sm btn-primary" data-action="ticket" data-id="${escapeHTML(f.finding_id)}">
          Tạo Ticket
        </button>
      </div>
    `;

    card.addEventListener('click', (e) => {
      if (e.target.closest('button')) return;
      state.currentFinding = f;
      state.currentFindingId = f.finding_id;
      updateAiContextBar();
    });

    // Action button listeners
    card.querySelector('[data-action="graph"]').addEventListener('click', () => {
      state.currentFinding = f;
      state.currentFindingId = f.finding_id;
      switchTab('tab-graph');
      loadSubgraphForCompanies(f.companies || []);
    });

    card.querySelector('[data-action="agent"]').addEventListener('click', () => {
      state.currentFinding = f;
      state.currentFindingId = f.finding_id;
      switchTab('tab-agent');
      runAgentInvestigation(f.finding_id);
    });

    card.querySelector('[data-action="ticket"]').addEventListener('click', () => {
      state.currentFinding = f;
      state.currentFindingId = f.finding_id;
      updateAiContextBar();
      createTicketFromFinding(f);
    });

    container.appendChild(card);
  });
}

async function reRunDetectors() {
  showToast('Đang quét quy tắc và xếp ưu tiên điều tra bằng GNN…', 'info');
  try {
    const res = await authFetch('/api/rules/run', { method: 'POST' });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'Chưa chạy được bộ luật');
    state.findings = data.findings || [];
    document.getElementById('tab-rules-badge').textContent = state.findings.length;
    applyFindingsFilter();
    populateReportTable();
    const g = data.gnn_priority;
    const note = g?.status === 'unavailable' ? 'GNN không khả dụng, giữ kết quả quy tắc.'
      : `GNN đề xuất ${g?.independent || 0} cụm độc lập.${g?.status === 'partial' ? ' Một số hồ sơ chưa xếp hạng.' : ''}`;
    showToast(`Có ${state.findings.length} hồ sơ. ${note}`, g?.status === 'ok' ? 'success' : 'info');
  } catch (err) {
    showToast(`Lỗi quét: ${err.message}`, 'danger');
  }
}

async function createTicketFromFinding(finding) {
  try {
    const res = await authFetch('/api/tickets/create', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        finding_id: finding.finding_id || 'FND-001',
        risk_score: finding.risk_score || 85.0,
        summary: finding.explanation || finding.risk_type || 'Cảnh báo rủi ro phát hiện bởi GraphAI'
      })
    });
    if (!res.ok) throw new Error('Không tạo được ticket');
    const newTicket = await res.json();
    showToast(`Đã tạo thành công Ticket ${newTicket.ticket_id}`, 'success');
    await fetchTickets();
    populateReportTable();
  } catch (err) {
    showToast(`Lỗi: ${err.message}`, 'danger');
  }
}

// ==========================================================================
// 4. Tab 3: Interactive Knowledge Graph Explorer (Ego-Cluster + Split-Horizon)
// ==========================================================================
let canvas, ctx;
let animFrameId = null;

const ENTITY_TYPE_META = {
  Company: { abbr: 'DN', nameVi: 'Doanh nghiệp', color: '#1e40af', col: 1 },
  Person: { abbr: 'CN', nameVi: 'Cá nhân / Giám đốc', color: '#b45309', col: 0 },
  Address: { abbr: 'ĐC', nameVi: 'Địa chỉ ĐKKD', color: '#0f766e', col: 0 },
  Invoice: { abbr: 'HĐ', nameVi: 'Hóa đơn', color: '#0284c7', col: 2 },
  BankAccount: { abbr: 'TK', nameVi: 'Tài khoản NH', color: '#15803d', col: 0 },
  CommercialTransaction: { abbr: 'GD', nameVi: 'Giao dịch thương mại', color: '#475569', col: 2 },
  BusinessEvent: { abbr: 'SK', nameVi: 'Sự kiện nghiệp vụ', color: '#64748b', col: 4 },
  InvoiceItem: { abbr: 'HH', nameVi: 'Hạng mục hàng hóa', color: '#0ea5e9', col: 2 },
  Contract: { abbr: 'HĐK', nameVi: 'Hợp đồng kinh tế', color: '#4f46e5', col: 2 },
  Asset: { abbr: 'TS', nameVi: 'Tài sản', color: '#7c3aed', col: 2 },
  RegulatoryBody: { abbr: 'CQ', nameVi: 'Cơ quan quản lý', color: '#334155', col: 0 },
  Other: { abbr: 'KH', nameVi: 'Thực thể khác', color: '#64748b', col: 2 },
  Payment: { abbr: 'TT', nameVi: 'Dòng tiền', color: '#dc2626', col: 4 },
  PaymentAllocation: { abbr: 'PB', nameVi: 'Phân bổ thanh toán', color: '#e11d48', col: 4 }
};

const PROP_LABEL_VI = {
  name: 'Tên thực thể',
  tax_id: 'Mã số thuế / Mã định danh',
  invoice_number: 'Số hóa đơn',
  invoice_key: 'Mã chứng từ HĐ',
  issue_date: 'Ngày lập hóa đơn',
  total_amount: 'Tổng giá trị',
  currency: 'Tiền tệ',
  account_number: 'Số tài khoản NH',
  bank_name: 'Ngân hàng',
  address_key: 'Mã chuẩn hóa địa chỉ',
  normalized_text: 'Địa chỉ đăng ký',
  uid: 'Mã định danh',
  payment_id: 'Mã lệnh chi',
  payment_date: 'Ngày thanh toán',
  amount: 'Số tiền',
  transaction_key: 'Mã giao dịch',
  transaction_date: 'Ngày giao dịch',
  status: 'Trạng thái',
  source_file: 'Tệp nguồn dữ liệu'
};

const LAYERED_COLUMN_DEFS = [
  { idx: 0, title: '1. Định danh chung', sub: 'TK NH · Địa chỉ · Giám đốc' },
  { idx: 1, title: '2. Bên bán', sub: 'Doanh nghiệp phát hành' },
  { idx: 2, title: '3. Hóa đơn', sub: 'Chứng từ thuế GTGT' },
  { idx: 3, title: '4. Bên mua', sub: 'Doanh nghiệp thụ hưởng' },
  { idx: 4, title: '5. Dòng tiền', sub: 'Ủy nhiệm chi · Ngân hàng' }
];

function getEntityMetaVi(type) {
  return ENTITY_TYPE_META[type] || { abbr: 'TT', nameVi: type || 'Thực thể', color: '#64748b', col: 2 };
}

function getShortBusinessKey(node) {
  if (!node) return '';
  if (node.isCluster) return `${node.clusterCount} thực thể`;
  const props = node.properties || {};
  return String(
    props.tax_id ||
    props.invoice_number ||
    props.account_number ||
    props.payment_id ||
    props.address_key ||
    props.uid ||
    props.invoice_key ||
    ''
  );
}

function syncGraphToolbarButtons() {
  const layoutLabelMap = {
    ego: 'Bố cục: Đồng tâm',
    force: 'Bố cục: Mạng cụm',
    layered: 'Bố cục: Luồng'
  };
  const btnLayout = document.getElementById('btn-toggle-graph-layout');
  if (btnLayout) {
    btnLayout.textContent = layoutLabelMap[state.graph.layoutMode] || 'Bố cục: Đồng tâm';
    btnLayout.className = 'btn btn-sm btn-outline-primary graph-legacy-cycle-btn';
    btnLayout.setAttribute?.('aria-pressed', String(state.graph.layoutMode !== 'ego'));
  }

  document.querySelectorAll('#graph-layout-switcher [data-graph-layout]').forEach(btn => {
    const active = btn.getAttribute('data-graph-layout') === state.graph.layoutMode;
    btn.classList?.toggle?.('is-active', active);
    btn.setAttribute?.('aria-pressed', String(active));
  });

  document.querySelectorAll('#graph-hop-switcher [data-graph-hop]').forEach(btn => {
    const active = Number(btn.getAttribute('data-graph-hop')) === Number(state.graph.hopDepth);
    btn.classList?.toggle?.('is-active', active);
    btn.setAttribute?.('aria-pressed', String(active));
  });

  const capSelect = document.getElementById('graph-node-cap');
  if (capSelect) capSelect.value = String(state.graph.nodeCap || 200);

  const btnOverview = document.getElementById('btn-graph-overview');
  if (btnOverview) {
    btnOverview.classList?.toggle?.('is-active', Boolean(state.graph.isOverviewMode));
    btnOverview.setAttribute?.('aria-pressed', String(Boolean(state.graph.isOverviewMode)));
  }

  const btnExpandAll = document.getElementById('btn-graph-expand-all');
  if (btnExpandAll) {
    btnExpandAll.textContent = state.graph.isOverviewMode
      ? 'Mở hết siêu cụm'
      : (state.graph.expandAllClusters ? 'Thu gọn cụm lớn' : 'Mở hết cụm con');
    btnExpandAll.setAttribute?.('aria-pressed', String(Boolean(state.graph.expandAllClusters)));
  }

  const btnBundle = document.getElementById('btn-toggle-edge-bundling');
  if (btnBundle) {
    btnBundle.textContent = state.graph.bundleEdges ? 'Gộp cạnh: Bật' : 'Gộp cạnh: Tắt';
    btnBundle.className = 'btn btn-sm btn-outline-primary';
    btnBundle.setAttribute?.('aria-pressed', String(state.graph.bundleEdges));
  }

  const btnDerived = document.getElementById('btn-toggle-derived-links');
  if (btnDerived) {
    btnDerived.textContent = state.graph.showDerivedLinks ? 'Liên kết gián tiếp: Bật' : 'Liên kết gián tiếp: Tắt';
    btnDerived.className = 'btn btn-sm btn-outline-primary';
    btnDerived.setAttribute?.('aria-pressed', String(state.graph.showDerivedLinks));
  }

  const btnFs = document.getElementById('btn-graph-fullscreen');
  if (btnFs) {
    btnFs.textContent = state.graph.isFullscreen ? 'Thu nhỏ màn hình' : 'Toàn màn hình';
    btnFs.setAttribute?.('aria-pressed', String(Boolean(state.graph.isFullscreen)));
  }

  const wrapper = document.getElementById('graph-wrapper');
  wrapper?.classList?.toggle?.('is-fullscreen', Boolean(state.graph.isFullscreen));
  const tabHost = document.getElementById('tab-graph');
  tabHost?.classList?.toggle?.('is-fullscreen-host', Boolean(state.graph.isFullscreen));

  const dock = document.getElementById('graph-bottom-dock');
  dock?.classList?.toggle?.('is-collapsed', Boolean(state.graph.dockCollapsed));
  const btnDockToggle = document.getElementById('btn-toggle-graph-dock');
  if (btnDockToggle) {
    btnDockToggle.textContent = state.graph.dockCollapsed ? 'Mở bảng chi tiết' : 'Thu gọn bảng';
  }

  document.querySelectorAll('#graph-entity-filters [data-entity-type]').forEach(chip => {
    const etype = chip.getAttribute('data-entity-type');
    const isHidden = Boolean(etype && state.graph.hiddenTypes.has(etype));
    chip.classList?.toggle?.('is-hidden', isHidden);
    chip.setAttribute?.('aria-pressed', String(!isHidden));
  });

  const lanesBar = document.querySelector('.graph-lanes-bar');
  if (lanesBar) {
    lanesBar.hidden = state.graph.layoutMode !== 'layered' || !(state.graph.activeColumns || []).length;
  }
}

function switchGraphDockTab(tabName) {
  state.graph.activeDockTab = tabName || 'inspector';
  document.querySelectorAll('.graph-dock-tab[data-dock-tab]').forEach(btn => {
    const active = btn.getAttribute('data-dock-tab') === state.graph.activeDockTab;
    btn.classList?.toggle?.('is-active', active);
    btn.setAttribute?.('aria-selected', String(active));
  });
  ['inspector', 'relations', 'cypher'].forEach(name => {
    const panel = document.getElementById(`dock-panel-${name}`);
    if (panel) {
      const active = name === state.graph.activeDockTab;
      panel.hidden = !active;
      panel.classList?.toggle?.('is-active', active);
    }
  });
}

function renderGraphBreadcrumbs() {
  const bar = document.getElementById('graph-breadcrumb-bar');
  if (!bar) return;
  const crumbs = state.graph.breadcrumbs || [];
  if (!crumbs.length) {
    bar.innerHTML = '<span class="crumb-muted">Sẵn sàng nạp đồ thị tri thức Neo4j</span>';
    return;
  }
  bar.innerHTML = crumbs.map((crumb, idx) => {
    const isLast = idx === crumbs.length - 1;
    const label = escapeHTML(crumb.label || 'Đồ thị');
    const sep = idx > 0 ? '<span class="graph-crumb-sep">›</span>' : '';
    if (isLast) {
      return `${sep}<span class="graph-crumb-current" title="${label}">${label}</span>`;
    }
    return `${sep}<button type="button" class="graph-crumb-btn" data-crumb-idx="${idx}" title="${label}">${label}</button>`;
  }).join('');

  bar.querySelectorAll?.('.graph-crumb-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      const idx = Number(btn.getAttribute('data-crumb-idx'));
      const chosen = (state.graph.breadcrumbs || [])[idx];
      if (!chosen) return;
      state.graph.breadcrumbs = state.graph.breadcrumbs.slice(0, idx + 1);
      if (chosen.mode === 'overview') {
        loadGraphOverview();
      } else if (chosen.nodeId) {
        const existing = (state.graph.nodes || []).find(n => n.id === chosen.nodeId) || { id: chosen.nodeId, label: chosen.label };
        expandNodeInPlace(existing, { limit: Math.min(state.graph.nodeCap || 200, 140), hop: Math.min(2, state.graph.hopDepth || 2), makeCenter: true, append: false, skipCrumb: true });
      } else if (chosen.taxIds?.length) {
        loadSubgraphForCompanies(chosen.taxIds);
      }
    });
  });
}

function updateGraphStatsHud() {
  const pill = document.getElementById('graph-stats-pill');
  const rawNodes = state.graph.nodes || [];
  const rawEdges = state.graph.edges || [];
  const dispNodes = state.graph.displayNodes || [];
  const clusterCount = dispNodes.filter(n => n.isCluster).length;
  const totalDb = state.graph.lastMeta?.total_db_nodes || state.status?.neo4j?.nodes || null;

  const countsByType = new Map();
  rawNodes.forEach(n => {
    countsByType.set(n.type, (countsByType.get(n.type) || 0) + 1);
  });
  document.querySelectorAll('[data-type-count]').forEach(el => {
    const t = el.getAttribute('data-type-count');
    el.textContent = String(countsByType.get(t) || 0);
  });

  if (!pill) return;
  if (rawNodes.length === 0) {
    pill.textContent = totalDb
      ? `Neo4j: ${Number(totalDb).toLocaleString('vi-VN')} nút sẵn sàng`
      : '0 thực thể · 0 quan hệ';
    return;
  }
  if (state.graph.isOverviewMode) {
    const dbText = totalDb ? ` / ${Number(totalDb).toLocaleString('vi-VN')} nút DB` : '';
    pill.textContent = `Bản đồ tổng quan: ${dispNodes.length} siêu cụm đại diện${dbText}`;
    return;
  }
  const suffix = clusterCount > 0 ? ` · ${clusterCount} cụm +N thu gọn` : '';
  const dbPart = totalDb ? ` / ${Number(totalDb).toLocaleString('vi-VN')} tổng DB` : '';
  pill.textContent = `Hiển thị ${dispNodes.length}/${rawNodes.length} nút · ${rawEdges.length} cạnh${suffix}${dbPart}`;
}

function initGraphExplorer() {
  canvas = document.getElementById('graph-canvas');
  if (!canvas) return;
  ctx = canvas.getContext('2d');

  window.addEventListener('resize', () => resizeGraphCanvas());
  if (typeof ResizeObserver !== 'undefined' && canvas.parentElement) {
    const canvasRo = new ResizeObserver(() => resizeGraphCanvas());
    canvasRo.observe(canvas.parentElement);
  }
  resizeGraphCanvas(true);
  syncGraphToolbarButtons();
  updateGraphStatsHud();
  renderGraphBreadcrumbs();

  // Canvas mouse interactions: Drag nodes, Pan, Hover, Single/Double Click & Cursor Zoom
  canvas.addEventListener('mousedown', onCanvasMouseDown);
  canvas.addEventListener('mousemove', onCanvasMouseMove);
  canvas.addEventListener('mouseup', onCanvasMouseUp);
  canvas.addEventListener('dblclick', onCanvasDblClick);
  canvas.addEventListener('wheel', onCanvasWheel, { passive: false });

  // MST / Node Search controls
  const mstInput = document.getElementById('graph-mst-input');
  const btnSearchMst = document.getElementById('btn-graph-search-mst');
  const triggerMstSearch = () => {
    const raw = mstInput?.value.trim() || '';
    const ids = raw.split(/[\s,;]+/).map(s => s.trim()).filter(Boolean);
    if (ids.length === 0) {
      showToast('Vui lòng nhập ít nhất một mã số thuế (MST) hoặc ID nút để tải cụm đồ thị.', 'info');
      mstInput?.focus();
      return;
    }
    loadSubgraphForCompanies(ids);
  };
  btnSearchMst?.addEventListener('click', triggerMstSearch);
  mstInput?.addEventListener('keydown', (e) => {
    if (e.key === 'Enter') {
      e.preventDefault();
      triggerMstSearch();
    }
  });

  // Top Toolbar Controls
  document.getElementById('btn-graph-overview')?.addEventListener('click', () => loadGraphOverview());
  document.getElementById('btn-graph-reset')?.addEventListener('click', resetGraphCamera);
  document.getElementById('btn-graph-zoom-in')?.addEventListener('click', () => zoomGraph(1.2));
  document.getElementById('btn-graph-zoom-out')?.addEventListener('click', () => zoomGraph(0.8));
  document.getElementById('btn-highlight-cycles')?.addEventListener('click', toggleHighlightCycles);
  document.getElementById('btn-highlight-ai-evidence')?.addEventListener('click', toggleHighlightAiEvidence);
  document.getElementById('btn-graph-highlight-gnn')?.addEventListener('click', toggleHighlightGnnPath);
  document.getElementById('btn-toggle-graph-layout')?.addEventListener('click', toggleGraphLayout);
  document.getElementById('btn-toggle-edge-bundling')?.addEventListener('click', toggleEdgeBundling);
  document.getElementById('btn-toggle-derived-links')?.addEventListener('click', toggleDerivedLinks);
  document.getElementById('btn-graph-expand-all')?.addEventListener('click', toggleExpandAllClusters);
  document.getElementById('btn-graph-fullscreen')?.addEventListener('click', toggleGraphFullscreen);
  document.getElementById('btn-graph-fullscreen-fab')?.addEventListener('click', toggleGraphFullscreen);

  document.querySelectorAll('#graph-layout-switcher [data-graph-layout]').forEach(btn => {
    btn.addEventListener('click', () => {
      const nextMode = btn.getAttribute('data-graph-layout');
      if (nextMode) setGraphLayoutMode(nextMode);
    });
  });

  document.querySelectorAll('#graph-hop-switcher [data-graph-hop]').forEach(btn => {
    btn.addEventListener('click', () => {
      const hopVal = Number(btn.getAttribute('data-graph-hop')) || 2;
      state.graph.hopDepth = hopVal;
      syncGraphToolbarButtons();
      reloadCurrentGraphDepthOrCap();
    });
  });

  document.getElementById('graph-node-cap')?.addEventListener('change', (e) => {
    state.graph.nodeCap = Number(e.target?.value) || 200;
    reloadCurrentGraphDepthOrCap();
  });

  document.getElementById('btn-refresh-subgraph')?.addEventListener('click', () => {
    if (state.findings.length > 0) {
      state.graph.findingCursor = (state.graph.findingCursor + 1) % state.findings.length;
      const nextFinding = state.findings[state.graph.findingCursor];
      state.currentFinding = nextFinding;
      state.currentFindingId = nextFinding?.finding_id || null;
      loadSubgraphForCompanies(nextFinding?.companies || []);
    } else {
      loadGraphOverview();
    }
  });

  // Entity Type Filter Chips
  document.querySelectorAll('#graph-entity-filters [data-entity-type]').forEach(chip => {
    chip.addEventListener('click', () => {
      const etype = chip.getAttribute('data-entity-type');
      if (!etype) return;
      if (state.graph.hiddenTypes.has(etype)) {
        state.graph.hiddenTypes.delete(etype);
      } else {
        state.graph.hiddenTypes.add(etype);
      }
      syncGraphToolbarButtons();
      rebuildDisplayGraph();
      applyGraphLayout();
      fitGraphToScreen();
      state.graph.needsRender = true;
    });
  });

  // Bottom Dock Tabs & Collapse
  document.querySelectorAll('.graph-dock-tab[data-dock-tab]').forEach(btn => {
    btn.addEventListener('click', () => {
      if (state.graph.dockCollapsed) {
        state.graph.dockCollapsed = false;
        syncGraphToolbarButtons();
      }
      switchGraphDockTab(btn.getAttribute('data-dock-tab') || 'inspector');
      resizeGraphCanvas(false);
    });
  });
  document.getElementById('btn-toggle-graph-dock')?.addEventListener('click', () => {
    state.graph.dockCollapsed = !state.graph.dockCollapsed;
    syncGraphToolbarButtons();
    setTimeout(() => resizeGraphCanvas(true), 40);
  });

  document.addEventListener?.('keydown', (e) => {
    if (e.key === 'Escape' && state.graph.isFullscreen) {
      state.graph.isFullscreen = false;
      syncGraphToolbarButtons();
      setTimeout(() => { resizeGraphCanvas(true); fitGraphToScreen(); }, 40);
    }
  });

  // Party Relationship Matrix filters
  document.querySelectorAll('#party-rel-filter-bar [data-rel-filter]').forEach(btn => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('#party-rel-filter-bar [data-rel-filter]').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      state.graph.activeRelFilter = btn.getAttribute('data-rel-filter') || 'ALL';
      renderPartyRelationshipsTable();
    });
  });

  // Horizontal Docked Node Inspector Actions
  document.getElementById('btn-close-drawer')?.addEventListener('click', closeNodeDrawer);
  document.getElementById('btn-drawer-expand-neighbors')?.addEventListener('click', () => {
    const sel = state.graph.selectedNode;
    if (!sel) {
      showToast('Hãy chọn một nút hoặc siêu cụm trên đồ thị trước.', 'info');
      return;
    }
    if (sel.isCluster) {
      state.graph.expandedClusters.add(sel.id);
      rebuildDisplayGraph();
      applyGraphLayout();
      fitGraphToScreen();
      return;
    }
    expandNodeInPlace(sel, {
      limit: Math.min(state.graph.nodeCap || 200, 150),
      hop: Math.min(2, state.graph.hopDepth || 2),
      makeCenter: true,
      append: !state.graph.isOverviewMode
    });
  });
  document.getElementById('btn-drawer-set-center')?.addEventListener('click', () => {
    const sel = state.graph.selectedNode;
    if (!sel || sel.isCluster) {
      showToast('Hãy chọn một thực thể thật để đặt làm tâm Ego.', 'info');
      return;
    }
    focusEgoOnExistingNode(sel);
  });
  document.getElementById('btn-drawer-investigate')?.addEventListener('click', () => {
    if (state.graph.selectedNode) {
      const targetFinding = state.findings.find(f =>
        (f.companies || []).some(c => state.graph.selectedNode.id.includes(c) || state.graph.selectedNode.properties?.tax_id === c)
      ) || state.currentFinding || state.findings[0];
      if (state.graph.isFullscreen) toggleGraphFullscreen();
      switchTab('tab-agent');
      runAgentInvestigation(targetFinding?.finding_id || state.graph.selectedNode.id);
    }
  });
  document.getElementById('btn-drawer-create-ticket')?.addEventListener('click', () => {
    if (state.graph.selectedNode) {
      const matchedFinding = state.findings.find(f =>
        (f.companies || []).some(c => state.graph.selectedNode.id.includes(c) || state.graph.selectedNode.properties?.tax_id === c)
      ) || state.currentFinding || state.findings[0];
      createTicketFromFinding(matchedFinding || {
        finding_id: state.graph.selectedNode.id,
        risk_score: 80,
        explanation: `Kiểm tra thực thể ${state.graph.selectedNode.label || state.graph.selectedNode.id}`
      });
    }
  });

  // Working KG Text-to-Graph HITL Workbench
  document.getElementById('btn-toggle-kg-extract')?.addEventListener('click', () => {
    const panel = document.getElementById('kg-extract-panel');
    if (!panel) return;
    panel.hidden = !panel.hidden;
    setTimeout(() => resizeGraphCanvas(true), 40);
  });
  document.getElementById('btn-run-kg-extract')?.addEventListener('click', runWorkingKgExtraction);
  document.getElementById('btn-commit-working-kg')?.addEventListener('click', commitWorkingKgToNeo4j);

  // Cypher Console
  document.getElementById('btn-execute-cypher')?.addEventListener('click', executeCustomCypher);
  document.getElementById('btn-preset-r001')?.addEventListener('click', () => {
    document.getElementById('cypher-input-text').value =
      "MATCH (c1:Company)-[:ISSUED]->(i:Invoice)-[:RECEIVED_BY]->(c2:Company) RETURN c1.name AS Seller, c2.name AS Buyer, i.total_amount AS Amount LIMIT 10";
  });
  document.getElementById('btn-preset-r008')?.addEventListener('click', () => {
    document.getElementById('cypher-input-text').value =
      "MATCH (p:Payment)-[:SETTLES]->(tx:CommercialTransaction)-[:DOCUMENTED_BY]->(inv:Invoice) RETURN p.payment_id, p.amount, inv.invoice_key, p.payment_date ORDER BY p.amount DESC LIMIT 10";
  });
  document.getElementById('btn-preset-shared-bank')?.addEventListener('click', () => {
    document.getElementById('cypher-input-text').value =
      "MATCH (c:Company)-[:USES_BANK]->(ba:BankAccount) RETURN ba.account_number, ba.bank_name, count(c) AS SharedCount, collect(c.name) AS Companies ORDER BY SharedCount DESC LIMIT 5";
  });

  // Findings load asynchronously; avoid a noisy empty graph request on startup.
  const initialCompanies = state.findings[0]?.companies || [];
  if (initialCompanies.length) loadSubgraphForCompanies(initialCompanies, { silent: state.activeTab !== 'tab-graph' });
  startSimulationLoop();
}

function renderWorkingKgToCanvasAndHitlList() {
  const wk = state.workingKg;
  const listEl = document.getElementById('kg-hitl-edges-list');
  const btnCommit = document.getElementById('btn-commit-working-kg');
  const badge = document.getElementById('kg-extract-status-badge');
  if (!wk) return;

  const edges = wk.edges || [];
  const acceptedCount = edges.filter(e => e.review_status === 'accepted').length;
  const pendingCount = edges.filter(e => e.review_status === 'pending').length;
  if (badge) {
    badge.textContent = `${acceptedCount} đã duyệt · ${pendingCount} pending`;
  }
  if (btnCommit) {
    btnCommit.disabled = acceptedCount === 0;
  }

  // Project non-rejected working KG edges onto Tab 3 canvas
  const visibleEdges = edges
    .filter(e => e.review_status !== 'rejected')
    .map((e, idx) => ({
      id: `wk_edge_${idx}`,
      source: e.source,
      target: e.target,
      label: e.type,
      type: e.type,
      review_status: e.review_status,
      properties: {
        review_status: e.review_status,
        confidence: e.confidence,
        evidence_span: e.evidence_span,
        source_doc_id: e.source_doc_id
      }
    }));

  hydrateLoadedGraphPayload(
    {
      nodes: (wk.nodes || []).map(n => ({ id: n.id, label: n.label, type: n.type || 'Company', properties: n.properties || {} })),
      edges: visibleEdges,
      derived_links: [],
      party_relationships: [],
      meta: { mode: 'working_kg', data_source: wk.extraction_source || 'kg_extract' }
    },
    { isOverview: false, resetClusters: true, breadcrumbs: [{ id: 'working_kg', label: 'Đồ thị làm việc ([MODE: KG_EXTRACT])' }] }
  );

  if (!listEl) return;
  if (!edges.length) {
    listEl.innerHTML = '<div class="drawer-empty-state">Không có quan hệ nào đạt ngưỡng kiểm chứng nguyên văn trong đoạn văn bản.</div>';
    return;
  }
  const nodeNameById = new Map((wk.nodes || []).map(n => [n.id, n.label || n.id]));
  listEl.innerHTML = edges.map((e, idx) => {
    const srcName = escapeHTML(nodeNameById.get(e.source) || e.source);
    const tgtName = escapeHTML(nodeNameById.get(e.target) || e.target);
    const spanTxt = escapeHTML(e.evidence_span || '');
    const statusLabel = e.review_status === 'accepted' ? 'Đã duyệt' : (e.review_status === 'rejected' ? 'Từ chối' : 'Pending HITL');
    const confPct = Math.round(Number(e.confidence || 0) * 100);
    return `
      <div class="kg-hitl-row" style="padding: 6px 8px; border-bottom: 1px solid var(--border-subtle, #e2e8f0); display: flex; justify-content: space-between; align-items: flex-start; gap: 8px;">
        <div style="font-size: 12px; line-height: 1.4;">
          <strong>${srcName}</strong> —<code>${escapeHTML(e.type)}</code>→ <strong>${tgtName}</strong>
          <span class="tab-badge" style="margin-left: 4px;">${statusLabel} (${confPct}%)</span>
          <div style="color: #475569; margin-top: 2px;">Bằng chứng: "${spanTxt}"</div>
        </div>
        <div style="display: flex; gap: 4px; flex-shrink: 0;">
          <button type="button" class="btn btn-sm btn-primary" data-kg-idx="${idx}" data-kg-action="accepted">Duyệt</button>
          <button type="button" class="btn btn-sm btn-outline-primary" data-kg-idx="${idx}" data-kg-action="rejected">Bỏ</button>
        </div>
      </div>
    `;
  }).join('');

  listEl.querySelectorAll('button[data-kg-idx]').forEach(btn => {
    btn.addEventListener('click', () => {
      const idx = Number(btn.getAttribute('data-kg-idx'));
      const act = btn.getAttribute('data-kg-action');
      if (!state.workingKg?.edges?.[idx] || !['accepted', 'pending', 'rejected'].includes(act)) return;
      state.workingKg.edges[idx].review_status = act;
      renderWorkingKgToCanvasAndHitlList();
    });
  });
}

async function runWorkingKgExtraction() {
  const txt = document.getElementById('kg-extract-textarea')?.value || '';
  if (!txt.trim()) {
    showToast('Vui lòng nhập hoặc dán đoạn văn bản tài chính/pháp lý trước khi trích xuất.', 'warning');
    return;
  }
  const btn = document.getElementById('btn-run-kg-extract');
  if (btn) btn.disabled = true;
  try {
    const res = await authFetch('/api/workflow/investigate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ action: 'extract_kg', kg_text: txt, source_doc_id: 'web_tab3_input', use_ollama: true })
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'Lỗi trích xuất KG');
    state.workingKg = data.working_kg;
    renderWorkingKgToCanvasAndHitlList();
    const warnings = state.workingKg.warnings || [];
    const coverageNote = warnings.filter(note => note.startsWith('Chưa xử lý được đoạn'));
    const summary = `Đã trích xuất ${state.workingKg.nodes?.length || 0} thực thể, ${state.workingKg.edges?.length || 0} quan hệ.`;
    showToast([summary, ...coverageNote].join(' '), coverageNote.length ? 'warning' : 'success');
  } catch (err) {
    showToast(`Lỗi trích xuất KG: ${err.message}`, 'danger');
  } finally {
    if (btn) btn.disabled = false;
  }
}

async function commitWorkingKgToNeo4j() {
  if (!state.workingKg) return;
  const btn = document.getElementById('btn-commit-working-kg');
  if (btn) btn.disabled = true;
  try {
    const res = await authFetch('/api/workflow/investigate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ action: 'commit_working_kg', working_kg: state.workingKg })
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'Không ghi được đồ thị làm việc vào Neo4j');
    showToast(`Đã ghi ${data.edges_merged} cạnh đã duyệt vào Neo4j (bỏ qua ${data.skipped_unapproved} cạnh chưa duyệt).`, 'success');
    await fetchSystemStatus();
  } catch (err) {
    showToast(`Lỗi ghi Neo4j: ${err.message}`, 'danger');
  } finally {
    if (btn) btn.disabled = false;
  }
}

function reloadCurrentGraphDepthOrCap() {
  if (state.graph.isLoading) return;
  if (state.graph.isOverviewMode) {
    loadGraphOverview();
    return;
  }
  const activeTax = document.getElementById('graph-mst-input')?.value.trim();
  if (state.graph.egoCenterId && !activeTax) {
    const center = (state.graph.nodes || []).find(n => n.id === state.graph.egoCenterId) || { id: state.graph.egoCenterId };
    expandNodeInPlace(center, {
      limit: Math.min(state.graph.nodeCap || 200, 300),
      hop: Math.min(2, state.graph.hopDepth || 2),
      makeCenter: true,
      append: false,
      skipCrumb: true
    });
  } else if (activeTax) {
    const ids = activeTax.split(/[\s,;]+/).map(s => s.trim()).filter(Boolean);
    if (ids.length) loadSubgraphForCompanies(ids);
  }
}

function fitGraphToScreen() {
  const nodes = state.graph.displayNodes || [];
  if (!canvas || !nodes.length) {
    state.graph.transform = { x: 0, y: 0, k: 1 };
    state.graph.needsRender = true;
    return;
  }
  const rect = canvas.parentElement?.getBoundingClientRect() || { width: 960, height: 520 };
  const viewW = rect.width > 0 ? rect.width : 960;
  const viewH = rect.height > 0 ? rect.height : 520;

  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
  nodes.forEach(n => {
    if (!Number.isFinite(n.x) || !Number.isFinite(n.y)) return;
    const pad = (n.radius || 20) + 32;
    minX = Math.min(minX, n.x - pad);
    maxX = Math.max(maxX, n.x + pad);
    minY = Math.min(minY, n.y - pad);
    maxY = Math.max(maxY, n.y + pad);
  });
  if (!Number.isFinite(minX)) {
    state.graph.transform = { x: 0, y: 0, k: 1 };
    state.graph.needsRender = true;
    return;
  }

  const boxW = Math.max(120, maxX - minX);
  const boxH = Math.max(120, maxY - minY);
  const hudTopPad = (state.graph.breadcrumbs || []).length ? 68 : 42;
  const botPad = 48;
  const availW = Math.max(160, viewW - 84);
  const availH = Math.max(100, viewH - hudTopPad - botPad);
  const k = Math.max(0.16, Math.min(1.22, Math.min(availW / boxW, availH / boxH)));
  const midX = (minX + maxX) / 2;
  const midY = (minY + maxY) / 2;
  const targetCenterY = hudTopPad + availH / 2;

  state.graph.transform = {
    x: viewW / 2 - midX * k,
    y: targetCenterY - midY * k,
    k
  };
  state.graph.needsRender = true;
}

function resizeGraphCanvas(forceRefit = false) {
  if (!canvas) return;
  const parent = canvas.parentElement;
  if (!parent) return;
  const rect = parent.getBoundingClientRect();
  if (rect.width <= 0 || rect.height <= 0) return;

  const dpr = window.devicePixelRatio || 1;
  const nextW = Math.round(rect.width);
  const nextH = Math.round(rect.height);
  const sizeChanged = forceRefit === true || nextW !== state.graph.lastWidth || nextH !== state.graph.lastHeight;

  canvas.width = Math.round(rect.width * dpr);
  canvas.height = Math.round(rect.height * dpr);
  if (ctx && typeof ctx.setTransform === 'function') ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

  if (sizeChanged) {
    state.graph.lastWidth = nextW;
    state.graph.lastHeight = nextH;
    if ((state.graph.displayNodes || []).length > 0 && state.graph.layoutMode !== 'force') {
      applyGraphLayout();
      fitGraphToScreen();
    }
    state.graph.needsRender = true;
    renderGraph();
  }
}

function toggleGraphFullscreen() {
  state.graph.isFullscreen = !state.graph.isFullscreen;
  syncGraphToolbarButtons();
  setTimeout(() => {
    resizeGraphCanvas(true);
    fitGraphToScreen();
    state.graph.needsRender = true;
  }, 50);
}

function toggleHighlightAiEvidence() {
  state.graph.highlightAiEvidence = !state.graph.highlightAiEvidence;
  const btn = document.getElementById('btn-highlight-ai-evidence');
  if (btn) {
    btn.textContent = state.graph.highlightAiEvidence ? 'AI: Bật' : 'AI';
    btn.className = 'btn btn-sm btn-cyan';
    btn.setAttribute?.('aria-pressed', String(state.graph.highlightAiEvidence));
  }
  state.graph.needsRender = true;
  const count = state.aiEvidence.nodes.length;
  showToast(state.graph.highlightAiEvidence ? `Đã tô sáng ${count} thực thể và quan hệ bằng chứng AI.` : 'Đã tắt tô sáng bằng chứng AI.', 'info');
}

function toggleHighlightGnnPath() {
  state.graph.highlightGnnPath = !state.graph.highlightGnnPath;
  const btn = document.getElementById('btn-graph-highlight-gnn');
  if (btn) {
    btn.textContent = state.graph.highlightGnnPath ? 'GNN: Bật' : 'GNN';
    btn.setAttribute?.('aria-pressed', String(state.graph.highlightGnnPath));
  }
  state.graph.needsRender = true;
  const pathLen = (state.gnnAudit?.explanationPath || []).length;
  showToast(
    state.graph.highlightGnnPath
      ? (pathLen > 0 ? `Đã tô sáng đường dẫn giải trình GNN (${pathLen} phần tử).` : 'Đã bật chế độ đường dẫn GNN (chạy thẩm định ở Bước 4 để nạp vết G×I).')
      : 'Đã tắt tô sáng đường dẫn GNN.',
    'info'
  );
}

function setGraphLayoutMode(nextMode) {
  if (!['ego', 'force', 'layered'].includes(nextMode)) return;
  state.graph.layoutMode = nextMode;
  applyGraphLayout();
  fitGraphToScreen();
  syncGraphToolbarButtons();
  state.graph.needsRender = true;
  const labels = {
    ego: 'Đã chuyển sang bố cục Đồng tâm quanh thực thể trung tâm.',
    force: 'Đã chuyển sang bố cục Mạng cụm tự do (kéo thả được từng thực thể).',
    layered: 'Đã chuyển sang bố cục Luồng thích ứng (tự ẩn các cột trống).'
  };
  showToast(labels[nextMode], 'info');
}

function toggleGraphLayout() {
  const order = ['ego', 'force', 'layered'];
  const next = order[(order.indexOf(state.graph.layoutMode) + 1) % order.length];
  setGraphLayoutMode(next);
}

function toggleEdgeBundling() {
  state.graph.bundleEdges = !state.graph.bundleEdges;
  syncGraphToolbarButtons();
  state.graph.needsRender = true;
  showToast(state.graph.bundleEdges ? 'Đang gộp các cạnh song song cùng loại giữa hai thực thể.' : 'Đang tách riêng từng cạnh chi tiết.', 'info');
}

function toggleDerivedLinks() {
  state.graph.showDerivedLinks = !state.graph.showDerivedLinks;
  syncGraphToolbarButtons();
  rebuildDisplayGraph();
  applyGraphLayout();
  fitGraphToScreen();
  state.graph.needsRender = true;
  showToast(
    state.graph.showDerivedLinks
      ? `Đang hiển thị ${(state.graph.derivedLinks || []).length} liên kết gián tiếp giữa các bên`
      : 'Đã ẩn liên kết gián tiếp, chỉ giữ quan hệ gốc',
    'info'
  );
}

function rebuildDisplayGraph() {
  const rawNodes = state.graph.nodes || [];
  const rawEdges = state.graph.edges || [];
  const hidden = state.graph.hiddenTypes || new Set();

  // Preserve previous screen coords for smooth visual continuity
  const prevPos = new Map();
  (state.graph.displayNodes || []).forEach(n => {
    if (Number.isFinite(n.x) && Number.isFinite(n.y)) prevPos.set(n.id, { x: n.x, y: n.y });
  });
  rawNodes.forEach(n => {
    if (!prevPos.has(n.id) && Number.isFinite(n.x) && Number.isFinite(n.y)) {
      prevPos.set(n.id, { x: n.x, y: n.y });
    }
  });

  const visibleRaw = rawNodes.filter(n => !hidden.has(n.type)).map(n => {
    const pos = prevPos.get(n.id);
    if (pos) { n.x = pos.x; n.y = pos.y; }
    return n;
  });
  const visibleIds = new Set(visibleRaw.map(n => n.id));
  const rawActiveEdges = rawEdges.filter(e => visibleIds.has(e.source) && visibleIds.has(e.target));

  // Build undirected adjacency for degree & Mega-Hub leaf clustering
  const adj = new Map();
  visibleRaw.forEach(n => adj.set(n.id, []));
  rawActiveEdges.forEach(e => {
    if (e.source === e.target) return;
    adj.get(e.source)?.push({ neighborId: e.target, edge: e });
    adj.get(e.target)?.push({ neighborId: e.source, edge: e });
  });

  // Annotate unloaded neighbor counts when Neo4j degree_in_db > loaded degree
  visibleRaw.forEach(n => {
    const dbDeg = Number(n.degree_in_db || n.member_count || 0);
    const loadedDeg = new Set((adj.get(n.id) || []).map(x => x.neighborId)).size;
    n._loadedDegree = loadedDeg;
    n._unloadedCount = dbDeg > loadedDeg ? (dbDeg - loadedDeg) : 0;
  });

  if (state.graph.isOverviewMode || state.graph.expandAllClusters) {
    state.graph.displayNodes = visibleRaw;
    state.graph.displayEdges = rawActiveEdges;
    updateGraphStatsHud();
    state.graph.needsRender = true;
    return;
  }

  // Automatic Mega-Hub Leaf Clustering: keep 6 visible leaves per hub+type, bundle rest into clickable "+N" cluster node
  const selectedId = state.graph.selectedNode?.id || null;
  const centerId = state.graph.egoCenterId || null;
  const focusIds = new Set([
    selectedId,
    centerId,
    state.graph.focusedRel?.source_id,
    state.graph.focusedRel?.target_id,
    state.graph.focusedRel?.via_node_id,
    ...(state.aiEvidence.nodes || [])
  ].filter(Boolean));

  const collapsedLeafIds = new Set();
  const virtualClusters = [];
  const virtualEdges = [];

  const hubs = [...visibleRaw]
    .filter(n => (adj.get(n.id) || []).length >= 10)
    .sort((a, b) => {
      if (a.id === centerId) return -1;
      if (b.id === centerId) return 1;
      return (adj.get(b.id) || []).length - (adj.get(a.id) || []).length;
    });
  const majorHubIds = new Set(
    visibleRaw
      .filter(n => n.id === centerId || n.is_super_cluster || (adj.get(n.id) || []).length >= 8)
      .map(n => n.id)
  );

  hubs.forEach(hub => {
    if (collapsedLeafIds.has(hub.id)) return;
    const neighborEntries = adj.get(hub.id) || [];
    const seenN = new Set();
    const byType = new Map();

    neighborEntries.forEach(({ neighborId, edge }) => {
      if (seenN.has(neighborId) || collapsedLeafIds.has(neighborId)) return;
      seenN.add(neighborId);
      const nb = visibleRaw.find(x => x.id === neighborId);
      if (!nb || focusIds.has(nb.id) || majorHubIds.has(nb.id) || nb.is_super_cluster) return;
      const nbNeighbors = Array.from(new Set((adj.get(nb.id) || []).map(x => x.neighborId)));
      const isPureSatellite = nbNeighbors.length <= 1 || (nbNeighbors.length <= 3 && nbNeighbors.every(nid => majorHubIds.has(nid)));
      if (isPureSatellite) {
        if (!byType.has(nb.type)) byType.set(nb.type, []);
        byType.get(nb.type).push({ node: nb, edge });
      }
    });

    byType.forEach((items, memberType) => {
      if (items.length <= 10) return;
      const clusterId = `cluster::${hub.id}::${memberType}`;
      if (state.graph.expandedClusters.has(clusterId)) return;

      const hiddenItems = items.slice(7);
      if (hiddenItems.length < 4) return;
      const memberNodes = hiddenItems.map(x => {
        collapsedLeafIds.add(x.node.id);
        return x.node;
      });
      const meta = getEntityMetaVi(memberType);
      const hubShort = String(hub.label || hub.id).slice(0, 18);
      const vPos = prevPos.get(clusterId);
      virtualClusters.push({
        id: clusterId,
        isCluster: true,
        hubId: hub.id,
        memberType,
        memberNodes,
        clusterCount: memberNodes.length,
        type: memberType,
        label: `+${memberNodes.length} ${meta.abbr} (${hubShort})`,
        x: vPos?.x ?? hub.x ?? 450,
        y: vPos?.y ?? hub.y ?? 260,
        vx: 0,
        vy: 0,
        radius: 23,
        properties: {
          name: `Cụm ${memberNodes.length} ${meta.nameVi} gắn với ${hub.label || hub.id}`,
          count: memberNodes.length,
          hub_label: hub.label || hub.id
        }
      });
      virtualEdges.push({
        id: `edge::${clusterId}`,
        source: hub.id,
        target: clusterId,
        type: 'CLUSTER_GROUP',
        label: `+${memberNodes.length} thực thể`,
        isClusterEdge: true,
        properties: {}
      });
    });
  });

  state.graph.displayNodes = [
    ...visibleRaw.filter(n => !collapsedLeafIds.has(n.id)),
    ...virtualClusters
  ];
  state.graph.displayEdges = [
    ...rawActiveEdges.filter(e => !collapsedLeafIds.has(e.source) && !collapsedLeafIds.has(e.target)),
    ...virtualEdges
  ];
  updateGraphStatsHud();
  state.graph.needsRender = true;
}

function updateAdaptiveLanesHeader(activeCols) {
  const lanesBar = document.getElementById('graph-lanes-bar');
  if (!lanesBar) return;
  if (state.graph.layoutMode !== 'layered' || !activeCols.length) {
    lanesBar.hidden = true;
    lanesBar.innerHTML = '';
    return;
  }
  lanesBar.hidden = false;
  lanesBar.style.gridTemplateColumns = `repeat(${activeCols.length}, minmax(0, 1fr))`;
  lanesBar.innerHTML = activeCols.map(col => `
    <div class="graph-lane-col">
      <span class="lane-title">${escapeHTML(col.title)}</span>
      <span class="lane-sub">${escapeHTML(col.sub)} (${col.nodes.length})</span>
    </div>
  `).join('');
}

function applyGraphLayout() {
  const nodes = state.graph.displayNodes || [];
  if (!nodes.length || !canvas) return;
  const rect = canvas.parentElement?.getBoundingClientRect() || { width: 1040, height: 520 };
  const width = rect.width > 0 ? rect.width : 1040;
  const height = rect.height > 0 ? rect.height : 520;
  const cx = width / 2;
  const cy = height / 2;
  const displayEdges = state.graph.displayEdges || [];

  state.graph.egoRings = null;
  state.graph.activeColumns = [];

  if (state.graph.layoutMode === 'layered') {
    const outScore = new Map();
    const inScore = new Map();
    [...displayEdges, ...(state.graph.derivedLinks || [])].forEach(e => {
      const t = e.label || e.type;
      if (t === 'ISSUED' || t === 'SELLER_IN' || t === 'INDIRECT_TRADE_LINK') {
        outScore.set(e.source, (outScore.get(e.source) || 0) + 1);
      }
      if (t === 'RECEIVED_BY' || t === 'BUYER_IN' || t === 'INDIRECT_TRADE_LINK') {
        inScore.set(e.target, (inScore.get(e.target) || 0) + 1);
      }
    });

    const buckets = [[], [], [], [], []];
    nodes.forEach(n => {
      n.vx = 0;
      n.vy = 0;
      n.radius = n.isCluster ? 22 : (n.type === 'Company' ? 20 : (n.type === 'Invoice' ? 16 : 15));
      if (n.type === 'Person' || n.type === 'BankAccount' || n.type === 'Address') {
        buckets[0].push(n);
      } else if (n.type === 'Company') {
        const os = outScore.get(n.id) || 0;
        const ins = inScore.get(n.id) || 0;
        if (ins > os) buckets[3].push(n);
        else buckets[1].push(n);
      } else if (
        n.type === 'Invoice' || n.type === 'CommercialTransaction' || n.type === 'PurchaseOrder' ||
        n.type === 'GoodsReceipt' || n.type === 'InvoiceType' || n.type === 'IssuanceMode' || n.type === 'Sector'
      ) {
        buckets[2].push(n);
      } else {
        buckets[4].push(n);
      }
    });

    const activeCols = LAYERED_COLUMN_DEFS
      .map(def => ({ ...def, nodes: buckets[def.idx] }))
      .filter(col => col.nodes.length > 0);
    state.graph.activeColumns = activeCols;
    updateAdaptiveLanesHeader(activeCols);

    const colCount = Math.max(1, activeCols.length);
    const colSpanW = (width - 120) / colCount;
    const topPad = 76;
    const botPad = 56;
    const usableH = Math.max(260, height - topPad - botPad);

    activeCols.forEach((col, cIdx) => {
      col.nodes.sort((a, b) => String(a.label || a.id).localeCompare(String(b.label || b.id)));
      const centerX = 60 + (cIdx + 0.5) * colSpanW;
      const maxRowsPerSub = Math.max(7, Math.floor(usableH / 46));
      const subCols = Math.max(1, Math.ceil(col.nodes.length / maxRowsPerSub));
      const subStepX = Math.min(130, Math.max(64, (colSpanW - 36) / subCols));

      col.nodes.forEach((n, idx) => {
        const subC = idx % subCols;
        const rowR = Math.floor(idx / subCols);
        const rowsInCol = Math.ceil(col.nodes.length / subCols);
        n.x = centerX + (subC - (subCols - 1) / 2) * subStepX;
        n.y = topPad + ((rowR + 0.5) / Math.max(1, rowsInCol)) * Math.max(usableH, rowsInCol * 42);
        n.colIdx = cIdx;
      });
    });
    state.graph.needsRender = true;
    return;
  }

  updateAdaptiveLanesHeader([]);

  // Overview Super-Cluster Radial Map
  if (state.graph.isOverviewMode && state.graph.layoutMode === 'ego') {
    const sorted = [...nodes].sort((a, b) => (b.member_count || 0) - (a.member_count || 0));
    sorted.forEach((n, idx) => {
      n.vx = 0;
      n.vy = 0;
      n.radius = Math.min(34, Math.max(18, 15 + Math.log2((n.member_count || 2) + 1) * 2.1));
      if (idx === 0) {
        n.x = cx;
        n.y = cy;
        state.graph.egoCenterId = n.id;
      } else if (idx <= 8) {
        const ang = ((idx - 1) / Math.min(8, sorted.length - 1)) * 2 * Math.PI - Math.PI / 2;
        const r = 148;
        n.x = cx + Math.cos(ang) * r;
        n.y = cy + Math.sin(ang) * r;
      } else {
        const outerIdx = idx - 9;
        const outerTotal = Math.max(1, sorted.length - 9);
        const ang = (outerIdx / outerTotal) * 2 * Math.PI + 0.22;
        const r = outerTotal > 14 ? (outerIdx % 2 === 0 ? 255 : 328) : 265;
        n.x = cx + Math.cos(ang) * r;
        n.y = cy + Math.sin(ang) * r;
      }
    });
    state.graph.egoRings = { cx, cy, r1: 148, r2: 270, hasRing2: sorted.length > 9 };
    state.graph.needsRender = true;
    return;
  }

  // Adjacency for Ego & Force Cluster placement
  const adj = new Map();
  nodes.forEach(n => adj.set(n.id, new Set()));
  displayEdges.forEach(e => {
    if (e.source === e.target) return;
    adj.get(e.source)?.add(e.target);
    adj.get(e.target)?.add(e.source);
  });

  const placeNodesInMultiRings = (list, startR, slotArc, trackStep, angleOfMap) => {
    if (!list.length) return { innerR: startR, outerR: startR };
    let cursor = 0;
    let r = startR;
    let trackIdx = 0;
    while (cursor < list.length) {
      const cap = Math.max(8, Math.floor((2 * Math.PI * r) / slotArc));
      const slice = list.slice(cursor, cursor + cap);
      const phase = (trackIdx % 2) * (Math.PI / Math.max(1, slice.length));
      slice.forEach((n, idx) => {
        const ang = -Math.PI / 2 + phase + (idx / Math.max(1, slice.length)) * 2 * Math.PI;
        n.x = cx + Math.cos(ang) * r;
        n.y = cy + Math.sin(ang) * r;
        angleOfMap.set(n.id, ang);
      });
      cursor += slice.length;
      if (cursor < list.length) {
        r += trackStep;
        trackIdx += 1;
      }
    }
    return { innerR: startR, outerR: r };
  };

  if (state.graph.layoutMode === 'ego') {
    let center = nodes.find(n => n.id === state.graph.egoCenterId)
      || (state.graph.selectedNode && !state.graph.selectedNode.isCluster ? nodes.find(n => n.id === state.graph.selectedNode.id) : null);
    if (!center) {
      center = [...nodes].sort((a, b) => (adj.get(b.id)?.size || 0) - (adj.get(a.id)?.size || 0))[0];
    }
    state.graph.egoCenterId = center.id;

    // BFS ring assignment
    const ringOf = new Map([[center.id, 0]]);
    const parentOf = new Map();
    const queue = [center.id];
    while (queue.length > 0) {
      const cur = queue.shift();
      const curRing = ringOf.get(cur);
      (adj.get(cur) || new Set()).forEach(nb => {
        if (!ringOf.has(nb)) {
          ringOf.set(nb, curRing + 1);
          parentOf.set(nb, cur);
          queue.push(nb);
        }
      });
    }

    const rings = [[], [], [], []];
    nodes.forEach(n => {
      n.vx = 0;
      n.vy = 0;
      if (n.id === center.id) n.radius = 28;
      else if (n.isCluster) n.radius = 23;
      else n.radius = n.type === 'Company' ? 18 : (n.type === 'Invoice' ? 15 : 16);

      const r = ringOf.has(n.id) ? Math.min(3, ringOf.get(n.id)) : 2;
      rings[r].push(n);
    });

    center.x = cx;
    center.y = cy;

    // Prioritize hubs, bridges, and cluster pills in inner track of Ring 1, then fan leaves cleanly
    const r1List = [...rings[1]].sort((a, b) => {
      const score = x => (x.isCluster ? 1000 : 0) + (x.type !== 'Company' ? 500 : 0) + (adj.get(x.id)?.size || 0);
      return score(b) - score(a);
    });
    const angleOf = new Map([[center.id, 0]]);
    const r1Span = placeNodesInMultiRings(r1List, 160, 62, 66, angleOf);
    const r1 = r1Span.innerR;

    // Ring 2 grouped by parent angle so spokes fan outward cleanly without collisions
    const r2List = rings[2];
    const byParent = new Map();
    r2List.forEach(n => {
      const pid = parentOf.get(n.id) || '__iso__';
      if (!byParent.has(pid)) byParent.set(pid, []);
      byParent.get(pid).push(n);
    });
    const r2Ordered = [];
    byParent.forEach((children, pid) => {
      const pAng = angleOf.has(pid) ? angleOf.get(pid) : 0;
      children.sort((a, b) => String(a.label || a.id).localeCompare(String(b.label || b.id)));
      children.forEach(ch => r2Ordered.push({ ch, pAng }));
    });
    r2Ordered.sort((a, b) => a.pAng - b.pAng);
    const r2Span = placeNodesInMultiRings(r2Ordered.map(x => x.ch), r1Span.outerR + 115, 58, 62, angleOf);
    const r2 = r2Span.innerR;

    // Ring 3+ outer ring
    const r3List = rings[3];
    if (r3List.length) {
      placeNodesInMultiRings(r3List, r2Span.outerR + 105, 56, 60, angleOf);
    }

    state.graph.egoRings = { cx, cy, r1, r2, hasRing2: r2List.length > 0 || r3List.length > 0 };
    state.graph.needsRender = true;
    return;
  }

  // 'force' mode: Hub-and-spoke seeded positions + bounded damped relaxation
  const hubs = nodes.filter(n => (adj.get(n.id)?.size || 0) >= 2 || n.is_super_cluster);
  const leaves = nodes.filter(n => !hubs.includes(n));
  const hubR = hubs.length <= 1 ? 0 : Math.max(140, Math.min(300, hubs.length * 24));
  hubs.forEach((n, idx) => {
    const ang = (idx / Math.max(1, hubs.length)) * 2 * Math.PI - Math.PI / 2;
    n.x = cx + Math.cos(ang) * hubR;
    n.y = cy + Math.sin(ang) * hubR;
    n.vx = 0;
    n.vy = 0;
    n.radius = n.is_super_cluster ? 26 : 21;
  });
  const nodeById = new Map(nodes.map(n => [n.id, n]));
  leaves.forEach((n, idx) => {
    const parentId = Array.from(adj.get(n.id) || [])[0];
    const parent = nodeById.get(parentId);
    const baseAng = (idx / Math.max(1, leaves.length)) * 2 * Math.PI;
    const rad = parent ? 115 + (idx % 3) * 24 : 260;
    n.x = (parent ? parent.x : cx) + Math.cos(baseAng) * rad;
    n.y = (parent ? parent.y : cy) + Math.sin(baseAng) * rad;
    n.vx = 0;
    n.vy = 0;
    n.radius = n.isCluster ? 22 : (n.type === 'Invoice' ? 16 : 15);
  });
  state.graph.forceTicksRemaining = nodes.length > 260 ? 55 : 130;
  state.graph.needsRender = true;
}

function bundleParallelEdges(rawEdges) {
  if (!state.graph.bundleEdges) {
    return rawEdges.map(e => ({ ...e, bundleCount: 1, memberIds: [e.id] }));
  }
  const groups = new Map();
  rawEdges.forEach(e => {
    const rel = e.label || e.type;
    const derivedFlag = e.properties?.derived ? 'D' : (e.isClusterEdge ? 'C' : 'R');
    const key = `${e.source}::${e.target}::${rel}::${derivedFlag}`;
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(e);
  });
  const bundled = [];
  groups.forEach(list => {
    const rep = list[0];
    bundled.push({
      ...rep,
      bundleCount: list.length,
      memberIds: list.map(x => x.id),
    });
  });
  return bundled;
}

function resolveNodeDisplayText(node) {
  const props = node.properties || {};
  const rawLabel = (node.label && node.label !== node.id)
    ? node.label
    : (props.name || props.account_number || props.normalized_text || props.address_key || props.payment_id || props.transaction_key || props.uid || props.invoice_key || props.tax_id || node.id);
  if (node.type === 'Company' && props.tax_id && String(rawLabel) !== String(props.tax_id) && !String(props.tax_id).startsWith('ICIJ-')) {
    return `${rawLabel} (${props.tax_id})`;
  }
  return String(rawLabel);
}

function hydrateLoadedGraphPayload(data, opts = {}) {
  const {
    isOverview = false,
    seedCenterId = null,
    breadcrumbs = null,
    resetClusters = true
  } = opts;
  (data.nodes || []).forEach(n => {
    n.label = resolveNodeDisplayText(n);
  });
  state.graph.nodes = data.nodes || [];
  state.graph.edges = data.edges || [];
  state.graph.derivedLinks = data.derived_links || [];
  state.graph.partyRelationships = data.party_relationships || [];
  state.graph.lastMeta = data.meta || null;
  if (data.gnn_overlay && data.gnn_overlay.model_status === 'loaded') {
    const ov = data.gnn_overlay;
    state.gnnAudit = {
      modelStatus: 'loaded',
      maxRisk: Number(ov.max_gnn_risk ?? 0),
      explanationPath: Array.isArray(ov.top_explanation_path) ? ov.top_explanation_path : [],
      explanationSteps: Array.isArray(ov.top_explanation_steps) ? ov.top_explanation_steps : [],
      nodeScores: ov.node_scores || {},
      companyScores: ov.company_scores || {},
      hlTrace: Array.isArray(ov.hl_pointer_trace) ? ov.hl_pointer_trace : [],
      latencyMs: Number(ov.latency_ms ?? 0)
    };
  }
  state.graph.focusedRel = null;
  state.graph.selectedNode = null;
  state.graph.isOverviewMode = Boolean(isOverview);
  if (resetClusters) {
    state.graph.expandedClusters = new Set();
    state.graph.expandAllClusters = false;
  }
  if (seedCenterId) {
    state.graph.egoCenterId = seedCenterId;
  } else {
    state.graph.egoCenterId = null;
  }
  if (Array.isArray(breadcrumbs)) {
    state.graph.breadcrumbs = breadcrumbs;
  }

  rebuildDisplayGraph();
  resizeGraphCanvas();
  applyGraphLayout();
  fitGraphToScreen();
  renderGraphBreadcrumbs();
  renderPartyRelationshipsTable();
  renderEmptyNodeInspector();
  syncGraphToolbarButtons();
  updateAiContextBar();
  state.graph.needsRender = true;
}

async function loadGraphOverview(opts = {}) {
  const { silent = false } = opts;
  if (state.graph.isLoading) return;
  state.graph.isLoading = true;
  const overlay = document.getElementById('graph-loading-overlay');
  const loadingText = document.getElementById('graph-loading-text');
  if (loadingText) loadingText.textContent = 'Đang tổng hợp các siêu cụm đại diện từ Neo4j...';
  if (overlay) overlay.style.display = 'flex';
  const controller = typeof AbortController !== 'undefined' ? new AbortController() : null;
  const timeoutId = controller ? setTimeout(() => controller.abort(), 30000) : null;
  try {
    const res = await authFetch('/api/graph/subgraph?mode=overview&limit=28', {
      ...(controller ? { signal: controller.signal } : {})
    });
    if (timeoutId && typeof clearTimeout === 'function') clearTimeout(timeoutId);
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'Không tải được bản đồ tổng quan');

    hydrateLoadedGraphPayload(data, {
      isOverview: true,
      breadcrumbs: [{ label: 'Toàn đồ thị (Siêu cụm)', mode: 'overview' }]
    });
    if (!silent) {
      const dbTotal = data.meta?.total_db_nodes;
      const suffix = dbTotal ? ` đại diện cho ${Number(dbTotal).toLocaleString('vi-VN')} nút trong Neo4j` : '';
      showToast(`Đã tải ${(data.nodes || []).length} siêu cụm trọng tâm${suffix}. Nhấp đúp hoặc bấm "Mở cụm" để đi sâu.`, 'success');
    }
  } catch (err) {
    if (timeoutId && typeof clearTimeout === 'function') clearTimeout(timeoutId);
    if (!silent) {
      showToast(err.name === 'AbortError' ? 'Hết thời gian tải tổng quan (30s).' : `Lỗi tải tổng quan: ${err.message}`, 'danger');
    }
  } finally {
    state.graph.isLoading = false;
    if (overlay) overlay.style.display = 'none';
  }
}

async function expandNodeInPlace(node, opts = {}) {
  if (!node || !node.id || state.graph.isLoading) return;
  const {
    limit = Math.min(state.graph.nodeCap || 200, 150),
    hop = Math.min(2, state.graph.hopDepth || 2),
    offset = 0,
    makeCenter = true,
    append = true,
    skipCrumb = false,
    silent = false
  } = opts;

  state.graph.isLoading = true;
  const overlay = document.getElementById('graph-loading-overlay');
  const loadingText = document.getElementById('graph-loading-text');
  if (loadingText) loadingText.textContent = `Đang mở rộng lân cận của "${node.label || node.id}"...`;
  if (overlay) overlay.style.display = 'flex';
  const controller = typeof AbortController !== 'undefined' ? new AbortController() : null;
  const timeoutId = controller ? setTimeout(() => controller.abort(), 30000) : null;

  try {
    const url = `/api/graph/subgraph?mode=expand&seed_node_id=${encodeURIComponent(node.id)}&hop_limit=${hop}&limit=${limit}&offset=${offset}`;
    const res = await authFetch(url, { ...(controller ? { signal: controller.signal } : {}) });
    if (timeoutId && typeof clearTimeout === 'function') clearTimeout(timeoutId);
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'Không mở rộng được cụm thực thể');

    (data.nodes || []).forEach(n => {
      n.label = resolveNodeDisplayText(n);
    });
    const seedResolvedId = data.meta?.resolved_seed_id || node.id;

    // Update breadcrumb trail cleanly
    let nextCrumbs = [...(state.graph.breadcrumbs || [])];
    if (!skipCrumb) {
      if (!nextCrumbs.length) {
        nextCrumbs.push({ label: 'Toàn đồ thị (Siêu cụm)', mode: 'overview' });
      }
      const existingIdx = nextCrumbs.findIndex(c => c.nodeId === seedResolvedId);
      if (existingIdx >= 0) {
        nextCrumbs = nextCrumbs.slice(0, existingIdx + 1);
      } else {
        nextCrumbs.push({ label: node.label || getShortBusinessKey(node) || seedResolvedId, nodeId: seedResolvedId });
      }
    }

    if (state.graph.isOverviewMode || !append) {
      hydrateLoadedGraphPayload(data, {
        isOverview: false,
        seedCenterId: makeCenter ? seedResolvedId : null,
        breadcrumbs: nextCrumbs
      });
    } else {
      // Merge newly loaded nodes & edges seamlessly into existing graph
      const nodeMap = new Map((state.graph.nodes || []).map(n => [n.id, n]));
      (data.nodes || []).forEach(n => {
        const prev = nodeMap.get(n.id);
        nodeMap.set(n.id, prev ? { ...prev, ...n, x: prev.x, y: prev.y } : n);
      });
      const edgeMap = new Map((state.graph.edges || []).map(e => [e.id, e]));
      (data.edges || []).forEach(e => edgeMap.set(e.id, e));
      const relMap = new Map((state.graph.partyRelationships || []).map(r => [r.edge_id, r]));
      (data.party_relationships || []).forEach(r => relMap.set(r.edge_id, r));

      state.graph.nodes = Array.from(nodeMap.values());
      state.graph.edges = Array.from(edgeMap.values());
      state.graph.partyRelationships = Array.from(relMap.values());
      state.graph.lastMeta = data.meta || state.graph.lastMeta;
      state.graph.breadcrumbs = nextCrumbs;
      if (makeCenter) state.graph.egoCenterId = seedResolvedId;

      rebuildDisplayGraph();
      applyGraphLayout();
      fitGraphToScreen();
      renderGraphBreadcrumbs();
      renderPartyRelationshipsTable();
      syncGraphToolbarButtons();
    }

    const activeNode = (state.graph.nodes || []).find(n => n.id === seedResolvedId);
    if (activeNode) openNodeDrawer(activeNode);

    if (!silent) {
      const totalNb = data.meta?.total_neighbors ?? (data.nodes || []).length;
      const moreMsg = data.meta?.has_more ? ` (còn thêm trong Neo4j, tăng giới hạn nút để xem tiếp)` : '';
      showToast(`Đã mở cụm quanh "${node.label || seedResolvedId}": ${(data.nodes || []).length} nút tải về / ${totalNb} lân cận trực tiếp${moreMsg}.`, 'success');
    }
  } catch (err) {
    if (timeoutId && typeof clearTimeout === 'function') clearTimeout(timeoutId);
    if (!silent) {
      showToast(err.name === 'AbortError' ? 'Quá thời gian mở rộng cụm (30s).' : `Lỗi mở rộng thực thể: ${err.message}`, 'danger');
    }
  } finally {
    state.graph.isLoading = false;
    if (overlay) overlay.style.display = 'none';
  }
}

async function toggleExpandAllClusters() {
  if (state.graph.isLoading) return;
  if (state.graph.isOverviewMode) {
    const topHubs = [...(state.graph.nodes || [])]
      .sort((a, b) => (b.member_count || 0) - (a.member_count || 0));
    if (!topHubs.length) return;
    const cap = state.graph.nodeCap || 200;
    state.graph.expandAllClusters = true;
    await expandNodeInPlace(topHubs[0], {
      limit: Math.min(480, cap),
      hop: Math.min(2, state.graph.hopDepth || 2),
      makeCenter: true,
      append: false,
      silent: false
    });
    state.graph.expandAllClusters = true;
    rebuildDisplayGraph();
    applyGraphLayout();
    fitGraphToScreen();
    syncGraphToolbarButtons();
    return;
  }

  state.graph.expandAllClusters = !state.graph.expandAllClusters;
  if (!state.graph.expandAllClusters) {
    state.graph.expandedClusters.clear();
  }

  // If expanding all and the current center hub still has unloaded DB neighbors within nodeCap, pull them too!
  const centerNode = (state.graph.nodes || []).find(n => n.id === state.graph.egoCenterId);
  if (
    state.graph.expandAllClusters &&
    centerNode &&
    (centerNode._unloadedCount || 0) > 0 &&
    (state.graph.nodes || []).length < (state.graph.nodeCap || 200)
  ) {
    const targetLimit = Math.min(500, state.graph.nodeCap || 200);
    await expandNodeInPlace(centerNode, {
      limit: targetLimit,
      hop: 1,
      makeCenter: true,
      append: true,
      skipCrumb: true,
      silent: true
    });
    state.graph.expandAllClusters = true;
  }

  rebuildDisplayGraph();
  applyGraphLayout();
  fitGraphToScreen();
  syncGraphToolbarButtons();
  showToast(
    state.graph.expandAllClusters
      ? `Đã mở hết toàn bộ ${(state.graph.displayNodes || []).length} nút trong cụm hiện tại (giới hạn ${state.graph.nodeCap} nút).`
      : 'Đã thu gọn lại các cụm mega-hub (+N) cho dễ quan sát.',
    'info'
  );
}

function focusEgoOnExistingNode(node) {
  if (!node || node.isCluster) return;
  state.graph.egoCenterId = node.id;
  if (state.graph.layoutMode !== 'ego') state.graph.layoutMode = 'ego';
  let crumbs = [...(state.graph.breadcrumbs || [])];
  if (!crumbs.length) crumbs.push({ label: 'Toàn đồ thị (Siêu cụm)', mode: 'overview' });
  const existingIdx = crumbs.findIndex(c => c.nodeId === node.id);
  if (existingIdx >= 0) crumbs = crumbs.slice(0, existingIdx + 1);
  else crumbs.push({ label: node.label || node.id, nodeId: node.id });
  state.graph.breadcrumbs = crumbs;

  rebuildDisplayGraph();
  applyGraphLayout();
  fitGraphToScreen();
  renderGraphBreadcrumbs();
  syncGraphToolbarButtons();
  openNodeDrawer(node);
}

async function loadSubgraphForCompanies(taxIds, opts = {}) {
  const { silent = false } = opts;
  state.graph.isLoading = true;
  const overlay = document.getElementById('graph-loading-overlay');
  const loadingText = document.getElementById('graph-loading-text');
  if (loadingText) loadingText.textContent = 'Đang truy xuất cụm đồ thị tri thức từ Neo4j...';
  if (overlay) overlay.style.display = 'flex';
  const normalizedIds = Array.isArray(taxIds)
    ? taxIds.map(s => String(s || '').trim()).filter(Boolean)
    : String(taxIds || '').split(/[\s,;]+/).map(s => s.trim()).filter(Boolean);

  const mstInput = document.getElementById('graph-mst-input');
  if (mstInput && normalizedIds.length > 0 && document.activeElement !== mstInput) {
    mstInput.value = normalizedIds.join(', ');
  }

  if (!silent) showToast('Đang tải đồ thị con quan hệ từ Neo4j...', 'info');
  const controller = typeof AbortController !== 'undefined' ? new AbortController() : null;
  const timeoutId = controller ? setTimeout(() => controller.abort(), 30000) : null;
  try {
    const taxParam = normalizedIds.join(',');
    let queryUrl = `/api/graph/subgraph?tax_ids=${encodeURIComponent(taxParam)}`;
    if (normalizedIds.length > 0) {
      queryUrl += `&hop_limit=${encodeURIComponent(state.graph.hopDepth || 2)}&max_nodes=${encodeURIComponent(state.graph.nodeCap || 200)}`;
    }
    const res = await authFetch(queryUrl, {
      ...(controller ? { signal: controller.signal } : {})
    });
    if (timeoutId && typeof clearTimeout === 'function') clearTimeout(timeoutId);
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'Không truy xuất được đồ thị');

    if (!silent && data.meta?.cached) {
      showToast('Đồ thị nạp từ bộ nhớ đệm (Cache v' + (data.meta?.graph_version || 1) + ')', 'info');
    }
    if (!silent && data.meta?.data_source !== 'neo4j') {
      showToast('Đồ thị: ' + (data.meta?.data_source || 'unavailable') + '. Không có xác minh trực tiếp.', 'info');
    }
    if (data.meta?.missing_evidence?.includes('RETRIEVAL_TIMEOUT')) {
      showToast('Cảnh báo: Truy vấn đồ thị bị quá hạn (timeout). Trả về kết quả rỗng có kiểm soát.', 'danger');
    }

    // If MST search returns 0 nodes (e.g. user entered node elementId/address_key/uid instead of tax_id), fallback cleanly to expand mode!
    if ((data.nodes || []).length === 0 && normalizedIds.length === 1 && data.meta?.data_source === 'neo4j') {
      state.graph.isLoading = false;
      await expandNodeInPlace({ id: normalizedIds[0], label: normalizedIds[0] }, {
        limit: Math.min(state.graph.nodeCap || 200, 150),
        hop: Math.min(2, state.graph.hopDepth || 2),
        makeCenter: true,
        append: false,
        silent
      });
      return;
    }

    const seedCompanyNode = (data.nodes || []).find(n => normalizedIds.includes(n.properties?.tax_id) || normalizedIds.includes(n.id));
    const crumbs = normalizedIds.length
      ? [
          { label: 'Toàn đồ thị (Siêu cụm)', mode: 'overview' },
          { label: `Cụm MST: ${normalizedIds.slice(0, 2).join(', ')}`, taxIds: normalizedIds }
        ]
      : [];
    hydrateLoadedGraphPayload(data, {
      isOverview: false,
      seedCenterId: seedCompanyNode?.id || null,
      breadcrumbs: crumbs
    });
    if (!silent) {
      showToast(`Đã nạp ${data.nodes.length} thực thể, ${data.edges.length} quan hệ gốc & ${state.graph.derivedLinks.length} liên kết suy diễn!`, 'success');
    }
  } catch (err) {
    if (timeoutId && typeof clearTimeout === 'function') clearTimeout(timeoutId);
    if (!silent) {
      if (err.name === 'AbortError') {
        showToast('Yêu cầu tải đồ thị quá 30 giây, đã tự động hủy (Client Timeout).', 'danger');
      } else {
        showToast(`Lỗi nạp đồ thị: ${err.message}`, 'danger');
      }
    }
  } finally {
    state.graph.isLoading = false;
    if (overlay) overlay.style.display = 'none';
  }
}

// Damped Force Simulation & On-Demand Render Loop (0% CPU at idle)
function startSimulationLoop() {
  function step() {
    const isGraphVisible = state.activeTab === 'tab-graph';
    if (isGraphVisible) {
      const moved = updateForces();
      if (moved || state.graph.needsRender || state.graph.dragNode || state.graph.isPanning) {
        renderGraph();
        state.graph.needsRender = false;
      }
    }
    animFrameId = requestAnimationFrame(step);
  }
  if (!animFrameId) animFrameId = requestAnimationFrame(step);
}

function updateForces() {
  if (state.graph.layoutMode !== 'force' || state.graph.forceTicksRemaining <= 0) return false;
  const nodes = state.graph.displayNodes || [];
  const edges = state.graph.displayEdges || [];
  if (!nodes.length) return false;

  state.graph.forceTicksRemaining -= 1;
  const rect = canvas.parentElement?.getBoundingClientRect() || { width: 1040, height: 520 };
  const cx = rect.width > 0 ? rect.width / 2 : 520;
  const cy = rect.height > 0 ? rect.height / 2 : 280;

  // Guard O(N^2) repulsion when displayNodes is large (keep smooth 60fps for 500-1500 nodes)
  if (nodes.length <= 260) {
    for (let i = 0; i < nodes.length; i++) {
      for (let j = i + 1; j < nodes.length; j++) {
        const n1 = nodes[i];
        const n2 = nodes[j];
        const dx = n2.x - n1.x;
        const dy = n2.y - n1.y;
        const dist = Math.sqrt(dx * dx + dy * dy) || 1;
        if (dist < 280) {
          const force = 2000 / (dist * dist);
          const fx = (dx / dist) * force;
          const fy = (dy / dist) * force;
          if (n1 !== state.graph.dragNode) { n1.vx -= fx; n1.vy -= fy; }
          if (n2 !== state.graph.dragNode) { n2.vx += fx; n2.vy += fy; }
        }
      }
    }
  }

  const nodeMap = new Map(nodes.map(n => [n.id, n]));
  edges.forEach(e => {
    const src = nodeMap.get(e.source);
    const tgt = nodeMap.get(e.target);
    if (!src || !tgt) return;
    const dx = tgt.x - src.x;
    const dy = tgt.y - src.y;
    const dist = Math.sqrt(dx * dx + dy * dy) || 1;
    const idealDist = e.isClusterEdge ? 120 : 145;
    const force = (dist - idealDist) * 0.036;
    const fx = (dx / dist) * force;
    const fy = (dy / dist) * force;
    if (src !== state.graph.dragNode) { src.vx += fx; src.vy += fy; }
    if (tgt !== state.graph.dragNode) { tgt.vx -= fx; tgt.vy -= fy; }
  });

  nodes.forEach(n => {
    if (n === state.graph.dragNode) return;
    n.vx += (cx - n.x) * 0.0025;
    n.vy += (cy - n.y) * 0.0025;
    n.vx *= 0.85;
    n.vy *= 0.85;
    n.x += n.vx;
    n.y += n.vy;
  });
  return true;
}

function drawRoundedPill(context, x, y, w, h, r) {
  context.beginPath();
  context.moveTo(x + r, y);
  context.lineTo(x + w - r, y);
  context.quadraticCurveTo(x + w, y, x + w, y + r);
  context.lineTo(x + w, y + h - r);
  context.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
  context.lineTo(x + r, y + h);
  context.quadraticCurveTo(x, y + h, x, y + h - r);
  context.lineTo(x, y + r);
  context.quadraticCurveTo(x, y, x + r, y);
  context.closePath();
}

function renderGraph() {
  if (!ctx || !canvas || typeof ctx.clearRect !== 'function') return;
  const rect = canvas.parentElement?.getBoundingClientRect() || { width: 960, height: 520 };
  if (rect.width <= 0 || rect.height <= 0) return;
  ctx.clearRect(0, 0, rect.width, rect.height);

  const nodes = state.graph.displayNodes || [];
  const baseEdges = state.graph.displayEdges || [];
  const derived = state.graph.showDerivedLinks ? (state.graph.derivedLinks || []).filter(e => {
    const vis = new Set(nodes.map(n => n.id));
    return vis.has(e.source) && vis.has(e.target);
  }) : [];
  const rawActiveEdges = [...baseEdges, ...derived];

  ctx.save();
  ctx.translate(state.graph.transform.x, state.graph.transform.y);
  ctx.scale(state.graph.transform.k, state.graph.transform.k);

  if (nodes.length === 0) {
    ctx.restore();
    ctx.save();
    ctx.fillStyle = '#64748b';
    ctx.font = '500 13px IBM Plex Sans, sans-serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    const msg = state.status?.neo4j?.connected
      ? 'Bấm "Toàn đồ thị" để xem siêu cụm Neo4j hoặc nhập MST để tải cụm.'
      : 'Chưa có dữ liệu đồ thị (Neo4j chưa kết nối hoặc chưa chọn cụm).';
    ctx.fillText(msg, rect.width / 2, rect.height / 2);
    ctx.restore();
    return;
  }

  const k = state.graph.transform.k || 1;
  const isDenseLod = nodes.length > 110 && k < 0.65;
  const nodeMap = new Map(nodes.map(n => [n.id, n]));
  const aiNodes = state.aiEvidence.nodes || [];
  const aiEdges = state.aiEvidence.edges || [];
  const isAiActive = state.graph.highlightAiEvidence && (aiNodes.length > 0 || aiEdges.length > 0);
  const gnnPath = state.gnnAudit?.explanationPath || [];
  const isGnnActive = Boolean(state.graph.highlightGnnPath && gnnPath.length > 0);
  const matchesGnnNodeId = (nodeObj) => {
    if (!isGnnActive || !nodeObj) return false;
    const tax = nodeObj.properties?.tax_id ? String(nodeObj.properties.tax_id) : '';
    return gnnPath.some(item => {
      const tok = String(item || '');
      return tok === nodeObj.id || (tax && tok === tax) || (nodeObj.id.length >= 4 && tok.includes(nodeObj.id));
    });
  };
  const focusedRel = state.graph.focusedRel;
  const rawSelectedId = state.graph.selectedNode?.id || null;
  const activeSelectedId = focusedRel ? null : rawSelectedId;

  // Draw Ego concentric dashed rings
  if (state.graph.layoutMode === 'ego' && state.graph.egoRings) {
    const { cx, cy, r1, r2, hasRing2 } = state.graph.egoRings;
    const drawRing = (rad, titleText) => {
      ctx.save();
      ctx.strokeStyle = 'rgba(148, 163, 184, 0.36)';
      ctx.lineWidth = 1.1;
      ctx.setLineDash([5, 5]);
      ctx.beginPath();
      ctx.arc(cx, cy, rad, 0, 2 * Math.PI);
      ctx.stroke();
      ctx.setLineDash([]);
      if (titleText) {
        ctx.fillStyle = '#64748b';
        ctx.font = '600 10px IBM Plex Sans, sans-serif';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText(titleText, cx, cy - rad - 10);
      }
      ctx.restore();
    };
    drawRing(r1, state.graph.isOverviewMode ? 'Siêu cụm trọng tâm' : 'Vòng 1 · Liên hệ trực tiếp (1 hop)');
    if (hasRing2 && r2) {
      drawRing(r2, state.graph.isOverviewMode ? 'Siêu cụm mở rộng' : 'Vòng 2 · Liên đới mở rộng (2 hop)');
    }
  }

  // Draw Adaptive Layered Column Guides ONLY for non-empty columns
  if (state.graph.layoutMode === 'layered' && (state.graph.activeColumns || []).length > 0) {
    const width = rect.width > 0 ? rect.width : 1040;
    const height = Math.max(rect.height, ...nodes.map(n => (n.y || 0) + 50));
    const colCount = state.graph.activeColumns.length;
    const colSpanW = (width - 120) / colCount;
    state.graph.activeColumns.forEach((col, idx) => {
      const colX = 60 + (idx + 0.5) * colSpanW;
      ctx.save();
      ctx.strokeStyle = 'rgba(148, 163, 184, 0.28)';
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.moveTo(colX, 18);
      ctx.lineTo(colX, height - 18);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.restore();
    });
  }

  // Build Ego focus set around activeSelectedId
  const connectedNodeIds = new Set();
  const connectedEdgeIds = new Set();
  if (activeSelectedId) {
    connectedNodeIds.add(activeSelectedId);
    rawActiveEdges.forEach(e => {
      const viaId = e.properties?.via_node_id ? String(e.properties.via_node_id) : null;
      if (e.source === activeSelectedId || e.target === activeSelectedId || viaId === activeSelectedId) {
        connectedEdgeIds.add(e.id);
        connectedNodeIds.add(e.source);
        connectedNodeIds.add(e.target);
        if (viaId) connectedNodeIds.add(viaId);
      }
    });
  }
  const hasFocusMode = Boolean(activeSelectedId || focusedRel || isAiActive || isGnnActive);
  const activeEdges = bundleParallelEdges(rawActiveEdges);

  const pairGroups = new Map();
  activeEdges.forEach((e, idx) => {
    const key = e.source <= e.target ? `${e.source}::${e.target}` : `${e.target}::${e.source}`;
    if (!pairGroups.has(key)) pairGroups.set(key, []);
    pairGroups.get(key).push({ edge: e, idx });
  });
  const pairMetaByIdx = new Map();
  pairGroups.forEach(list => {
    list.forEach((item, pos) => pairMetaByIdx.set(item.idx, { pos, total: list.length }));
  });

  const preparedEdges = [];
  activeEdges.forEach((e, idx) => {
    const src = nodeMap.get(e.source);
    const tgt = nodeMap.get(e.target);
    if (!src || !tgt || src.id === tgt.id) return;
    const meta = getEdgeMetaVi(e.label || e.type);
    const memberIds = e.memberIds || [e.id];
    const isDerived = Boolean(e.properties?.derived || meta.dashed);
    const isPendingHitl = String(e.properties?.review_status || e.review_status || '').toLowerCase() === 'pending';
    const isCycle = state.graph.highlightCycles && (e.label === 'ISSUED' || e.label === 'RECEIVED_BY' || e.label === 'INDIRECT_TRADE_LINK');
    const isAiEdge = isAiActive && (memberIds.some(mid => aiEdges.includes(mid)) || (aiNodes.includes(e.source) && aiNodes.includes(e.target)));
    const isGnnEdge = isGnnActive && (
      memberIds.some(mid => gnnPath.some(tok => String(tok) === mid || (mid.length >= 3 && String(tok).includes(mid)))) ||
      (matchesGnnNodeId(src) && matchesGnnNodeId(tgt))
    );
    const isSelectedEdge = Boolean(activeSelectedId && memberIds.some(mid => connectedEdgeIds.has(mid)));
    const isFocusedEdge = Boolean(
      focusedRel && (
        memberIds.includes(focusedRel.edge_id) ||
        (e.source === focusedRel.source_id && e.target === focusedRel.target_id && (e.label || e.type) === focusedRel.edge_type) ||
        (focusedRel.via_node_id && ((e.source === focusedRel.source_id && e.target === focusedRel.via_node_id) || (e.source === focusedRel.via_node_id && e.target === focusedRel.target_id)))
      )
    );
    const isHighlightedEdge = isFocusedEdge || isSelectedEdge || isAiEdge || isGnnEdge || isCycle;
    preparedEdges.push({ e, idx, src, tgt, meta, isDerived, isPendingHitl, isCycle, isAiEdge, isGnnEdge, isSelectedEdge, isFocusedEdge, isHighlightedEdge });
  });
  preparedEdges.sort((a, b) => Number(a.isHighlightedEdge) - Number(b.isHighlightedEdge));

  // 1. Draw Edges
  preparedEdges.forEach(({ e, idx, src, tgt, meta, isDerived, isPendingHitl, isCycle, isAiEdge, isGnnEdge, isSelectedEdge, isFocusedEdge, isHighlightedEdge }) => {
    const dx = tgt.x - src.x;
    const dy = tgt.y - src.y;
    const dist = Math.hypot(dx, dy) || 1;
    const pairInfo = pairMetaByIdx.get(idx) || { pos: 0, total: 1 };
    const curveOffset = pairInfo.total > 1 ? (pairInfo.pos - (pairInfo.total - 1) / 2) * 32 : 0;
    const canonSign = e.source <= e.target ? 1 : -1;
    const nx = (-dy / dist) * canonSign;
    const ny = (dx / dist) * canonSign;
    const ctrlX = (src.x + tgt.x) / 2 + nx * curveOffset;
    const ctrlY = (src.y + tgt.y) / 2 + ny * curveOffset;

    ctx.save();
    if (hasFocusMode && !isHighlightedEdge) {
      ctx.globalAlpha = 0.08;
    } else if (isDenseLod && !isHighlightedEdge && !e.isClusterEdge) {
      ctx.globalAlpha = 0.45;
    }

    if (e.isClusterEdge) {
      ctx.setLineDash([4, 4]);
    } else if (isPendingHitl || isDerived) {
      ctx.setLineDash([6, 4]);
    }

    let strokeColor = e.isClusterEdge ? '#1d5fbf' : (isPendingHitl ? '#d97706' : meta.color);
    let lineWidth = isDenseLod ? 1.1 : (isPendingHitl || isDerived ? 1.9 : 1.6);
    if (e.bundleCount > 1) lineWidth += 0.6;
    if (isFocusedEdge) {
      strokeColor = '#ea580c';
      lineWidth = 3.5;
    } else if (isGnnEdge) {
      strokeColor = '#7c3aed';
      lineWidth = 3.4;
    } else if (isAiEdge) {
      strokeColor = '#0891b2';
      lineWidth = 3.4;
    } else if (isSelectedEdge) {
      lineWidth = isDerived ? 2.8 : 2.6;
    } else if (isCycle) {
      strokeColor = '#dc2626';
      lineWidth = 2.5;
    }

    const useLayeredCubic = state.graph.layoutMode === 'layered' && Math.abs(dx) >= 35;
    const c1x = src.x + dx * 0.42;
    const c1y = src.y + curveOffset * 0.65;
    const c2x = tgt.x - dx * 0.42;
    const c2y = tgt.y + curveOffset * 0.65;

    ctx.beginPath();
    ctx.moveTo(src.x, src.y);
    if (useLayeredCubic) {
      ctx.bezierCurveTo(c1x, c1y, c2x, c2y, tgt.x, tgt.y);
    } else if (curveOffset !== 0) {
      ctx.quadraticCurveTo(ctrlX, ctrlY, tgt.x, tgt.y);
    } else {
      ctx.lineTo(tgt.x, tgt.y);
    }
    ctx.strokeStyle = strokeColor;
    ctx.lineWidth = lineWidth;
    ctx.stroke();
    ctx.setLineDash([]);

    // Arrowhead (skip in dense zoom-out LOD for speed/clarity)
    if (!e.isClusterEdge && (!isDenseLod || isHighlightedEdge)) {
      const tangentAngle = useLayeredCubic
        ? Math.atan2(tgt.y - c2y, tgt.x - c2x)
        : (curveOffset !== 0 ? Math.atan2(tgt.y - ctrlY, tgt.x - ctrlX) : Math.atan2(tgt.y - src.y, tgt.x - src.x));
      const arrowDist = (tgt.radius || 16) + 6;
      const arrowX = tgt.x - Math.cos(tangentAngle) * arrowDist;
      const arrowY = tgt.y - Math.sin(tangentAngle) * arrowDist;
      ctx.save();
      ctx.translate(arrowX, arrowY);
      ctx.rotate(tangentAngle);
      ctx.beginPath();
      ctx.moveTo(0, 0);
      ctx.lineTo(-7, -3.5);
      ctx.lineTo(-7, 3.5);
      ctx.closePath();
      ctx.fillStyle = strokeColor;
      ctx.fill();
      ctx.restore();
    }

    // Midpoint Edge Pill (shown only when highlighted, bundled > 1, or graph is clean/zoomed in)
    const baseText = e.type === 'CLUSTER_BRIDGE' && e.properties?.shared_count
      ? `${e.properties.shared_count} DN chung`
      : (meta.shortVi || e.label || '');
    const labelText = baseText && e.bundleCount > 1 ? `${baseText} (×${e.bundleCount})` : baseText;
    const showEdgePill = labelText && !e.isClusterEdge && (
      isHighlightedEdge || (!isDenseLod && nodes.length <= 55 && !hasFocusMode)
    );
    if (showEdgePill) {
      const midX = useLayeredCubic
        ? (0.125 * src.x + 0.375 * c1x + 0.375 * c2x + 0.125 * tgt.x)
        : (0.25 * src.x + 0.5 * ctrlX + 0.25 * tgt.x);
      const midY = useLayeredCubic
        ? (0.125 * src.y + 0.375 * c1y + 0.375 * c2y + 0.125 * tgt.y)
        : (0.25 * src.y + 0.5 * ctrlY + 0.25 * tgt.y);
      ctx.font = (isFocusedEdge || isAiEdge || isSelectedEdge) ? '600 9.5px IBM Plex Sans, sans-serif' : '500 9px IBM Plex Sans, sans-serif';
      const textWidth = ctx.measureText(labelText).width;
      const pillW = textWidth + 10;
      const pillH = 15;
      drawRoundedPill(ctx, midX - pillW / 2, midY - pillH / 2, pillW, pillH, 4);
      ctx.fillStyle = isFocusedEdge ? '#fff7ed' : 'rgba(255, 255, 255, 0.94)';
      ctx.fill();
      ctx.strokeStyle = strokeColor;
      ctx.lineWidth = (isFocusedEdge || isSelectedEdge) ? 1.3 : 0.75;
      ctx.stroke();

      ctx.fillStyle = strokeColor;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(labelText, midX, midY);
    }
    ctx.restore();
  });

  // 2. Draw Nodes (Virtual Cluster Pills, Super-Clusters, Standard Nodes + LOD)
  const hoveredId = state.graph.hoveredNodeId;
  const preparedNodes = nodes.map(n => {
    const isCenter = Boolean(state.graph.egoCenterId && n.id === state.graph.egoCenterId);
    const isSelected = Boolean(rawSelectedId && n.id === rawSelectedId);
    const isHovered = Boolean(hoveredId && n.id === hoveredId);
    const isNeighborOfSelected = Boolean(activeSelectedId && !isSelected && connectedNodeIds.has(n.id));
    const isFocusedNode = Boolean(
      focusedRel && (
        n.id === focusedRel.source_id ||
        n.id === focusedRel.target_id ||
        (focusedRel.via_node_id && n.id === focusedRel.via_node_id)
      )
    );
    const isCycleNode = state.graph.highlightCycles && (n.type === 'Company' || n.type === 'Invoice');
    const isAiNode = isAiActive && (aiNodes.includes(n.id) || aiNodes.some(tax => n.properties?.tax_id === tax || n.id.includes(tax)));
    const isGnnNode = matchesGnnNodeId(n);
    const isHighlightedNode = isSelected || isHovered || isNeighborOfSelected || isFocusedNode || isAiNode || isGnnNode || isCycleNode;
    const zRank = isSelected || isHovered ? 4 : (isCenter ? 3 : (n.isCluster || isNeighborOfSelected || isFocusedNode || isAiNode || isGnnNode ? 2 : (isCycleNode ? 1 : 0)));
    return { n, isCenter, isSelected, isHovered, isNeighborOfSelected, isFocusedNode, isCycleNode, isAiNode, isGnnNode, isHighlightedNode, zRank };
  });
  preparedNodes.sort((a, b) => a.zRank - b.zRank);

  preparedNodes.forEach(({ n, isCenter, isSelected, isHovered, isNeighborOfSelected, isFocusedNode, isCycleNode, isAiNode, isGnnNode, isHighlightedNode }) => {
    ctx.save();
    if (hasFocusMode && !isHighlightedNode && !isCenter) {
      ctx.globalAlpha = 0.14;
    }

    // Virtual Clickable Cluster Pill Node ("+N DN")
    if (n.isCluster) {
      const badgeLabel = `+${n.clusterCount} ${getEntityMetaVi(n.memberType).abbr}`;
      ctx.font = '700 11px IBM Plex Sans, sans-serif';
      const w = Math.max(66, ctx.measureText(badgeLabel).width + 20);
      const h = 30;
      n._hitW = w;
      n._hitH = h;
      drawRoundedPill(ctx, n.x - w / 2, n.y - h / 2, w, h, 15);
      ctx.fillStyle = isHovered || isSelected ? '#dbeafe' : '#eff6ff';
      ctx.fill();
      ctx.setLineDash([4, 3]);
      ctx.strokeStyle = isHovered || isSelected ? '#1e40af' : '#3b82f6';
      ctx.lineWidth = isHovered || isSelected ? 2.2 : 1.6;
      ctx.stroke();
      ctx.setLineDash([]);

      ctx.fillStyle = '#1e3a8a';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(badgeLabel, n.x, n.y);

      ctx.font = '500 10px IBM Plex Sans, sans-serif';
      ctx.fillStyle = '#475569';
      ctx.textBaseline = 'top';
      ctx.fillText('Bấm để bung cụm', n.x, n.y + h / 2 + 4);
      ctx.restore();
      return;
    }

    const r = isDenseLod && !isCenter && !isHighlightedNode && !n.is_super_cluster ? Math.max(5.5, (n.radius || 16) * 0.5) : (n.radius || 18);

    // Outer Rings (Selected / Ego Center / Super-Cluster / AI / GNN / Cycle)
    if (isSelected) {
      ctx.beginPath();
      ctx.arc(n.x, n.y, r + 9, 0, 2 * Math.PI);
      ctx.fillStyle = 'rgba(29, 95, 191, 0.20)';
      ctx.fill();
      ctx.strokeStyle = '#1d5fbf';
      ctx.lineWidth = 2.6;
      ctx.stroke();
    } else if (isCenter && !isFocusedNode) {
      ctx.beginPath();
      ctx.arc(n.x, n.y, r + 7, 0, 2 * Math.PI);
      ctx.strokeStyle = '#0f172a';
      ctx.lineWidth = 2.0;
      ctx.stroke();
    } else if (isFocusedNode) {
      ctx.beginPath();
      ctx.arc(n.x, n.y, r + 8, 0, 2 * Math.PI);
      ctx.fillStyle = 'rgba(234, 88, 12, 0.22)';
      ctx.fill();
      ctx.strokeStyle = '#ea580c';
      ctx.lineWidth = 2.4;
      ctx.stroke();
    } else if (isNeighborOfSelected) {
      ctx.beginPath();
      ctx.arc(n.x, n.y, r + 6, 0, 2 * Math.PI);
      ctx.fillStyle = 'rgba(2, 132, 199, 0.16)';
      ctx.fill();
      ctx.strokeStyle = '#0284c7';
      ctx.lineWidth = 1.8;
      ctx.stroke();
    } else if (isGnnNode) {
      ctx.beginPath();
      ctx.arc(n.x, n.y, r + 8, 0, 2 * Math.PI);
      ctx.fillStyle = 'rgba(124, 58, 237, 0.22)';
      ctx.fill();
      ctx.strokeStyle = '#7c3aed';
      ctx.lineWidth = 2.4;
      ctx.stroke();
    } else if (isAiNode) {
      ctx.beginPath();
      ctx.arc(n.x, n.y, r + 8, 0, 2 * Math.PI);
      ctx.fillStyle = 'rgba(8, 145, 178, 0.22)';
      ctx.fill();
      ctx.strokeStyle = '#0891b2';
      ctx.lineWidth = 2.4;
      ctx.stroke();
    } else if (isCycleNode) {
      ctx.beginPath();
      ctx.arc(n.x, n.y, r + 5, 0, 2 * Math.PI);
      ctx.fillStyle = 'rgba(220, 38, 38, 0.16)';
      ctx.fill();
      ctx.strokeStyle = '#dc2626';
      ctx.lineWidth = 1.5;
      ctx.stroke();
    } else if (n.is_super_cluster) {
      ctx.beginPath();
      ctx.arc(n.x, n.y, r + 4, 0, 2 * Math.PI);
      ctx.setLineDash([3, 3]);
      ctx.strokeStyle = getNodeColor(n.type);
      ctx.lineWidth = 1.5;
      ctx.stroke();
      ctx.setLineDash([]);
    }

    // Node circle body
    ctx.beginPath();
    ctx.arc(n.x, n.y, r, 0, 2 * Math.PI);
    ctx.fillStyle = isGnnNode ? '#6d28d9' : (isAiNode ? '#0e7490' : getNodeColor(n.type));
    ctx.fill();
    ctx.strokeStyle = '#ffffff';
    ctx.lineWidth = isSelected || isCenter ? 2.4 : 1.8;
    ctx.stroke();

    // Inner Abbreviation (hidden when shrunk to dot in dense LOD)
    if (r >= 11) {
      ctx.fillStyle = '#ffffff';
      ctx.font = n.is_super_cluster ? '700 10.5px IBM Plex Sans, sans-serif' : '700 9.5px IBM Plex Sans, sans-serif';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      const abbr = isGnnNode
        ? 'GNN'
        : isAiNode
          ? 'AI'
          : getEntityMetaVi(n.type).abbr;
      ctx.fillText(abbr, n.x, n.y);
    }

    // Corner Expandable Count Badge ("+316") when Neo4j has more neighbors for this hub
    const extraCount = n.is_super_cluster ? (n.member_count || 0) : (n._unloadedCount || 0);
    if (extraCount > 0 && r >= 13) {
      const badgeTxt = n.is_super_cluster ? `${extraCount}` : `+${extraCount}`;
      ctx.font = '700 9px IBM Plex Sans, sans-serif';
      const bw = Math.max(20, ctx.measureText(badgeTxt).width + 8);
      const bx = n.x + r * 0.58;
      const by = n.y - r * 0.88;
      drawRoundedPill(ctx, bx, by, bw, 15, 7);
      ctx.fillStyle = '#0f172a';
      ctx.fill();
      ctx.strokeStyle = '#ffffff';
      ctx.lineWidth = 1.2;
      ctx.stroke();
      ctx.fillStyle = '#ffffff';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(badgeTxt, bx + bw / 2, by + 7.5);
    }

    // Label below node (LOD hides crowded leaf labels unless zoomed in, hovered, selected, center, or super-cluster)
    const showLabel = !isDenseLod || isCenter || isSelected || isHovered || isFocusedNode || isNeighborOfSelected || n.is_super_cluster || (n._loadedDegree || 0) >= 3;
    if (showLabel) {
      ctx.font = (isSelected || isCenter || isFocusedNode || n.is_super_cluster)
        ? '700 11px IBM Plex Sans, sans-serif'
        : '500 10px IBM Plex Sans, sans-serif';
      ctx.fillStyle = isSelected ? '#1e3a8a' : (isFocusedNode ? '#c2410c' : (hasFocusMode && !isHighlightedNode && !isCenter ? 'rgba(15,23,42,0.35)' : '#0f172a'));
      ctx.textAlign = 'center';
      ctx.textBaseline = 'top';
      const maxChars = n.is_super_cluster ? 28 : 24;
      const rawText = String(n.label || n.id);
      const shortLabel = rawText.length > maxChars ? `${rawText.slice(0, maxChars - 1)}…` : rawText;
      ctx.fillText(shortLabel, n.x, n.y + r + 5);
    }
    ctx.restore();
  });

  ctx.restore();
}

function getNodeColor(type) {
  return getEntityMetaVi(type).color;
}

function hitTestDisplayNode(mouseX, mouseY) {
  const nodes = state.graph.displayNodes || [];
  // Iterate backwards so top-drawn (higher z-order / center) nodes win hit-testing
  for (let i = nodes.length - 1; i >= 0; i--) {
    const n = nodes[i];
    if (n.isCluster) {
      const hw = (n._hitW || 72) / 2 + 4;
      const hh = (n._hitH || 30) / 2 + 4;
      if (Math.abs(mouseX - n.x) <= hw && Math.abs(mouseY - n.y) <= hh) return n;
    } else {
      const dist = Math.hypot(n.x - mouseX, n.y - mouseY);
      if (dist <= (n.radius || 18) + 6) return n;
    }
  }
  return null;
}

function screenToWorld(clientX, clientY) {
  const rect = canvas.getBoundingClientRect();
  return {
    x: (clientX - rect.left - state.graph.transform.x) / state.graph.transform.k,
    y: (clientY - rect.top - state.graph.transform.y) / state.graph.transform.k
  };
}

// Canvas Drag / Pan / Zoom / Click / Double-Click Events
function onCanvasMouseDown(e) {
  state.graph.mouseDownPos = { x: e.clientX, y: e.clientY };
  const pt = screenToWorld(e.clientX, e.clientY);
  const clickedNode = hitTestDisplayNode(pt.x, pt.y);

  if (clickedNode) {
    // Clicking a collapsed virtual cluster pill immediately opens that cluster!
    if (clickedNode.isCluster) {
      state.graph.expandedClusters.add(clickedNode.id);
      rebuildDisplayGraph();
      applyGraphLayout();
      fitGraphToScreen();
      const firstMember = clickedNode.memberNodes?.[0];
      if (firstMember) openNodeDrawer(firstMember);
      showToast(`Đã bung cụm "${clickedNode.label}" (${clickedNode.clusterCount} thực thể).`, 'success');
      return;
    }

    state.graph.dragNode = clickedNode;
    state.graph.focusedRel = null;
    const wasAlreadySelected = state.graph.selectedNode?.id === clickedNode.id;
    state.graph.selectedNode = clickedNode;
    openNodeDrawer(clickedNode);
    renderPartyRelationshipsTable();
    state.graph.needsRender = true;

    // In Overview mode, tapping an already-selected super-cluster drills right in!
    if (state.graph.isOverviewMode && clickedNode.is_super_cluster && wasAlreadySelected) {
      expandNodeInPlace(clickedNode, {
        limit: Math.min(state.graph.nodeCap || 200, 140),
        hop: Math.min(2, state.graph.hopDepth || 2),
        makeCenter: true,
        append: false
      });
    }
  } else {
    state.graph.isPanning = true;
    state.graph.panStart = { x: e.clientX, y: e.clientY };
  }
}

function onCanvasMouseMove(e) {
  if (state.graph.dragNode) {
    const pt = screenToWorld(e.clientX, e.clientY);
    state.graph.dragNode.x = pt.x;
    state.graph.dragNode.y = pt.y;
    state.graph.dragNode.vx = 0;
    state.graph.dragNode.vy = 0;
    state.graph.needsRender = true;
  } else if (state.graph.isPanning) {
    const dx = e.clientX - state.graph.panStart.x;
    const dy = e.clientY - state.graph.panStart.y;
    state.graph.transform.x += dx;
    state.graph.transform.y += dy;
    state.graph.panStart = { x: e.clientX, y: e.clientY };
    state.graph.needsRender = true;
  } else if (canvas) {
    const pt = screenToWorld(e.clientX, e.clientY);
    const hovered = hitTestDisplayNode(pt.x, pt.y);
    const nextHoverId = hovered?.id || null;
    if (nextHoverId !== state.graph.hoveredNodeId) {
      state.graph.hoveredNodeId = nextHoverId;
      canvas.style.cursor = hovered ? 'pointer' : 'grab';
      state.graph.needsRender = true;
    }
  }
}

function onCanvasMouseUp(e) {
  const wasDraggingNode = Boolean(state.graph.dragNode);
  const downPos = state.graph.mouseDownPos;
  state.graph.dragNode = null;
  state.graph.isPanning = false;
  state.graph.mouseDownPos = null;

  if (!wasDraggingNode && downPos && e) {
    const moveDist = Math.hypot(e.clientX - downPos.x, e.clientY - downPos.y);
    if (moveDist < 5 && (state.graph.selectedNode || state.graph.focusedRel)) {
      closeNodeDrawer();
    }
  }
}

function onCanvasDblClick(e) {
  const pt = screenToWorld(e.clientX, e.clientY);
  const target = hitTestDisplayNode(pt.x, pt.y);
  if (!target || target.isCluster) return;
  expandNodeInPlace(target, {
    limit: Math.min(state.graph.nodeCap || 200, 150),
    hop: Math.min(2, state.graph.hopDepth || 2),
    makeCenter: true,
    append: !state.graph.isOverviewMode
  });
}

function onCanvasWheel(e) {
  e.preventDefault();
  const rect = canvas.getBoundingClientRect();
  const pivotX = e.clientX - rect.left;
  const pivotY = e.clientY - rect.top;
  const zoomFactor = e.deltaY < 0 ? 1.12 : 0.89;
  zoomGraph(zoomFactor, pivotX, pivotY);
}

function zoomGraph(factor, pivotX = null, pivotY = null) {
  const prevK = state.graph.transform.k || 1;
  const nextK = Math.max(0.15, Math.min(3.5, prevK * factor));
  if (pivotX !== null && pivotY !== null) {
    const ratio = nextK / prevK;
    state.graph.transform.x = pivotX - (pivotX - state.graph.transform.x) * ratio;
    state.graph.transform.y = pivotY - (pivotY - state.graph.transform.y) * ratio;
  } else if (canvas) {
    const rect = canvas.getBoundingClientRect();
    const cx = rect.width / 2;
    const cy = rect.height / 2;
    const ratio = nextK / prevK;
    state.graph.transform.x = cx - (cx - state.graph.transform.x) * ratio;
    state.graph.transform.y = cy - (cy - state.graph.transform.y) * ratio;
  }
  state.graph.transform.k = nextK;
  state.graph.needsRender = true;
}

function resetGraphCamera() {
  fitGraphToScreen();
  closeNodeDrawer();
  showToast('Đã căn giữa vừa khung nhìn đồ thị.', 'info');
}

function toggleHighlightCycles() {
  state.graph.highlightCycles = !state.graph.highlightCycles;
  const btn = document.getElementById('btn-highlight-cycles');
  if (btn) {
    btn.textContent = state.graph.highlightCycles ? 'Chu trình: Bật' : 'Chu trình';
    btn.className = 'btn btn-sm btn-rose';
    btn.setAttribute?.('aria-pressed', String(state.graph.highlightCycles));
  }
  state.graph.needsRender = true;
  showToast(state.graph.highlightCycles ? 'Đã tô sáng chu kỳ khép kín (R001/R008)' : 'Đã tắt tô sáng chu trình rủi ro', 'info');
}

function renderEmptyNodeInspector() {
  const typeEl = document.getElementById('drawer-node-type');
  const titleEl = document.getElementById('drawer-node-title');
  const propsEl = document.getElementById('drawer-node-props');
  const btnExp = document.getElementById('btn-drawer-expand-neighbors');
  if (typeEl) typeEl.textContent = state.graph.isOverviewMode ? 'Bản đồ tổng quan · Siêu cụm' : 'Chưa chọn thực thể';
  if (titleEl) {
    titleEl.textContent = state.graph.isOverviewMode
      ? 'Bấm vào một siêu cụm phía trên để xem chi tiết hoặc nhấp đúp để mở'
      : 'Chọn một nút trên đồ thị để xem thông tin chi tiết';
  }
  if (btnExp) btnExp.textContent = 'Mở rộng lân cận';
  if (propsEl) {
    propsEl.innerHTML = `<div class="drawer-empty-state">
      Bấm vào bất kỳ nút nào trên đồ thị để xem thuộc tính chuẩn hóa và danh sách đối tác; bấm nút cụm <strong>+N</strong> để bung cụm đó hoặc nhấn <strong>Mở hết cụm con</strong> để xem toàn bộ.
    </div>`;
  }
}

// Horizontal Docked Node Inspector Drawer
function openNodeDrawer(node) {
  const drawer = document.getElementById('node-drawer');
  if (!drawer || !node) return;
  state.graph.selectedNode = node;
  if (state.graph.dockCollapsed) {
    state.graph.dockCollapsed = false;
    syncGraphToolbarButtons();
    setTimeout(() => resizeGraphCanvas(false), 30);
  }
  switchGraphDockTab('inspector');

  const meta = getEntityMetaVi(node.type);
  const bizKey = getShortBusinessKey(node);
  const extraDb = node.is_super_cluster ? (node.member_count || 0) : (node._unloadedCount || 0);
  document.getElementById('drawer-node-type').textContent = `${meta.nameVi} (${meta.abbr})${bizKey ? ` · ${bizKey}` : ''}`;
  document.getElementById('drawer-node-title').textContent = node.label || bizKey || node.id;

  const btnExpand = document.getElementById('btn-drawer-expand-neighbors');
  if (btnExpand) {
    btnExpand.textContent = node.is_super_cluster
      ? `Mở siêu cụm (${extraDb} nút)`
      : (extraDb > 0 ? `Mở rộng (+${extraDb} nút Neo4j)` : 'Mở rộng lân cận');
  }

  const propsBox = document.getElementById('drawer-node-props');
  const props = node.properties || {};

  let propRowsHtml = '';
  if (node.is_super_cluster || node._loadedDegree != null) {
    const dbCount = Number(node.degree_in_db || node.member_count || 0);
    propRowsHtml += `
      <div class="drawer-prop-row">
        <span class="drawer-prop-key">Tổng kết nối trong Neo4j:</span>
        <span class="drawer-prop-val tabular-nums">${dbCount.toLocaleString('vi-VN')} quan hệ</span>
      </div>`;
  }
  for (const [key, val] of Object.entries(props)) {
    if (val === null || val === undefined || val === '' || typeof val === 'object') continue;
    const labelVi = PROP_LABEL_VI[key] || key;
    const formatted = key.includes('amount') && typeof val === 'number' ? formatVND(val) : String(val);
    propRowsHtml += `
      <div class="drawer-prop-row">
        <span class="drawer-prop-key">${escapeHTML(labelVi)}:</span>
        <span class="drawer-prop-val tabular-nums">${escapeHTML(formatted)}</span>
      </div>`;
  }
  if (!propRowsHtml) {
    propRowsHtml = '<div style="font-size: 12px; color: var(--text-muted);">Không có thuộc tính bổ sung.</div>';
  }

  // Connected Relationships for selected node (with click-to-jump onto partner node)
  const related = (state.graph.partyRelationships || []).filter(
    rel => rel.source_id === node.id || rel.target_id === node.id || rel.via_node_id === node.id
  );
  let relsHtml = '';
  if (related.length === 0) {
    relsHtml = node.is_super_cluster
      ? `<div style="font-size: 12.5px; color: var(--text-muted);">Đây là siêu cụm <strong>${escapeHTML(node.label || node.id)}</strong> gồm <strong>${Number(node.member_count || 0).toLocaleString('vi-VN')}</strong> thực thể liên kết. Bấm <strong>Mở siêu cụm</strong> hoặc nhấp đúp nút này để phóng vào bên trong cụm.</div>`
      : '<div style="font-size: 12.5px; color: var(--text-muted);">Chưa ghi nhận quan hệ cầu nối trong khung nhìn hiện tại (bấm "Mở rộng lân cận" để tải từ Neo4j).</div>';
  } else {
    relsHtml = '<div class="drawer-rel-list">';
    related.slice(0, 12).forEach(rel => {
      const isSource = rel.source_id === node.id;
      const isVia = rel.via_node_id === node.id;
      const partnerId = isVia ? rel.source_id : (isSource ? rel.target_id : rel.source_id);
      const counterpartyLabel = isVia
        ? `${rel.source_label} · ${rel.target_label}`
        : (isSource ? rel.target_label : rel.source_label);
      const badgeText = rel.derived ? 'Suy diễn' : 'Gốc';
      const badgeColor = rel.derived ? '#0f766e' : '#0369a1';
      relsHtml += `
        <button type="button" class="drawer-rel-card" data-jump-node-id="${escapeHTML(partnerId)}">
          <div style="display: flex; justify-content: space-between; align-items: center; gap: 6px; margin-bottom: 2px;">
            <strong style="font-size: 12px; color: var(--text-main);">${escapeHTML(rel.relation_vi)}</strong>
            <span style="font-size: 10.5px; font-weight: 600; color: ${badgeColor};">[${badgeText}]</span>
          </div>
          <div style="font-size: 12px; color: var(--text-body); overflow: hidden; text-overflow: ellipsis; white-space: nowrap;">
            Đối tác: <strong>${escapeHTML(counterpartyLabel)}</strong>
          </div>
        </button>`;
    });
    relsHtml += '</div>';
    if (related.length > 12) {
      relsHtml += `<div style="margin-top: 6px; font-size: 11.5px; color: var(--text-muted);">Hiển thị 12 / ${related.length} quan hệ — xem đầy đủ ở tab "Bảng cầu nối các bên".</div>`;
    }
  }

  propsBox.innerHTML = `
    <div class="drawer-horizontal-grid">
      <div class="drawer-props-card">
        <div class="drawer-section-title">Thuộc tính thực thể</div>
        ${propRowsHtml}
      </div>
      <div class="drawer-rels-card">
        <div class="drawer-section-title">Mối quan hệ liên đới (${related.length})</div>
        ${relsHtml}
      </div>
    </div>`;

  propsBox.querySelectorAll?.('[data-jump-node-id]').forEach(btn => {
    btn.addEventListener('click', () => {
      const pid = btn.getAttribute('data-jump-node-id');
      const target = (state.graph.nodes || []).find(n => n.id === pid);
      if (target) {
        openNodeDrawer(target);
        state.graph.needsRender = true;
      }
    });
  });

  drawer.hidden = false;
  drawer.classList.add('open');
  updateAiContextBar();
  state.graph.needsRender = true;
}

function closeNodeDrawer() {
  state.graph.selectedNode = null;
  state.graph.focusedRel = null;
  renderEmptyNodeInspector();
  renderPartyRelationshipsTable();
  updateAiContextBar();
  state.graph.needsRender = true;
}

function renderPartyRelationshipsTable() {
  const tbody = document.getElementById('party-relationships-tbody');
  const countBadge = document.getElementById('party-rel-count-badge');
  if (!tbody) return;

  const allRels = state.graph.partyRelationships || [];
  const filter = state.graph.activeRelFilter || 'ALL';
  const filtered = allRels.filter(rel => {
    if (filter === 'DERIVED') return Boolean(rel.derived);
    if (filter === 'TRADE_INVOICE') return rel.category === 'invoice' || rel.category === 'trade' || rel.category === 'derived_trade';
    if (filter === 'SHARED_IDENTITY') return rel.category === 'identity' || rel.category === 'derived_identity';
    return true;
  });

  if (countBadge) countBadge.textContent = String(filtered.length);

  if (filtered.length === 0) {
    tbody.innerHTML = '<tr><td colspan="5" class="table-empty-cell">Không có mối quan hệ phù hợp bộ lọc hiện tại.</td></tr>';
    return;
  }

  tbody.innerHTML = filtered.slice(0, 150).map((rel, index) => {
    const isFocused = state.graph.focusedRel && state.graph.focusedRel.edge_id === rel.edge_id;
    const rowBg = isFocused ? 'background: #fff7ed;' : '';
    const evidenceText = rel.derived ? 'Suy diễn · derived=True' : 'Chứng từ gốc';
    const evidenceBadge = rel.derived
      ? `<span class="rule-tag" style="background: #f0fdfa; color: #0f766e; border-color: #99f6e4;" title="${escapeHTML(evidenceText)}">${escapeHTML(evidenceText)}</span>`
      : `<span class="rule-tag" style="background: #e0f2fe; color: #0369a1; border-color: #bae6fd;" title="${escapeHTML(evidenceText)}">${escapeHTML(evidenceText)}</span>`;
    const bridgeText = rel.via_label
      ? `${rel.via_label} (${rel.derivation_rule || 'BRIDGE'})`
      : 'Liên kết trực tiếp';
    const sourceTitle = `${rel.source_label || ''} · ${rel.source_role_vi || ''}`.trim();
    const relTitle = `${rel.relation_vi || ''} (${rel.edge_type || ''})`.trim();
    const targetTitle = `${rel.target_label || ''} · ${rel.target_role_vi || ''}`.trim();
    return `
      <tr data-rel-idx="${index}" style="cursor: pointer; ${rowBg}">
        <td class="col-party" title="${escapeHTML(sourceTitle)}">
          <div style="font-weight: 600; color: var(--text-main); overflow: hidden; text-overflow: ellipsis; white-space: nowrap;">${escapeHTML(rel.source_label)}</div>
          <div style="font-size: 12px; color: var(--text-muted); overflow: hidden; text-overflow: ellipsis; white-space: nowrap;">${escapeHTML(rel.source_role_vi)}</div>
        </td>
        <td class="col-rel" title="${escapeHTML(relTitle)}">
          <div style="font-weight: 600; color: ${rel.derived ? '#9a3412' : '#0369a1'}; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;">${escapeHTML(rel.relation_vi)}</div>
          <div style="font-size: 12px; color: var(--text-muted); overflow: hidden; text-overflow: ellipsis; white-space: nowrap;"><code>${escapeHTML(rel.edge_type)}</code></div>
        </td>
        <td class="col-party" title="${escapeHTML(targetTitle)}">
          <div style="font-weight: 600; color: var(--text-main); overflow: hidden; text-overflow: ellipsis; white-space: nowrap;">${escapeHTML(rel.target_label)}</div>
          <div style="font-size: 12px; color: var(--text-muted); overflow: hidden; text-overflow: ellipsis; white-space: nowrap;">${escapeHTML(rel.target_role_vi)}</div>
        </td>
        <td class="col-bridge" title="${escapeHTML(bridgeText)}">${escapeHTML(bridgeText)}</td>
        <td class="col-evidence" title="${escapeHTML(evidenceText)}">${evidenceBadge}</td>
      </tr>
    `;
  }).join('');

  tbody.querySelectorAll('tr[data-rel-idx]').forEach(row => {
    row.addEventListener('click', () => {
      const rel = filtered[Number(row.getAttribute('data-rel-idx'))];
      if (!rel) return;
      if (state.graph.focusedRel && state.graph.focusedRel.edge_id === rel.edge_id) {
        state.graph.focusedRel = null;
        state.graph.needsRender = true;
        renderPartyRelationshipsTable();
        showToast('Đã bỏ chế độ làm sáng dòng quan hệ.', 'info');
        return;
      }
      state.graph.focusedRel = rel;
      state.graph.needsRender = true;
      const sourceNode = (state.graph.nodes || []).find(n => n.id === rel.source_id);
      if (sourceNode) {
        state.graph.selectedNode = sourceNode;
      }
      renderPartyRelationshipsTable();
      showToast(`Đang làm sáng quan hệ: ${rel.source_label} → ${rel.target_label} (${rel.relation_vi})`, 'info');
    });
  });
}

// Cypher Console
async function executeCustomCypher() {
  const query = document.getElementById('cypher-input-text')?.value.trim();
  if (!query) {
    showToast('Vui lòng nhập câu lệnh Cypher', 'danger');
    return;
  }
  showToast('Đang thực thi Cypher trên Neo4j...', 'info');

  try {
    const res = await authFetch('/api/graph/cypher', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ query })
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'Lỗi thực thi Cypher');

    const resultBox = document.getElementById('cypher-result-box');
    const table = document.getElementById('cypher-result-table');
    resultBox.style.display = 'block';

    const cols = data.columns || [];
    const rows = data.records || [];
    const numericCols = new Set(cols.filter(c => {
      const nonNullVals = rows.map(r => r[c]).filter(v => v !== null && v !== undefined && v !== '');
      if (nonNullVals.length > 0) {
        return nonNullVals.every(v => typeof v === 'number' && Number.isFinite(v));
      }
      return /(amount|count|score|total|sum|qty|quantity|price)/i.test(c);
    }));

    const thead = '<thead><tr>' + cols.map(c => {
      const cls = numericCols.has(c) ? ' class="col-num"' : '';
      return `<th${cls} title="${escapeHTML(c)}">${escapeHTML(c)}</th>`;
    }).join('') + '</tr></thead>';

    let tbody = '<tbody>';
    if (rows.length === 0) {
      tbody += `<tr><td colspan="${Math.max(1, cols.length)}" class="table-empty-cell">Không có bản ghi trả về</td></tr>`;
    } else {
      rows.forEach(r => {
        tbody += '<tr>' + cols.map(c => {
          const rawVal = r[c];
          const isNum = numericCols.has(c);
          const cls = isNum ? ' class="col-num"' : '';
          const fullStr = typeof rawVal === 'object' && rawVal !== null
            ? JSON.stringify(rawVal)
            : String(rawVal ?? '');
          const displayStr = isNum && typeof rawVal === 'number'
            ? rawVal.toLocaleString('vi-VN')
            : fullStr;
          return `<td${cls} title="${escapeHTML(fullStr)}">${escapeHTML(displayStr)}</td>`;
        }).join('') + '</tr>';
      });
    }
    tbody += '</tbody>';

    table.innerHTML = thead + tbody;
    showToast(`Truy vấn hoàn tất: ${rows.length} bản ghi trả về!`, 'success');
  } catch (err) {
    showToast(`Lỗi: ${err.message}`, 'danger');
  }
}

// ==========================================================================
// 5. Tab 4: Multi-Agent Audit Pipeline & Persistent Analytical Assistant
// ==========================================================================
function initMultiAgent() {
  const btnRun = document.getElementById('btn-trigger-agent-run');
  if (btnRun) {
    btnRun.addEventListener('click', () => {
      const targetId = state.currentFinding?.finding_id || state.findings[0]?.finding_id;
      if (targetId) runAgentInvestigation(targetId);
      else showToast('Chưa có cảnh báo để thẩm định.', 'info');
    });
  }

  // Highlight AI evidence on graph shortcut
  document.getElementById('btn-comp-highlight-graph')?.addEventListener('click', () => {
    switchTab('tab-graph');
    if (!state.graph.highlightAiEvidence) {
      toggleHighlightAiEvidence();
    }
    showToast('Đang tô sáng các thực thể và dòng tiền được trích dẫn trên đồ thị.', 'info');
  });

  // Highlight GNN explanation path on graph shortcut
  document.getElementById('btn-highlight-gnn-path')?.addEventListener('click', () => {
    switchTab('tab-graph');
    if (!state.graph.highlightGnnPath) {
      toggleHighlightGnnPath();
    } else {
      renderGraph();
      showToast('Đang hiển thị đường dẫn giải trình GNN trên đồ thị.', 'info');
    }
  });
}

function renderGnnAuditPanel(gnnAudit, riskEnsemble) {
  const gnn = gnnAudit || {};
  const ens = riskEnsemble || null;
  const status = gnn.model_status || 'unavailable';
  state.gnnAudit = {
    modelStatus: status,
    maxRisk: Number(gnn.max_gnn_risk ?? 0),
    explanationPath: Array.isArray(gnn.top_explanation_path) ? gnn.top_explanation_path : [],
    explanationSteps: Array.isArray(gnn.top_explanation_steps) ? gnn.top_explanation_steps : [],
    nodeScores: gnn.node_scores || {},
    companyScores: gnn.company_scores || {},
    hlTrace: Array.isArray(gnn.hl_pointer_trace) ? gnn.hl_pointer_trace : [],
    latencyMs: Number(gnn.latency_ms ?? 0)
  };
  state.riskEnsemble = ens;

  const statusBadge = document.getElementById('gnn-model-status-badge');
  const maxRiskEl = document.getElementById('gnn-max-risk-val');
  const pathListEl = document.getElementById('gnn-explanation-path-list');
  const hlListEl = document.getElementById('gnn-hl-pointer-list');

  if (statusBadge) {
    if (status === 'loaded') {
      statusBadge.textContent = `GNN đa quan hệ: Đã nạp (${state.gnnAudit.latencyMs.toFixed(1)} ms)`;
      statusBadge.style.background = '#ede9fe';
      statusBadge.style.color = '#5b21b6';
    } else {
      statusBadge.textContent = 'GNN đa quan hệ: Chưa có checkpoint';
      statusBadge.style.background = '';
      statusBadge.style.color = '';
    }
  }

  if (maxRiskEl) {
    maxRiskEl.textContent = status === 'loaded' ? `${state.gnnAudit.maxRisk.toFixed(1)}/100` : '--/100';
  }

  if (pathListEl) {
    if (status !== 'loaded') {
      pathListEl.innerHTML = '<li>Mô hình GNN ở trạng thái <code>unavailable</code>; hệ thống giữ nguyên điểm tất định CRO không giả lập số liệu.</li>';
    } else if (state.gnnAudit.explanationSteps.length > 0) {
      pathListEl.innerHTML = state.gnnAudit.explanationSteps
        .slice(0, 8)
        .map((step, i) => `<li><strong>Bước G×I #${i + 1}:</strong> ${escapeHTML(String(step.label || step.id || ''))} <code style="opacity:0.7;">[${escapeHTML(String(step.id || ''))}]</code></li>`)
        .join('');
    } else if (state.gnnAudit.explanationPath.length > 0) {
      pathListEl.innerHTML = state.gnnAudit.explanationPath
        .slice(0, 8)
        .map((step, i) => `<li><strong>Bước G×I #${i + 1}:</strong> <code>${escapeHTML(String(step))}</code></li>`)
        .join('');
    } else {
      pathListEl.innerHTML = '<li>Không có đường dẫn cạnh vượt ngưỡng đóng góp đạo hàm trên cụm hiện tại.</li>';
    }
  }

  if (hlListEl) {
    const lines = [];
    const compEntries = Object.entries(state.gnnAudit.companyScores || {})
      .sort((a, b) => Number(b[1] || 0) - Number(a[1] || 0))
      .slice(0, 4);
    if (compEntries.length > 0) {
      lines.push(
        `<li><strong>Điểm nơ-ron theo DN:</strong> ${compEntries
          .map(([cid, sc]) => `<code>${escapeHTML(cid)}</code>: ${Number(sc).toFixed(1)}/100`)
          .join(' · ')}</li>`
      );
    }
    hlListEl.innerHTML = lines.length > 0
      ? lines.join('')
      : '<li>Chưa có điểm GNN theo doanh nghiệp cho hồ sơ này.</li>';
  }

  const ensScoreEl = document.getElementById('risk-ensemble-score-val');
  const ensBreakEl = document.getElementById('risk-ensemble-breakdown-val');
  const ensFactorsEl = document.getElementById('risk-ensemble-factors-list');
  const ensLoaded = ens && ens.model_status === 'loaded';
  if (ensScoreEl) {
    ensScoreEl.textContent = ensLoaded ? `${Number(ens.max_risk_score ?? 0).toFixed(1)}/100` : '--/100';
  }
  if (ensBreakEl) {
    if (ensLoaded) {
      const bd = ens.component_breakdown || {};
      const cMax = Number(ens.max_company_risk ?? 0).toFixed(1);
      const iMax = Number(ens.max_invoice_risk ?? 0).toFixed(1);
      const domLabel = bd.dominant_entity_type === 'invoice' ? 'Hóa đơn' : 'Doanh nghiệp';
      const gnnPart = bd.finhrm_gnn_applied === false
        ? 'GNN không áp dụng cho HĐ'
        : `GNN ${Number(bd.finhrm_gnn ?? 0).toFixed(1)}`;
      ensBreakEl.textContent = `DN: ${cMax} · HĐ: ${iMax} | Đầu dẫn điểm: ${domLabel} (LGB ${Number(bd.lightgbm ?? 0).toFixed(1)} · XGB ${Number(bd.xgboost ?? 0).toFixed(1)} · ${gnnPart})`;
    } else {
      ensBreakEl.textContent = 'LightGBM · XGBoost · GNN';
    }
  }
  if (ensFactorsEl) {
    const factors = ensLoaded && Array.isArray(ens.top_risk_factors) ? ens.top_risk_factors : [];
    if (!ensLoaded) {
      ensFactorsEl.innerHTML = '<li>Chạy thẩm định tác tử để xem các đặc trưng đồ thị &amp; hóa đơn đóng góp cao nhất.</li>';
    } else if (factors.length > 0) {
      ensFactorsEl.innerHTML = factors.slice(0, 5).map(f => {
        const sign = Number(f.shap_contribution ?? 0) >= 0 ? '+' : '';
        return `<li><strong>${escapeHTML(String(f.label_vi || f.feature || ''))}:</strong> <code>${sign}${Number(f.shap_contribution ?? 0).toFixed(3)}</code> (${escapeHTML(String(f.direction || ''))}, val=${Number(f.value ?? 0).toFixed(2)})</li>`;
      }).join('');
    } else {
      ensFactorsEl.innerHTML = '<li>Không có yếu tố đóng góp vượt ngưỡng trên cụm hiện tại.</li>';
    }
  }
}

async function runAgentInvestigation(findingId) {
  state.currentFindingId = findingId;
  const matched = state.findings.find(f => f.finding_id === findingId);
  if (matched) state.currentFinding = matched;
  updateAiContextBar();
  showToast(`Đang chạy quy trình thẩm định 4 tác tử cho hồ sơ: ${findingId}...`, 'info');

  const inspectorStream = document.getElementById('inspector-log-stream');
  const auditStream = document.getElementById('graph-audit-log-stream');
  const croStream = document.getElementById('cro-log-stream');
  const aiStream = document.getElementById('ai-reasoner-log-stream');
  const croContent = document.getElementById('cro-executive-content');
  const croBadge = document.getElementById('cro-final-score-badge');
  const croTitle = document.getElementById('cro-finding-target');

  croTitle.textContent = `Hồ sơ: ${findingId} (Đang xử lý...)`;
  inspectorStream.innerHTML = '<span style="color: #0284c7;">[Tác tử Thanh tra] Đang đối chiếu thông tin đăng ký kinh doanh và MST...</span>';
  auditStream.innerHTML = '<span style="color: #b45309;">[Kiểm toán đồ thị] Chờ kết quả đối chiếu pháp lý...</span>';
  croStream.innerHTML = '<span style="color: var(--text-dim);">[Kiểm soát rủi ro CRO] Chờ tập bằng chứng cấu trúc...</span>';
  const aiPendingCaption = getAiPendingCaption('Khởi động mô hình');
  if (aiStream) aiStream.innerHTML = `<span style="color: #0369a1;">[Tác tử suy luận AI] ${escapeHTML(aiPendingCaption)}...</span>`;
  croContent.textContent = 'Đang thực thi quy trình thẩm định 4 tác tử và đối chiếu bằng chứng...';

  // Two generation attempts plus retrieval and graph analysis.
  const aiTimeoutMs = Math.round((state.config?.ollama_timeout_s || 70) * 2000) + 30000;
  const controller = typeof AbortController !== 'undefined' ? new AbortController() : null;
  const timeoutId = controller ? setTimeout(() => controller.abort(), aiTimeoutMs) : null;
  const aiStartedAt = Date.now();
  const aiTicker = (aiStream && typeof setInterval === 'function')
    ? setInterval(() => {
        const sec = Math.max(1, Math.floor((Date.now() - aiStartedAt) / 1000));
        aiStream.innerHTML = `<span style="color: #0369a1;">[Tác tử suy luận AI] ${escapeHTML(aiPendingCaption)} (${sec}s)...</span>`;
      }, 1000)
    : null;
  try {
    const res = await authFetch('/api/workflow/investigate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ finding_id: findingId }),
      ...(controller ? { signal: controller.signal } : {})
    });
    if (timeoutId && typeof clearTimeout === 'function') clearTimeout(timeoutId);
    if (aiTicker && typeof clearInterval === 'function') clearInterval(aiTicker);
    const result = await res.json();
    if (!res.ok) throw new Error(result.detail || 'Điều tra chưa được thực hiện');
    if (result.decision_comparison?.local_ai_reasoner?.source_mode === 'ollama_live') {
      state.lastAiSuccessAt = Date.now();
    }

    // Staggered sequential handoff animation for 4 agents
    setTimeout(() => {
      const step1 = result.steps[0];
      if (step1) inspectorStream.innerHTML = step1.details.map(d => `<div>${escapeHTML(d)}</div>`).join('');
    }, 400);

    setTimeout(() => {
      const step2 = result.steps[1];
      if (step2) auditStream.innerHTML = step2.details.map(d => `<div>${escapeHTML(d)}</div>`).join('');
    }, 1000);

    setTimeout(() => {
      const step3 = result.steps[2];
      if (step3) croStream.innerHTML = step3.details.map(d => `<div>${escapeHTML(d)}</div>`).join('');
      croContent.textContent = result.executive_summary;
      const rank = result.priority_rank ? ` #${result.priority_rank}` : '';
      const priority = result.priority ? ` · Ưu tiên điều tra${rank} ${result.priority}` : '';
      croTitle.textContent = `Hồ sơ: ${result.rule_id} · ${result.finding_id}${priority}`;
      const nsScore = result.neuro_symbolic_score;
      croBadge.textContent = nsScore != null && !Number.isNaN(Number(nsScore))
        ? `Điểm hợp nhất: ${Number(nsScore).toFixed(1)}/100 (CRO ${result.final_risk_score.toFixed(1)})`
        : `Điểm rủi ro: ${result.final_risk_score.toFixed(1)}/100`;
    }, 1600);

    setTimeout(() => {
      const step4 = result.steps[3];
      if (step4 && aiStream) {
        aiStream.innerHTML = step4.details.map(d => `<div>${escapeHTML(d)}</div>`).join('');
      }

      // Populate Decision Comparison Matrix
      const comp = result.decision_comparison;
      if (comp) {
        const discovery = result.rule_id === 'GNN';
        document.getElementById('compare-rule-pill').textContent = comp.deterministic_rule.title;
        document.getElementById('compare-ai-pill').textContent = comp.local_ai_reasoner.title;
        document.getElementById('compare-score-label').textContent = discovery ? 'Điểm GNN khi quét hóa đơn' : 'Điểm CRO khi thẩm định';
        document.getElementById('comp-rule-verdict').textContent = `${comp.deterministic_rule.decision} · ${comp.deterministic_rule.verdict}`;
        document.getElementById('comp-rule-score').textContent = comp.deterministic_rule.risk_score;
        const nsScoreEl = document.getElementById('comp-neuro-symbolic-score');
        if (nsScoreEl) {
          nsScoreEl.textContent = comp.deterministic_rule.neuro_symbolic_score
            ? `Hợp nhất Neuro-Symbolic (CRO + GNN + Ensemble): ${comp.deterministic_rule.neuro_symbolic_score}`
            : discovery ? 'Điểm sàng lọc trên hóa đơn. Chưa có quy tắc xác nhận.' : 'Chỉ có điểm CRO';
        }
        document.getElementById('comp-rule-basis').textContent = comp.deterministic_rule.basis;
        document.getElementById('comp-rule-weight').textContent = comp.deterministic_rule.legal_weight;

        document.getElementById('comp-ai-verdict').textContent = comp.local_ai_reasoner.recommendation;
        document.getElementById('comp-ai-confidence').textContent = comp.local_ai_reasoner.confidence;
        document.getElementById('comp-ai-motive').textContent = comp.local_ai_reasoner.behavioral_motive;
      }

      // Populate Symbolic Audit & Reasoning Trace
      const consistencyBadge = document.getElementById('symbolic-consistency-badge');
      const derivedCountEl = document.getElementById('symbolic-derived-count');
      const derivedListEl = document.getElementById('symbolic-derived-list');
      const violationsListEl = document.getElementById('symbolic-violations-list');
      const traceListEl = document.getElementById('symbolic-trace-list');
      const faithListEl = document.getElementById('symbolic-faithfulness-list');

      const audit = result.consistency_audit;
      if (consistencyBadge) {
        if (!audit) {
          consistencyBadge.textContent = 'Chưa có báo cáo';
        } else if (audit.is_consistent) {
          consistencyBadge.textContent = `Nhất quán (${audit.ai_status || 'ok'})`;
          consistencyBadge.style.background = '#dcfce7';
          consistencyBadge.style.color = '#166534';
        } else {
          consistencyBadge.textContent = `Cảnh báo sai lệch (${audit.violation_count ?? (audit.violations || []).length})`;
          consistencyBadge.style.background = '#fee2e2';
          consistencyBadge.style.color = '#991b1b';
        }
      }
      const derivedLinks = result.derived_links || [];
      if (derivedCountEl) derivedCountEl.textContent = String(derivedLinks.length);
      if (derivedListEl) {
        derivedListEl.innerHTML = derivedLinks.length
          ? derivedLinks.slice(0, 6).map(l => `<li><code>${escapeHTML(l.type)}</code>: ${escapeHTML(l.source)} → ${escapeHTML(l.target)} (via ${escapeHTML(l.properties?.via_node_id || 'N/A')})</li>`).join('')
          : '<li>Không phát sinh liên kết gián tiếp bổ sung trong cụm đồ thị hiện tại.</li>';
      }
      if (violationsListEl) {
        const violations = audit?.violations || [];
        const structural = audit?.structural_contradictions || [];
        const neuralAlerts = audit?.neural_divergence_alerts || [];
        const overlapInfo = audit?.gnn_llm_path_overlap != null
          ? [`Độ khớp đường dẫn giải trình GNN ↔ LLM: ${Math.round(Number(audit.gnn_llm_path_overlap) * 100)}%`]
          : [];
        const allItems = [...overlapInfo, ...violations, ...structural, ...neuralAlerts];
        violationsListEl.innerHTML = allItems.length
          ? allItems.map(v => `<li>${escapeHTML(typeof v === 'string' ? v : JSON.stringify(v))}</li>`).join('')
          : '<li>Không phát hiện sai lệch giữa Mô hình nội bộ và CRO hoặc mâu thuẫn cấu trúc chứng từ.</li>';
      }
      if (traceListEl) {
        const trace = result.reasoning_trace || [];
        traceListEl.innerHTML = trace.length
          ? trace.map(t => `<li><strong>${escapeHTML(t.step)}</strong> · ${escapeHTML(String(t.duration_ms ?? 0))} ms</li>`).join('')
          : '<li>Chưa có vết thực thi.</li>';
      }
      if (faithListEl) {
        const faith = result.faithfulness_audit;
        const hlLog = result.hl_cycle_log || [];
        const lines = [];
        if (faith) {
          const pct = Math.round((faith.faithfulness_score ?? 0) * 100);
          lines.push(`<li><strong>Độ trung thực bằng chứng:</strong> ${pct}% (Giảm tổng ΔRisk = -${escapeHTML(String(faith.combined_drop ?? 0))}) · ${faith.is_faithful ? 'Đạt chuẩn' : 'Cảnh báo trích dẫn yếu'}</li>`);
          (faith.top_bottlenecks || []).slice(0, 3).forEach(b => {
            lines.push(`<li><strong>Mắt xích [${escapeHTML(b.kind)}]:</strong> ${escapeHTML(b.label)} → ΔRisk = <strong>-${escapeHTML(String(b.delta_risk))}</strong></li>`);
          });
        }
        if (hlLog.length) {
          lines.push(...hlLog.map(c => `<li><strong>Chu kỳ H/L #${escapeHTML(String(c.cycle))} (hop=${escapeHTML(String(c.hop_limit))}):</strong> Halt ${escapeHTML(String(c.halted_count))}, Mở rộng ${escapeHTML(String(c.continued_count))}, Entropy=${escapeHTML(String(c.entropy))}</li>`));
        }
        faithListEl.innerHTML = lines.length ? lines.join('') : '<li>Chưa có dữ liệu kiểm định phản thực tế.</li>';
      }

      // Store AI Evidence & FinHRM-GNN Audit for Graph Highlighting & Tab 6 Dossier Export
      state.lastInvestigation = result;
      if (result.ai_draft) {
        state.aiEvidence = {
          nodes: result.ai_draft.cited_node_ids || [],
          edges: result.ai_draft.cited_edge_ids || []
        };
      }
      renderGnnAuditPanel(result.gnn_audit, result.risk_ensemble);

      showToast('Đã hoàn thành quy trình thẩm định 4 tác tử và đối chiếu bằng chứng.', 'success');
    }, 2200);

  } catch (err) {
    if (timeoutId && typeof clearTimeout === 'function') clearTimeout(timeoutId);
    if (aiTicker && typeof clearInterval === 'function') clearInterval(aiTicker);
    const isAbort = err?.name === 'AbortError';
    const sec = Math.round(aiTimeoutMs / 1000);
    croTitle.textContent = `Hồ sơ: ${findingId} · Chưa đánh giá`;
    croContent.textContent = isAbort ? `Quá thời gian chờ phản hồi (${sec}s) — mô hình cục bộ hoặc Neo4j đang bận xử lý. Vui lòng thử gửi lại.` : `Thẩm định chưa hoàn tất: ${err.message}`;
    croBadge.textContent = 'Chưa có đánh giá';
    showToast(isAbort ? `Thẩm định tác tử quá ${sec} giây, đã tự động hủy yêu cầu.` : `Lỗi thẩm định: ${err.message}`, 'danger');
  }
}

// ==========================================================================
// Persistent Right Analytical Assistant — Minimalist GraphAI Chat & NL2DSL
// ==========================================================================
const GRAPHAI_MARK_SVG = `
  <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">
    <circle cx="18" cy="5" r="3"/>
    <circle cx="6" cy="12" r="3"/>
    <circle cx="18" cy="19" r="3"/>
    <line x1="8.59" y1="13.51" x2="15.42" y2="17.49"/>
    <line x1="15.41" y1="6.51" x2="8.59" y2="10.49"/>
  </svg>
`;

const GRAPHAI_WELCOME_HTML = `
  <div class="copilot-message bot gem-welcome-msg">
    <div class="gem-avatar-slot" aria-hidden="true">${GRAPHAI_MARK_SVG}</div>
    <div class="gem-bot-content">
      <div class="msg-sender">
        <span class="gem-sender-meta">
          <span class="gem-sender-name">GraphAI</span>
          <span class="gem-source-pill">Dữ liệu Web</span>
        </span>
      </div>
      <div class="msg-body gem-markdown">
        <p>Xin chào! Bạn có thể hỏi về dữ liệu đang mở trên Web (Neo4j, cảnh báo, đồ thị 5 tầng, tệp CSV/ZIP, điểm GNN), căn cứ NĐ 123/2020 · TT 78/2021, câu lệnh Logical DSL hoặc trò chuyện tự nhiên.</p>
      </div>
    </div>
  </div>
`;

let setCopilotChipsOpen = () => {};

function resizeComposerInput(inputEl, sendBtn) {
  if (!inputEl) return;
  const val = String(inputEl.value || '');
  if (inputEl.style) {
    inputEl.style.height = 'auto';
    if (inputEl.scrollHeight > 0) {
      inputEl.style.height = `${Math.min(120, Math.max(24, inputEl.scrollHeight))}px`;
    } else {
      inputEl.style.height = '24px';
    }
  }
  sendBtn?.classList?.toggle?.('has-text', val.trim().length > 0);
}

function renderInlineMarkdown(escapedLine) {
  const tokens = [];
  const withCodePlaceholders = escapedLine.replace(/`([^`\n]+)`/g, (_, code) => {
    const idx = tokens.length;
    tokens.push(`<code class="gem-inline-code">${code}</code>`);
    return `@@GEMCODE${idx}@@`;
  });
  const formatted = withCodePlaceholders
    .replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>')
    .replace(/\*([^*\n]+)\*/g, '<em>$1</em>');
  return formatted.replace(/@@GEMCODE(\d+)@@/g, (_, idx) => tokens[Number(idx)] || '');
}

function formatCopilotTextBlock(rawText) {
  const normalized = String(rawText ?? '')
    .replace(/\r\n/g, '\n')
    .replace(/\\n/g, '\n');
  const lines = normalized.split('\n');
  const out = [];
  let listType = null;
  let paraLines = [];

  const flushPara = () => {
    if (!paraLines.length) return;
    out.push(`<p>${paraLines.map(l => renderInlineMarkdown(escapeHTML(l))).join('<br>')}</p>`);
    paraLines = [];
  };

  const flushList = () => {
    if (!listType) return;
    out.push(listType === 'ol' ? '</ol>' : '</ul>');
    listType = null;
  };

  lines.forEach(line => {
    const trimmed = line.trim();
    const ulMatch = trimmed.match(/^[-*•]\s+(.*)$/);
    const olMatch = trimmed.match(/^\d+[.)]\s+(.*)$/);

    if (!trimmed) {
      flushPara();
      flushList();
      return;
    }
    if (ulMatch) {
      flushPara();
      if (listType !== 'ul') {
        flushList();
        listType = 'ul';
        out.push('<ul>');
      }
      out.push(`<li>${renderInlineMarkdown(escapeHTML(ulMatch[1]))}</li>`);
      return;
    }
    if (olMatch) {
      flushPara();
      if (listType !== 'ol') {
        flushList();
        listType = 'ol';
        out.push('<ol>');
      }
      out.push(`<li>${renderInlineMarkdown(escapeHTML(olMatch[1]))}</li>`);
      return;
    }
    flushList();
    paraLines.push(line);
  });

  flushPara();
  flushList();
  return out.join('');
}

function formatCopilotMarkdown(rawText) {
  const source = String(rawText ?? '').replace(/\r\n/g, '\n');
  const fenceRegex = /```([a-zA-Z0-9_-]*)[ \t]*\n?([\s\S]*?)```/g;
  const parts = [];
  let lastIdx = 0;
  let match;

  while ((match = fenceRegex.exec(source)) !== null) {
    if (match.index > lastIdx) {
      parts.push(formatCopilotTextBlock(source.slice(lastIdx, match.index)));
    }
    const lang = escapeHTML((match[1] || '').trim());
    const codeBody = escapeHTML(match[2].replace(/\n$/, ''));
    parts.push(`<pre class="gem-code-block" data-lang="${lang}"><code>${codeBody}</code></pre>`);
    lastIdx = fenceRegex.lastIndex;
  }

  if (lastIdx < source.length) {
    parts.push(formatCopilotTextBlock(source.slice(lastIdx)));
  }
  return parts.join('') || `<p>${escapeHTML(source)}</p>`;
}

function initCopilot() {
  const chips = document.querySelectorAll('.copilot-chip');
  const input = document.getElementById('copilot-input-field');
  const btnSubmit = document.getElementById('btn-submit-copilot');
  const chipsDrawer = document.getElementById('copilot-chips-drawer');
  const btnToggleChips = document.getElementById('btn-toggle-copilot-chips');
  const btnNewChat = document.getElementById('btn-new-copilot-chat');
  const chatWindow = document.getElementById('copilot-chat-window');

  setCopilotChipsOpen = (isOpen) => {
    if (chipsDrawer) chipsDrawer.classList?.toggle?.('is-open', Boolean(isOpen));
    if (btnToggleChips) {
      btnToggleChips.classList?.toggle?.('is-active', Boolean(isOpen));
      btnToggleChips.setAttribute?.('aria-expanded', String(Boolean(isOpen)));
    }
  };

  btnToggleChips?.addEventListener?.('click', () => {
    const currentlyOpen = Boolean(chipsDrawer?.classList?.contains?.('is-open'));
    setCopilotChipsOpen(!currentlyOpen);
  });

  btnNewChat?.addEventListener?.('click', () => {
    state.copilotHistory = [];
    if (chatWindow) {
      chatWindow.innerHTML = GRAPHAI_WELCOME_HTML;
      chatWindow.scrollTop = 0;
    }
    setCopilotChipsOpen(true);
    if (input) {
      input.value = '';
      resizeComposerInput(input, btnSubmit);
      input.focus?.();
    }
    showToast('Đã bắt đầu cuộc trò chuyện mới', 'info');
  });

  chips.forEach(chip => {
    chip.addEventListener('click', () => {
      const q = chip.getAttribute('data-question');
      if (q && input) {
        input.value = q;
        resizeComposerInput(input, btnSubmit);
        setCopilotChipsOpen(false);
        submitCopilotQuery(q);
      }
    });
  });

  input?.addEventListener?.('input', () => resizeComposerInput(input, btnSubmit));

  btnSubmit?.addEventListener('click', () => {
    const q = input?.value.trim();
    if (q) submitCopilotQuery(q);
  });

  input?.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) {
      e.preventDefault?.();
      const q = input.value.trim();
      if (q) submitCopilotQuery(q);
    }
  });

  resizeComposerInput(input, btnSubmit);
}

function buildWebContextSnapshot() {
  const [stepNo, tabTitle] = STEP_META[state.activeTab] || [1, 'Hóa đơn & Nạp tệp'];
  const graphNodes = state.graph.nodes || [];
  const graphEdges = state.graph.edges || [];
  const derivedLinks = state.graph.derivedLinks || [];
  const preview = state.realUpload.preview;
  return {
    active_tab: state.activeTab,
    active_tab_label: `Bước ${stepNo} — ${tabTitle}`,
    ingest_mode: state.ingestMode,
    visible_findings_count: (state.filteredFindings || []).length,
    kpi_snapshot: {
      monitored_invoices: state.status?.counts?.monitored_invoices ?? null,
      detected_findings: (state.findings || []).length,
      governance_tickets: (state.tickets || []).length,
      neo4j_connected: Boolean(state.status?.neo4j?.connected),
      neo4j_nodes: state.status?.neo4j?.nodes ?? null,
      neo4j_edges: state.status?.neo4j?.edges ?? null
    },
    subgraph_summary: {
      mode: state.graph.isOverviewMode ? 'overview' : 'subgraph',
      node_count: graphNodes.length,
      visible_display_nodes: (state.graph.displayNodes || []).length,
      edge_count: graphEdges.length,
      derived_link_count: derivedLinks.length,
      layout_mode: state.graph.layoutMode,
      ego_center_id: state.graph.egoCenterId || null,
      bundle_edges: Boolean(state.graph.bundleEdges),
      selected_node_id: state.graph.selectedNode?.id || null,
      selected_entity: (state.graph.selectedNode && !state.graph.selectedNode.isCluster) ? {
        id: state.graph.selectedNode.id,
        type: state.graph.selectedNode.type,
        label: state.graph.selectedNode.label,
        tax_id: state.graph.selectedNode.properties?.tax_id || null
      } : null,
      sample_tax_ids: graphNodes
        .filter(n => n.type === 'Company')
        .slice(0, 8)
        .map(n => n.properties?.tax_id || n.id),
      sample_nodes: graphNodes.slice(0, 10).map(n => ({
        id: n.id,
        type: n.type,
        label: n.label
      })),
      relationship_types: Array.from(new Set(graphEdges.map(e => e.type || e.label).filter(Boolean))).slice(0, 12)
    },
    dataset_preview_summary: preview ? {
      filename: preview.filename,
      dataset_kind: preview.dataset_kind,
      dataset_kind_label_vi: preview.dataset_kind_label_vi,
      mapping_source: preview.mapping_source,
      headers: (preview.headers || []).slice(0, 20),
      sample_row_count: (preview.sample_rows || []).length,
      mapping: preview.mapping || {}
    } : null,
    parsed_xml_summary: state.parsedInvoice ? {
      invoice_number: state.parsedInvoice.invoice_number || null,
      seller_name: state.parsedInvoice.seller?.name || state.parsedInvoice.seller?.legal_name || null,
      buyer_name: state.parsedInvoice.buyer?.name || state.parsedInvoice.buyer?.legal_name || null,
      total_amount: state.parsedInvoice.total_amount ?? null,
      is_demo: Boolean(state.parsedInvoice.is_demo)
    } : null
  };
}

function formatCopilotSourceBadge(data) {
  const src = data?.answer_source || '';
  const model = data?.model_used || '';
  if (src === 'ollama_live') {
    return model || (state.config && state.config.ollama_primary_model) || 'graphai-qwen3';
  }
  if (src === 'nl2dsl_symbolic') {
    return 'NL2DSL';
  }
  if (src === 'registry_lookup') {
    return 'Tra cứu mã số thuế';
  }
  if (src === 'deterministic_fallback') {
    return 'Dữ liệu Web';
  }
  return model || 'Dữ liệu Web';
}

async function submitCopilotQuery(question) {
  const chatWindow = document.getElementById('copilot-chat-window');
  const input = document.getElementById('copilot-input-field');
  const btnSubmit = document.getElementById('btn-submit-copilot');
  if (!chatWindow || !question) return;

  if (!state.aiPanelOpen) {
    state.aiPanelOpen = true;
    syncAiSidePanelUi();
  }
  setCopilotChipsOpen(false);

  const targetId = state.currentFindingId || state.currentFinding?.finding_id || null;
  const webContext = buildWebContextSnapshot();
  const historyPayload = (state.copilotHistory || []).slice(-12);

  // Append clean user bubble (no sender name)
  const userMsg = document.createElement('div');
  userMsg.className = 'copilot-message user';
  userMsg.innerHTML = `<div class="msg-body">${escapeHTML(question)}</div>`;
  chatWindow.appendChild(userMsg);

  // Append calm GraphAI thinking indicator
  const loadingMsg = document.createElement('div');
  loadingMsg.className = 'copilot-message bot';
  loadingMsg.id = 'copilot-temp-loading';
  const loadingCaption = getAiPendingCaption('Đang xử lý ngữ cảnh Web');
  loadingMsg.innerHTML = `
    <div class="gem-avatar-slot" aria-hidden="true">${GRAPHAI_MARK_SVG}</div>
    <div class="gem-bot-content">
      <div class="msg-sender">
        <span class="gem-sender-meta">
          <span class="gem-sender-name">GraphAI</span>
          <span class="gem-source-pill">Đang phản hồi...</span>
        </span>
      </div>
      <div class="msg-body">
        <div class="gem-thinking-lines" aria-hidden="true">
          <div class="gem-shimmer-line w-90"></div>
          <div class="gem-shimmer-line w-75"></div>
          <div class="gem-shimmer-line w-55"></div>
        </div>
        <div class="gem-thinking-caption">${escapeHTML(loadingCaption)}...</div>
      </div>
    </div>
  `;
  chatWindow.appendChild(loadingMsg);
  chatWindow.scrollTop = chatWindow.scrollHeight;
  if (input) {
    input.value = '';
    resizeComposerInput(input, btnSubmit);
  }

  const chatTimeoutMs = Math.max(15000, Math.round((state.config?.ollama_timeout_s || 70) * 1000) + 5000);
  const controller = typeof AbortController !== 'undefined' ? new AbortController() : null;
  const timeoutId = controller ? setTimeout(() => controller.abort(), chatTimeoutMs) : null;
  const chatStartedAt = Date.now();
  const captionEl = loadingMsg.querySelector?.('.gem-thinking-caption');
  const chatTicker = (captionEl && typeof setInterval === 'function')
    ? setInterval(() => {
        const sec = Math.max(1, Math.floor((Date.now() - chatStartedAt) / 1000));
        captionEl.textContent = `${loadingCaption} (${sec}s)...`;
      }, 1000)
    : null;
  try {
    const res = await authFetch('/api/workflow/investigate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        finding_id: targetId,
        question: question,
        chat_history: historyPayload,
        web_context: webContext
      }),
      ...(controller ? { signal: controller.signal } : {})
    });
    if (timeoutId && typeof clearTimeout === 'function') clearTimeout(timeoutId);
    if (chatTicker && typeof clearInterval === 'function') clearInterval(chatTicker);
    const data = await res.json();
    loadingMsg.remove();

    if (!res.ok) throw new Error(data.detail || 'Không thể phản hồi câu hỏi');

    if (data.answer_source === 'ollama_live' || data.answer_source === 'ollama') {
      state.lastAiSuccessAt = Date.now();
    }
    state.copilotHistory.push(
      { role: 'user', content: String(question).slice(0, 1200) },
      { role: 'assistant', content: String(data.copilot_answer || '').slice(0, 1200) }
    );
    if (state.copilotHistory.length > 12) {
      state.copilotHistory = state.copilotHistory.slice(-12);
    }
    if ((data.gnn_audit?.model_status === 'loaded' || data.risk_ensemble?.model_status === 'loaded') && state.gnnAudit.modelStatus !== 'loaded') {
      renderGnnAuditPanel(data.gnn_audit, data.risk_ensemble);
    }

    const botMsg = document.createElement('div');
    botMsg.className = 'copilot-message bot is-fresh';

    const sourceBadgeText = formatCopilotSourceBadge(data);
    const ragCount = Array.isArray(data.legal_rag_citations) ? data.legal_rag_citations.length : 0;
    const verifyStatus = String(data.legal_citation_verification?.status || '');
    const ragBadgeHtml = verifyStatus.startsWith('warning_')
      ? '<span class="tab-badge gem-source-pill" style="background: rgba(245, 158, 11, 0.14); color: #b45309; border-color: rgba(245, 158, 11, 0.35);">Hậu kiểm luật</span>'
      : (data.legal_rag_status === 'retrieved' && ragCount > 0
        ? `<span class="tab-badge gem-source-pill" style="background: rgba(16, 185, 129, 0.12); color: #047857; border-color: rgba(16, 185, 129, 0.3);">RAG Pháp lý: ${escapeHTML(String(ragCount))} điều</span>`
        : '');
    const answerHtml = data.answer_source === 'registry_lookup'
      ? escapeHTML(data.copilot_answer || '').replace(/\n\n/g, '<br><br>')
      : formatCopilotMarkdown(data.copilot_answer || '');
    const taxId = data.registry_lookup?.tax_id || '';
    const registryLink = /^[0-9]{10}(?:-[0-9]{3})?$/.test(taxId)
      ? `<p><a href="https://masothue.com/Search/?q=${encodeURIComponent(taxId)}&amp;type=auto" target="_blank" rel="noopener noreferrer">Mở kết quả trên MaSoThue</a></p>`
      : '';
    const gdtNotices = Array.isArray(data.gdt_tax_risk?.notices) ? data.gdt_tax_risk.notices : [];
    const gdtLinksHtml = data.gdt_tax_risk?.matched
      ? gdtNotices
          .filter(n => n && typeof n.source_url === 'string' && /^https:\/\//i.test(n.source_url))
          .slice(0, 3)
          .map(n => {
            const label = `${n.province || 'GDT'} (${n.notice_date || '--'}) · ${n.notice_title || 'Văn bản gốc'}`;
            const reviewTag = n.review === 'review_against_original' ? ' [Cần đối chiếu gốc]' : '';
            return `<li><a href="${escapeHTML(n.source_url)}" target="_blank" rel="noopener noreferrer">${escapeHTML(label)}</a>${escapeHTML(reviewTag)}</li>`;
          })
          .join('')
      : '';
    const gdtDisclosureBlock = gdtLinksHtml
      ? `<div style="margin-top:0.4rem;"><div style="font-size:11px; font-weight:700; color:#b45309;">Công bố gốc từ Cục Thuế (tối đa 3 văn bản gần nhất):</div><ul style="margin:0.25rem 0 0 1.1rem; padding:0;">${gdtLinksHtml}</ul></div>`
      : '';
    const groundsHtml = (data.legal_grounds || []).map(g => `<li>${escapeHTML(g)}</li>`).join('');
    const actionsHtml = (data.suggested_next_steps || []).map(a => `<li>${escapeHTML(a)}</li>`).join('');
    const hasMetaDisclosure = Boolean(groundsHtml || actionsHtml);

    botMsg.innerHTML = `
      <div class="gem-avatar-slot" aria-hidden="true">${GRAPHAI_MARK_SVG}</div>
      <div class="gem-bot-content">
        <div class="msg-sender">
          <span class="gem-sender-meta">
            <span class="gem-sender-name">GraphAI</span>
            <span class="tab-badge gem-source-pill">${escapeHTML(sourceBadgeText)}</span>
            ${ragBadgeHtml}
          </span>
          <button type="button" class="gem-copy-btn" aria-label="Sao chép phản hồi" title="Sao chép phản hồi">
            <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
              <rect x="9" y="9" width="13" height="13" rx="2"/>
              <path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/>
            </svg>
          </button>
        </div>
        <div class="msg-body gem-markdown">
          ${answerHtml}
          ${gdtDisclosureBlock}
          ${registryLink}
          ${data.dsl_result?.generated_dsl ? `
            <div style="margin-top: 0.55rem; background: var(--gem-composer-bg); border: 1px solid var(--border-subtle); padding: 0.55rem 0.75rem; border-radius: 10px;">
              <div style="font-size: 11px; font-weight: 700; color: var(--text-muted); margin-bottom: 0.35rem;">Truy vấn Logical DSL (${escapeHTML(data.dsl_result.translation_source || 'direct')}), có thể chỉnh sửa trực tiếp:</div>
              <div style="display: flex; gap: 6px; align-items: center;">
                <input type="text" name="copilot_dsl_query" class="copilot-dsl-edit-input" value="${escapeHTML(data.dsl_result.generated_dsl)}" style="flex: 1; min-width: 0; font-size: 12px; padding: 4px 8px; border: 1px solid var(--border-medium); border-radius: 6px;" aria-label="Chỉnh sửa câu truy vấn DSL">
                <button type="button" class="btn btn-sm btn-primary btn-rerun-dsl">Thực thi lại</button>
              </div>
            </div>
          ` : ''}
          ${data.dsl_result?.compiled_cypher ? `
            <div style="margin-top: 0.55rem; background: #0f172a; color: #e2e8f0; padding: 0.55rem 0.75rem; border-radius: 10px; font-size: 11.5px; overflow-x: auto;">
              <div style="color: #38bdf8; margin-bottom: 0.25rem;">Cypher chỉ đọc (${escapeHTML(data.dsl_result.target_label)} · ${escapeHTML(String(data.dsl_result.match_count ?? 0))} kết quả):</div>
              <pre style="margin: 0; white-space: pre-wrap;"><code>${escapeHTML(data.dsl_result.compiled_cypher)}</code></pre>
            </div>
          ` : ''}
          ${hasMetaDisclosure ? `
            <details class="gem-meta-disclosure">
              <summary class="gem-meta-summary">
                <span>Căn cứ pháp lý &amp; đề xuất bước tiếp theo</span>
                <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
                  <polyline points="6 9 12 15 18 9"/>
                </svg>
              </summary>
              <div class="gem-meta-body">
                ${groundsHtml ? `
                  <div>
                    <div class="gem-meta-block-title">Căn cứ pháp lý viện dẫn</div>
                    <ul class="gem-meta-list">${groundsHtml}</ul>
                  </div>
                ` : ''}
                ${actionsHtml ? `
                  <div>
                    <div class="gem-meta-block-title next">Đề xuất bước tiếp theo</div>
                    <ul class="gem-meta-list">${actionsHtml}</ul>
                  </div>
                ` : ''}
              </div>
            </details>
          ` : ''}
        </div>
      </div>
    `;
    const bodyEl = botMsg.querySelector?.('.msg-body.gem-markdown');
    if (bodyEl?.children) {
      Array.from(bodyEl.children).forEach((blk, idx) => {
        blk.style?.setProperty?.('--blk-i', String(Math.min(idx, 6)));
      });
    }
    chatWindow.appendChild(botMsg);

    const copyBtn = botMsg.querySelector?.('.gem-copy-btn');
    if (copyBtn) {
      copyBtn.addEventListener?.('click', async () => {
        try {
          if (typeof navigator !== 'undefined' && navigator.clipboard?.writeText) {
            await navigator.clipboard.writeText(String(data.copilot_answer || ''));
            copyBtn.classList?.add?.('copied');
            showToast('Đã sao chép phản hồi', 'info');
            setTimeout(() => copyBtn.classList?.remove?.('copied'), 1600);
          }
        } catch (_) {
          // Ignore clipboard permission errors
        }
      });
    }

    const dslInput = botMsg.querySelector?.('.copilot-dsl-edit-input');
    const rerunBtn = botMsg.querySelector?.('.btn-rerun-dsl');
    if (dslInput && rerunBtn) {
      rerunBtn.addEventListener?.('click', () => {
        const edited = dslInput.value.trim();
        if (edited) submitCopilotQuery(edited);
      });
    }
    if (typeof botMsg.scrollIntoView === 'function') {
      botMsg.scrollIntoView({ behavior: 'smooth', block: 'start' });
    } else {
      chatWindow.scrollTop = chatWindow.scrollHeight;
    }
  } catch (err) {
    loadingMsg.remove();
    const isAbort = err?.name === 'AbortError';
    const errText = isAbort
      ? `Quá thời gian chờ phản hồi (${Math.round(chatTimeoutMs / 1000)}s) — mô hình cục bộ hoặc Neo4j đang bận xử lý. Vui lòng thử gửi lại.`
      : err.message;
    const errorMsg = document.createElement('div');
    errorMsg.className = 'copilot-message bot';
    errorMsg.innerHTML = `
      <div class="gem-avatar-slot" aria-hidden="true">${GRAPHAI_MARK_SVG}</div>
      <div class="gem-bot-content">
        <div class="msg-sender">
          <span class="gem-sender-meta">
            <span class="gem-sender-name">GraphAI</span>
          </span>
        </div>
        <div class="msg-body" style="color: #991b1b;">
          Không thể xử lý yêu cầu: ${escapeHTML(errText)}
        </div>
      </div>
    `;
    chatWindow.appendChild(errorMsg);
    chatWindow.scrollTop = chatWindow.scrollHeight;
  } finally {
    if (timeoutId && typeof clearTimeout === 'function') clearTimeout(timeoutId);
    if (chatTicker && typeof clearInterval === 'function') clearInterval(chatTicker);
  }
}

// ==========================================================================
// 6. Tab 5: Governance & Tickets Board ("Đã được duyệt")
// ==========================================================================
let lastFocusedElement = null;

function initTickets() {
  document.getElementById('btn-refresh-tickets')?.addEventListener('click', fetchTickets);
  document.getElementById('btn-export-annotation-dataset')?.addEventListener('click', downloadAnnotationDataset);
  document.getElementById('btn-modal-cancel')?.addEventListener('click', closeTicketModal);
  document.getElementById('btn-modal-approve')?.addEventListener('click', () => submitTicketAction('APPROVE'));
  document.getElementById('btn-modal-reject')?.addEventListener('click', () => submitTicketAction('REJECTED'));

  document.getElementById('ticket-action-modal')?.addEventListener('keydown', (e) => {
    if (e.key !== 'Tab') return;
    const focusable = Array.from(e.currentTarget.querySelectorAll('button:not([disabled]), textarea:not([disabled])'));
    if (!focusable.length) return;
    const first = focusable[0];
    const last = focusable[focusable.length - 1];
    if (e.shiftKey && document.activeElement === first) {
      e.preventDefault();
      last.focus();
    } else if (!e.shiftKey && document.activeElement === last) {
      e.preventDefault();
      first.focus();
    }
  });

  window.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && state.currentTicket) {
      closeTicketModal();
    }
  });
}

async function fetchTickets() {
  try {
    const res = await authFetch('/api/tickets');
    const data = await res.json();
    state.tickets = Array.isArray(data) ? data : [];
    const ticketBadge = document.getElementById('tab-tickets-badge');
    if (ticketBadge) ticketBadge.textContent = state.tickets.length;
    renderTicketsKanban();
    populateReportTable();
  } catch (err) {
    console.error('Failed to fetch tickets:', err);
  }
}

function renderTicketsKanban() {
  const cols = {
    NEW: document.getElementById('cards-col-new'),
    INVESTIGATING: document.getElementById('cards-col-investigating'),
    APPROVED: document.getElementById('cards-col-approved'),
    REJECTED: document.getElementById('cards-col-rejected')
  };

  const counts = { NEW: 0, INVESTIGATING: 0, APPROVED: 0, REJECTED: 0 };
  Object.values(cols).forEach(col => { if (col) col.innerHTML = ''; });

  state.tickets.forEach(ticket => {
    const st = ticket.status || 'NEW';
    counts[st] = (counts[st] || 0) + 1;
    const targetCol = cols[st];
    if (!targetCol) return;

    const statusLabel = formatTicketStatusVi(st);
    const item = document.createElement('div');
    item.className = 'ticket-item-card';
    item.innerHTML = `
      <div style="display: flex; justify-content: space-between; align-items: center; gap: 0.5rem; margin-bottom: 0.25rem; min-width: 0;">
        <div class="ticket-id-tag">${escapeHTML(ticket.ticket_id)}</div>
        <span class="tab-badge">${escapeHTML(statusLabel)}</span>
      </div>
      <div class="ticket-summary-text">${escapeHTML(ticket.summary || 'Cảnh báo rủi ro hóa đơn')}</div>
      <div class="ticket-footer-row">
        <span class="risk-score-badge ${ticket.risk_score >= 85 ? 'critical' : 'high'}" style="font-size: 0.75rem;">
          ${Number(ticket.risk_score || 0).toFixed(1)}
        </span>
        <span>${ticket.events?.length || 1} sự kiện</span>
      </div>
    `;
    item.addEventListener('click', () => openTicketModal(ticket));
    targetCol.appendChild(item);
  });

  document.getElementById('badge-col-new').textContent = counts.NEW;
  document.getElementById('badge-col-investigating').textContent = counts.INVESTIGATING;
  document.getElementById('badge-col-approved').textContent = counts.APPROVED;
  document.getElementById('badge-col-rejected').textContent = counts.REJECTED;
}

function openTicketModal(ticket) {
  state.currentTicket = ticket;
  lastFocusedElement = document.activeElement;
  const modal = document.getElementById('ticket-action-modal');
  if (!modal) return;

  const statusLabel = formatTicketStatusVi(ticket.status);
  document.getElementById('modal-ticket-title').textContent = `Thẩm định Ticket: ${ticket.ticket_id}`;
  document.getElementById('modal-ticket-sub').textContent = `Cảnh báo: ${ticket.finding_id} · Trạng thái: ${statusLabel} · Điểm rủi ro: ${Number(ticket.risk_score || 0).toFixed(1)}`;
  document.getElementById('modal-ticket-summary').textContent = ticket.summary;
  document.getElementById('modal-ticket-note').value = '';

  const eventsList = document.getElementById('modal-ticket-events-list');
  eventsList.innerHTML = '';
  (ticket.events || []).forEach(ev => {
    const actionLabel = formatTicketStatusVi(ev.action);
    const actorLabel = ev.actor === 'APPROVED' ? 'Đã được duyệt' : (ev.actor || 'Hệ thống');
    const row = document.createElement('div');
    row.style.borderLeft = '1px solid var(--border-subtle)';
    row.style.paddingLeft = '0.6rem';
    row.innerHTML = `
      <div><span class="tab-badge">${escapeHTML(actionLabel)}</span> · <span style="font-weight: 600; color: var(--text-main);">${escapeHTML(actorLabel)}</span> (${new Date(ev.at).toLocaleString('vi-VN')})</div>
      <div style="color: var(--text-muted); margin-top: 0.15rem;">${escapeHTML(ev.note || 'Đã được duyệt')}</div>
    `;
    eventsList.appendChild(row);
  });

  modal.classList.add('open');
  updateAiContextBar();
  document.getElementById('btn-modal-cancel')?.focus();
}

function closeTicketModal() {
  document.getElementById('ticket-action-modal')?.classList.remove('open');
  state.currentTicket = null;
  updateAiContextBar();
  if (lastFocusedElement && typeof lastFocusedElement.focus === 'function') {
    lastFocusedElement.focus();
  }
}

async function submitTicketAction(newStatus) {
  if (!state.currentTicket) return;
  const normalizedStatus = newStatus === 'APPROVE' ? 'APPROVED' : (newStatus === 'REJECT' ? 'REJECTED' : newStatus);
  const isApprove = normalizedStatus === 'APPROVED';
  const actor = isApprove ? 'Đã được duyệt' : (state.role || 'Đã được duyệt');
  const defaultNote = isApprove ? 'Đã được duyệt' : 'Từ chối và chuyển điều tra';
  const note = document.getElementById('modal-ticket-note')?.value.trim() || defaultNote;
  const statusLabel = formatTicketStatusVi(normalizedStatus);
  showToast(`Đang cập nhật Ticket sang: ${statusLabel}...`, 'info');

  try {
    const res = await authFetch(`/api/tickets/${state.currentTicket.ticket_id}/action`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        status: normalizedStatus,
        actor: actor,
        note: note
      })
    });
    if (!res.ok) throw new Error('Không cập nhật được trạng thái');
    const updated = await res.json();
    showToast(`Đã chuyển trạng thái Ticket sang: ${formatTicketStatusVi(updated.status)}`, 'success');
    closeTicketModal();
    await fetchTickets();
    populateReportTable();
  } catch (err) {
    showToast(`Lỗi: ${err.message}`, 'danger');
  }
}

// ==========================================================================
// 7. Tab 6: Comprehensive Report & Dossier
// ==========================================================================
function initReport() {
  document.getElementById('btn-download-json-dossier')?.addEventListener('click', downloadJsonDossier);
  document.getElementById('btn-download-annotation-dataset')?.addEventListener('click', downloadAnnotationDataset);
}

function populateReportTable() {
  const tbody = document.getElementById('report-summary-tbody');
  if (!tbody) return;
  tbody.innerHTML = '';

  const ticketByFinding = new Map((state.tickets || []).map(t => [t.finding_id, t]));
  const approved = state.findings.filter(f => ticketByFinding.get(f.finding_id)?.status === 'APPROVED').length;
  document.getElementById('report-approval-summary').textContent =
    `Đã duyệt ${approved}/${state.findings.length} cảnh báo · Đối chiếu chứng từ gốc trước khi kết luận.`;
  if (state.findings.length === 0) {
    tbody.innerHTML = '<tr><td colspan="5" class="table-empty-cell">Chưa có cảnh báo rủi ro để tổng hợp</td></tr>';
    return;
  }

  state.findings.forEach(f => {
    const linkedTicket = ticketByFinding.get(f.finding_id);
    const statusText = linkedTicket
      ? formatTicketStatusVi(linkedTicket.status)
      : 'Chưa tạo Ticket';
    const riskTypeLabel = f.rule_id === 'GNN' ? 'GNN đề xuất xác minh' : formatRiskTypeVi(f.risk_type);
    const companiesList = f.companies || [];
    const allCompanies = companiesList.join(', ');
    const shownCompanies = companiesList.length > 2
      ? `${companiesList.slice(0, 2).join(', ')} (+${companiesList.length - 2})`
      : (allCompanies || '--');
    const row = document.createElement('tr');
    row.innerHTML = `
      <td class="col-rule">${escapeHTML(f.rule_id || '--')}${f.priority_rank ? ' · #' + escapeHTML(String(f.priority_rank)) : ''}</td>
      <td class="col-type" title="${escapeHTML(riskTypeLabel)}">${escapeHTML(riskTypeLabel)}</td>
      <td class="col-score col-num">
        <span class="risk-score-badge ${f.rule_id !== 'GNN' && f.risk_score >= 85 ? 'critical' : 'high'}">
          ${Number(f.risk_score || 0).toFixed(1)}
        </span>
      </td>
      <td class="col-entities" title="${escapeHTML(allCompanies || '--')}">${escapeHTML(shownCompanies)}</td>
      <td class="col-status"><span class="tab-badge" title="${escapeHTML(statusText)}">${escapeHTML(statusText)}</span></td>
    `;
    tbody.appendChild(row);
  });
}

function downloadJsonDossier() {
  populateReportTable();
  const dossier = {
    title: "GraphAI Complete Audit Dossier",
    exported_at: new Date().toISOString(),
    approval_status: document.getElementById('report-approval-summary').textContent,
    system_status: state.status,
    total_findings: state.findings.length,
    findings: state.findings,
    last_investigation: state.lastInvestigation
      ? {
          finding_id: state.lastInvestigation.finding_id,
          rule_id: state.lastInvestigation.rule_id,
          deterministic_risk_score: state.lastInvestigation.rule_id === 'GNN' ? null : state.lastInvestigation.final_risk_score,
          priority: state.lastInvestigation.priority ?? null,
          priority_rank: state.lastInvestigation.priority_rank ?? null,
          priority_score: state.lastInvestigation.priority_score ?? null,
          priority_gnn: state.lastInvestigation.priority_gnn ?? null,
          assessment_decision: state.lastInvestigation.assessment?.decision ?? null,
          ai_source: state.lastInvestigation.steps?.[3]?.source_mode ?? null,
          neuro_symbolic_score: state.lastInvestigation.neuro_symbolic_score ?? null,
          gnn_audit: state.lastInvestigation.gnn_audit || null,
          risk_ensemble: state.lastInvestigation.risk_ensemble || null,
          consistency_audit: state.lastInvestigation.consistency_audit || null,
          ai_draft: state.lastInvestigation.ai_draft || null,
        }
      : null,
    tickets: (state.tickets || []).map(t => ({
      ...t,
      status_label: formatTicketStatusVi(t.status)
    }))
  };

  const blob = new Blob([JSON.stringify(dossier, null, 2)], { type: 'application/json' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `GraphAI_Audit_Dossier_${Date.now()}.json`;
  a.click();
  URL.revokeObjectURL(url);
  showToast('Đã tải xuống toàn bộ Hồ sơ Kiểm toán JSON.', 'success');
}

/**
 * Xuất tập dữ liệu gán nhãn chuẩn hóa (Ground Truth Dataset) phục vụ huấn luyện tinh chỉnh QLoRA
 * Tuân thủ schema adjudicated_case.example.json của Tầng 3
 */
function downloadAnnotationDataset() {
  if (!state.tickets || state.tickets.length === 0) {
    showToast('Chưa có ticket nào để xuất tập dữ liệu gán nhãn.', 'info');
    return;
  }

  const samples = state.tickets.map(ticket => {
    const finding = state.findings.find(f => f.finding_id === ticket.finding_id) || {
      finding_id: ticket.finding_id,
      rule_id: ticket.rule_id || 'R001',
      risk_score: ticket.risk_score || 80
    };
    const lastEvent = ticket.events && ticket.events.length > 0 ? ticket.events[ticket.events.length - 1] : {};

    let decisionTarget = "REVIEW";
    if (ticket.status === "APPROVED") decisionTarget = "APPROVE";
    else if (ticket.status === "REJECTED") decisionTarget = "ESCALATE";
    else if (ticket.status === "INVESTIGATING") decisionTarget = "HOLD";

    return {
      case_id: ticket.ticket_id,
      split_group: `split-${(ticket.ticket_id || '').slice(-4) || 'default'}`,
      event_date: ticket.created_at ? ticket.created_at.split('T')[0] : "2026-10-28",
      input: {
        finding: {
          finding_id: finding.finding_id,
          rule_id: finding.rule_id,
          risk_type: finding.risk_type || "UNKNOWN",
          risk_score: finding.risk_score,
          companies: finding.companies || []
        },
        evidence_context: {
          finding_id: finding.finding_id,
          nodes: state.aiEvidence?.nodes || [],
          edges: state.aiEvidence?.edges || [],
          paths: [],
          missing_evidence: [],
          query_metadata: {
            retrieval_strategy: "2_hop_bounded_subgraph",
            graph_version: state.status?.neo4j_nodes ? `nodes_${state.status.neo4j_nodes}` : "live"
          }
        }
      },
      target: {
        decision: decisionTarget,
        explanation_vi: lastEvent.note || lastEvent.comment || finding.explanation || "Đã được duyệt",
        cited_node_ids: state.aiEvidence?.nodes || [],
        cited_edge_ids: state.aiEvidence?.edges || [],
        missing_evidence: []
      },
      adjudication: {
        reviewer_id: lastEvent.actor || state.role || "Đã được duyệt",
        reviewed_at: lastEvent.at || lastEvent.timestamp || new Date().toISOString()
      }
    };
  });

  const jsonlContent = samples.map(s => JSON.stringify(s)).join('\n');
  const blob = new Blob([jsonlContent], { type: 'application/x-jsonlines' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `GraphAI_QLoRA_Dataset_${Date.now()}.jsonl`;
  a.click();
  URL.revokeObjectURL(url);
  showToast(`Đã xuất ${samples.length} mẫu gán nhãn Ground Truth (JSONL) cho QLoRA.`, 'success');
}
