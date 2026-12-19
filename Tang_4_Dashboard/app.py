"""Streamlit dashboard for invoice review, graph evidence and approvals."""

from __future__ import annotations

import json
from html import escape
from pathlib import Path

from Tang_1_Data_Ingestion.invoice_parser import parse_einvoice_xml

from Tang_4_Dashboard.tickets import TicketStore
from Tang_3_Multi_Agent.models import EvidenceContext


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FINDINGS = ROOT / "Tang_2_Graph_Engine" / "Task_2B" / "rule_results" / "findings.json"
DEFAULT_TICKETS = ROOT / "Tang_4_Dashboard" / "data" / "tickets.json"


def _load_findings(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return _findings_from_payload(json.loads(path.read_text(encoding="utf-8")))


def _findings_from_payload(payload: object) -> list[dict]:
    contexts = {}
    if isinstance(payload, dict):
        contexts = {item["finding_id"]: item for item in payload.get("evidence_contexts", [])}
        payload = payload.get("findings", payload.get("assessments", []))
    if not isinstance(payload, list) or any(not isinstance(item, dict) for item in payload):
        raise ValueError("Dữ liệu phải là danh sách findings hoặc kết quả workflow JSON.")
    findings = []
    for item in payload:
        source = item.get("source_finding") or {}
        if not isinstance(source, dict):
            raise ValueError("source_finding phải là một JSON object.")
        finding = {**source, **item}
        finding["evidence_context"] = finding.get("evidence_context") or contexts.get(finding.get("finding_id"))
        findings.append(finding)
    return findings


def _graph_data(findings: list[dict]) -> dict:
    """Only verified context incidence becomes an edge; company lists imply none."""
    nodes, edges, contexts, missing = {}, {}, [], []
    for finding in findings:
        raw = finding.get("evidence_context")
        if not raw:
            missing.append(str(finding.get("finding_id") or "UNIDENTIFIED"))
            continue
        try:
            context = EvidenceContext.model_validate(raw).model_dump(mode="json")
        except ValueError:
            missing.append(str(finding.get("finding_id") or "UNIDENTIFIED"))
            continue
        contexts.append(context)
        local_ids = {node["id"] for node in context["nodes"]}
        for node in context["nodes"]:
            nodes.setdefault(node["id"], node)
        for edge in context["edges"]:
            if edge["source"] in local_ids and edge["target"] in local_ids:
                edges.setdefault(edge["id"], edge)
    return {"nodes": [nodes[key] for key in sorted(nodes)], "edges": [edges[key] for key in sorted(edges)],
            "contexts": contexts, "missing_contexts": missing}


def _network_html(findings: list[dict]) -> str:
    from pyvis.network import Network

    network = Network(height="560px", width="100%", directed=True, cdn_resources="in_line")
    graph = _graph_data(findings)
    for node in graph["nodes"]:
        properties = node["properties"]
        label = next((str(properties[key]) for key in ("name", "tax_id", "invoice_key", "payment_id", "event_id", "source_file") if properties.get(key)), node["id"])
        network.add_node(node["id"], label=label, group=":".join(node["labels"]),
                         title=escape(json.dumps(node, ensure_ascii=False, sort_keys=True)))
    for edge in graph["edges"]:
        network.add_edge(edge["source"], edge["target"], id=edge["id"], label=edge["type"],
                         title=escape(json.dumps(edge, ensure_ascii=False, sort_keys=True)), arrows="to")
    network.barnes_hut()
    return network.generate_html(notebook=False)


def main() -> None:
    import streamlit as st
    import streamlit.components.v1 as components

    st.set_page_config(page_title="GraphAI Risk Review", layout="wide")
    st.title("GraphAI – Kiểm soát rủi ro hóa đơn")
    st.caption("Cảnh báo là chỉ báo sàng lọc; quyết định cuối cùng thuộc người có thẩm quyền.")

    upload_tab, findings_tab, graph_tab, tickets_tab = st.tabs(
        ["Nạp hóa đơn", "Cảnh báo", "Đồ thị", "Phê duyệt"]
    )
    uploaded_findings = st.file_uploader("Tải findings hoặc workflow JSON", type=["json"])
    try:
        findings = (_findings_from_payload(json.loads(uploaded_findings.getvalue()))
                    if uploaded_findings is not None else _load_findings(DEFAULT_FINDINGS))
    except (ValueError, OSError, KeyError, TypeError) as exc:
        st.error(f"Không đọc được dữ liệu: {exc}")
        findings = []
    store = TicketStore(DEFAULT_TICKETS)

    with upload_tab:
        uploaded = st.file_uploader("Tải XML hóa đơn", type=["xml"])
        if uploaded is not None:
            try:
                record = parse_einvoice_xml(uploaded.getvalue())
                st.success("XML đã được phân tích và kiểm tra cấu trúc.")
                st.json(record.model_dump(mode="json"))
            except ValueError as exc:
                st.error(str(exc))

    with findings_tab:
        minimum = st.slider("Điểm rủi ro tối thiểu", 0, 100, 60)
        filtered = [item for item in findings if float(item.get("risk_score", 0)) >= minimum]
        st.metric("Số cảnh báo", len(filtered))
        for finding in filtered:
            with st.expander(f"{finding.get('rule_id')} · {finding.get('risk_type')} · {finding.get('risk_score')}"):
                st.write(finding.get("explanation"))
                st.json(finding.get("evidence", {}))

    with graph_tab:
        if findings:
            graph = _graph_data(findings)
            if graph["missing_contexts"]:
                st.info(f"{len(graph['missing_contexts'])} cảnh báo chưa có evidence context hợp lệ; danh sách công ty không xác nhận quan hệ đồ thị.")
            if graph["nodes"]:
                try:
                    components.html(_network_html(findings), height=590, scrolling=True)
                except ImportError:
                    st.warning("Cài pyvis để hiển thị đồ thị tương tác.")
            for context in graph["contexts"]:
                with st.expander(f"Bằng chứng · {context['finding_id']}"):
                    for path in context["paths"]:
                        st.text(path["description"])
                    if context["missing_evidence"]:
                        st.warning("Bằng chứng thiếu: " + ", ".join(context["missing_evidence"]))
                    st.caption("Nguồn/provenance và thời gian nằm trong thuộc tính từng node/cạnh.")
                    st.json(context)
        else:
            st.info("Chưa có findings để trực quan hóa.")

    with tickets_tab:
        actor = st.text_input("Người xử lý", value="CFO")
        for ticket in store.load():
            st.subheader(f"{ticket.ticket_id} · {ticket.status} · {ticket.risk_score:.1f}")
            st.write(ticket.summary)
            approve, reject = st.columns(2)
            if approve.button("Duyệt thanh toán", key=f"approve-{ticket.ticket_id}"):
                store.transition(ticket.ticket_id, "APPROVED", actor)
                st.rerun()
            if reject.button("Từ chối & chuyển điều tra", key=f"reject-{ticket.ticket_id}"):
                store.transition(ticket.ticket_id, "INVESTIGATING", actor)
                st.rerun()


if __name__ == "__main__":
    main()
