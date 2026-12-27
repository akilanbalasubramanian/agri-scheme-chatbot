"""
Complete Streamlit Frontend for the Tamil Nadu Paddy Agricultural Schemes Advisor.

Includes:
- Classical Display Mode ON/OFF toggle (archival serif parchment vs. modern Streamlit)
  with Material Symbols icon font preservation
- Retrieval Controls ON/OFF toggle + Auto Language & Hybrid+KG toggles
- Tamil / Tanglish / English / Bilingual cross-lingual Q&A
- Interactive PyVis Knowledge Graph via st.iframe (Streamlit 1.56+ compliant)
- Exit Application button that cleanly stops both FastAPI backend & Streamlit frontend
"""

import os
import threading
from typing import Any, Dict, List, Optional
import certifi
import requests
import streamlit as st
from pyvis.network import Network
os.environ["SSL_CERT_FILE"] = certifi.where()

DEFAULT_API_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")

RETRIEVAL_MODES = {
    "Hybrid (FAISS + BM25) + Knowledge Graph": "hybrid_kg",
    "Hybrid Only (FAISS + BM25)": "hybrid",
    "Vector Only (FAISS)": "vector",
    "Keyword Only (BM25)": "bm25",
    "Knowledge Graph Only": "kg_only",
}

LANGUAGE_MODES = {
    "Auto (Match Question)": "auto",
    "தமிழ் (Tamil)": "tamil",
    "Tanglish (Tamil in English)": "tanglish",
    "English": "english",
    "Bilingual (தமிழ் + English)": "bilingual",
}

ENTITY_COLORS: Dict[str, str] = {
    "Scheme": "#1B5E20",
    "Component": "#00695C",
    "SubsidyOrBenefit": "#B27B00",
    "Eligibility": "#1565C0",
    "ContactOfficer": "#B71C1C",
    "Department": "#5E35B1",
    "Crop": "#558B2F",
    "Document": "#D84315",
    "Location": "#0277BD",
    "Entity": "#546E7A",
}

SAMPLE_QUESTIONS = [
    "நெல் விதைப் பெருக்கத் திட்டத்திற்கு எவ்வளவு மானியம் கிடைக்கும்? யாரை தொடர்பு கொள்ள வேண்டும்?",
    "Paddy farm mechanization subsidy evlo kidaikkum? Yaarai contact pannanum?",
    "List the eligibility conditions and benefits under seed distribution or certification schemes.",
    "சொட்டு நீர் பாசனம் மற்றும் பயிர் காப்பீடு திட்டங்கள் என்னென்ன உள்ளன?",
]

# Classical archival stylesheet injected when Classical Display Mode is ON
CLASSICAL_CSS = """
<style>
  /* Parchment canvas & classical serif typography */
  .stApp {
    background-color: #FAF7F0;
    color: #24211C;
    font-family: "Georgia", "Palatino Linotype", "Book Antiqua", "Times New Roman", serif;
  }

  .stApp h1, .stApp h2, .stApp h3, .stApp h4,
  .stApp p, .stApp li, .stApp label {
    font-family: "Georgia", "Palatino Linotype", "Book Antiqua", "Times New Roman", serif;
  }

  /* Preserve Material Symbols icon font for avatars, expander arrows, and sidebar icons */
  [data-testid="stIconMaterial"],
  .material-symbols-rounded,
  .material-icons {
    font-family: "Material Symbols Rounded", "Material Icons" !important;
  }

  /* Sidebar styled as warm linen ledger */
  [data-testid="stSidebar"] {
    background-color: #F1ECE0;
    border-right: 2px solid #C5B493;
  }

  [data-testid="stSidebar"] h1,
  [data-testid="stSidebar"] h2,
  [data-testid="stSidebar"] h3 {
    color: #1B4332;
    letter-spacing: 0.3px;
  }

  /* Classical institutional masthead */
  .classical-masthead {
    background: linear-gradient(180deg, #FDFBF5 0%, #F4EFE2 100%);
    border-top: 4px double #1B4332;
    border-bottom: 4px double #B08D57;
    border-left: 1px solid #D6CCB8;
    border-right: 1px solid #D6CCB8;
    padding: 18px 24px;
    margin-bottom: 18px;
    text-align: center;
    box-shadow: 0 2px 6px rgba(36, 33, 28, 0.06);
  }

  .classical-masthead .eyebrow {
    font-size: 11px;
    letter-spacing: 2.2px;
    text-transform: uppercase;
    color: #8C6D1F;
    font-weight: 700;
    margin-bottom: 6px;
  }

  .classical-masthead .main-title {
    font-size: 28px;
    font-weight: 700;
    color: #1B4332;
    margin: 0;
    line-height: 1.25;
  }

  .classical-masthead .subtitle {
    font-size: 13.5px;
    font-style: italic;
    color: #524A3E;
    margin-top: 6px;
  }

  /* Framed classical chat cards */
  [data-testid="stChatMessage"] {
    background-color: #FFFDF8;
    border: 1px solid #D8CEB8;
    border-left: 4px solid #1B4332;
    border-radius: 4px;
    padding: 14px 18px;
    margin-bottom: 12px;
    box-shadow: 0 1px 4px rgba(36, 33, 28, 0.05);
  }

  /* Classical buttons */
  .stButton > button {
    background-color: #FFFDF8;
    color: #1B4332;
    border: 1px solid #B08D57;
    border-radius: 3px;
    font-family: "Georgia", serif;
    transition: all 0.15s ease;
  }

  .stButton > button:hover {
    background-color: #1B4332;
    color: #FAF7F0;
    border-color: #1B4332;
  }

  /* Primary / Exit button distinct crimson seal */
  .stButton > button[kind="primary"] {
    background-color: #8B1E1E;
    color: #FAF7F0;
    border: 1px solid #6E1414;
  }

  .stButton > button[kind="primary"]:hover {
    background-color: #6E1414;
    color: #FFFFFF;
    border-color: #4A0D0D;
  }

  /* Metric cards */
  [data-testid="stMetric"] {
    background-color: #FFFDF8;
    border: 1px solid #D8CEB8;
    border-radius: 3px;
    padding: 8px 10px;
  }

  [data-testid="stMetricValue"] {
    color: #1B4332;
    font-family: "Georgia", serif;
  }

  /* Expanders */
  [data-testid="stExpander"] {
    background-color: #FDFBF5;
    border: 1px solid #D8CEB8;
    border-radius: 4px;
  }

  /* Bottom chat input container */
  [data-testid="stChatInput"] textarea {
    font-family: "Georgia", serif;
    background-color: #FFFDF8;
    border-color: #B08D57;
  }
</style>
"""


# =============================================================================
# Backend API Client Helpers
# =============================================================================
def api_get_health(base_url: str) -> Optional[Dict[str, Any]]:
    try:
        resp = requests.get(f"{base_url.rstrip('/')}/health", timeout=5)
        resp.raise_for_status()
        return resp.json()
    except requests.RequestException:
        return None


def api_post_ingest(base_url: str, force_rebuild: bool = True) -> Dict[str, Any]:
    resp = requests.post(
        f"{base_url.rstrip('/')}/ingest",
        params={"force_rebuild": str(force_rebuild).lower()},
        timeout=300,
    )
    resp.raise_for_status()
    return resp.json()


def api_post_chat(
    base_url: str,
    question: str,
    mode: str,
    top_k: int,
    faiss_weight: float,
    bm25_weight: float,
    chat_history: List[Dict[str, str]],
    response_language: str = "auto",
) -> Dict[str, Any]:
    payload = {
        "question": question,
        "mode": mode,
        "top_k": top_k,
        "faiss_weight": faiss_weight,
        "bm25_weight": bm25_weight,
        "chat_history": chat_history,
        "response_language": response_language,
    }
    resp = requests.post(
        f"{base_url.rstrip('/')}/chat",
        json=payload,
        timeout=120,
    )
    resp.raise_for_status()
    return resp.json()


def api_get_graph_sample(base_url: str, limit: int = 40) -> Dict[str, Any]:
    resp = requests.get(
        f"{base_url.rstrip('/')}/graph/sample",
        params={"limit": limit},
        timeout=20,
    )
    resp.raise_for_status()
    return resp.json()


def api_post_shutdown(base_url: str) -> bool:
    """Ask the FastAPI backend to terminate cleanly."""
    try:
        requests.post(f"{base_url.rstrip('/')}/shutdown", timeout=3)
        return True
    except requests.RequestException:
        return False


def trigger_full_shutdown(api_url: str) -> None:
    """Stop FastAPI backend and flag frontend to render shutdown screen & exit."""
    backend_stopped = api_post_shutdown(api_url)
    st.session_state.app_exited = True
    st.session_state.backend_stopped = backend_stopped


# =============================================================================
# Interactive Knowledge Graph Rendering (PyVis + st.iframe)
# =============================================================================
def render_entity_legend() -> None:
    badges = []
    for entity_type, color in ENTITY_COLORS.items():
        if entity_type == "Entity":
            continue
        badges.append(
            f"<span style='display:inline-block;margin:2px 6px 2px 0;padding:2px 9px;"
            f"border-radius:12px;font-size:12px;color:#fff;background:{color};'>"
            f"{entity_type}</span>"
        )
    st.markdown("".join(badges), unsafe_allow_html=True)


def render_interactive_kg(
    subgraph: Dict[str, Any],
    classical_mode: bool = True,
    height: int = 460,
) -> None:
    nodes = subgraph.get("nodes", []) if subgraph else []
    edges = subgraph.get("edges", []) if subgraph else []

    if not nodes and not edges:
        st.info("No Knowledge Graph nodes or edges matched this view.")
        return

    bg_color = "#FAF7F0" if classical_mode else "#0E1117"
    font_color = "#24211C" if classical_mode else "#FAFAFA"
    edge_color = "#8C7A5B" if classical_mode else "#90A4AE"
    edge_font_color = "#4A4236" if classical_mode else "#CFD8DC"

    net = Network(
        height=f"{height}px",
        width="100%",
        directed=True,
        bgcolor=bg_color,
        font_color=font_color,
        cdn_resources="remote",
    )
    net.force_atlas_2based(
        gravity=-45,
        central_gravity=0.015,
        spring_length=140,
        spring_strength=0.06,
        damping=0.5,
    )

    added_nodes = set()
    for node in nodes:
        node_id = str(node.get("id", "")).strip()
        node_type = str(node.get("type", "Entity"))
        if not node_id or node_id in added_nodes:
            continue
        color = ENTITY_COLORS.get(node_type, ENTITY_COLORS["Entity"])
        short_label = node_id if len(node_id) <= 32 else f"{node_id[:29]}..."
        net.add_node(
            node_id,
            label=short_label,
            title=f"<b>{node_id}</b><br>Type: {node_type}",
            color=color,
            shape="dot",
            size=20 if node_type == "Scheme" else 14,
        )
        added_nodes.add(node_id)

    for edge in edges:
        src = str(edge.get("source", "")).strip()
        tgt = str(edge.get("target", "")).strip()
        rel = str(edge.get("relation", "RELATED_TO"))
        if not src or not tgt:
            continue
        for endpoint in (src, tgt):
            if endpoint not in added_nodes:
                net.add_node(
                    endpoint,
                    label=endpoint[:32],
                    title=endpoint,
                    color=ENTITY_COLORS["Entity"],
                    size=14,
                )
                added_nodes.add(endpoint)

        net.add_edge(
            src,
            tgt,
            label=rel,
            title=f"{src} --[{rel}]--> {tgt}",
            color=edge_color,
            arrows="to",
            font={"size": 10, "color": edge_font_color, "strokeWidth": 0},
        )

    net.set_options(
        """
        {
          "interaction": {
            "hover": true,
            "navigationButtons": true,
            "tooltipDelay": 100
          },
          "physics": {
            "stabilization": {"iterations": 120}
          }
        }
        """
    )

    html_graph = net.generate_html()
    st.iframe(
        html_graph,
        width="stretch",
        height=height + 20,
        alt="Interactive Agricultural Schemes Knowledge Graph",
    )


# =============================================================================
# Evidence & Citation Panels
# =============================================================================
def render_assistant_evidence(msg: Dict[str, Any], classical_mode: bool) -> None:
    sources: List[Dict[str, Any]] = msg.get("sources", [])
    kg_facts: List[str] = msg.get("kg_facts", [])
    subgraph: Dict[str, Any] = msg.get("subgraph", {})
    mode_used = msg.get("mode", "hybrid_kg")
    kg_backend = msg.get("kg_backend", "networkx")
    detected_lang = msg.get("detected_language")
    response_lang = msg.get("response_language")
    english_query = msg.get("english_query")

    if detected_lang and detected_lang != "english" and english_query:
        st.info(
            f"**Cross-Lingual Retrieval** — Detected: `{detected_lang}` | "
            f"Reply: `{response_lang}`  \n"
            f"**English Search Query:** *{english_query}*"
        )

    st.caption(
        f"Mode: `{mode_used}` | KG Backend: `{kg_backend}` | "
        f"Chunks: {len(sources)} | KG Facts: {len(kg_facts)}"
    )

    if sources:
        with st.expander(f"Retrieved Document Sources ({len(sources)})", expanded=False):
            for idx, src in enumerate(sources, start=1):
                section = src.get("section") or "General Schemes"
                chunk_id = src.get("chunk_id") or f"chunk_{idx}"
                retriever = src.get("retriever") or "unknown"
                rrf_score = src.get("rrf_score")
                score_badge = f" | RRF Score: `{rrf_score}`" if rrf_score is not None else ""

                st.markdown(
                    f"**{idx}. {section}**  \n"
                    f"`{chunk_id}` | Retriever: `{retriever}`{score_badge}"
                )
                st.code(src.get("preview", "").strip(), language="markdown")

    if kg_facts or (subgraph and subgraph.get("nodes")):
        with st.expander(
            f"Knowledge Graph Evidence & Subgraph ({len(kg_facts)} facts)",
            expanded=False,
        ):
            if kg_facts:
                st.markdown("**Retrieved Graph Triples**")
                for fact in kg_facts:
                    st.markdown(f"- `{fact}`")

            if subgraph and subgraph.get("nodes"):
                st.markdown("**Query Subgraph**")
                render_entity_legend()
                render_interactive_kg(subgraph, classical_mode=classical_mode, height=400)


# =============================================================================
# Clean Shutdown Screen
# =============================================================================
def render_shutdown_screen(classical_mode: bool) -> None:
    if classical_mode:
        st.html(CLASSICAL_CSS)

    backend_status = (
        "FastAPI backend shutdown confirmed."
        if st.session_state.get("backend_stopped")
        else "FastAPI backend was already offline."
    )

    st.markdown(
        f"""
        <div class="classical-masthead" style="margin-top:40px;">
          <div class="eyebrow">Session Terminated</div>
          <div class="main-title">Tamil Nadu Paddy Agricultural Schemes Advisor</div>
          <div class="subtitle">
            {backend_status} Streamlit frontend process is stopping cleanly.
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.success("Application shut down cleanly. You may now close this browser tab.")

    # Attempt automatic tab close (browsers may require manual close if tab wasn't script-opened)
    st.iframe(
        """
        <html><body>
        <script>
          setTimeout(function() {
            try { window.top.open('', '_self'); window.top.close(); } catch (e) {}
            try { window.close(); } catch (e) {}
          }, 300);
        </script>
        </body></html>
        """,
        height=1,
        alt="Window close trigger",
    )

    # Terminate the Streamlit Python process after flushing this page to the browser
    if not st.session_state.get("_exit_scheduled"):
        st.session_state._exit_scheduled = True
        threading.Timer(1.2, lambda: os._exit(0)).start()

    st.stop()


# =============================================================================
# Main Application
# =============================================================================
def main() -> None:
    st.set_page_config(
        page_title="Tamil Nadu Agri Scheme Chatbot",
        page_icon="🌾",
        layout="wide",
    )

    # Session state defaults
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "pending_prompt" not in st.session_state:
        st.session_state.pending_prompt = None
    if "latest_subgraph" not in st.session_state:
        st.session_state.latest_subgraph = None
    if "classical_mode" not in st.session_state:
        st.session_state.classical_mode = True
    if "app_exited" not in st.session_state:
        st.session_state.app_exited = False

    if st.session_state.app_exited:
        render_shutdown_screen(st.session_state.classical_mode)

    # -------------------------------------------------------------------------
    # Sidebar: Display Toggle, Health, Retrieval Toggles & Exit Control
    # -------------------------------------------------------------------------
    with st.sidebar:
        st.markdown("### Display & Session")
        classical_mode = st.toggle(
            "Classical Display Mode",
            value=st.session_state.classical_mode,
            help="Toggle ON for classical archival serif display, or OFF for standard modern Streamlit display.",
        )
        st.session_state.classical_mode = classical_mode

        if classical_mode:
            st.html(CLASSICAL_CSS)

        st.divider()

        api_url = st.text_input("FastAPI Backend URL", value=DEFAULT_API_URL)
        health = api_get_health(api_url)

        if health and health.get("status") == "ok":
            st.success("Backend Connected")
            kg_stats = health.get("kg_stats", {})
            c1, c2, c3 = st.columns(3)
            c1.metric("Chunks", health.get("chunks_loaded", 0))
            c2.metric("KG Nodes", kg_stats.get("nodes", 0))
            c3.metric("KG Edges", kg_stats.get("edges", 0))
            st.caption(f"Active KG Engine: `{health.get('kg_backend', 'unknown')}`")
        else:
            st.error("Backend Offline")
            st.caption("Start backend from `backend/`: `python api.py`")

        st.divider()

        # --- Master Retrieval Controls Toggle ---
        show_retrieval_controls = st.toggle(
            "Retrieval Controls",
            value=True,
            key="toggle_retrieval_controls",
            help="Toggle ON to customize language and retrieval settings, or OFF to use default Auto + Hybrid KG mode.",
        )

        # Safe defaults when Retrieval Controls is toggled OFF
        selected_language = "auto"
        selected_mode = "hybrid_kg"
        top_k = 5
        faiss_weight = 0.55
        bm25_weight = 0.45

        if show_retrieval_controls:
            # 1. Response Language Toggle
            st.markdown("**Response Language (மொழி)**")
            auto_language = st.toggle(
                "Auto (Match Question)",
                value=True,
                key="toggle_auto_lang",
                help="ON: replies in the same language as your question. OFF: choose a fixed output language.",
            )
            if auto_language:
                selected_language = "auto"
            else:
                manual_lang_options = [
                    k for k in LANGUAGE_MODES if k != "Auto (Match Question)"
                ]
                lang_label = st.selectbox(
                    "Select Output Language",
                    options=manual_lang_options,
                    index=0,
                    label_visibility="collapsed",
                )
                selected_language = LANGUAGE_MODES[lang_label]

            # 2. Retrieval Strategy Toggle
            st.markdown("**Retrieval Strategy**")
            use_hybrid_kg = st.toggle(
                "Hybrid (FAISS + BM25) + Knowledge Graph",
                value=True,
                key="toggle_hybrid_kg",
                help="ON: combines FAISS, BM25, and Knowledge Graph. OFF: choose an individual retrieval strategy.",
            )
            if use_hybrid_kg:
                selected_mode = "hybrid_kg"
            else:
                custom_mode_options = [
                    k
                    for k in RETRIEVAL_MODES
                    if k != "Hybrid (FAISS + BM25) + Knowledge Graph"
                ]
                mode_label = st.selectbox(
                    "Select Retrieval Strategy",
                    options=custom_mode_options,
                    index=0,
                    label_visibility="collapsed",
                )
                selected_mode = RETRIEVAL_MODES[mode_label]

            # 3. Depth & RRF Sliders
            top_k = st.slider(
                "Top-K Document Chunks",
                min_value=1,
                max_value=12,
                value=5,
                disabled=(selected_mode == "kg_only"),
            )

            is_hybrid = selected_mode in {"hybrid_kg", "hybrid"}
            faiss_weight = st.slider(
                "FAISS Vector Weight (Hybrid RRF)",
                min_value=0.0,
                max_value=1.0,
                value=0.55,
                step=0.05,
                disabled=not is_hybrid,
                help="BM25 weight automatically adjusts to (1.0 - FAISS weight).",
            )
            bm25_weight = round(1.0 - faiss_weight, 2)
            if is_hybrid:
                st.caption(
                    f"RRF Weights — FAISS: `{faiss_weight:.2f}` | BM25: `{bm25_weight:.2f}`"
                )
        else:
            st.caption("Defaults active: `Auto` language · `Hybrid (FAISS + BM25) + KG`")

        st.divider()
        st.subheader("Maintenance")

        col_a, col_b = st.columns(2)
        with col_a:
            if st.button("Rebuild Index", width="stretch", disabled=health is None):
                with st.spinner("Rebuilding FAISS, BM25 & KG..."):
                    try:
                        res = api_post_ingest(api_url, force_rebuild=True)
                        st.success(f"Rebuilt {res.get('chunks', 0)} chunks.")
                        st.rerun()
                    except requests.RequestException as exc:
                        st.error(f"Ingest failed: {exc}")
        with col_b:
            if st.button("Clear Chat", width="stretch"):
                st.session_state.messages = []
                st.session_state.latest_subgraph = None
                st.rerun()

        st.divider()
        if st.button(
            "Exit Application",
            type="primary",
            width="stretch",
            help="Stops both the FastAPI backend server and this Streamlit frontend.",
        ):
            trigger_full_shutdown(api_url)
            st.rerun()

    # -------------------------------------------------------------------------
    # Header Masthead (Classical vs. Modern) & Top Action Strip
    # -------------------------------------------------------------------------
    if classical_mode:
        st.markdown(
            """
            <div class="classical-masthead">
              <div class="eyebrow">Tamil Nadu Agricultural University · Paddy Schemes Knowledge Archive</div>
              <div class="main-title">Tamil Nadu Paddy Agricultural Schemes Advisor</div>
              <div class="subtitle">
                Hybrid Vector (FAISS) · Lexical (BM25) · Knowledge Graph RAG · English, தமிழ் &amp; Tanglish
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.title("🌾 Tamil Nadu Paddy Agricultural Schemes Advisor")

    nav_col, exit_col = st.columns([5, 1], vertical_alignment="center")
    with nav_col:
        active_view = st.radio(
            "Workspace",
            options=["Chat Assistant", "Knowledge Graph Explorer"],
            horizontal=True,
            label_visibility="collapsed",
        )
    with exit_col:
        if st.button(
            "Exit App",
            key="top_exit_btn",
            type="primary",
            width="stretch",
            help="Stop backend & close frontend",
        ):
            trigger_full_shutdown(api_url)
            st.rerun()

    # =========================================================================
    # VIEW 1: Chat Assistant
    # =========================================================================
    if active_view == "Chat Assistant":
        if not st.session_state.messages:
            st.markdown(
                "Select a sample inquiry below or enter your question in **English, தமிழ், or Tanglish**:"
            )
            cols = st.columns(2)
            for idx, sample in enumerate(SAMPLE_QUESTIONS):
                if cols[idx % 2].button(sample, key=f"sample_{idx}", width="stretch"):
                    st.session_state.pending_prompt = sample
                    st.rerun()

        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg["role"] == "assistant":
                    render_assistant_evidence(msg, classical_mode=classical_mode)

        user_input = st.chat_input(
            "Ask about paddy schemes, subsidies, eligibility, or contact officers...",
            disabled=health is None,
        )

        prompt = user_input or st.session_state.pending_prompt
        st.session_state.pending_prompt = None

        if prompt:
            history_payload = [
                {"role": m["role"], "content": m["content"]}
                for m in st.session_state.messages
            ]

            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)

            with st.chat_message("assistant"):
                with st.status(
                    f"Retrieving via `{selected_mode}` and generating answer...",
                    expanded=False,
                ) as status:
                    try:
                        response = api_post_chat(
                            base_url=api_url,
                            question=prompt,
                            mode=selected_mode,
                            top_k=top_k,
                            faiss_weight=faiss_weight,
                            bm25_weight=bm25_weight,
                            chat_history=history_payload,
                            response_language=selected_language,
                        )
                        status.update(label="Answer generated", state="complete")
                    except requests.RequestException as exc:
                        detail = ""
                        if exc.response is not None:
                            try:
                                detail = exc.response.json().get("detail", exc.response.text)
                            except ValueError:
                                detail = exc.response.text
                        status.update(
                            label="Backend request failed",
                            state="error",
                            expanded=True,
                        )
                        st.error(f"Backend `/chat` error: {detail or exc}")
                        st.stop()

                answer_text = response.get("answer", "No response returned.")
                st.markdown(answer_text)

                assistant_msg = {
                    "role": "assistant",
                    "content": answer_text,
                    "mode": response.get("mode", selected_mode),
                    "kg_backend": response.get("kg_backend", "networkx"),
                    "detected_language": response.get("detected_language", "english"),
                    "response_language": response.get("response_language", selected_language),
                    "english_query": response.get("english_query", ""),
                    "sources": response.get("sources", []),
                    "kg_facts": response.get("kg_facts", []),
                    "subgraph": response.get("subgraph", {}),
                }
                render_assistant_evidence(assistant_msg, classical_mode=classical_mode)
                st.session_state.messages.append(assistant_msg)

                if assistant_msg["subgraph"] and assistant_msg["subgraph"].get("nodes"):
                    st.session_state.latest_subgraph = assistant_msg["subgraph"]

    # =========================================================================
    # VIEW 2: Knowledge Graph Explorer
    # =========================================================================
    else:
        st.subheader("Interactive Agricultural Schemes Knowledge Graph")
        render_entity_legend()

        graph_source = st.radio(
            "Graph Scope",
            options=["Global KG Sample (/graph/sample)", "Latest Chat Query Subgraph"],
            horizontal=True,
        )

        if graph_source == "Latest Chat Query Subgraph":
            if st.session_state.latest_subgraph:
                render_interactive_kg(
                    st.session_state.latest_subgraph,
                    classical_mode=classical_mode,
                    height=600,
                )
            else:
                st.info(
                    "Ask a question in Hybrid + KG or KG Only mode first to inspect its matched subgraph."
                )
        else:
            edge_limit = st.slider(
                "Max Edges to Display", min_value=10, max_value=120, value=45, step=5
            )
            if health is None:
                st.warning("Start the FastAPI backend to load the Knowledge Graph.")
            else:
                try:
                    with st.spinner("Fetching Knowledge Graph sample from backend..."):
                        sample_graph = api_get_graph_sample(api_url, limit=edge_limit)
                    st.caption(
                        f"Displaying {len(sample_graph.get('nodes', []))} nodes and "
                        f"{len(sample_graph.get('edges', []))} edges."
                    )
                    render_interactive_kg(
                        sample_graph, classical_mode=classical_mode, height=620
                    )
                except requests.RequestException as exc:
                    st.error(f"Failed to load graph sample: {exc}")


if __name__ == "__main__":
    main()