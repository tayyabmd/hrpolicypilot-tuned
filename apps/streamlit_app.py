"""Streamlit employee-facing chat UI for PolicyPilot."""

from __future__ import annotations

import io
import logging
import shutil
import tempfile
from pathlib import Path

import streamlit as st

from policypilot import __version__
from policypilot.audit.logger import AuditLogger
from policypilot.config import configure_logging, get_settings
from policypilot.exceptions import IngestionError, LLMUnavailableError, UnsupportedFormatError
from policypilot.generation.llm_client import LLMClient
from policypilot.generation.streaming import QueryPipeline
from policypilot.ingestion.pipeline import ingest_path
from policypilot.models.audit import AuditEntry, Feedback, RetrievedChunkRecord
from policypilot.retrieval.vector_store import VectorStore

configure_logging()
logger = logging.getLogger(__name__)

SUGGESTED_QUESTIONS = [
    "How many vacation days do I have?",
    "What's the remote work policy?",
    "How do I submit an expense?",
    "What's the process for reporting harassment?",
    "Can I carry forward unused PTO?",
]


# --------------------------------------------------------------------- caches


@st.cache_resource(show_spinner="Initialising PolicyPilot…")
def _get_singletons() -> dict[str, object]:
    settings = get_settings()
    vs = VectorStore(settings)
    pipeline = QueryPipeline(settings=settings)
    audit = AuditLogger(settings)
    llm = LLMClient(settings)
    return {"settings": settings, "vs": vs, "pipeline": pipeline, "audit": audit, "llm": llm}


# --------------------------------------------------------------------- helpers


def _is_admin() -> bool:
    return bool(st.session_state.get("is_admin"))


def _admin_login_form(expected_password: str) -> None:
    with st.sidebar.expander("Admin login", expanded=False):
        pw = st.text_input("Admin password", type="password", key="_admin_pw")
        if st.button("Sign in as admin", use_container_width=True):
            if pw and pw == expected_password:
                st.session_state["is_admin"] = True
                st.success("Admin mode active.")
                st.rerun()
            else:
                st.error("Incorrect password.")
        if _is_admin() and st.button("Sign out", use_container_width=True):
            st.session_state["is_admin"] = False
            st.rerun()


def _build_pdf(messages: list[dict[str, str]]) -> bytes:
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, title="PolicyPilot Conversation")
    styles = getSampleStyleSheet()
    story = [Paragraph("<b>PolicyPilot — Conversation Export</b>", styles["Title"]), Spacer(1, 12)]
    for m in messages:
        role = m.get("role", "user").capitalize()
        content = m.get("content", "").replace("\n", "<br/>")
        story.append(Paragraph(f"<b>{role}:</b> {content}", styles["BodyText"]))
        story.append(Spacer(1, 8))
    doc.build(story)
    return buf.getvalue()


# --------------------------------------------------------------------- page


def main() -> None:
    st.set_page_config(
        page_title="PolicyPilot — HR Assistant",
        page_icon="📘",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    objs = _get_singletons()
    settings = objs["settings"]  # type: ignore[assignment]
    pipeline: QueryPipeline = objs["pipeline"]  # type: ignore[assignment]
    audit: AuditLogger = objs["audit"]  # type: ignore[assignment]
    vs: VectorStore = objs["vs"]  # type: ignore[assignment]
    llm: LLMClient = objs["llm"]  # type: ignore[assignment]

    # ------------- header
    col_logo, col_title, col_status = st.columns([1, 6, 2])
    with col_logo:
        st.markdown("### 📘")
    with col_title:
        st.markdown("## PolicyPilot")
        st.caption(
            "Privacy-first AI assistant that turns your HR handbook into an always-on policy expert."
        )
    with col_status:
        reachable = llm.health()
        st.metric(
            "LM Studio",
            "Connected" if reachable else "Offline",
            delta="ok" if reachable else "error",
            delta_color="normal" if reachable else "inverse",
        )

    st.divider()

    # ------------- sidebar
    with st.sidebar:
        st.markdown(f"**Version:** {__version__}")
        st.markdown(f"**Model:** `{settings.lm_studio_model}`")
        st.markdown(f"**Chunks indexed:** {vs.count()}")
        st.divider()

        st.markdown("### 📚 Document library")
        docs = vs.all_documents()
        if not docs:
            st.info("No documents ingested yet.")
        else:
            for d in docs:
                with st.container(border=True):
                    st.markdown(f"**{d['filename']}**")
                    meta_bits = [
                        d.get("doc_type", ""),
                        d.get("version", ""),
                        d.get("effective_date", ""),
                    ]
                    st.caption(" · ".join(b for b in meta_bits if b))
                    if _is_admin() and st.button("Delete", key=f"del_{d['doc_id']}"):
                        vs.delete_document(d["doc_id"])
                        st.rerun()

        st.divider()
        _admin_login_form(settings.admin_password)

        if _is_admin():
            st.markdown("### ⬆️ Upload policy")
            upl = st.file_uploader(
                "PDF, DOCX, TXT, MD",
                type=["pdf", "docx", "txt", "md", "markdown"],
                accept_multiple_files=False,
            )
            if upl is not None and st.button("Ingest", use_container_width=True):
                with st.spinner("Ingesting…"):
                    suffix = Path(upl.name).suffix
                    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                        shutil.copyfileobj(upl, tmp)
                        tmp_path = Path(tmp.name)
                    try:
                        result = ingest_path(tmp_path, vs)
                        if result is None:
                            st.warning("This document is already ingested (SHA-256 match).")
                        else:
                            st.success(f"Ingested {result.chunk_count} chunks.")
                    except UnsupportedFormatError as exc:
                        st.error(str(exc))
                    except IngestionError as exc:
                        st.error(f"Ingestion failed: {exc}")
                    finally:
                        tmp_path.unlink(missing_ok=True)
                st.rerun()

    # ------------- conversation state
    if "messages" not in st.session_state:
        st.session_state["messages"] = []
    if "user_id" not in st.session_state:
        st.session_state["user_id"] = "demo@acme.com"

    # ------------- empty-state suggestions
    if not st.session_state["messages"]:
        st.markdown("#### Try one of these:")
        cols = st.columns(len(SUGGESTED_QUESTIONS))
        for col, q in zip(cols, SUGGESTED_QUESTIONS, strict=True):
            with col:
                if st.button(q, use_container_width=True, key=f"sugg_{q}"):
                    st.session_state["pending_question"] = q
                    st.rerun()

    # ------------- chat history render
    for i, m in enumerate(st.session_state["messages"]):
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m["role"] == "assistant" and m.get("citations"):
                with st.expander(f"Sources ({len(m['citations'])})", expanded=False):
                    for c in m["citations"]:
                        st.markdown(
                            f"**{c['source']}** — section *{c.get('section') or '—'}* — "
                            f"score {c['score']:.2f}\n\n> {c['snippet']}"
                        )
                meta = m.get("meta", {})
                colA, colB, colC = st.columns([1, 1, 6])
                if colA.button("👍", key=f"up_{i}"):
                    audit.update_feedback(
                        meta.get("timestamp", ""), st.session_state["user_id"], "up"
                    )
                    st.toast("Thanks for your feedback!")
                if colB.button("👎", key=f"down_{i}"):
                    audit.update_feedback(
                        meta.get("timestamp", ""), st.session_state["user_id"], "down"
                    )
                    st.toast("Logged — HR will review.")
                colC.caption(
                    f"confidence {meta.get('confidence', 0):.0%} · "
                    f"{meta.get('latency_ms', 0)} ms · model {meta.get('model', '?')}"
                )

    # ------------- input
    user_msg = st.chat_input("Ask a policy question…")
    if "pending_question" in st.session_state:
        user_msg = st.session_state.pop("pending_question")

    if user_msg:
        st.session_state["messages"].append({"role": "user", "content": user_msg})
        with st.chat_message("user"):
            st.markdown(user_msg)

        with st.chat_message("assistant"):
            placeholder = st.empty()
            try:
                history = [
                    {"role": m["role"], "content": m["content"]}
                    for m in st.session_state["messages"][:-1]
                ]
                response, chunks = pipeline.answer(user_msg, history)
            except LLMUnavailableError as exc:
                placeholder.error(f"LM Studio is not reachable: {exc}")
                return
            placeholder.markdown(response.answer)

            entry = AuditEntry(
                user_id=st.session_state["user_id"],
                question=user_msg,
                answer=response.answer,
                refused=response.refused,
                model=response.model,
                response_time_ms=response.response_time_ms,
                retrieved_chunks=[
                    RetrievedChunkRecord(
                        chunk_id=c.chunk_id,
                        source=str(c.metadata.get("filename", "unknown")),
                        score=float(c.score),
                        snippet=c.text[:300],
                    )
                    for c in chunks
                ],
                feedback=Feedback.NONE,
            )
            audit.log(entry)

            st.session_state["messages"].append(
                {
                    "role": "assistant",
                    "content": response.answer,
                    "citations": [c.model_dump() for c in response.citations],
                    "meta": {
                        "timestamp": entry.timestamp.isoformat(),
                        "confidence": response.confidence,
                        "latency_ms": response.response_time_ms,
                        "model": response.model,
                    },
                }
            )
            st.rerun()

    # ------------- export PDF
    if st.session_state["messages"]:
        st.divider()
        pdf_bytes = _build_pdf(st.session_state["messages"])
        st.download_button(
            "⬇️ Export conversation as PDF",
            data=pdf_bytes,
            file_name="policypilot_conversation.pdf",
            mime="application/pdf",
        )


if __name__ == "__main__":
    main()
