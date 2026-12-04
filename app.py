import streamlit as st

from pipeline import run_pipeline


st.set_page_config(
    page_title="Multi-Agent Research Assistant",
    page_icon=":mag:",
    layout="centered",
)

st.title("Multi-Agent Research Assistant")
st.write("Enter a topic to generate an evidence-based research report.")

with st.form("research_form"):
    topic = st.text_input(
        "Research topic",
        placeholder="For example: impact of COVID-19 on stock markets",
    )
    submitted = st.form_submit_button(
        "Generate report",
        type="primary",
    )

if submitted:
    st.session_state["research_result"] = None
    clean_topic = topic.strip()

    if not clean_topic:
        st.error("Enter a research topic to continue.")
    else:
        try:
            with st.spinner("Searching sources and preparing your report..."):
                st.session_state["research_result"] = run_pipeline(clean_topic)
        except Exception as error:
            st.error(f"Research failed: {error}")

result = st.session_state.get("research_result")

if result:
    st.subheader("Final research report")

    score_column, sources_column = st.columns(2)
    with score_column:
        st.metric(
            "Evidence accuracy score",
            f"{result['accuracy_score']}/10",
        )
    with sources_column:
        st.metric("Sources retrieved", len(result["sources"]))

    st.caption(
        "The accuracy score is the Critic Agent's assessment, "
        "not an independently verified measurement."
    )
    st.markdown(result["report"])

    with st.expander("Supporting evidence links"):
        for source in result["evidence_sources"]:
            label = source["title"] or source["url"]
            st.link_button(
                f"{source['source_id']} - {label}",
                source["url"],
            )
            st.caption(source["evidence_type"])

    with st.expander("Search Agent draft"):
        st.caption("Preliminary draft based on search results.")
        st.markdown(result["draft_report"])