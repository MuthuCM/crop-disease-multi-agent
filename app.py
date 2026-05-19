from __future__ import annotations
import base64
import os

# Dual secret loading: st.secrets for Streamlit Cloud, .env for local
try:
    import streamlit as st
    _openai_key = st.secrets.get("OPENAI_API_KEY", "") if hasattr(st, "secrets") else ""
    if _openai_key:
        os.environ["OPENAI_API_KEY"] = _openai_key
except Exception:
    pass

from dotenv import load_dotenv
load_dotenv()

import streamlit as st
from agents.orchestrator import CropDiseaseOrchestrator
from models.schemas import AgentState

st.set_page_config(page_title="Crop Disease Advisory", page_icon="🌾", layout="wide")
st.title("🌾 Multi-Agent Crop Disease Detection and Advisory System")
st.caption("Orchestrator-Workers + Multi-Agent RAG Pattern | Powered by GPT-4o Vision")

with st.sidebar:
    st.header("About")
    st.markdown(
        "This system uses a multi-agent pipeline to advise on crop diseases:\n\n"
        "1. **SymptomAnalysisAgent** — structures symptom observations (text + image)\n"
        "2. **DiseaseIdentificationAgent** — RAG over 15-entry disease knowledge base\n"
        "3. **PesticideSafetyRoutingAgent** — classifies treatment safety level\n"
        "4. **TreatmentRecommendationAgent** — generates cost-aware treatment plan\n"
        "5. **RecommendationEvaluationAgent** — validates plan (up to 3 iterations)"
    )
    st.markdown("---")
    st.markdown("**Safety Classes:**")
    st.markdown("🟢 Organic | 🔵 Low-hazard | 🟠 High-hazard | 🔴 Refer to agronomist")

col_left, col_right = st.columns([1, 1])

with col_left:
    case_id = st.text_input("Case ID", value="FARM001")
    crop = st.selectbox("Crop", ["Rice", "Wheat", "Cotton", "Tomato", "Potato", "Other"])
    symptom_text = st.text_area(
        "Describe the crop symptoms",
        height=180,
        placeholder="Describe what you see: leaf colour, spots, lesions, wilting, pests, affected parts, environmental conditions...",
    )

with col_right:
    uploaded_image = st.file_uploader(
        "Upload crop image (optional)",
        type=["jpg", "jpeg", "png", "webp"],
        help="Upload a photo of the affected crop for visual analysis with GPT-4o Vision.",
    )
    if uploaded_image:
        st.image(uploaded_image, caption="Uploaded crop image", use_container_width=True)

if st.button("Analyse and Generate Advisory", type="primary") and symptom_text.strip():
    image_b64 = None
    if uploaded_image:
        image_b64 = base64.b64encode(uploaded_image.read()).decode("utf-8")

    with st.spinner("Running multi-agent pipeline..."):
        orchestrator = CropDiseaseOrchestrator()
        state = AgentState(
            case_id=case_id,
            raw_input=symptom_text,
            image_base64=image_b64,
            metadata={"crop": crop},
        )
        result = orchestrator.run(state)

    plan = result.treatment_plan
    eval_res = result.evaluation_result

    safety_icons = {
        "Organic": "🟢",
        "Low-hazard Chemical": "🔵",
        "High-hazard Chemical": "🟠",
        "Refer to agronomist": "🔴",
    }
    safety_class = plan.pesticide_safety_class if plan else "Unknown"
    safety_icon = safety_icons.get(safety_class, "⚪")

    col1, col2, col3 = st.columns(3)
    with col1:
        top_disease = plan.top_diseases[0].disease_name if plan and plan.top_diseases else "N/A"
        st.metric("Top Identified Disease", top_disease)
    with col2:
        st.metric("Safety Classification", f"{safety_icon} {safety_class}")
    with col3:
        score = eval_res.score if eval_res else 0
        st.metric("Evaluation Score", f"{score}/100", delta="PASS" if result.passed else "FAIL")

    if result.symptom_summary:
        st.subheader("Symptom Summary")
        st.text(result.symptom_summary)

    if plan:
        st.subheader("Disease Candidates")
        for disease in plan.top_diseases:
            confidence_colour = {"high": "🔴", "medium": "🟡", "low": "🟢"}.get(
                disease.confidence.lower(), "⚪"
            )
            with st.expander(f"{confidence_colour} {disease.disease_name} (confidence: {disease.confidence})"):
                st.write(f"**Evidence:** {disease.supporting_evidence}")
                st.write(f"**Source:** {disease.source}")

        st.subheader("Treatment Plan")
        for i, step in enumerate(plan.treatment_steps, 1):
            st.write(f"{i}. {step}")

        col_cost, col_safety = st.columns(2)
        with col_cost:
            st.info(f"**Estimated Cost:** {plan.cost_estimate}")
        with col_safety:
            st.warning(f"**Safety Class:** {safety_icon} {plan.pesticide_safety_class}")

        st.error(plan.disclaimer)

    if eval_res:
        st.subheader("Evaluation Feedback")
        st.write(eval_res.feedback)
        st.write(f"Iterations completed: {result.iteration}")

    st.subheader("Agent Message Log")
    for msg in result.messages:
        with st.expander(msg.agent):
            st.text(msg.content[:1000])
