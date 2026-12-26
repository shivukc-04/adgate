import os
import json
import time
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from PIL import Image

from pipeline.config import (
    MODEL_PRICING,
    build_payload,
    calculate_budget,
    payload_json,
)
from pipeline.generator import (
    HuggingFaceAdapter,
    OpenAIImageAdapter,
    StudioSampleRenderer,
)
from pipeline.qa_auditor import VisualQAAuditor


st.set_page_config(
    page_title="AdGate Studio",
    page_icon="🎬",
    layout="wide",
)

SAMPLES_DIR = Path("samples")
SAMPLES_DIR.mkdir(parents=True, exist_ok=True)


def init_state():
    defaults = {
        "payload": None,
        "reference_path": None,
        "shots": [],
        "qa_results": {},
        "approved": {},
        "heal_retries": {},
        "pipeline_started": False,
        "run_status": "Idle",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def shot_plan(cuts, product_name):
    plans = [
        {
            "title": "Macro Condensation Hook",
            "visual": "Chilled bottle on dark basalt, golden rim light, slow push-in",
            "cta": "DISCOVER",
        },
        {
            "title": "Pour and Label Hero",
            "visual": "Pouring over clear ice, product label facing the camera",
            "cta": "ZERO SUGAR",
        },
        {
            "title": "Packshot and Offer",
            "visual": "Centered bottle packshot with crisp mobile-safe CTA",
            "cta": "SHOP NOW",
        },
        {
            "title": "Brand Finish",
            "visual": "Close-up logo lockup with confident brand end card",
            "cta": "ORDER NOW",
        },
    ]
    result = plans[:cuts]
    for shot in result:
        shot["product_name"] = product_name
    return result


def get_secret(name):
    env_value = os.getenv(name)
    if env_value:
        return env_value
    try:
        return st.secrets[name]
    except Exception:
        return None


def stitch_preview(shot_paths):
    if not shot_paths:
        return None
    frames = []
    for path in shot_paths:
        frame = cv2.imread(str(path))
        if frame is None:
            continue
        frame = cv2.resize(frame, (540, 960))
        frames.append(frame)
    if not frames:
        return None
    output = SAMPLES_DIR / "adgate_stitched_preview.mp4"
    writer = cv2.VideoWriter(
        str(output),
        cv2.VideoWriter_fourcc(*"mp4v"),
        1.0,
        (540, 960),
    )
    if not writer.isOpened():
        return None
    for frame in frames:
        writer.write(frame)
        writer.write(frame)
    writer.release()
    return output


@st.cache_resource
def build_default_renderer():
    return StudioSampleRenderer(str(SAMPLES_DIR))


init_state()

st.markdown(
    """
    <style>
    .adgate-card {border: 1px solid #27334f; border-radius: 12px; padding: 14px;
                  background: #131a2a;}
    .pass-chip {color:#34d399; background:rgba(16,185,129,.12); border:1px solid
                rgba(16,185,129,.35); border-radius:999px;padding:4px 8px;}
    .fail-chip {color:#f87171; background:rgba(239,68,68,.12); border:1px solid
                rgba(239,68,68,.35); border-radius:999px;padding:4px 8px;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🎬 AdGate Studio")
st.caption("Pre-flight credit control • Two-pass reference locking • Automated vision QA")

tab_plan, tab_pipeline, tab_skill = st.tabs([
    "1. API & Credit Planner",
    "2. Async Pipeline & QA Board",
    "3. Generated Domain Skill",
])

with tab_plan:
    left, right = st.columns([1.15, 0.85], gap="large")
    with left:
        st.subheader("Campaign Inputs & Model Routing")
        product_name = st.text_input(
            "Product Name & Brand Tagline",
            value="Kaveri Cold Brew — Zero Sugar Filter Roast",
        )
        c1, c2 = st.columns(2)
        with c1:
            image_model = st.selectbox(
                "Keyframe Image Model",
                list(MODEL_PRICING.keys())[:3],
                index=0,
            )
            voice_model = st.selectbox(
                "Voiceover Model",
                ["Fish Audio S3 Pro", "No Voiceover"],
            )
        with c2:
            video_model = st.selectbox(
                "Video Animation Model",
                ["Muse Video 2", "Boreal-H3"],
            )
            cuts = st.select_slider(
                "Number of Cuts",
                options=[3, 4],
                value=3,
            )

        retries = st.select_slider(
            "Max Auto-Heal Retries per Failed Shot",
            options=[0, 1, 2],
            value=1,
        )
        provider = st.selectbox(
            "Generation Provider",
            ["Studio Sample Renderer", "OpenAI Images", "Hugging Face"],
        )
        uploaded_packshot = st.file_uploader(
            "Optional reference packshot",
            type=["png", "jpg", "jpeg", "webp"],
        )
        if uploaded_packshot:
            uploaded_path = SAMPLES_DIR / "uploaded_packshot.png"
            uploaded_path.write_bytes(uploaded_packshot.getvalue())
            st.session_state["reference_path"] = str(uploaded_path)

        budget = calculate_budget(
            cuts, image_model, video_model, voice_model, retries
        )
        pct = min(100, budget["estimated_total"] / 10)
        st.markdown("**Estimated Credit Spend**")
        st.progress(
            pct / 100,
            text=f"{budget['estimated_total']} / 1,000 credits",
        )
        if not budget["within_cap"]:
            st.error("This plan exceeds the 1,000-credit hard cap.")
        else:
            st.success("Plan is within the 1,000-credit hard cap.")

        guardrail = (
            "Fast camera pans above 30 degrees may cause micro-label shimmer. "
            "Lock camera pan below 15 degrees per second."
            if video_model == "Boreal-H3"
            else "Multi-reference packaging lock enabled; static keyframes are "
                 "verified before I2V animation."
        )
        st.warning(f"**Failure-Mode Guardrail:** {guardrail}")

        payload = build_payload(
            product_name, cuts, image_model, video_model,
            voice_model, retries, str(SAMPLES_DIR),
        )
        payload["generation_provider"] = provider
        st.session_state["payload"] = payload

        if st.button("Dispatch Job to Async Pipeline", type="primary",
                     disabled=not budget["within_cap"]):
            st.session_state["pipeline_started"] = True
            st.session_state["run_status"] = "Running"
            st.session_state["shots"] = []
            st.session_state["qa_results"] = {}
            st.session_state["approved"] = {}
            st.session_state["heal_retries"] = {}
            st.success("Job dispatched. Open the QA Board tab.")

    with right:
        st.subheader("Structured Backend API Request Payload")
        st.code(payload_json(st.session_state["payload"]), language="json")

with tab_pipeline:
    st.subheader("Shot-Level Generation & Visual QA")
    show_safe_zones = st.toggle("Show 9:16 Reels/Shorts UI safe zones", value=True)

    if not st.session_state["pipeline_started"]:
        st.info("Configure a campaign in the planner and dispatch the job.")
    else:
        payload = st.session_state["payload"]
        cuts = payload["cuts"]
        provider = payload["generation_provider"]
        renderer = build_default_renderer()

        if not st.session_state["shots"]:
            with st.status("Running pass-one and pass-two pipeline...", expanded=True) as status:
                st.write("Compiling script and generating reference packshot")
                reference = st.session_state["reference_path"]
                if not reference:
                    reference = renderer.render_reference_packshot(payload["product_brief"])
                    st.session_state["reference_path"] = reference

                shot_specs = shot_plan(cuts, payload["product_brief"])
                generated = []
                auditor = VisualQAAuditor()

                external_adapter = None
                if provider == "OpenAI Images":
                    external_adapter = OpenAIImageAdapter(get_secret("OPENAI_API_KEY"))
                elif provider == "Hugging Face":
                    external_adapter = HuggingFaceAdapter(get_secret("HF_TOKEN"))

                for index, shot in enumerate(shot_specs):
                    st.write(f"Locking shot {index + 1}: {shot['title']}")
                    pass1 = renderer.generate_keyframe(
                        shot, index, cuts, reference, pass_number=1
                    )
                    pass2 = renderer.generate_keyframe(
                        shot, index, cuts, reference, pass_number=2
                    )

                    if external_adapter:
                        prompt = (
                            f"{shot['visual']}. 9:16 vertical product ad. "
                            f"Keep exact reference product packshot, label, logo, "
                            f"lighting and brand palette. CTA: {shot['cta']}."
                        )
                        try:
                            pass2 = external_adapter.generate(
                                prompt,
                                reference,
                                str(SAMPLES_DIR / f"shot_{index + 1}_pass_2.png"),
                            )
                        except Exception as exc:
                            st.warning(
                                f"Hosted adapter unavailable for shot {index + 1}; "
                                f"using deterministic offline frame. ({exc})"
                            )

                    result = auditor.audit(pass2, reference)
                    generated.append(pass2)
                    st.session_state["qa_results"][index] = result
                    st.session_state["approved"][index] = result["passed"]

                st.session_state["shots"] = generated
                status.update(label="Keyframes locked and audited", state="complete")

        shot_paths = st.session_state["shots"]
        cols = st.columns(cuts)
        for index, path in enumerate(shot_paths):
            qa = st.session_state["qa_results"][index]
            with cols[index]:
                st.markdown(
                    f"<div class='adgate-card'><b>SHOT {index + 1}</b></div>",
                    unsafe_allow_html=True,
                )
                st.image(path, use_container_width=True)
                chip_class = "pass-chip" if qa["passed"] else "fail-chip"
                st.markdown(
                    f"<span class='{chip_class}'>QA {qa['status']} "
                    f"• label {qa['label_confidence']:.0%}</span>",
                    unsafe_allow_html=True,
                )
                st.caption(
                    f"Sharpness {qa['sharpness']} | "
                    f"Lighting Δ {qa['lighting_delta']} | "
                    f"CTA collision {qa['cta_collision']:.3f}"
                )
                if qa["issues"]:
                    st.warning(" • ".join(qa["issues"]))

                retry_cap = payload["budget_guardrail"]["max_retries"]
                retry_count = st.session_state["heal_retries"].get(index, 0)
                if not qa["passed"]:
                    if st.button("⚡ Targeted Auto-Heal", key=f"heal_{index}",
                                 disabled=retry_count >= retry_cap):
                        renderer = build_default_renderer()
                        healed_specs = shot_plan(cuts, payload["product_brief"])
                        healed = renderer.generate_keyframe(
                            healed_specs[index], index, cuts,
                            st.session_state["reference_path"],
                            pass_number=3,
                        )
                        healed_qa = VisualQAAuditor().audit(
                            healed, st.session_state["reference_path"]
                        )
                        st.session_state["shots"][index] = healed
                        st.session_state["qa_results"][index] = healed_qa
                        st.session_state["approved"][index] = healed_qa["passed"]
                        st.session_state["heal_retries"][index] = retry_count + 1
                        st.success("Shot auto-healed and re-audited.")

                approved = st.toggle(
                    "Approved for stitch",
                    value=st.session_state["approved"][index],
                    key=f"approval_{index}",
                )
                st.session_state["approved"][index] = approved

        st.divider()
        approved_paths = [
            path for index, path in enumerate(st.session_state["shots"])
            if st.session_state["approved"].get(index)
        ]
        all_approved = len(approved_paths) == len(st.session_state["shots"])
        c1, c2 = st.columns(2)
        with c1:
            if st.button("Stitch Approved Preview",
                         disabled=not all_approved):
                stitched = stitch_preview(approved_paths)
                if stitched:
                    st.session_state["stitched_path"] = str(stitched)
                    st.success(f"Created {stitched}")
                else:
                    st.error("MP4 stitch could not be initialized.")
        with c2:
            if st.session_state.get("stitched_path"):
                st.video(st.session_state["stitched_path"])

with tab_skill:
    st.subheader("Companion Domain Skill")
    skill_path = Path("skills/ad_director_qa/SKILL.md")
    if skill_path.exists():
        st.code(skill_path.read_text(encoding="utf-8"), language="markdown")
    else:
        st.error("skills/ad_director_qa/SKILL.md was not found.")
