"""Pricing, guardrails, and structured request configuration."""

import json

HARD_CAP_CREDITS = 1000

MODEL_PRICING = {
    "Studio Sample Renderer": {"cost": 0, "kind": "offline"},
    "Nano Banana 3": {"cost": 15, "kind": "image"},
    "FLUX 3.1 Image Fast": {"cost": 6, "kind": "image"},
    "Muse Video 2": {"cost": 160, "kind": "video"},
    "Boreal-H3": {"cost": 110, "kind": "video"},
    "Fish Audio S3 Pro": {"cost": 25, "kind": "voice"},
    "No Voiceover": {"cost": 0, "kind": "voice"},
}

QA_THRESHOLDS = {
    "min_label_confidence": 0.90,
    "min_sharpness": 45.0,
    "max_lighting_delta": 18.0,
    "max_cta_collision": 0.15,
    "top_safe_fraction": 0.08,
    "bottom_safe_fraction": 0.13,
    "side_safe_fraction": 0.06,
}

FAILURE_GUARDRAILS = {
    "Muse Video 2": (
        "Multi-reference packaging lock enabled. Static keyframes must pass "
        "before I2V animation."
    ),
    "Boreal-H3": (
        "Fast camera pans above 30 degrees may cause micro-label shimmer. "
        "Lock camera pan below 15 degrees per second."
    ),
}


def calculate_budget(cuts, image_model, video_model, voice_model, retries):
    """Calculate the complete plan and reserve the configured retry buffer."""
    llm_cost = 10
    base = llm_cost
    base += cuts * MODEL_PRICING[image_model]["cost"]
    base += cuts * MODEL_PRICING[video_model]["cost"]
    base += MODEL_PRICING[voice_model]["cost"]
    retry_reserve = retries * (
        MODEL_PRICING[image_model]["cost"]
        + MODEL_PRICING[video_model]["cost"]
    )
    total = base + retry_reserve
    return {
        "llm_planning": llm_cost,
        "base_render": base - llm_cost,
        "retry_reserve": retry_reserve,
        "max_retries": retries,
        "estimated_total": total,
        "hard_cap": HARD_CAP_CREDITS,
        "within_cap": total <= HARD_CAP_CREDITS,
    }


def build_payload(product_brief, cuts, image_model, video_model,
                  voice_model, retries, output_dir="samples"):
    """Build the stable, JSON-serializable pipeline payload."""
    budget = calculate_budget(cuts, image_model, video_model, voice_model, retries)
    return {
        "job_id": "ad_job_adgate_884",
        "product_brief": product_brief,
        "aspect_ratio": "9:16",
        "duration_seconds": "12-15",
        "cuts": cuts,
        "budget_guardrail": budget,
        "pipeline_nodes": {
            "planner": "ad-director-qa",
            "pass_1_keyframes": image_model,
            "reference_lock": "enabled",
            "pass_2_keyframes": image_model,
            "video_generator": video_model,
            "voiceover": voice_model,
            "output_dir": output_dir,
        },
        "qa_gate": QA_THRESHOLDS,
    }


def payload_json(payload):
    return json.dumps(payload, indent=2)

