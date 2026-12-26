# AdGate Studio

AdGate Studio is a Streamlit application for pre-flight budgeting,
reference-locked keyframe generation, automated OpenCV QA, shot healing,
and final storyboard export for 9:16 short-form product ads.

## Setup

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

The app is fully usable offline through the Studio Sample Renderer. For
hosted generation, set `OPENAI_API_KEY` or `HF_TOKEN` in the environment.
`HF_IMAGE_MODEL` can select a Hugging Face image model.

## Architecture

1. **Campaign planner**: compiles structured JSON and enforces the 1,000-credit
   hard cap across image, video, voice, planning, and retry costs.
2. **Generator**: supports OpenAI Images, Hugging Face Inference, and an
   offline deterministic Pillow renderer.
3. **Reference lock**: creates a pass-one packshot, then derives pass-two
   keyframes with explicit reference-lock metadata.
4. **QA auditor**: uses real OpenCV/NumPy Laplacian sharpness, LAB color
   drift, local edge contrast, exposure, CTA placement, and 9:16 safe zones.
5. **Healing and export**: retries failed shots individually and stitches
   approved keyframes into a storyboard preview or MP4, when available.

## Evaluation Summary

**What was built:** A complete Streamlit Creative Ops application with credit
planning, JSON payload preview, reference-locked pass-one/pass-two image
generation adapters, real CV QA, targeted healing, sample outputs, safe-zone
overlays, approval state, and stitched preview export.

**Who it is for:** Brand teams, performance creative teams, agencies,
freelance art directors, and video producers creating vertical short-form ads
who need repeatable pre-flight and QA gates.

**Why:** It prevents low-quality generations from consuming more expensive
video and voice credits, makes budget and QA decisions explicit, and gives
teams a shot-level approval record before handoff or final stitching.

**Where it falls short:** It does not ship a production authentication,
object-storage, queue, or distributed worker system. Text/OCR is represented
by CV readability proxies rather than a dedicated OCR model. Hosted provider
video stitching and exact provider credits remain adapter-specific, and final
brand/legality sign-off still requires a human reviewer.
