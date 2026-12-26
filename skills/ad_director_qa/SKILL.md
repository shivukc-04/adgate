---
name: ad-director-qa-gate
description: Enforce AdGate Studio credit, reference-lock, and visual QA rules
---

# AdGate Studio: Ad Director QA Gate

## Budget guardrails
- The hard credit cap is 1,000 credits for any campaign.
- First calculate the complete plan plus the configured retry reserve.
- Never dispatch a generation run that exceeds the cap.
- Keep the script within 12-15 seconds and use 3-4 vertical cuts.

## Two-pass reference locking
1. Generate a pass-one set of static 9:16 keyframes.
2. Generate or select one reference packshot and lock its product geometry,
   label direction, lighting temperature, and brand palette.
3. Re-render pass-two keyframes with that reference passed into the prompt
   or image-conditioning adapter.
4. Audit pass-two keyframes before any video or voice generation.

## OpenCV QA thresholds
- Reject label/product shots with label confidence below 90%.
- Reject frames below the configured Laplacian sharpness threshold.
- Reject lighting or color drift above 18 LAB-distance units.
- Reject CTA placement that intrudes on Reels/Shorts UI zones.
- Preserve 8% top, 13% bottom, and 6% per-side UI clearance.

## Healing loop
- Retry only the failed shot, not the entire campaign.
- Apply one targeted regeneration pass, then re-run the same CV audit.
- Stop after the configured retry cap.
- Never mark an unverified shot as stitch-ready.

