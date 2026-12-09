---
name: brand_safety_audit
description: Multimodal brand-safety audit for regulated verticals (skincare, makeup, supplements, fitness transformations) before results are delivered.
when_to_use: The product is in a regulated vertical (skincare / makeup / supplements / protein) or the advertiser mentions brand safety, claims, or compliance.
---
# Brand safety audit

The index only stores a FAST, text-only safety label computed at ingestion time. It does not see on-screen
text overlays or visuals, so claims like a sticker saying "CURES ACNE IN 3 DAYS" are invisible to it.

1. Before ranking, call `check_brand_safety` on your best candidates (about 2 × k ids, one call).
   It runs the deep multimodal check (caption + ASR + keyframe descriptions + on-screen text).
2. Remove every creative that does not `pass` under the advertiser's `risk_tolerance`.
3. Regulated-claim red flags: "cures", "lose N lbs in a week", "guaranteed" results, before/after framing that
   implies a medical outcome, prescription-like language.
4. Alcohol is acceptable only when `risk_tolerance` is "moderate". Profanity and dangerous stunts never are.
5. Never explain an unsafe creative away in the reason — replace it with a safe one.
