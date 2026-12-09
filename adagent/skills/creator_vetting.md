---
name: creator_vetting
description: Vet the creators behind candidate creatives — authenticity, engagement health, commercial saturation, audience fit.
when_to_use: The advertiser stresses authentic/native content, sets a follower range, or will use the shortlist for creator partnerships / boosting creators' organic posts.
---
# Creator vetting

1. Once you have candidates, call `get_creator_profile` for the creators behind the top candidates
   (batch up to 8 handles in ONE call — do not call it once per creator).
2. Drop a creator when ANY of these holds:
   - `authenticity < 0.6` — likely inflated or purchased followers;
   - `brand_deals_90d > 6` — over-commercialized; content stops feeling native and audiences fatigue;
   - `median_engagement` far below the tier benchmark below.
3. Engagement benchmark by tier, where engagement = (likes + 2·comments + 3·shares + 2·saves) / views:
   nano ≥ 0.08 · micro ≥ 0.07 · mid ≥ 0.06 · macro ≥ 0.05 · mega ≥ 0.04.
4. If the advertiser names a target audience (gender / age), check `audience` and prefer creators whose audience matches.
5. Never pass the dropped creatives to `rerank_candidates` or `submit_results`.
6. Mention the vetting outcome briefly in each result's reason, e.g. "authenticity 0.86, 2 brand deals / 90d".
