---
name: trend_scout
description: Explain what native content works in a category / market (formats, hooks, benchmarks) and back it with exemplar creatives.
when_to_use: The advertiser asks what is trending, what works, or wants creative inspiration rather than a specific shortlist.
---
# Trend scouting

1. Call `analyze_trends` for the category (pass regions if the advertiser named a market).
2. Take the top 2 formats by average ad score and search for exemplars of each (one search per format, in parallel).
3. Rerank the exemplars, then submit. In the `summary`, explain the pattern first — which format and hook types win,
   with the benchmark numbers (avg ad score, completion rate) — then let the exemplars illustrate it.
