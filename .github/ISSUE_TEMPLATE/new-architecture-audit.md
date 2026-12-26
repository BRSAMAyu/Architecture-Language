---
name: New Architecture Audit
about: Propose auditing a new Post-Transformer or classical architecture using the 5-Question Checklist & zero-lookup extractor
title: "[Arch Audit] "
labels: ["architecture", "proposal"]
---

## Architecture Name & Primary Source
- Paper title / arXiv / repo URL:
- Publication date:

## Pre-Training 5-Question Checklist
1. **Information bottleneck / merge timing**: Where could distinctions be irreversibly lost before the query arrives?
2. **Fast/slow decoupling**: Do new params add active matrix FLOPs or low-access-exponent slow memory? Does fast state support selective erasure?
3. **Gradient coherence**: When routing/splitting updates, is it grounded in reproducible gradient conflict or only load balancing?
4. **Reachability & manifold stability**: At init (`step 0`), is the long-range Jacobian reachable (no fast-decay saddle) and spectral norm controlled?
5. **Scaling bill**: Does overhead grow with scale (`h1/h0`), and which axis (`W`, `T`, `D`, `K`) improves?

## Zero-Lookup Primitive Extraction (Optional)
Output of `graph_primitive_extractor_v2.py` (confirm `rename_max_abs_diff == 0.0`).
