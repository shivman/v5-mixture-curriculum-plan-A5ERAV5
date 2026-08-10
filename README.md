# V5 Mixture & Curriculum Plan

**ERA V5 · Session 5** · Author: `shivman`  
**Scale assumed:** 2T pretrain tokens (Session 5 Mixture Composer supply-check).  
**Thesis:** the mixture is the model. Every share below is a hypothesis sized against inventory, protected by floors, and only trusted after a cheap proxy.

---

## 1. Locked capability budget (main pretrain)

| Lane | Share | Tokens @ 2T | Benchmarks this lane is meant to buy | Funding |
|------|------:|------------:|--------------------------------------|---------|
| General web | **34%** | 680B | MMLU | Funded |
| Code | **24%** | 480B | LiveCodeBench, Aider | Funded |
| Indic | **16%** | 320B | MILU, IndicGenBench | Funded |
| STEM / math | **12%** | 240B | AIME, GPQA (with reasoning) | Funded |
| Reasoning traces | **6%** | 120B | AIME, GPQA, HLE | Starved on purpose |
| Long-context | **6%** | 120B | long-eval | Starved on purpose |
| Agentic / tool-use | **2%** | 40B | SWE-bench, BFCL v3, GAIA, Terminal-Bench | Starved on purpose |

**Why these numbers (not wishful):**  
Web is largest because supply is largest (~4.5–4.8T) and world knowledge still needs a backbone. Code at 24% matches the coding+agentic mission without pretending agentic data exists at web scale. Indic at 16% sits **above** the 12% floor and **below** a fantasy 25% that verified native cannot fill. Reasoning / long-context / agentic stay small in the main run so their Tier-A mass can be spent in anneal, not diluted across 2T.

---

## 2. Indic provenance split (of the 16%)

| Tier | Share of Indic | Tokens @ 2T | Role |
|------|---------------:|------------:|------|
| **A · Verified native** | **40%** | 128B | Always prefer; HI/TA/TE/BN/MR news, books, curated |
| **B · Unverified crawl** | **25%** | 80B | Volume after quality gates; never alone |
| **C · Translated** | **20%** | 64B | Bridge when native is thin; watch translationese |
| **D · Synthetic** | **15%** | 48B | Fill remaining demand; never dominate |

**Supply honesty:** inventory Indic ≈ **276B** total; trusted non-synthetic ≈ **114B**, synthetic ≈ **162B**. Verified native alone **cannot** meet 320B demand. At 16% we accept **~1.16× repetition** on the Indic pool and keep synthetic capped at 15% of the Indic slice so the model does not become a translation/synth echo.

---

## 3. Inventory → lane (what actually fills each slot)

| Lane | Primary sets (Session 5 inventory) | Supply | How the share is reached |
|------|-------------------------------------|--------|---------------------------|
| Web | FineWeb / FineWeb-Edu-class, DCLM-style web | ~4.5T+ | Unique tokens; Session 4 cleaning continues here |
| Code | The Stack v2 (~900B), D3 Code (~199B), CommitPack (~4B) | **1.1T** | Unique; covered at 480B demand |
| Indic | Sangraha + verified native / crawl / translate / synth tiers | **276B** | Repeat ~1.16×; synth ≤15% of Indic |
| STEM | DCLM STEM + math corpora in inventory | **~250B** | Covered at 240B |
| Reasoning | Math/code/general traces binned LOW→ULTRA | **~85B** | Repeat ~1.41×; hold HIGH/ULTRA for anneal |
| Long-context | Long docs / books / multi-doc packs | **~100B** | Repeat ~1.2× |
| Agentic | ToolBench, Glaive FC v2, ToolACE, xLAM/APIGen, NexusRaven, SWE-smith, Hermes FC, OpenHands | **~0.63B** | **Must synthesize** ~39B of the 40B demand |

Agentic is the binding constraint at 2T. A plan that quietly assigns 8–10% agentic without a synth factory is wishful accounting.

---

## 4. Protected always-on floor

Selector / OPUS **may not cross**:

| Floor | Value | Why |
|-------|------:|-----|
| Indic | **≥ 12%** | English-heavy selectors starve Indic; V4 lesson |
| Agentic | **≥ 2%** | Trajectories look “log-like”; OPUS drops them |

**Reconciliation with prior work:** V4 pinned Always-On at **8%**. Session 3 plan used Always-ON **10%**. V5 makes the floor **explicit in the mixture**: Indic 12% + Agentic 2% (= **14%** hard protection), with reasoning also treated as protected from total starvation during OPUS (extend Always-On spirit; main-run share stays 6%). Floors are a guarantee, not a large share — long-tail capability is a decision, not a residue.

---

## 5. Anneal reserve (cooldown)

| Item | Commit |
|------|--------|
| Stage budget | Pretrain **~95%** · Mid-train / Anneal **~2%** · SFT / Reasoning / Pref each **&lt;1%** |
| Reserve held back at composition | **40B tokens** (2% of 2T) |
| What is reserved | Best **Tier-A Indic**, **long agentic trajectories**, **HIGH/ULTRA reasoning** |
| Anneal batch mix (hypothesis) | Web **10%** · Code **25%** · Indic **20%** (Tier-A heavy) · STEM **10%** · Reasoning **15%** · Long-context **10%** · Agentic **10%** |

Web collapses in anneal; scarce lanes get concentrated exposure at low LR. Reserve is decided **now**, not scavenged at the end.

---

## 6. Curriculum: stages, difficulty, reasoning length

### Stages (order matters)

`Seed → General → Reasoning → Long-context → Anneal`

Early: web-heavy language base (web starts ~50–55%, thins later).  
Mid: code + STEM + reasoning climb.  
Late: long-context stretch.  
Final: anneal spends the reserve.  
**No hard cut** at seams — blend (~60/40 for ~3B tokens) so grad-norm stays &lt; ~3× spike (V4 Hindi/frozen-embed failure mode).

### Difficulty bands (B0–B5) — one real example each

| Band | Example |
|------|---------|
| **B0 Nursery** | “राम स्कूल जाता है।” / “The cat sat on the mat.” |
| **B1 Grade-school** | Word problem: 3 buses × 40 seats; how many seats? |
| **B2 High-school** | Factor quadratic / explain photosynthesis for board exam |
| **B3 Undergraduate** | Derive softmax cross-entropy gradient sketch |
| **B4 Graduate** | Sketch attention complexity tradeoffs for long sequences |
| **B5 Research / PhD** | Critique a mixture ablation; propose a follow-up experiment |

Bands overlap at edges (diffuse B1↔B2); sudden band jumps caused V4 loss spikes.

### Reasoning-length bands — same problem, four traces

**Problem:** How many integers in 1…1000 are divisible by 3 or 5? **Answer: 467.**

| Band | Style | Illustrative length |
|------|--------|---------------------|
| **LOW** | Near-direct inclusion-exclusion | ~37 tok |
| **MEDIUM** | A few explicit steps | ~100–300 tok |
| **HIGH** | Derive + check edge cases | ~500–2k tok |
| **ULTRA** | Deliberate explore + verify | multi-k tok |

Ultra on easy problems wastes budget; tag effort and schedule length with difficulty.

---

## 7. Proxy protocol (testable hypothesis)

### H1
At matched token budget, **v5_main** (floors on) beats **naive_web** (Indic 5%, Agentic 0.5%) on held-out Indic and agentic probes, without harming code (&gt;10% PPL regression).

### Full proxy (what we commit to before trusting 2T)
| Scale | Tokens | Arms | Confirm if |
|------:|-------:|------|------------|
| **1B** params | 20B | v5_main vs naive_web | Indic PPL ↓ ≥8%; BFCL-mini ↑ ≥8% rel; code pass@1 not down &gt;2 pp |
| **3B** params | 20B | same | Same direction as 1B |
| Stability | — | seam blends | grad-norm spike &lt; 3× |

Promote shares to full scale only if **both** 1B and 3B agree.

### Micro-proxy already run (method rehearsal)

Uses the **shared ERAv5 root venv** (not a per-assignment env):

```bash
# from ERAv5 master folder
cd /path/to/ERAv5
source .venv/bin/activate   # or: .venv/bin/python …
python Assignment_5/session5_mixture_curriculum/proxy/run_proxy.py
# → Assignment_5/session5_mixture_curriculum/out/proxy_results.json
```

Tiny transformer, 80k synthetic lane-tagged tokens/arm, 800 steps, CPU. **Not** a 1B/3B substitute — it validates the measurement design.

| Arm | Indic PPL ↓ | Agentic PPL ↓ | Code PPL ratio (v5/naive) | H1 (all thresholds) |
|-----|------------:|--------------:|--------------------------:|---------------------|
| v5_main vs naive_web | **5.1%** | **16.0%** | **0.95** (code unharmed) | **Not fully confirmed** |

**Reading:** Agentic floor clears the bar; Indic is a **borderline miss** at micro scale (5.1% vs 8% threshold); code is fine. That is the point of a proxy — do **not** promote the Indic share on vibes; escalate to the real **1B/3B** protocol before trusting 2T. See `out/proxy_results.json`.

---

## 8. Cleaning continues (starved slots first)

Session 4 delivered FineWeb-Edu cleanup (~12.4M kept tokens, 8 stages / 36 strategies) as web-lane practice. Cumulative cleaning priority for V5:

1. **Agentic synth + real** — quality, schema validity, loss-mask on tool observations  
2. **Indic Tier A/B** — script-aware normalize, PII, dedup, decontam (Always-ON continuity)  
3. **Reasoning / long-context** — length tags, band labels, leak checks vs AIME/MILU  
4. Web/code — maintain gates; do not spend all cleaners on the abundant lanes

A mixture is only as trustworthy as the cleaned tokens behind it.

---

## 9. Reviewer one-pager

| Decision | Number | Evidence |
|----------|--------|----------|
| Main mix | 34/24/16/12/6/6/2 | Composer preset + mission + supply |
| Indic tiers | 40/25/20/15 | Verified scarcity (114B trusted) |
| Floors | Indic ≥12%, Agentic ≥2% | OPUS starvation lesson |
| Anneal reserve | 2% / 40B @ 2T | Stage budget; Tier-A holdback |
| Binding constraint | Agentic must synthesize | 40B demand vs 0.63B supply |
| Proxy | Agentic lift confirmed; Indic borderline → escalate to 1B/3B | `out/proxy_results.json` |

**Claim:** this plan is specific enough to defend, honest about synthesis/repetition, and written so a cheap experiment can kill it.
