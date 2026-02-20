# NeuroFlow
### Multimodal Cognitive Intelligence Infrastructure

> **One liner:** Real-time cognitive state detection that fuses smartwatch biometrics, computer vision, and semantic task understanding — then adapts your study environment using a cross-attention fusion architecture grounded in peer-reviewed research.

---

## The Problem (Why This Matters)

Students study for hours with zero visibility into whether their brain is actually absorbing information. They push through fatigue, fracture flow states, and have no feedback loop on their own cognition. Every productivity tool on the market tracks *content* — what you read, what you wrote, what you completed.

**Nothing tracks the human.**

Burnout, cognitive overload, and inefficient studying are not discipline problems. They are signal problems. The data exists inside every student's body — it's just never been captured, fused, and acted on in real time.

---

## Why This Wins (Judge's View)

This project hits every axis that separates top-3 from the field:

| Axis | Why NeuroFlow Scores High |
|---|---|
| **Creativity** | No existing paper adds semantic content understanding to biosignal fusion. That is our novel contribution. |
| **Research Depth** | Directly adapts PSFMMA (Li et al., 2025) — a published cross-attention fusion architecture for cognitive state recognition. Citable, defensible, real. |
| **Technical Scope** | 4 data sources, cross-attention ML, adaptive audio, real-time dashboard, embedding store. Variety AND complexity. |
| **Sponsor Integration** | Every sponsor has a structural role. None are bolted on. |
| **Demo** | Visceral. Judge sits down, system detects their state, audio adapts live. |
| **Commercial Potential** | B2B SaaS for universities, EdTech platforms, corporate L&D. Cognitive infrastructure, not a study timer. |

---

## Research Foundation

**Key Paper:** *"Learner's Cognitive State Recognition Based on Multimodal Physiological Signal Fusion"* — Li et al., Applied Intelligence, December 2024 (PSFMMA)

Their result: fusing EEG + EDA + PPG via multi-level cross-attention achieves **96.32% accuracy** in cognitive state classification — far exceeding any single-modality approach.

**What we borrow:** The cross-attention fusion architecture.

**What we innovate:** We replace clinical-grade sensors with consumer hardware, and we add a **third modality no paper has used** — semantic understanding of what the student is actually studying.

> A heart rate spike during a calculus problem set means something completely different than the same spike during a stretching break. No existing system understands this. Ours does.

This is the sentence judges will write down.

---

## Architecture

```
┌──────────────────────────────────────────────────────────────┐
│                        SENSING LAYER                          │
├────────────────────┬──────────────────┬───────────────────────┤
│   Presage SDK      │   Apple Watch    │   Gemini Vision       │
│   (Webcam)         │   (BLE Stream)   │   (Periodic Capture)  │
│                    │                  │                       │
│ • Heart Rate       │ • Heart Rate     │ • Subject Detection   │
│ • Breathing Rate   │ • HRV (RMSSD,    │   (math/reading/code) │
│ • Facial AUs       │   SDNN)          │ • Difficulty Estimate │
│ • Engagement       │ • Movement /     │ • Stuck Probability   │
│ • Stress Score     │   Fidget         │ • Time-on-Task        │
└────────┬───────────┴────────┬─────────┴─────────┬─────────────┘
         │                    │                   │
         ▼                    ▼                   ▼
┌──────────────────────────────────────────────────────────────┐
│               INGEST + STORAGE  (Vultr + Snowflake)           │
│                                                              │
│  🥉 Bronze  →  Raw append-only event streams                 │
│  🥈 Silver  →  Aligned, cleaned, quality-scored signals      │
│  🥇 Gold    →  30-second windowed feature vectors            │
│                                                              │
│  Vultr handles:  WebSocket relay, inference API, GPU compute  │
│  Snowflake handles:  Canonical store, SQL over physiology     │
└────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌──────────────────────────────────────────────────────────────┐
│              CROSS-ATTENTION FUSION ENGINE                    │
│          (Adapted from PSFMMA — Li et al., 2025)             │
│                                                              │
│  1. Per-Modality Encoders → 64-dim embedding each            │
│     • Presage → MLP encoder                                  │
│     • Watch   → MLP encoder                                  │
│     • Gemini  → projection layer                             │
│                                                              │
│  2. Cross-Modal Attention                                    │
│     • Presage attends to Watch                               │
│     • Watch attends to Presage                               │
│     • Gemini context gates physiological relevance           │
│       → High cognitive load context = amplify HR signal      │
│       → Light-reading context = suppress HR spike            │
│                                                              │
│  3. Output: Cognitive State + Confidence + Modality Weights  │
│     → Focus | Flow | Stress | Fatigue | Disengagement        │
└─────────────────────────────┬────────────────────────────────┘
                              │
                              ▼
┌──────────────────────────────────────────────────────────────┐
│               ADAPTIVE RESPONSE ENGINE                        │
├──────────────────────┬─────────────────────────────────────── ┤
│   ElevenLabs         │   Gemini Intelligence                  │
│   Audio Engine       │                                        │
│                      │ • Personalized intervention text       │
│ • State-aware        │ • Post-session cognitive analysis      │
│   soundscapes        │ • "You've been on derivatives for      │
│ • Voice coaching     │   30 min. Focus declining.             │
│ • Guided breathing   │   Try practice problems."              │
│                      │                                        │
│ FLOW PROTECTION:     │                                        │
│ If state == Flow →   │                                        │
│   suppress ALL       │                                        │
│   interventions.     │                                        │
│   Do not interrupt.  │                                        │
└──────────────────────┴────────────────────────────────────────┘
                              │
                              ▼
┌──────────────────────────────────────────────────────────────┐
│              PERSONALIZATION  (Actian VectorAI)               │
│                                                              │
│  Every 30s: cognitive state → embedding vector → stored      │
│                                                              │
│  Enables:                                                    │
│  • "Last time you had this exact profile during calc,        │
│     switching to practice problems added 18 min of focus."  │
│  • Cross-session pattern mining                              │
│  • Personal cognitive fingerprint over time                  │
└──────────────────────────────────────────────────────────────┘
```

---

## Sponsor Integration — Structural Roles

Every sponsor is load-bearing. None are cosmetic.

### Presage SDK — Primary Human Sensing Layer

Presage is not a face detection gimmick. It is the **primary biosignal encoder**.

- Heart rate, breathing rate, facial action units (AUs), engagement, stress
- Multi-feature vector fed directly into cross-attention fusion model
- **Cross-validated against Apple Watch HR** — if they agree within ±5 BPM, sensor pipeline is reliable. If they diverge, system flags data quality. This is scientific rigor, and judges notice it.

Why this wins Best Use of Presage: continuous deep integration with multi-feature extraction fed into ML architecture. Not surface-level usage.

---

### ElevenLabs — Adaptive Audio Intelligence

Not TTS. A cognitive intervention engine.

- State-aware soundscapes (Focus+Math → brown noise; Stress spike → guided breathing)
- Voice coaching generated dynamically: Gemini writes the text, ElevenLabs delivers it
- **Flow protection**: when engagement is high and stable, the system goes silent
- Smooth crossfades on state transitions — no jarring audio changes

> The best intervention is sometimes no intervention. Knowing when to be silent is the design decision that shows you understand the problem deeply.

---

### Gemini AI — Semantic Intelligence Layer

Used in two structural ways:

**1. Vision Context Extraction** (every 15–30 seconds)
```json
{
  "subject": "calculus",
  "difficulty": "high",
  "stuck": false,
  "time_on_current_topic_sec": 1200,
  "content_embedding": [...]
}
```

**2. Intervention Intelligence**
- Generates personalized coaching text conditioned on cognitive state + task context
- Post-session analysis and recommendations

This is our core novelty: physiological signal interpretation conditioned on semantic task understanding. No existing paper does this.

---

### Vultr — Infrastructure & Compute

Not just hosting. Production-grade deployment:

- Backend APIs + WebSocket relay for real-time BLE streams
- GPU instance for low-latency fusion inference
- Multi-user scaling
- Cloud-first architecture demonstrates infrastructure maturity

---

### Snowflake — Data Lake & Analytics Backbone

Medallion architecture for a real data product:

- **Bronze:** Raw multimodal event streams (append-only)
- **Silver:** Aligned, cleaned, quality-scored signals
- **Gold:** 30-second windowed feature vectors ready for inference

SQL over physiology + semantic context. Reproducible datasets. Analytics dashboards. Judges see a data engineering discipline that 90% of hackathon projects lack.

---

### Actian VectorAI — Cognitive Embedding Store

Every 30 seconds: `{timestamp, cognitive_state, context, modality_weights, intervention, outcome}` stored as a vector embedding.

Enables:
- Similarity search: *"Sessions where your profile looked like this"*
- Cross-session learning: *"Your focus peaks at 2pm for math, 10am for reading"*
- Personal cognitive fingerprint — the long-term moat

This is the infrastructure-level value. This is what makes NeuroFlow a platform, not a project.

---

### Sphinx — Reproducibility Layer

Auto-generated documentation for every dataset transformation step in the pipeline. API docs, feature schema docs, model experiment logs.

Framing for judges: *"We use Sphinx to ensure transparency and reproducibility of our multimodal cognitive data processing pipeline."* Novel application of documentation tooling to ML data engineering.

---

## ML Architecture (Implementation)

```python
import torch
import torch.nn as nn

class CrossModalAttention(nn.Module):
    """
    Adapted from PSFMMA multi-level attention (Li et al., 2025).
    Modified for Presage + Watch + Gemini triple fusion.
    """
    def __init__(self, d_model=64, n_heads=4):
        super().__init__()
        self.presage_to_watch = nn.MultiheadAttention(d_model, n_heads)
        self.watch_to_presage = nn.MultiheadAttention(d_model, n_heads)
        self.context_gate = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.Sigmoid()
        )
        self.classifier = nn.Sequential(
            nn.Linear(d_model * 3, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 5)  # Focus | Flow | Stress | Fatigue | Disengagement
        )

    def forward(self, presage_feat, watch_feat, context_feat):
        p2w, _ = self.presage_to_watch(presage_feat, watch_feat, watch_feat)
        w2p, _ = self.watch_to_presage(watch_feat, presage_feat, presage_feat)

        # Semantic context gates how much physiological signal matters
        gate = self.context_gate(context_feat)
        fused = (p2w + w2p) * gate

        combined = torch.cat([fused, presage_feat, context_feat], dim=-1)
        return self.classifier(combined)
```

**Why this beats threshold-based approaches:**

Most hackathon projects: `if heart_rate > 100: stressed = True`

This fails because HR=100 during calculus ≠ HR=100 during stretching. Single-signal approaches miss the cross-modal patterns that define real cognitive states. Cross-attention learns which signals matter most *in which contexts* — a capability no rule-based system can replicate.

---

## Feature Engineering

**Presage (per-frame):**
- Facial action unit vector (brow furrow, lip press, eye squeeze)
- Composite engagement score
- Breathing rate
- Camera-derived HR (cross-validation source)

**Apple Watch (30-second sliding windows):**
- Mean HR, HR standard deviation
- RMSSD (root mean square of successive differences)
- SDNN (standard deviation of NN intervals)
- Movement variance from accelerometer (fidget detection)

**Gemini Vision (every 15–30 seconds):**
- Subject category, difficulty, stuck probability, time-on-current-topic
- Semantic content embedding

---

## 36-Hour Execution Plan

| Person | Role | Hours 0–12 | Hours 12–24 | Hours 24–36 |
|---|---|---|---|---|
| **1** | Sensor Pipeline | BLE streaming, Presage SDK, unified feature vectors | Cross-validation logic, edge case handling | Integration testing, reliability |
| **2** | ML / Fusion Engine | CrossModalAttention module, feature extractors, training pipeline | Real-time inference integration, calibration | Model tuning, judge Q&A prep |
| **3** | Adaptive Response | ElevenLabs integration, Gemini Vision, decision engine | Full adaptive loop, flow protection, audio polish | Demo support, transitions |
| **4** | Frontend + Storage | Dashboard skeleton, Snowflake + VectorAI setup | Live state gauge, session timeline, post-session report | Video pitch, demo rehearsal |

---

## Risk Mitigation

| Risk | Mitigation |
|---|---|
| Fusion model doesn't train well | Weighted ensemble fallback. Still cite paper as architecture inspiration. |
| ElevenLabs too slow for real-time | Pre-generate audio library, select context-aware rather than generate live. |
| Gemini Vision rate limits | Capture every 30s. Content changes slowly — no UX impact. |
| Apple Watch disconnects | Graceful degradation: continue on Presage only, flag reduced confidence. |
| Running out of time | Cut post-session reports first. Core loop (sense → classify → respond) is MVP. |

---

## Prize Strategy

| Prize | Why We Win |
|---|---|
| **Healthcare 1st** | Real research foundation, real architecture, real clinical applicability |
| **Overall Top 3** | Strongest technical scope in the field |
| **Best Use of Presage** | Deep multi-feature fusion, not face detection |
| **Best Use of ElevenLabs** | Adaptive audio system with flow protection logic |
| **Best Use of Gemini** | Non-chatbot. Vision + semantic intelligence as a fusion modality |
| **Best Use of Actian VectorAI** | Cognitive embedding store with similarity search |
| **Best Use of Vultr** | GPU inference + WebSocket streaming + production deployment |

**7 prize tracks. Zero architectural compromise.**

---

## 2-Minute Pitch

**0:00–0:15 — The Hook**
*"Students study for hours with no idea if their brain is actually learning. NeuroFlow fixes that."*

**0:15–0:45 — The Solution** *(live demo running)*
*"NeuroFlow fuses your Apple Watch, your webcam, and AI understanding of what you're studying — to detect your cognitive state in real time and adapt your environment."*

**0:45–1:15 — The Science**
*"Our architecture adapts the cross-attention fusion approach from Li et al. 2025, which achieved 96% accuracy on cognitive state classification. We extend it with a novel third modality: semantic understanding of the task itself. Heart rate during calculus is not the same signal as heart rate during a stretch break. Our system knows the difference."*

**1:15–1:45 — The Response**
*"When stress spikes during a problem set, ElevenLabs generates guided breathing. When focus drops, the audio environment shifts. And when you hit flow — the system goes completely silent. Because sometimes the best intervention is no intervention."*

**1:45–2:00 — The Vision**
*"Every student deserves a personal cognitive coach. NeuroFlow makes it possible with a laptop and a smartwatch. This is the infrastructure layer for human performance."*

---

## What This Really Is

NeuroFlow is not a study app with biosignals bolted on.

It is a **multimodal cognitive intelligence infrastructure platform** — one that transforms unstructured physiological and semantic streams into structured embeddings, adaptive interventions, and compounding personal intelligence.

It senses you.
It understands your context.
It predicts your cognitive state.
It adapts your environment.
It learns you over time.

The research is real. The architecture is defensible. The demo is visceral. The sponsors are integrated, not sprinkled.

**Now go build it.**

---

*Hacklytics 2026 | Healthcare Track | 36 Hours*
