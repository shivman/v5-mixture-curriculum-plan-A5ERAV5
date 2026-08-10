#!/usr/bin/env python3
"""
V5 mixture micro-proxy (method rehearsal for the 1B / 3B protocol).

Hypothesis H1
  At equal token budget, the V5 main mix (floors on) beats a naive web-heavy
  mix on held-out Indic + agentic probes, without collapsing code.

What this script is
  A cheap stand-in: lane-tagged synthetic docs + tiny next-token model.
  It is NOT a 1B/3B train. It tests whether the *measurement design* can
  confirm or refute a mixture before full scale.

Confirm H1 if:
  (indic_ppl_naive - indic_ppl_v5) / indic_ppl_naive >= 0.08
  AND (agentic_ppl_naive - agentic_ppl_v5) / agentic_ppl_naive >= 0.08
  AND code_ppl_v5 <= code_ppl_naive * 1.10
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "out"
SEED = 42


def stable_seed(name: str) -> int:
    """Deterministic seed offset (do not use built-in hash — it is randomized per process)."""
    digest = hashlib.md5(name.encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % 10_000

# Inventory-scale supply (Session 5 composer), tokens
SUPPLY = {
    "web": 4.5e12,
    "code": 1.1e12,
    "indic": 276e9,
    "stem": 250e9,
    "reasoning": 85.1e9,
    "longctx": 100e9,
    "agentic": 0.627e9,
}

MIXTURES = {
    "v5_main": {
        "web": 0.34,
        "code": 0.24,
        "indic": 0.16,
        "stem": 0.12,
        "reasoning": 0.06,
        "longctx": 0.06,
        "agentic": 0.02,
    },
    "naive_web": {
        "web": 0.70,
        "code": 0.15,
        "indic": 0.05,  # below floor — wishful / OPUS-starved
        "stem": 0.06,
        "reasoning": 0.02,
        "longctx": 0.015,
        "agentic": 0.005,  # below floor
    },
    "no_floor": {
        "web": 0.50,
        "code": 0.28,
        "indic": 0.08,  # below Indic floor 12%
        "stem": 0.10,
        "reasoning": 0.03,
        "longctx": 0.01,
        "agentic": 0.00,  # floor violation
    },
}

FLOORS = {"indic": 0.12, "agentic": 0.02}

# Distinctive lane vocab so under-exposure is measurable
LANE_WORDS = {
    "web": "news world city people government market culture history science report".split(),
    "code": "def class return import async await function const let compile debug".split(),
    "indic": "भारत हिंदी तेलुगु தமிழ் বাংলা मराठी भाषा शिक्षा संविधान दिल्ली".split(),
    "stem": "theorem proof integral matrix derivative equation molecule velocity quantum entropy".split(),
    "reasoning": "therefore because step check verify deduce conclude assume imply contradict".split(),
    "longctx": "chapter earlier previously section context earlierpage continue remember earlierchapter".split(),
    "agentic": "tool call schema action observe recover plan browser terminal api result".split(),
}


def supply_check(mix: dict[str, float], budget_tokens: float = 2e12) -> list[dict]:
    rows = []
    for lane, share in mix.items():
        demand = budget_tokens * share
        supply = SUPPLY[lane]
        if demand <= supply:
            status = "covered"
            repeats = 1.0
            must_synth = 0.0
        else:
            # agentic: inventory too thin → synthesize the gap
            if lane == "agentic":
                status = "must_synthesize"
                repeats = supply / demand if demand else 0.0
                must_synth = demand - supply
            else:
                status = "needs_repetition"
                repeats = demand / supply
                must_synth = 0.0
        rows.append(
            {
                "lane": lane,
                "share": share,
                "demand_B": round(demand / 1e9, 1),
                "supply_B": round(supply / 1e9, 2),
                "status": status,
                "epochs_if_unique_cap": round(repeats, 2),
                "synth_gap_B": round(must_synth / 1e9, 2),
            }
        )
    return rows


def floor_ok(mix: dict[str, float]) -> dict[str, bool]:
    return {k: mix.get(k, 0.0) >= v for k, v in FLOORS.items()}


def make_doc(lane: str, n_tokens: int, rng: random.Random) -> str:
    words = LANE_WORDS[lane]
    # slight leakage so model must learn rates, not pure keywords
    filler = LANE_WORDS["web"][:4]
    pool = words * 3 + filler
    return " ".join(rng.choice(pool) for _ in range(n_tokens))


def build_corpus(mix: dict[str, float], total_tokens: int, rng: random.Random) -> list[tuple[str, str]]:
    docs: list[tuple[str, str]] = []
    for lane, share in mix.items():
        n = max(1, int(total_tokens * share))
        # many short docs; agentic/indic stay scarce in naive mixes by share
        chunk = 32
        made = 0
        while made < n:
            take = min(chunk, n - made)
            docs.append((lane, make_doc(lane, take, rng)))
            made += take
    rng.shuffle(docs)
    return docs


def build_probes(rng: random.Random, tokens_per_lane: int = 800) -> dict[str, str]:
    return {lane: make_doc(lane, tokens_per_lane, rng) for lane in LANE_WORDS}


class TinyLM(nn.Module):
    def __init__(self, vocab: int, dim: int = 64, layers: int = 2):
        super().__init__()
        self.emb = nn.Embedding(vocab, dim)
        self.blocks = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    d_model=dim,
                    nhead=4,
                    dim_feedforward=128,
                    batch_first=True,
                    dropout=0.0,
                    activation="gelu",
                )
                for _ in range(layers)
            ]
        )
        self.ln = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, vocab, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.emb(x)
        for blk in self.blocks:
            h = blk(h)
        return self.head(self.ln(h))


def encode(text: str, stoi: dict[str, int]) -> list[int]:
    return [stoi.get(w, stoi["<unk>"]) for w in text.split()]


@dataclass
class TrainCfg:
    steps: int = 800
    seq: int = 32
    batch: int = 32
    lr: float = 3e-3


def train_and_eval(
    mix_name: str,
    mix: dict[str, float],
    train_tokens: int,
    probes: dict[str, str],
    device: torch.device,
    cfg: TrainCfg,
) -> dict:
    rng = random.Random(SEED + stable_seed(mix_name))
    docs = build_corpus(mix, train_tokens, rng)
    words = sorted({w for _, d in docs for w in d.split()} | {"<unk>"})
    stoi = {w: i for i, w in enumerate(words)}
    vocab = len(stoi)

    # flatten stream
    stream: list[int] = []
    for _, d in docs:
        stream.extend(encode(d, stoi))
    if len(stream) < cfg.seq + 2:
        raise RuntimeError("stream too short")

    model = TinyLM(vocab).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr)
    model.train()
    t0 = time.time()
    for step in range(cfg.steps):
        xb, yb = [], []
        for _ in range(cfg.batch):
            i = rng.randrange(0, len(stream) - cfg.seq - 1)
            xb.append(stream[i : i + cfg.seq])
            yb.append(stream[i + 1 : i + cfg.seq + 1])
        x = torch.tensor(xb, device=device)
        y = torch.tensor(yb, device=device)
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, vocab), y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    train_sec = round(time.time() - t0, 2)

    model.eval()
    ppls = {}
    with torch.no_grad():
        for lane, text in probes.items():
            ids = encode(text, stoi)
            if len(ids) < cfg.seq + 1:
                continue
            losses = []
            for i in range(0, len(ids) - cfg.seq - 1, cfg.seq):
                x = torch.tensor([ids[i : i + cfg.seq]], device=device)
                y = torch.tensor([ids[i + 1 : i + cfg.seq + 1]], device=device)
                logits = model(x)
                losses.append(F.cross_entropy(logits.reshape(-1, vocab), y.reshape(-1)).item())
            mean_nll = sum(losses) / max(1, len(losses))
            ppls[lane] = round(math.exp(min(mean_nll, 20.0)), 3)

    return {
        "mixture": mix_name,
        "shares": mix,
        "floors_ok": floor_ok(mix),
        "train_tokens": train_tokens,
        "steps": cfg.steps,
        "train_sec": train_sec,
        "final_train_loss": round(float(loss.item()), 4),
        "heldout_ppl": ppls,
        "supply_check_2T": supply_check(mix),
    }


def decide_h1(v5: dict, naive: dict) -> dict:
    ip = naive["heldout_ppl"]["indic"]
    ap = naive["heldout_ppl"]["agentic"]
    cp = naive["heldout_ppl"]["code"]
    iv = v5["heldout_ppl"]["indic"]
    av = v5["heldout_ppl"]["agentic"]
    cv = v5["heldout_ppl"]["code"]
    indic_lift = (ip - iv) / ip
    agentic_lift = (ap - av) / ap
    code_ok = cv <= cp * 1.10
    confirmed = indic_lift >= 0.08 and agentic_lift >= 0.08 and code_ok
    return {
        "hypothesis": "H1",
        "confirmed": confirmed,
        "indic_ppl_relative_drop": round(indic_lift, 4),
        "agentic_ppl_relative_drop": round(agentic_lift, 4),
        "code_ppl_ratio_v5_over_naive": round(cv / cp, 4),
        "thresholds": {
            "indic_drop_min": 0.08,
            "agentic_drop_min": 0.08,
            "code_ppl_ratio_max": 1.10,
        },
        "interpretation": (
            "V5 floors protect Indic+agentic exposure; naive web-heavy starves them."
            if confirmed
            else "Micro-proxy did not clear thresholds — revisit shares or train longer before trusting at 1B/3B."
        ),
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu")
    random.seed(SEED)
    torch.manual_seed(SEED)
    rng = random.Random(SEED)
    probes = build_probes(rng)

    # ~80k synthetic tokens — cheap rehearsal of the 1B/3B protocol
    train_tokens = 80_000
    cfg = TrainCfg()
    results = {}
    for name, mix in MIXTURES.items():
        results[name] = train_and_eval(name, mix, train_tokens, probes, device, cfg)

    decision = decide_h1(results["v5_main"], results["naive_web"])

    # Indic provenance absolute tokens @ 2T × 16%
    indic_budget = 2e12 * 0.16
    indic_tiers = {
        "A_verified_native": 0.40,
        "B_unverified_crawl": 0.25,
        "C_translated": 0.20,
        "D_synthetic": 0.15,
    }
    indic_abs = {
        k: {"share_of_indic": v, "tokens_B_at_2T": round(indic_budget * v / 1e9, 1)}
        for k, v in indic_tiers.items()
    }

    payload = {
        "title": "V5 mixture micro-proxy",
        "role": "method rehearsal for 1B/3B protocol — not a substitute for full proxy trains",
        "seed": SEED,
        "device": str(device),
        "train_tokens_per_mix": train_tokens,
        "protected_floors": FLOORS,
        "indic_tiers_absolute_at_2T": indic_abs,
        "anneal_reserve": {
            "fraction_of_total_budget": 0.02,
            "tokens_at_2T_B": 40.0,
            "held_back": ["Tier-A Indic", "long agentic trajectories", "long reasoning (HIGH/ULTRA)"],
        },
        "mixtures": results,
        "h1_decision": decision,
        "full_scale_protocol": {
            "scales": ["1B params", "3B params"],
            "tokens_each": "20B matched budget",
            "arms": ["v5_main", "naive_web"],
            "confirm_metrics": {
                "indic": "MILU / IndicGenBench proxy + Hindi held-out PPL",
                "agentic": "BFCL-mini tool-call accuracy",
                "code": "HumanEval-lite / LiveCodeBench-lite pass@1",
                "stability": "grad-norm spike < 3× at mixture seams",
            },
            "promote_to_full_scale_if": "H1 holds at both 1B and 3B with same direction",
        },
    }
    out_path = OUT / "proxy_results.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({"wrote": str(out_path), "h1": decision}, indent=2))


if __name__ == "__main__":
    main()
