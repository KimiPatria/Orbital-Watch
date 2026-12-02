"""Generate the tiny PI-GAT artifact the backend parity test runs against.

`backend/tests/test_pigat_nn.py` must check the numpy forward against torch
without importing torch, so the comparison target is committed: a d=8,
2-head network with random weights, exported through the *same*
`export_artifact_json` the trainer uses, golden vectors included. Feature
names are placeholders -- the fixture tests the network, not the features.

Deterministic: rerunning reproduces the file byte for byte on the same torch
build (seeded init). Regenerate only when the forward pass itself changes.

Usage:  backend/.venv/Scripts/python.exe training/make_pigat_fixture.py
"""
from __future__ import annotations

import json

import _common
import torch

import pigat_model as pm

OUT = _common.BACKEND / "tests" / "fixtures" / "pigat_tiny.json"
NODE = [f"tiny_node_{i}" for i in range(5)]
EDGE = [f"tiny_edge_{i}" for i in range(4)]
PHYS = ["n_rad_day", "sma_km", "inc_rad", "ecc", "h_mean_km", "a_drag_kmday2",
        "drag_valid", "T_now_K", "T_fit_K", "regime"]


def build() -> dict:
    torch.manual_seed(1234)
    cfg = pm.PigatConfig(f_node=len(NODE), f_edge=len(EDGE), d=8, heads=2, d_edge=4,
                         d_drag=4, mu_scale_km=[0.3, 4.0, 0.2],
                         log_sigma_bias=[-1.0, 1.5, -1.5])
    model = pm.PigatModel(cfg)
    with torch.no_grad():
        # Default init at d=8 gives near-zero correlations; perturb so every
        # branch (correlated C, tanh-bounded p, dT) is exercised.
        for p in model.parameters():
            p.add_(0.5 * torch.randn_like(p))
    art = pm.export_artifact_json(
        model.eval(), cfg,
        {"node_features": NODE, "edge_features": EDGE, "query_physics": PHYS},
        extra={"notes": "test fixture: random weights, not a trained model"},
    )
    return art


def main() -> None:
    art = build()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(art, f, separators=(",", ":"))
        f.write("\n")
    print(f"wrote {OUT} ({OUT.stat().st_size} bytes, {art['n_params']} params)")


if __name__ == "__main__":
    main()
