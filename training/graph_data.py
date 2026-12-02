"""Loader for data/training/graph_dataset.npz (built by build_graph_dataset.py).

Numpy only, so the trainer decides when tensors and devices enter. The file
stores every snapshot concatenated with pointer arrays; this unpacks it into
one `Snapshot` per day with local (0-based, per-snapshot) edge indices:

    ctx_ei    [2, Ec]   row0 = source context index, row1 = target context index
    q_ei      [2, Eq]   row0 = source context index, row1 = target query index
    q_conj_ei [2, Ecj]  same layout, conjunction edges (ablation arm only)

Shell and conjunction edges are kept apart so the trainer toggles the ablation
by choosing which arrays to feed; never mix them silently.

`v2_split_masks` replicates train_uncertainty.py's object-level split exactly
(design 1.2), so the PI-GAT test split is v2's test split row for row; the
validation set for early stopping is carved out of the *fit* objects only.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np

import _common  # noqa: F401  (puts backend/ on sys.path)


@dataclass
class Snapshot:
    day: int                      # unix days, 00:00 UTC of the snapshot
    ctx_x: np.ndarray             # [Nc, F] float32
    ctx_ei: np.ndarray            # [2, Ec] int64
    ctx_ea: np.ndarray            # [Ec, Fe] float32
    ctx_norad: np.ndarray         # [Nc]
    ctx_epoch: np.ndarray         # [Nc] unix days, all < day
    q_x: np.ndarray               # [Nq, F] float32
    q_ei: np.ndarray              # [2, Eq] int64
    q_ea: np.ndarray              # [Eq, Fe] float32
    q_conj_ei: np.ndarray         # [2, Ecj] int64
    q_conj_ea: np.ndarray         # [Ecj, Fe] float32
    q_tau: np.ndarray             # [Nq] days (epoch_ref - epoch_old)
    q_y: np.ndarray               # [Nq, 3] signed RSW error, km (pred - ref)
    q_phys: np.ndarray            # [Nq, P] QUERY_PHYSICS
    q_row: np.ndarray             # [Nq] row index into error_dataset.csv order
    q_norad: np.ndarray           # [Nq]
    q_type: np.ndarray            # [Nq] str: PAY / DEB / R/B / UNK
    q_regime: np.ndarray          # [Nq] str: UNCERTAINTY_REGIMES name (v2's binning)
    q_manv: np.ndarray            # [Nq] maneuver score as in the CSV (3 dp)
    q_epoch_old: np.ndarray       # [Nq] unix days
    q_epoch_ref: np.ndarray       # [Nq] unix days
    q_old_index: np.ndarray       # [Nq] index of the old TLE in its object's series
    weather: dict = field(default_factory=dict)  # day D and the terms used

    @property
    def n_ctx(self) -> int:
        return len(self.ctx_x)

    @property
    def n_query(self) -> int:
        return len(self.q_x)


class GraphDataset(list):
    """A list of `Snapshot`s, plus `.meta` (feature lists, build parameters,
    stats, timings) and `.n_rows` (pair rows in the CSV)."""

    meta: dict
    n_rows: int


def _sl(arr, ptr, s):
    return arr[ptr[s]:ptr[s + 1]]


def load_graph_dataset(path=None, check_features: bool = True) -> GraphDataset:
    path = path or (_common.TRAINING_DATA_DIR / "graph_dataset.npz")
    z = np.load(path, allow_pickle=False)
    meta = json.loads(str(z["meta_json"]))
    if check_features:
        from app.ml import pigat_features as pf
        for key, ref in (("node_features", pf.NODE_FEATURES),
                         ("edge_features", pf.EDGE_FEATURES),
                         ("query_physics", pf.QUERY_PHYSICS)):
            if meta[key] != ref:
                raise ValueError(f"{key} in {path} does not match pigat_features - rebuild")
    types = np.array(meta["type_names"])
    regimes = np.array(meta["regime_names"])
    wx_fields = meta["snap_weather_fields"]
    a = {k: z[k] for k in z.files if k != "meta_json"}
    cp, cep, qp, qep, qcp = (a[k] for k in ("ctx_ptr", "ctx_e_ptr", "q_ptr", "q_e_ptr",
                                             "q_cj_ptr"))
    ds = GraphDataset()
    for s, day in enumerate(a["snap_day"]):
        ds.append(Snapshot(
            day=int(day),
            ctx_x=_sl(a["ctx_x"], cp, s),
            ctx_ei=a["ctx_ei"][:, cep[s]:cep[s + 1]].astype(np.int64),
            ctx_ea=_sl(a["ctx_ea"], cep, s),
            ctx_norad=_sl(a["ctx_norad"], cp, s),
            ctx_epoch=_sl(a["ctx_epoch"], cp, s),
            q_x=_sl(a["q_x"], qp, s),
            q_ei=a["q_ei"][:, qep[s]:qep[s + 1]].astype(np.int64),
            q_ea=_sl(a["q_ea"], qep, s),
            q_conj_ei=a["q_conj_ei"][:, qcp[s]:qcp[s + 1]].astype(np.int64),
            q_conj_ea=_sl(a["q_conj_ea"], qcp, s),
            q_tau=_sl(a["q_tau"], qp, s),
            q_y=_sl(a["q_y"], qp, s),
            q_phys=_sl(a["q_phys"], qp, s),
            q_row=_sl(a["q_row"], qp, s),
            q_norad=_sl(a["q_norad"], qp, s),
            q_type=types[_sl(a["q_type"], qp, s)],
            q_regime=regimes[_sl(a["q_regime"], qp, s)],
            q_manv=_sl(a["q_manv"], qp, s),
            q_epoch_old=_sl(a["q_epoch_old"], qp, s),
            q_epoch_ref=_sl(a["q_epoch_ref"], qp, s),
            q_old_index=_sl(a["q_old_index"], qp, s),
            weather=dict(zip(wx_fields, a["snap_wx"][s].tolist())),
        ))
    ds.meta = meta
    ds.n_rows = int(meta["stats"]["rows"])
    return ds


def row_arrays(ds: GraphDataset) -> dict:
    """Per-row arrays in CSV row order (norad, manv, type, regime), for splits
    and for joining against v2 predictions."""
    n = ds.n_rows
    out = {"norad": np.zeros(n, np.int64), "manv": np.zeros(n), "seen": np.zeros(n, bool),
           "type": np.empty(n, object), "regime": np.empty(n, object)}
    for s in ds:
        out["norad"][s.q_row] = s.q_norad
        out["manv"][s.q_row] = s.q_manv
        out["type"][s.q_row] = s.q_type
        out["regime"][s.q_row] = s.q_regime
        out["seen"][s.q_row] = True
    if not out["seen"].all():
        raise ValueError("dataset does not cover every CSV row (built with --max-snapshots?)")
    return out


def v2_split_masks(norad: np.ndarray, manv: np.ndarray, threshold: float | None = None,
                   val_fraction: float = 0.15) -> dict:
    """fit / val / cal / test boolean masks over pair rows (CSV order).

    Replicates train_uncertainty.py: keep = manv < threshold;
    rng = default_rng(42); uniq = unique(ids[keep]); rng.shuffle(uniq); first
    60% of objects fit, next 20% calibrate, rest test. Then validation =
    `val_fraction` of the fit objects: default_rng(7).shuffle(sorted fit ids),
    first int(val_fraction * n_fit) objects. `fit` excludes `val`. Rows that
    fail the maneuver screen are in no split.
    """
    if threshold is None:
        from app.ml.artifacts import load_anomaly_artifact
        threshold = float(load_anomaly_artifact()["threshold"])
    norad = np.asarray(norad)
    keep = np.asarray(manv) < threshold
    rng = np.random.default_rng(42)
    uniq = np.unique(norad[keep])
    rng.shuffle(uniq)
    n_obj = len(uniq)
    fit_ids = np.sort(uniq[: int(0.6 * n_obj)])
    cal_ids = uniq[int(0.6 * n_obj): int(0.8 * n_obj)]
    rng7 = np.random.default_rng(7)
    shuffled = fit_ids.copy()
    rng7.shuffle(shuffled)
    val_ids = shuffled[: int(val_fraction * len(fit_ids))]
    m_fit_all = keep & np.isin(norad, fit_ids)
    m_cal = keep & np.isin(norad, cal_ids)
    m_test = keep & ~(m_fit_all | m_cal)
    m_val = m_fit_all & np.isin(norad, val_ids)
    return {"fit": m_fit_all & ~m_val, "val": m_val, "cal": m_cal, "test": m_test,
            "keep": keep, "threshold": threshold,
            "n_objects": {"all": n_obj, "fit": len(fit_ids) - len(val_ids),
                          "val": len(val_ids), "cal": len(cal_ids),
                          "test": n_obj - int(0.8 * n_obj)}}


def snapshot_masks(snap: Snapshot, row_masks: dict) -> dict:
    """Row-level split masks restricted to one snapshot's queries."""
    return {k: v[snap.q_row] for k, v in row_masks.items() if isinstance(v, np.ndarray)}
