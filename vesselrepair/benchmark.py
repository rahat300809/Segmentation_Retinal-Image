"""Run every repair method on one image and evaluate it the same way.

Methods (review sections 5.7 and M4):
  base            thresholded prediction, no repair
  closing_r{r}    morphological closing
  naive_d{d}      all endpoint-endpoint straight bridges up to d px (the notebook's baseline)
  rules_5g        the report's five gates, on notebook-style straight candidates
  geodesic_prob   geodesic bridges accepted on bottleneck probability alone
  learned         learned scorer, threshold from conformal calibration

``pr_sweep`` gives bridge precision / recall over each method's main parameter,
so methods are compared at matched operating points, not at one setting each.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from . import repair as R
from .biomarkers import biomarkers
from .joining_eval import evaluate_bridges
from .metrics import all_metrics
from .rules import rules_5g, rules_5g_score
from .scorer import CandidateConfig, GapScorer, ImageCandidates, build_image_candidates

NOTEBOOK_CANDIDATES = CandidateConfig(path="straight", endpoint_to_segment=False, one_per_pair=False, dedupe_eps=5.0,
                                      isolated_endpoints=False)


@dataclass
class MethodSettings:
    closing_radius: int = 2
    naive_distance: float = 12.0
    geodesic_min_prob: float = 0.20
    learned_threshold: float = 0.5
    with_paths: bool = True
    with_biomarkers: bool = True
    with_betti_matching: bool = False


def _eval(mask, ic: ImageCandidates, truth, valid, prob, settings) -> Dict[str, float]:
    m = all_metrics(mask, truth, valid, prob, with_paths=settings.with_paths,
                    with_betti_matching=settings.with_betti_matching)
    if settings.with_biomarkers:
        m.update({f"bio_{k}": v for k, v in biomarkers(mask, valid).items()})
    return m


def run_image(record, maps: Dict[str, np.ndarray], threshold: float, scorer: Optional[GapScorer],
              settings: MethodSettings = MethodSettings(), cand_cfg: CandidateConfig = CandidateConfig()):
    """Returns (rows of per-method metrics, candidate tables for PR sweeps)."""
    truth, valid, prob = record.truth, record.valid, maps["mean"]
    ours = build_image_candidates(record.name, record.rgb, valid, maps, threshold, cand_cfg, truth)
    nb = build_image_candidates(record.name, record.rgb, valid, maps, threshold, NOTEBOOK_CANDIDATES, truth)
    ctx = ours.ctx
    rows = []

    def add(method, mask, bridges=None, ic=None):
        r = {"image": record.name, "dataset": record.dataset, "method": method, "threshold": threshold}
        r.update(_eval(mask, ic or ours, truth, valid, prob, settings))
        if bridges is not None:
            r.update({f"bridge_{k}": v for k, v in evaluate_bridges(bridges, (ic or ours).labels, ours.ref_gaps).items()})
        rows.append(r)

    add("base", ctx.binary)
    add(f"closing_r{settings.closing_radius}", R.morphological_closing(ctx.binary, valid, settings.closing_radius))

    nt = nb.table
    if len(nt):
        naive_sc = np.where(nt["distance"] <= settings.naive_distance, 1.0, -1.0)
        br = R.accept(nb.cands, naive_sc, 0.0, skip_redundant=False, n_comp=ctx.n_comp)
        add(f"naive_d{int(settings.naive_distance)}", R.render(nb.ctx, br, width="none"), br, nb)
        r5 = rules_5g(nt, threshold).astype(float) * 2 - 1
        br = R.accept(nb.cands, r5, 0.0, skip_redundant=False, n_comp=ctx.n_comp)
        add("rules_5g", R.render(nb.ctx, br, width="none"), br, nb)
    else:
        for m in (f"naive_d{int(settings.naive_distance)}", "rules_5g"):
            add(m, ctx.binary, [], nb)

    ot = ours.table
    if len(ot):
        br = R.accept(ours.cands, ot["gap_min_prob"].to_numpy(), settings.geodesic_min_prob, n_comp=ctx.n_comp)
        add("geodesic_prob", R.render(ctx, br), br)
        if scorer is not None:
            sc = scorer.score(ot)
            ot["score"] = sc
            br = R.accept(ours.cands, sc, settings.learned_threshold, n_comp=ctx.n_comp)
            add("learned", R.render(ctx, br), br)
    else:
        add("geodesic_prob", ctx.binary, [])
        if scorer is not None:
            add("learned", ctx.binary, [])

    # tables for precision-recall sweeps
    if len(nt):
        nt["score_naive"] = -nt["distance"]
        nt["score_rules5g"] = rules_5g_score(nt, threshold)
    if len(ot):
        ot["score_geodesic_prob"] = ot["gap_min_prob"]
    return rows, {"ours": ours, "notebook": nb}


def pr_sweep(ics: List[ImageCandidates], score_col: str, grid=None, skip_redundant: bool = True) -> pd.DataFrame:
    """Bridge precision (strict and lenient) and recall over a grid of score thresholds."""
    allsc = np.concatenate([ic.table[score_col].to_numpy() for ic in ics if len(ic.table)]) if ics else np.array([])
    if grid is None:
        grid = np.unique(np.quantile(allsc, np.linspace(0, 1, 50))) if len(allsc) else np.array([0.0])
    out = []
    for t in grid:
        tot = {"true": 0, "false": 0, "unverifiable": 0, "ref": 0, "rep": 0, "bridges": 0}
        for ic in ics:
            if not len(ic.table):
                tot["ref"] += len(ic.ref_gaps or [])
                continue
            br = R.accept(ic.cands, ic.table[score_col].to_numpy(), t, skip_redundant, ic.ctx.n_comp)
            e = evaluate_bridges(br, ic.labels, ic.ref_gaps)
            tot["true"] += e["true"]; tot["false"] += e["false"]; tot["unverifiable"] += e["unverifiable"]
            tot["ref"] += e["reference_gaps"]; tot["rep"] += e["gaps_repaired"]; tot["bridges"] += e["bridges"]
        n = tot["bridges"]
        out.append({"threshold": t, "bridges": n, "false_merges_strict": tot["false"] + tot["unverifiable"],
                    "precision_strict": tot["true"] / n if n else np.nan,
                    "precision_lenient": tot["true"] / max(tot["true"] + tot["false"], 1) if n else np.nan,
                    "recall": tot["rep"] / tot["ref"] if tot["ref"] else np.nan})
    return pd.DataFrame(out)
