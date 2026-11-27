"""FastAPI real-time uplift scoring & RTB maximum profitable bid service."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Protocol

import sklearn  # noqa: F401, I001  # isort: skip  # Preload VC++ DLLs before lightgbm on Windows
import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.adtech_uplift import __version__
from src.adtech_uplift.config import (
    DEFAULT_AD_COST_USD,
    DEFAULT_CONVERSION_VALUE_USD,
    FEATURE_COLS,
    ProjectPaths,
)


class _UpliftModel(Protocol):
    def predict(self, X: np.ndarray) -> np.ndarray: ...


@dataclass(frozen=True)
class ServingPolicy:
    """Frozen unit-economics policy metadata loaded alongside the trained uplift model."""

    model_name: str
    optimal_budget_fraction: float
    tau_threshold: float
    ad_cost_usd: float
    conversion_value_usd: float


class UserFeatures(BaseModel):
    """Exact 12-feature Criteo Uplift v2.1 inference payload."""

    f0: float
    f1: float
    f2: float
    f3: float
    f4: float
    f5: float
    f6: float
    f7: float
    f8: float
    f9: float
    f10: float
    f11: float


class ScoreRequest(BaseModel):
    """Batch or single-user uplift scoring request."""

    users: list[UserFeatures] = Field(..., min_length=1, max_length=10_000)


class UserDecision(BaseModel):
    """Per-user causal uplift estimate and real-time bidding decision."""

    predicted_uplift: float
    should_target: bool
    max_profitable_bid_usd: float
    expected_net_value_usd: float


class ScoreResponse(BaseModel):
    """Batch scoring response with policy metadata and latency."""

    model_name: str
    tau_threshold: float
    n_users: int
    n_targeted: int
    latency_ms: float
    decisions: list[UserDecision]


class HealthResponse(BaseModel):
    """Service readiness and active bidding policy details."""

    status: str
    version: str
    model_name: str
    optimal_budget_fraction: float
    tau_threshold: float
    ad_cost_usd: float
    conversion_value_usd: float


def load_local_bundle(paths: ProjectPaths | None = None) -> tuple[_UpliftModel, ServingPolicy]:
    """Load the validation-selected conversion uplift model and frozen policy from disk."""
    resolved = paths or ProjectPaths.from_root()
    if not resolved.metrics_json.exists():
        raise FileNotFoundError(
            f"Missing metrics policy file: {resolved.metrics_json}. Run training & charts first."
        )
    metrics = json.loads(resolved.metrics_json.read_text(encoding="utf-8"))
    opt_block = metrics.get("budget_optimization", {})
    model_key = str(opt_block.get("best_model", "t_learner"))
    model_path = resolved.models_dir / f"conversion_{model_key}.joblib"
    if not model_path.exists():
        raise FileNotFoundError(f"Missing trained model artifact: {model_path}")

    model = joblib.load(model_path)
    cutoff = opt_block.get("optimal_cutoff", {})
    policy = ServingPolicy(
        model_name=str(opt_block.get("best_model_label", model_key)),
        optimal_budget_fraction=float(cutoff.get("b_star", 0.10)),
        tau_threshold=float(opt_block.get("tau_threshold", 0.0)),
        ad_cost_usd=float(opt_block.get("ad_cost_per_user_usd", DEFAULT_AD_COST_USD)),
        conversion_value_usd=float(
            opt_block.get("conversion_value_usd", DEFAULT_CONVERSION_VALUE_USD)
        ),
    )
    return model, policy


def create_app(
    model: _UpliftModel | None = None,
    policy: ServingPolicy | None = None,
    paths: ProjectPaths | None = None,
) -> FastAPI:
    """Create the FastAPI uplift scoring and real-time bidding decision app."""
    app = FastAPI(
        title="AdTech Causal Uplift & RTB Bidding API",
        version=__version__,
        description="Real-time CATE scoring and unit-economics targeting decision service.",
    )
    state: dict[str, object] = {"model": model, "policy": policy}

    def _get_bundle() -> tuple[_UpliftModel, ServingPolicy]:
        if state["model"] is None or state["policy"] is None:
            loaded_model, loaded_policy = load_local_bundle(paths)
            state["model"] = loaded_model
            state["policy"] = loaded_policy
        return state["model"], state["policy"]  # type: ignore[return-value]

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        try:
            _, active_policy = _get_bundle()
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        return HealthResponse(
            status="ok",
            version=__version__,
            model_name=active_policy.model_name,
            optimal_budget_fraction=active_policy.optimal_budget_fraction,
            tau_threshold=active_policy.tau_threshold,
            ad_cost_usd=active_policy.ad_cost_usd,
            conversion_value_usd=active_policy.conversion_value_usd,
        )

    @app.post("/score", response_model=ScoreResponse)
    def score(payload: ScoreRequest) -> ScoreResponse:
        t0 = time.perf_counter()
        try:
            active_model, active_policy = _get_bundle()
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

        matrix = np.array(
            [[getattr(user, col) for col in FEATURE_COLS] for user in payload.users],
            dtype=np.float32,
        )
        preds = active_model.predict(matrix)
        decisions: list[UserDecision] = []
        n_targeted = 0
        for tau in preds:
            tau_val = float(tau)
            max_bid = max(0.0, active_policy.conversion_value_usd * tau_val)
            expected_net = (
                active_policy.conversion_value_usd * tau_val
            ) - active_policy.ad_cost_usd
            target = tau_val >= active_policy.tau_threshold and expected_net > 0.0
            if target:
                n_targeted += 1
            decisions.append(
                UserDecision(
                    predicted_uplift=round(tau_val, 6),
                    should_target=target,
                    max_profitable_bid_usd=round(max_bid, 4),
                    expected_net_value_usd=round(expected_net, 4),
                )
            )
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return ScoreResponse(
            model_name=active_policy.model_name,
            tau_threshold=active_policy.tau_threshold,
            n_users=len(decisions),
            n_targeted=n_targeted,
            latency_ms=round(latency_ms, 3),
            decisions=decisions,
        )

    return app


app = create_app()
