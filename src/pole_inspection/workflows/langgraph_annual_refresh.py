from __future__ import annotations

from pathlib import Path
from typing import Literal, TypedDict

from src.pole_inspection.modeling import promotion, train as modeling, tuning
from src.pole_inspection.workflows import annual_refresh


class AnnualRefreshState(TypedDict, total=False):
    """State passed between LangGraph nodes for the annual workflow."""

    mode: Literal["tune", "train"]
    root: str
    modeling_output: str
    feature_set_name: str | None
    search_output_root: str
    model_output_root: str
    promotion_output_root: str
    config_path: str
    iterations: int
    random_state: int
    min_precision: float | None
    threshold_min: float
    threshold_max: float
    threshold_step: float
    time_column: str
    validation_year: int | None
    test_year: int | None
    promote_best: bool
    write_shap: bool
    top_n_shap: int
    pipeline_result: dict
    tuning_result: dict
    promotion_result: dict
    training_result: dict


def _state_path(state: AnnualRefreshState, key: str, default: Path) -> Path:
    raw = state.get(key)
    return Path(raw) if raw is not None else default


def pipeline_node(state: AnnualRefreshState) -> dict:
    """Run the data pipeline node."""
    return {
        "pipeline_result": annual_refresh.run_pipeline_step(
            root=_state_path(state, "root", annual_refresh.run_full_pipeline.extraction.DEFAULT_ROOT),
            modeling_output=_state_path(
                state,
                "modeling_output",
                annual_refresh.run_full_pipeline.modeling_features.DEFAULT_OUTPUT,
            ),
        )
    }


def tuning_node(state: AnnualRefreshState) -> dict:
    """Run the tuning node without training a final model yet."""
    pipeline_result = state["pipeline_result"]
    return {
        "tuning_result": annual_refresh.run_tuning_step(
            input_path=Path(pipeline_result["modeling_output_path"]),
            feature_set_name=state.get("feature_set_name"),
            search_output_root=_state_path(
                state,
                "search_output_root",
                tuning.DEFAULT_SEARCH_OUTPUT_ROOT,
            ),
            iterations=int(state.get("iterations", tuning.DEFAULT_SEARCH_ITERATIONS)),
            random_state=int(state.get("random_state", 42)),
            min_precision=state.get("min_precision"),
            threshold_min=float(state.get("threshold_min", tuning.DEFAULT_THRESHOLD_MIN)),
            threshold_max=float(state.get("threshold_max", tuning.DEFAULT_THRESHOLD_MAX)),
            threshold_step=float(state.get("threshold_step", tuning.DEFAULT_THRESHOLD_STEP)),
            time_column=str(state.get("time_column", modeling.DEFAULT_TIME_COLUMN)),
            validation_year=state.get("validation_year"),
            test_year=state.get("test_year"),
        )
    }


def promotion_node(state: AnnualRefreshState) -> dict:
    """Promote the best tuning result into the shared config."""
    tuning_result = state["tuning_result"]
    return {
        "promotion_result": annual_refresh.promote_tuning_result_step(
            search_dir=Path(tuning_result["search_dir"]),
            config_path=_state_path(
                state,
                "config_path",
                promotion.DEFAULT_MODEL_TRAINING_CONFIG,
            ),
            promotion_output_root=_state_path(
                state,
                "promotion_output_root",
                promotion.DEFAULT_PROMOTION_OUTPUT_ROOT,
            ),
        )
    }


def training_node(state: AnnualRefreshState) -> dict:
    """Train the final model using either promoted or explicit tuned params."""
    pipeline_result = state["pipeline_result"]
    config_path = _state_path(state, "config_path", promotion.DEFAULT_MODEL_TRAINING_CONFIG)
    if state.get("tuning_result") and not state.get("promote_best", True):
        best_candidate = state["tuning_result"]["best_candidate"]
        training_result = annual_refresh.train_model_step(
            input_path=Path(pipeline_result["modeling_output_path"]),
            feature_set_name=state.get("feature_set_name"),
            model_output_root=_state_path(
                state,
                "model_output_root",
                modeling.DEFAULT_OUTPUT_ROOT,
            ),
            config_path=config_path,
            random_state=int(state.get("random_state", 42)),
            threshold=float(best_candidate["selected_threshold"]),
            xgb_params=dict(best_candidate["params"]),
            write_shap=bool(state.get("write_shap", True)),
            top_n_shap=int(state.get("top_n_shap", 10)),
            time_column=str(state.get("time_column", modeling.DEFAULT_TIME_COLUMN)),
            validation_year=state.get("validation_year"),
            test_year=state.get("test_year"),
        )
    else:
        training_result = annual_refresh.train_model_step(
            input_path=Path(pipeline_result["modeling_output_path"]),
            feature_set_name=state.get("feature_set_name"),
            model_output_root=_state_path(
                state,
                "model_output_root",
                modeling.DEFAULT_OUTPUT_ROOT,
            ),
            config_path=config_path,
            random_state=int(state.get("random_state", 42)),
            write_shap=bool(state.get("write_shap", True)),
            top_n_shap=int(state.get("top_n_shap", 10)),
            time_column=str(state.get("time_column", modeling.DEFAULT_TIME_COLUMN)),
            validation_year=state.get("validation_year"),
            test_year=state.get("test_year"),
        )
    return {"training_result": training_result}


def _route_after_pipeline(state: AnnualRefreshState) -> str:
    return "tuning" if state.get("mode", "tune") == "tune" else "training"


def _route_after_tuning(state: AnnualRefreshState) -> str:
    return "promotion" if state.get("promote_best", True) else "training"


def build_annual_refresh_graph():
    """Build the LangGraph workflow for annual refresh operations."""
    try:
        from langgraph.graph import END, START, StateGraph
    except ImportError as exc:
        raise ImportError(
            "LangGraph is not installed. Install 'langgraph' to build the annual refresh graph."
        ) from exc

    workflow = StateGraph(AnnualRefreshState)
    workflow.add_node("pipeline", pipeline_node)
    workflow.add_node("tuning", tuning_node)
    workflow.add_node("promotion", promotion_node)
    workflow.add_node("training", training_node)
    workflow.add_edge(START, "pipeline")
    workflow.add_conditional_edges(
        "pipeline",
        _route_after_pipeline,
        {
            "tuning": "tuning",
            "training": "training",
        },
    )
    workflow.add_conditional_edges(
        "tuning",
        _route_after_tuning,
        {
            "promotion": "promotion",
            "training": "training",
        },
    )
    workflow.add_edge("promotion", "training")
    workflow.add_edge("training", END)
    return workflow.compile()


def run_annual_refresh_graph(initial_state: AnnualRefreshState) -> AnnualRefreshState:
    """Invoke the compiled LangGraph workflow for one annual refresh run."""
    graph = build_annual_refresh_graph()
    return graph.invoke(initial_state)
