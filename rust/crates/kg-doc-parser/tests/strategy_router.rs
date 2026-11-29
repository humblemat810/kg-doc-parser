use kg_doc_parser::service::{evaluate_workflow_predicate, WorkflowEdgeInfo};
use kg_doc_parser::strategy::{
    select_parse_strategy, ParseStrategy, ParseStrategyAssessment, ParseStrategyRequest,
    ParseStrategyTriage, HARD_CODED_STRATEGY_PRIORITY,
};
use serde_json::{json, Value};

#[test]
fn selected_triage_strategy_activates_only_its_rust_workflow_edge() {
    let triage_fn = |_: &Value| {
        Ok(ParseStrategyTriage {
            selected_strategy: ParseStrategy::LayerBoundary,
            confidence: 0.82,
            rationale: "Headings provide useful boundaries".to_string(),
            assessments: HARD_CODED_STRATEGY_PRIORITY
                .iter()
                .map(|strategy| ParseStrategyAssessment {
                    strategy: *strategy,
                    advantages: vec!["fits sample".to_string()],
                    limitations: vec!["small fixture".to_string()],
                })
                .collect(),
        })
    };
    let decision = select_parse_strategy(
        ParseStrategyRequest::Auto,
        &json!({"document_summary":"heading and prose"}),
        true,
        Some(&triage_fn),
        &HARD_CODED_STRATEGY_PRIORITY,
        &[],
        0.55,
    )
    .unwrap();
    assert_eq!(decision.selected_strategy, ParseStrategy::LayerBoundary);

    let state = json!({
        "current_layer_context": {
            "metadata": {"parse_strategy": "layer_boundary", "disabled_strategies": []}
        }
    });
    for (name, target, expected) in [
        (
            "parse_strategy_layer_excerpt",
            "workflow|layer_excerpt_method",
            false,
        ),
        (
            "parse_strategy_layer_boundary",
            "workflow|layer_boundary_method",
            true,
        ),
        (
            "parse_strategy_page_index",
            "workflow|page_index_layer",
            false,
        ),
    ] {
        assert_eq!(
            evaluate_workflow_predicate(
                name,
                &WorkflowEdgeInfo {
                    dst: target.to_string(),
                },
                &state,
            ),
            expected,
            "unexpected routing result for {name}"
        );
    }
}
