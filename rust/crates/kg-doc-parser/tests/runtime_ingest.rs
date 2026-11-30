use kg_doc_parser::page_index_provider::{DeterministicPageIndexProvider, PageIndexMode};
use kg_doc_parser::providers::ParseStrategy;
use kg_doc_parser::runtime::{
    build_default_engines, build_runtime, run_ingest_workflow, EngineOptions, RuntimeDeps,
    WorkflowIngestInput, DEFAULT_WORKFLOW_ID,
};

#[test]
fn runs_an_ingest_workflow_and_persists_the_canonical_graph() {
    let temp = tempfile::tempdir().unwrap();
    let engines = build_default_engines(temp.path(), &EngineOptions::default()).unwrap();
    assert!(engines.workflow.persist_directory.is_dir());
    assert!(engines.conversation.persist_directory.is_dir());
    assert!(engines.knowledge.persist_directory.is_dir());

    let provider = DeterministicPageIndexProvider::default();
    let runtime = build_runtime(
        engines.workflow.clone(),
        engines.conversation.clone(),
        Some(engines.knowledge.clone()),
        RuntimeDeps {
            parse_strategy_order: Some(vec![ParseStrategy::PageIndex]),
            page_index_mode: PageIndexMode::Fake,
            page_index_provider: Some(&provider),
            ..RuntimeDeps::default()
        },
    );
    let input = WorkflowIngestInput::from_text(
        "doc",
        "Alpha paragraph.\n\nBeta paragraph.",
        Some("Document"),
    );
    let result = run_ingest_workflow(&input, &runtime, DEFAULT_WORKFLOW_ID, None, false).unwrap();
    assert_eq!(result.status, "succeeded");
    assert_eq!(result.workflow_id, DEFAULT_WORKFLOW_ID);
    assert!(result.run_id.starts_with("run-doc-"));

    let graph_path = result.final_state["canonical_write_result"]["path"]
        .as_str()
        .expect("canonical write path");
    let graph: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(graph_path).unwrap()).unwrap();
    assert!(
        graph.get("nodes").is_some(),
        "the export bundle carries nodes"
    );
    assert_eq!(
        result.final_state["canonical_write_result"]["confirmed"],
        serde_json::Value::Bool(true)
    );
}

#[test]
fn rejects_an_ingest_request_without_collections() {
    let temp = tempfile::tempdir().unwrap();
    let engines = build_default_engines(temp.path(), &EngineOptions::default()).unwrap();
    let runtime = build_runtime(
        engines.workflow,
        engines.conversation,
        Some(engines.knowledge),
        RuntimeDeps::default(),
    );
    let mut input = WorkflowIngestInput::from_text("doc", "text", None);
    input.collections.clear();
    let error = run_ingest_workflow(&input, &runtime, DEFAULT_WORKFLOW_ID, None, false)
        .expect_err("an empty request must be rejected");
    assert!(error.to_string().contains("at least one collection"));
}
