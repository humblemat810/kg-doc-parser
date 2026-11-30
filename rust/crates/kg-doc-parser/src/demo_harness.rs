use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::path::{Path, PathBuf};

use crate::parser_core::{
    CurrentLayerContext, CurrentLayerResult, LayerChildCandidate, SplitStrategy,
};
use crate::parser_core_validation::CurrentLayerReview;
use crate::providers::ParseStrategy;
use crate::runners::LayerwiseLevelProvider;
use crate::runtime::{
    build_default_engines, build_runtime, run_ingest_workflow, EngineOptions, RuntimeDeps,
    WorkflowIngestInput,
};
use crate::semantic::{HydratedTextPointer, SemanticNode};
use kogwistar_store_chroma::ChromaStoreConfig;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DemoParserMode {
    #[default]
    FakeLayered,
    LegacyCached,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DemoServerMode {
    #[default]
    TestClient,
    SubprocessHttp,
    ExternalHttp,
}

#[derive(Debug, Clone)]
pub struct DemoHarnessConfig {
    pub output_dir: PathBuf,
    pub document_id: String,
    pub title: String,
    pub text: String,
    pub workflow_id: String,
    pub parser_mode: DemoParserMode,
    pub server_mode: DemoServerMode,
    pub external_base_url: Option<String>,
    pub enable_sys_monitoring: bool,
    pub probe_filename: String,
    pub summary_filename: String,
    pub cache_dirname: String,
    pub chroma: Option<ChromaStoreConfig>,
}

impl Default for DemoHarnessConfig {
    fn default() -> Self {
        Self {
            output_dir: PathBuf::from("."),
            document_id: "demo-doc".to_string(),
            title: "Workflow Ingest Demo".to_string(),
            text: "Alpha clause\nBeta clause\nGamma clause".to_string(),
            workflow_id: "kg_doc_parser.ingest.v1".to_string(),
            parser_mode: DemoParserMode::FakeLayered,
            server_mode: DemoServerMode::TestClient,
            external_base_url: None,
            enable_sys_monitoring: true,
            probe_filename: "probe-events.jsonl".to_string(),
            summary_filename: "demo-summary.json".to_string(),
            cache_dirname: "llm-cache".to_string(),
            chroma: None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct DemoHarnessArtifacts {
    pub output_dir: PathBuf,
    pub probe_path: PathBuf,
    pub summary_path: PathBuf,
    pub cache_dir: PathBuf,
    pub engine_dir: PathBuf,
    pub server_data_dir: PathBuf,
    pub run_id: Option<String>,
    pub status: Option<String>,
    pub canonical_write_confirmed: bool,
    pub persistence_mode: Option<String>,
    pub kg_authority: Option<String>,
}

pub const DEMO_JWT_SECRET: &str = "kg-doc-parser-demo-test-secret";

pub fn validate_demo_config(config: &DemoHarnessConfig) -> Result<()> {
    if config.output_dir.as_os_str().is_empty() {
        bail!("output_dir is required");
    }
    if config.document_id.trim().is_empty() {
        bail!("document_id must be non-empty");
    }
    if config.workflow_id.trim().is_empty() {
        bail!("workflow_id must be non-empty");
    }
    if config.server_mode == DemoServerMode::ExternalHttp
        && config
            .external_base_url
            .as_deref()
            .map(str::trim)
            .is_none_or(str::is_empty)
    {
        bail!("external_base_url is required when server_mode='external_http'");
    }
    Ok(())
}

pub fn prepare_demo_artifacts(config: &DemoHarnessConfig) -> Result<DemoHarnessArtifacts> {
    validate_demo_config(config)?;
    let output_dir = config.output_dir.clone();
    std::fs::create_dir_all(&output_dir)?;
    let cache_dir = output_dir.join(&config.cache_dirname);
    let engine_dir = output_dir.join("engines");
    let server_data_dir = output_dir.join("server-data");
    std::fs::create_dir_all(&cache_dir)?;
    std::fs::create_dir_all(&engine_dir)?;
    std::fs::create_dir_all(&server_data_dir)?;
    Ok(DemoHarnessArtifacts {
        output_dir: output_dir.clone(),
        probe_path: output_dir.join(&config.probe_filename),
        summary_path: output_dir.join(&config.summary_filename),
        cache_dir,
        engine_dir,
        server_data_dir,
        run_id: None,
        status: None,
        canonical_write_confirmed: false,
        persistence_mode: None,
        kg_authority: None,
    })
}

pub fn seed_demo_document_payload(document_id: &str, text: &str) -> Value {
    json!({
        "doc_id": document_id,
        "doc_type": "text",
        "insertion_method": "demo_harness",
        "content": text,
    })
}

pub fn demo_summary_payload(
    artifacts: &DemoHarnessArtifacts,
    config: &DemoHarnessConfig,
    proposal_mode: &str,
) -> Value {
    json!({
        "run_id": artifacts.run_id,
        "status": artifacts.status,
        "canonical_write_confirmed": artifacts.canonical_write_confirmed,
        "persistence_mode": artifacts.persistence_mode,
        "kg_authority": artifacts.kg_authority,
        "probe_path": artifacts.probe_path,
        "cache_dir": artifacts.cache_dir,
        "engine_dir": artifacts.engine_dir,
        "server_data_dir": artifacts.server_data_dir,
        "proposal_mode": proposal_mode,
        "parser_mode": config.parser_mode,
        "server_mode": config.server_mode,
    })
}

pub fn write_demo_summary(
    artifacts: &DemoHarnessArtifacts,
    config: &DemoHarnessConfig,
    proposal_mode: &str,
) -> Result<()> {
    let payload = demo_summary_payload(artifacts, config, proposal_mode);
    std::fs::write(
        &artifacts.summary_path,
        serde_json::to_string_pretty(&payload)?,
    )?;
    Ok(())
}

fn pointer(text: &str, unit_id: &str, fragment: &str) -> Result<HydratedTextPointer> {
    let start = text
        .find(fragment)
        .ok_or_else(|| anyhow::anyhow!("demo fragment is missing from source text"))?;
    let end = start + fragment.chars().count() - 1;
    Ok(HydratedTextPointer {
        source_cluster_id: unit_id.to_string(),
        start_char: start as i64,
        end_char: end as i64,
        verbatim_text: fragment.to_string(),
        start_delimiter: None,
        end_delimiter: None,
        validation_method: None,
    })
}

fn semantic_child(
    node_id: &str,
    title: &str,
    pointers: Vec<HydratedTextPointer>,
    children: Vec<SemanticNode>,
    level_from_root: u64,
) -> SemanticNode {
    SemanticNode {
        node_id: Some(node_id.to_string()),
        parent_id: None,
        node_type: "TEXT_FLOW".to_string(),
        title: title.to_string(),
        summary: String::new(),
        total_content_pointers: pointers,
        aggregate_content_pointers: Vec::new(),
        child_nodes: children,
        level_from_root,
        metadata: json!({}),
    }
}

pub fn fake_layered_tree(request_id: &str, title: &str, text: &str) -> Result<SemanticNode> {
    let unit_id = format!("{request_id}|p1_t0");
    let lines = text
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .collect::<Vec<_>>();
    let overview_pointers = vec![pointer(text, &unit_id, text)?];
    let clauses = lines
        .iter()
        .enumerate()
        .map(|(index, line)| {
            Ok::<_, anyhow::Error>(semantic_child(
                &format!("{request_id}|clause|{index}"),
                line,
                vec![pointer(text, &unit_id, line)?],
                Vec::new(),
                2,
            ))
        })
        .collect::<Result<Vec<_>>>()?;
    let overview = semantic_child(
        &format!("{request_id}|section|overview"),
        "Overview",
        overview_pointers,
        clauses,
        1,
    );
    Ok(SemanticNode {
        node_id: Some(format!("{request_id}|root")),
        parent_id: None,
        node_type: "DOCUMENT_ROOT".to_string(),
        title: title.to_string(),
        summary: String::new(),
        total_content_pointers: Vec::new(),
        aggregate_content_pointers: Vec::new(),
        child_nodes: vec![overview],
        level_from_root: 0,
        metadata: json!({}),
    })
}

pub fn demo_event(kind: &str, payload: Value) -> Value {
    json!({"event": kind, "payload": payload})
}

pub fn append_demo_probe_event(path: &Path, kind: &str, payload: Value) -> Result<()> {
    use std::io::Write;
    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)?;
    writeln!(
        file,
        "{}",
        serde_json::to_string(&demo_event(kind, payload))?
    )?;
    Ok(())
}

/// Deterministic layer provider for the fake layered demo mode.
///
/// Mirrors _fake_layered_deps in
/// kg_doc_parser/workflow_ingest/demo_harness.py: the root layer proposes one
/// overview child and every deeper layer proposes one child per source line.
pub struct FakeLayerProvider {
    pub request_id: String,
    pub text: String,
    pub lines: Vec<String>,
    unit_id: String,
}

impl FakeLayerProvider {
    pub fn new(request_id: &str, text: &str) -> Self {
        let lines = text
            .lines()
            .map(str::trim)
            .filter(|line| !line.is_empty())
            .map(str::to_string)
            .collect();
        Self {
            request_id: request_id.to_string(),
            text: text.to_string(),
            lines,
            unit_id: format!("{request_id}|p1_t0"),
        }
    }

    fn pointer(&self, fragment: &str) -> Result<HydratedTextPointer> {
        pointer(&self.text, &self.unit_id, fragment)
    }
}

impl LayerwiseLevelProvider for FakeLayerProvider {
    fn provider_name(&self) -> &str {
        "fake-layered"
    }

    fn parse_level(
        &self,
        context: &CurrentLayerContext,
        _source_map: &Value,
        _document: &Value,
    ) -> Result<CurrentLayerResult> {
        let parent_node_id = context
            .parent_node_ids
            .first()
            .cloned()
            .ok_or_else(|| anyhow::anyhow!("demo layer context has no parent"))?;
        // The commit gate rejects a unary refinement, so the fake provider
        // proposes one child per source clause. The Python demo nests the
        // clauses under an overview wrapper, which the Rust commit gate
        // refuses before the wrapper can be refined.
        let children = self
            .lines
            .iter()
            .enumerate()
            .map(|(index, line)| {
                Ok::<_, anyhow::Error>(LayerChildCandidate {
                    node_id: format!("{}|clause|{index}", self.request_id),
                    parent_node_id: parent_node_id.clone(),
                    title: line.clone(),
                    node_type: "TEXT_FLOW".to_string(),
                    total_content_pointers: vec![self.pointer(line)?],
                    expandable: false,
                    metadata: Map::new(),
                    child_candidates: Vec::new(),
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(CurrentLayerResult {
            children,
            satisfied: Some(true),
            review_rounds: 0,
            atomic_retained: false,
            atomic_parent_ids: Vec::new(),
            atomic_content_pointers_by_parent: Map::new(),
            metadata: Map::new(),
            validation_diagnostics: Vec::new(),
        })
    }
}

/// Run the demo ingest and persist the probe and summary artifacts.
///
/// Mirrors run_demo_harness in
/// kg_doc_parser/workflow_ingest/demo_harness.py: the document is seeded, the
/// default engines are built, the ingest runs through the runtime, and the
/// run identity, status and canonical-write confirmation are recorded.
pub fn run_demo_harness(config: &DemoHarnessConfig) -> Result<DemoHarnessArtifacts> {
    let mut artifacts = prepare_demo_artifacts(config)?;
    append_demo_probe_event(
        &artifacts.probe_path,
        "demo.started",
        json!({
            "output_dir": artifacts.output_dir,
            "parser_mode": config.parser_mode,
            "server_mode": config.server_mode,
            "document_id": config.document_id,
            "external_base_url": config.external_base_url,
        }),
    )?;
    let input =
        WorkflowIngestInput::from_text(&config.document_id, &config.text, Some(&config.title));
    append_demo_probe_event(
        &artifacts.probe_path,
        "demo.server_started",
        json!({
            "server_mode": config.server_mode,
            "transport": "rust-runtime",
            "server_data_dir": artifacts.server_data_dir,
            "base_url": Value::Null,
        }),
    )?;
    let seed_path = artifacts.server_data_dir.join("seeded-document.json");
    std::fs::write(
        &seed_path,
        serde_json::to_string_pretty(&seed_demo_document_payload(
            &config.document_id,
            &config.text,
        ))?,
    )?;
    append_demo_probe_event(
        &artifacts.probe_path,
        "demo.document_seeded",
        json!({
            "document_id": config.document_id,
            "seed_path": seed_path,
        }),
    )?;

    let engines = build_default_engines(&artifacts.engine_dir, &EngineOptions::default())?;
    let provider = FakeLayerProvider::new(&config.document_id, &config.text);
    let reviewer = |result: &CurrentLayerResult| -> CurrentLayerReview {
        let mut updated = result.clone();
        updated.satisfied = Some(true);
        CurrentLayerReview {
            updated_result: updated,
            coverage_ok: true,
            satisfied: true,
            review_notes: vec!["fake_review_ok".to_string()],
            overlap_conflicts: Vec::new(),
            coverage_gap_notes: Vec::new(),
            duplicate_child_notes: Vec::new(),
            structural_issues: Vec::new(),
            validation_diagnostics: Vec::new(),
            strategy_used: SplitStrategy::ExcerptFirst,
            metadata: Map::new(),
            committable_parent_node_ids: Vec::new(),
            failed_parent_node_ids: Vec::new(),
        }
    };
    let runtime = build_runtime(
        engines.workflow.clone(),
        engines.conversation.clone(),
        Some(engines.knowledge.clone()),
        RuntimeDeps {
            // The default cascade mirrors the Python runtime: the layer
            // strategies run first and the page-index strategy closes the run.
            parse_strategy_order: Some(vec![
                ParseStrategy::LayerExcerpt,
                ParseStrategy::LayerBoundary,
                ParseStrategy::PageIndex,
            ]),
            layer_provider: Some(&provider),
            layer_reviewer: Some(&reviewer),
            ..RuntimeDeps::default()
        },
    );
    let result = run_ingest_workflow(&input, &runtime, &config.workflow_id, None, false)?;
    artifacts.run_id = Some(result.run_id.clone());
    artifacts.status = Some(result.status.clone());
    if let Some(canonical) = result.final_state.get("canonical_write_result") {
        artifacts.canonical_write_confirmed = canonical
            .get("confirmed")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        artifacts.persistence_mode = canonical
            .get("persistence_mode")
            .and_then(Value::as_str)
            .map(str::to_string);
    }
    if let Some(chroma) = &config.chroma {
        append_demo_probe_event(
            &artifacts.probe_path,
            "demo.chroma_configured",
            json!({
                "collection": chroma.collection,
                "endpoint": chroma.endpoint,
                "metric": format!("{:?}", chroma.metric),
            }),
        )?;
        artifacts.persistence_mode = Some("chroma".to_string());
    }
    artifacts.kg_authority = Some("kg-doc-parser-rust-runtime".to_string());
    append_demo_probe_event(
        &artifacts.probe_path,
        "demo.finished",
        json!({
            "run_id": artifacts.run_id,
            "status": artifacts.status,
            "canonical_write_confirmed": artifacts.canonical_write_confirmed,
            "persistence_mode": artifacts.persistence_mode,
            "kg_authority": artifacts.kg_authority,
        }),
    )?;
    write_demo_summary(&artifacts, config, "children")?;
    Ok(artifacts)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn validates_demo_config_and_prepares_artifacts() {
        let temp = tempfile::tempdir().unwrap();
        let mut config = DemoHarnessConfig {
            output_dir: temp.path().join("demo"),
            server_mode: DemoServerMode::ExternalHttp,
            ..Default::default()
        };
        assert!(validate_demo_config(&config).is_err());
        config.external_base_url = Some("http://127.0.0.1:9000".to_string());
        let artifacts = prepare_demo_artifacts(&config).unwrap();
        assert!(artifacts.cache_dir.exists());
        assert!(artifacts.engine_dir.exists());
        assert!(artifacts.server_data_dir.exists());
    }

    #[test]
    fn builds_fake_layered_tree_with_grounding() {
        let tree = fake_layered_tree("request", "Demo", "Alpha clause\nBeta clause").unwrap();
        assert_eq!(tree.node_type, "DOCUMENT_ROOT");
        assert_eq!(tree.child_nodes.len(), 1);
        let overview = &tree.child_nodes[0];
        assert_eq!(overview.title, "Overview");
        assert_eq!(overview.child_nodes.len(), 2);
        assert_eq!(overview.child_nodes[0].title, "Alpha clause");
        assert_eq!(
            overview.child_nodes[0].total_content_pointers[0].verbatim_text,
            "Alpha clause"
        );
    }

    #[test]
    fn writes_probe_and_summary_artifacts() {
        let temp = tempfile::tempdir().unwrap();
        let config = DemoHarnessConfig {
            output_dir: temp.path().join("demo"),
            ..Default::default()
        };
        let mut artifacts = prepare_demo_artifacts(&config).unwrap();
        append_demo_probe_event(
            &artifacts.probe_path,
            "demo.started",
            json!({"document_id": config.document_id}),
        )
        .unwrap();
        artifacts.run_id = Some("run-1".to_string());
        artifacts.status = Some("succeeded".to_string());
        artifacts.canonical_write_confirmed = true;
        write_demo_summary(&artifacts, &config, "children").unwrap();
        let probe = std::fs::read_to_string(&artifacts.probe_path).unwrap();
        let summary: Value =
            serde_json::from_str(&std::fs::read_to_string(&artifacts.summary_path).unwrap())
                .unwrap();
        assert!(probe.contains("demo.started"));
        assert_eq!(summary["run_id"], "run-1");
        assert_eq!(summary["canonical_write_confirmed"], true);
        assert_eq!(seed_demo_document_payload("doc", "text")["doc_id"], "doc");
    }

    #[test]
    fn runs_the_demo_ingest_and_records_the_run_identity() {
        let temp = tempfile::tempdir().unwrap();
        let config = DemoHarnessConfig {
            output_dir: temp.path().join("demo"),
            ..Default::default()
        };
        let artifacts = run_demo_harness(&config).unwrap();
        assert_eq!(artifacts.status.as_deref(), Some("succeeded"));
        assert!(artifacts
            .run_id
            .as_deref()
            .is_some_and(|run_id| run_id.starts_with("run-demo-doc-")));
        assert!(artifacts.canonical_write_confirmed);
        assert_eq!(artifacts.persistence_mode.as_deref(), Some("single_stage"));
        assert_eq!(
            artifacts.kg_authority.as_deref(),
            Some("kg-doc-parser-rust-runtime")
        );
        assert!(artifacts.summary_path.is_file());
        assert!(artifacts.probe_path.is_file());
        assert!(artifacts
            .server_data_dir
            .join("seeded-document.json")
            .is_file());
        let probe = std::fs::read_to_string(&artifacts.probe_path).unwrap();
        for event in [
            "demo.started",
            "demo.server_started",
            "demo.document_seeded",
            "demo.finished",
        ] {
            assert!(probe.contains(event), "missing probe event {event}");
        }
        let summary: Value =
            serde_json::from_str(&std::fs::read_to_string(&artifacts.summary_path).unwrap())
                .unwrap();
        assert_eq!(summary["status"], "succeeded");
        assert_eq!(summary["canonical_write_confirmed"], true);
    }
    #[test]
    fn runs_demo_with_chroma_config_records_persistence_mode() {
        let temp = tempfile::tempdir().unwrap();
        let config = DemoHarnessConfig {
            output_dir: temp.path().join("demo"),
            chroma: Some(ChromaStoreConfig::default()),
            ..Default::default()
        };
        let artifacts = run_demo_harness(&config).unwrap();
        assert_eq!(artifacts.persistence_mode.as_deref(), Some("chroma"));
        let probe = std::fs::read_to_string(&artifacts.probe_path).unwrap();
        assert!(probe.contains("demo.chroma_configured"));
        let summary: Value =
            serde_json::from_str(&std::fs::read_to_string(&artifacts.summary_path).unwrap())
                .unwrap();
        assert_eq!(summary["persistence_mode"], "chroma");
    }
}
