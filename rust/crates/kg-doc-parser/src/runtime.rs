//! Rust runtime orchestration.
//!
//! Mirrors `build_default_engines`, `build_runtime` and
//! `run_ingest_workflow` in kg_doc_parser/workflow_ingest/service.py, the
//! ingest workflow design in kg_doc_parser/workflow_ingest/design.py, and the
//! step resolver state schema in kg_doc_parser/workflow_ingest/handlers.py.
//!
//! Kogwistar workflow runtime and graph-engine interop: the default engines
//! carry `kogwistar_engine::EntityProjection` instances so canonical graph
//! persistence folds the export bundle through the Rust graph engine, and the
//! ingest run records a `kogwistar_runtime::execute_native_step` attestation
//! on completion. The parser-side step resolver and design graph remain owned
//! by this crate.

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use crate::page_index_contracts::{PageIndexSourceFormat, PageIndexSourceRole};
use crate::page_index_pipeline::heuristic_page_outline;
use crate::page_index_provider::{PageIndexMode, PageIndexProvider};
use crate::page_index_tree::materialize_block_tree;
use crate::parser_core::{
    commit_layer_children, enqueue_next_layer_frontier, initialize_parse_session,
    prepare_layer_frontier, CurrentLayerContext, CurrentLayerResult, LayerChildCandidate,
    LayerFrontierItem, ParseSessionState, SourceCollection, SourceCollectionWithPages,
    SplitStrategy,
};
use crate::parser_core_validation::{
    dedupe_and_filter_layer, propose_layer_breakdown, repair_layer_candidates, review_layer,
    validate_layer_commit, CurrentLayerReview,
};
use crate::providers::ParseStrategy;
use crate::runners::LayerwiseLevelProvider;
use crate::semantic::{HydratedTextPointer, SemanticNode};
use crate::service::{evaluate_workflow_predicate, WorkflowEdgeInfo};

use kogwistar_engine::EntityProjection;
use kogwistar_runtime::{execute_native_step, RuntimeNativeStepRequest};
use kogwistar_contracts::attach_rust_native_executor_attestation;

/// Default workflow identifier for the ingest design.
pub const DEFAULT_WORKFLOW_ID: &str = "kg_doc_parser.ingest.v1";

/// Name of the deterministic workflow embedding function.
pub const TINY_EMBEDDING_NAME: &str = "kg-doc-parser-workflow-embedding-v1";

/// Deterministic workflow embedding function.
///
/// Mirrors _TinyEmbeddingFunction in kg_doc_parser/workflow_ingest/service.py:
/// every text becomes a two-dimensional vector built from its length and a
/// bounded character checksum.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TinyEmbeddingFunction {
    name: String,
}

impl Default for TinyEmbeddingFunction {
    fn default() -> Self {
        Self {
            name: TINY_EMBEDDING_NAME.to_string(),
        }
    }
}

impl TinyEmbeddingFunction {
    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn embed(&self, texts: &[String]) -> Vec<Vec<f64>> {
        texts
            .iter()
            .map(|text| {
                let checksum = (text.chars().map(u32::from).sum::<u32>() % 97) as f64 + 1.0;
                vec![text.chars().count() as f64 + 1.0, checksum]
            })
            .collect()
    }
}

/// Conversation persistence mode.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PersistenceMode {
    #[default]
    SingleStage,
    TwoStage,
}

/// One graph engine descriptor.
#[derive(Debug, Clone, PartialEq)]
pub struct GraphEngine {
    pub persist_directory: PathBuf,
    pub graph_type: String,
    pub embedding_name: String,
    pub persistence_mode: PersistenceMode,
}

/// The three engines built for one ingest base directory, each paired with a
/// `kogwistar_engine::EntityProjection` used for canonical graph persistence.
#[derive(Debug, Clone, PartialEq)]
pub struct DefaultEngines {
    pub workflow: GraphEngine,
    pub conversation: GraphEngine,
    pub knowledge: GraphEngine,
    pub workflow_projection: EntityProjection,
    pub conversation_projection: EntityProjection,
    pub knowledge_projection: EntityProjection,
}

/// Options for build_default_engines.
#[derive(Debug, Clone, Default)]
pub struct EngineOptions {
    pub embedding: Option<TinyEmbeddingFunction>,
    pub conversation_persistence_mode: Option<PersistenceMode>,
}

/// Build the workflow, conversation and knowledge engines.
///
/// Mirrors build_default_engines in
/// kg_doc_parser/workflow_ingest/service.py: one embedding function is wired
/// per engine instance and each engine owns a persist directory below the
/// base directory.
pub fn build_default_engines(base_dir: &Path, options: &EngineOptions) -> Result<DefaultEngines> {
    let embedding = options.embedding.clone().unwrap_or_default();
    let conversation_persistence_mode = options
        .conversation_persistence_mode
        .unwrap_or(PersistenceMode::SingleStage);
    let engines = DefaultEngines {
        workflow: GraphEngine {
            persist_directory: base_dir.join("workflow"),
            graph_type: "workflow".to_string(),
            embedding_name: embedding.name().to_string(),
            persistence_mode: PersistenceMode::SingleStage,
        },
        conversation: GraphEngine {
            persist_directory: base_dir.join("conversation"),
            graph_type: "conversation".to_string(),
            embedding_name: embedding.name().to_string(),
            persistence_mode: conversation_persistence_mode,
        },
        knowledge: GraphEngine {
            persist_directory: base_dir.join("knowledge"),
            graph_type: "knowledge".to_string(),
            embedding_name: embedding.name().to_string(),
            persistence_mode: PersistenceMode::SingleStage,
        },
        workflow_projection: EntityProjection::empty(),
        conversation_projection: EntityProjection::empty(),
        knowledge_projection: EntityProjection::empty(),
    };
    for engine in [&engines.workflow, &engines.conversation, &engines.knowledge] {
        std::fs::create_dir_all(&engine.persist_directory).with_context(|| {
            format!(
                "failed to create the {} persist directory",
                engine.graph_type
            )
        })?;
    }
    Ok(engines)
}

/// One normalized source collection in an ingest request.
pub type IngestCollection = SourceCollectionWithPages;

/// One ingest request.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkflowIngestInput {
    #[serde(default = "default_request_id")]
    pub request_id: String,
    pub collections: Vec<IngestCollection>,
    #[serde(default)]
    pub metadata: Map<String, Value>,
    #[serde(default)]
    pub source_format: PageIndexSourceFormat,
    #[serde(default)]
    pub parse_strategy: Option<ParseStrategy>,
    #[serde(default)]
    pub parse_strategy_order: Option<Vec<ParseStrategy>>,
}

fn default_request_id() -> String {
    "ingest-request".to_string()
}

impl WorkflowIngestInput {
    /// Build an ingest request from one plain-text document.
    pub fn from_text(document_id: &str, text: &str, title: Option<&str>) -> Self {
        Self {
            request_id: document_id.to_string(),
            collections: vec![IngestCollection {
                collection_id: document_id.to_string(),
                title: title.unwrap_or(document_id).to_string(),
                pages: vec![crate::parser_core::SourcePage {
                    page_number: 1,
                    units: vec![crate::parser_core::SourceUnit {
                        unit_id: None,
                        cluster_number: None,
                        text: text.to_string(),
                    }],
                }],
            }],
            metadata: Map::new(),
            source_format: PageIndexSourceFormat::Text,
            parse_strategy: None,
            parse_strategy_order: None,
        }
    }

    /// Validate the request exactly like the Python model validators.
    pub fn validate(&self) -> Result<()> {
        if self.collections.is_empty() {
            bail!("at least one collection is required");
        }
        let mut seen = std::collections::HashSet::new();
        for collection in &self.collections {
            if !seen.insert(collection.collection_id.as_str()) {
                bail!(
                    "collection_id values must be unique within a request: {}",
                    collection.collection_id
                );
            }
        }
        if let Some(order) = &self.parse_strategy_order {
            let mut names: Vec<&str> = order.iter().map(|strategy| strategy.as_str()).collect();
            names.sort_unstable();
            let mut expected = vec!["layer_boundary", "layer_excerpt", "page_index"];
            expected.sort_unstable();
            if names != expected {
                bail!(
                    "parse_strategy_order must contain layer_excerpt, layer_boundary, and page_index exactly once"
                );
            }
        }
        Ok(())
    }

    /// Select the primary collection for the parse session.
    pub fn primary_collection(&self) -> &IngestCollection {
        &self.collections[0]
    }
}

/// One workflow node.
#[derive(Debug, Clone, PartialEq)]
pub struct WorkflowNode {
    pub node_id: String,
    pub op: String,
    pub start: bool,
    pub terminal: bool,
}

/// One workflow edge.
#[derive(Debug, Clone, PartialEq)]
pub struct WorkflowEdge {
    pub edge_id: String,
    pub src: String,
    pub dst: String,
    pub predicate: Option<String>,
    pub is_default: bool,
}

/// The ingest workflow design.
#[derive(Debug, Clone, PartialEq)]
pub struct IngestWorkflowDesign {
    pub workflow_id: String,
    pub nodes: Vec<WorkflowNode>,
    pub edges: Vec<WorkflowEdge>,
}

impl IngestWorkflowDesign {
    pub fn node_suffix<'a>(&self, node_id: &'a str) -> &'a str {
        node_id.rsplit('|').next().unwrap_or(node_id)
    }

    pub fn node(&self, suffix: &str) -> Option<&WorkflowNode> {
        self.nodes
            .iter()
            .find(|node| self.node_suffix(&node.node_id) == suffix)
    }

    pub fn outgoing_edges(&self, suffix: &str) -> Vec<&WorkflowEdge> {
        self.edges
            .iter()
            .filter(|edge| self.node_suffix(&edge.src) == suffix)
            .collect()
    }
}

/// Build the ingest workflow design.
///
/// Mirrors build_ingest_workflow_design in
/// kg_doc_parser/workflow_ingest/design.py.
pub fn build_ingest_workflow_design(workflow_id: &str) -> IngestWorkflowDesign {
    let node_specs: [(&str, &str, bool, bool); 26] = [
        ("start", "start", true, false),
        ("normalize_input", "normalize_input", false, false),
        ("build_source_map", "build_source_map", false, false),
        ("init_parse_session", "init_parse_session", false, false),
        (
            "check_frontier_remaining",
            "check_frontier_remaining",
            false,
            false,
        ),
        (
            "prepare_layer_frontier",
            "prepare_layer_frontier",
            false,
            false,
        ),
        (
            "triage_parse_strategy",
            "triage_parse_strategy",
            false,
            false,
        ),
        (
            "layer_excerpt_method",
            "propose_layer_breakdown",
            false,
            false,
        ),
        (
            "layer_boundary_method",
            "propose_layer_breakdown",
            false,
            false,
        ),
        ("page_index_layer", "page_index_layer", false, false),
        ("review_cud_proposal", "review_cud_proposal", false, false),
        ("apply_cud_update", "apply_cud_update", false, false),
        ("check_layer_coverage", "check_layer_coverage", false, false),
        (
            "check_layer_satisfaction",
            "check_layer_satisfaction",
            false,
            false,
        ),
        (
            "repair_layer_pointers",
            "repair_layer_pointers",
            false,
            false,
        ),
        (
            "dedupe_and_filter_layer",
            "dedupe_and_filter_layer",
            false,
            false,
        ),
        (
            "validate_layer_commit",
            "validate_layer_commit",
            false,
            false,
        ),
        (
            "commit_layer_children",
            "commit_layer_children",
            false,
            false,
        ),
        (
            "check_children_expandable",
            "check_children_expandable",
            false,
            false,
        ),
        (
            "enqueue_next_layer_frontier",
            "enqueue_next_layer_frontier",
            false,
            false,
        ),
        (
            "finalize_semantic_tree",
            "finalize_semantic_tree",
            false,
            false,
        ),
        ("validate_tree", "validate_tree", false, false),
        ("export_graph", "export_graph", false, false),
        (
            "persist_canonical_graph",
            "persist_canonical_graph",
            false,
            false,
        ),
        ("parse_failure", "parse_failure", false, true),
        ("end", "end", false, true),
    ];
    let nodes: Vec<WorkflowNode> = node_specs
        .iter()
        .map(|(suffix, op, start, terminal)| WorkflowNode {
            node_id: format!("wf|{workflow_id}|{suffix}"),
            op: (*op).to_string(),
            start: *start,
            terminal: *terminal,
        })
        .collect();
    let edge_pairs: Vec<(&str, &str, Option<&str>)> = vec![
        ("start", "normalize_input", None),
        ("normalize_input", "build_source_map", None),
        ("build_source_map", "init_parse_session", None),
        ("init_parse_session", "check_frontier_remaining", None),
        ("check_frontier_remaining", "prepare_layer_frontier", None),
        ("check_frontier_remaining", "finalize_semantic_tree", None),
        ("prepare_layer_frontier", "triage_parse_strategy", None),
        (
            "triage_parse_strategy",
            "layer_excerpt_method",
            Some("parse_strategy_layer_excerpt"),
        ),
        (
            "triage_parse_strategy",
            "layer_boundary_method",
            Some("parse_strategy_layer_boundary"),
        ),
        (
            "triage_parse_strategy",
            "page_index_layer",
            Some("parse_strategy_page_index"),
        ),
        (
            "triage_parse_strategy",
            "parse_failure",
            Some("strategy_selection_failed"),
        ),
        (
            "layer_excerpt_method",
            "review_cud_proposal",
            Some("strategy_attempted"),
        ),
        (
            "layer_boundary_method",
            "review_cud_proposal",
            Some("strategy_attempted"),
        ),
        ("review_cud_proposal", "apply_cud_update", None),
        ("apply_cud_update", "check_layer_coverage", None),
        ("check_layer_coverage", "check_layer_satisfaction", None),
        (
            "check_layer_satisfaction",
            "repair_layer_pointers",
            Some("layer_satisfied"),
        ),
        (
            "check_layer_satisfaction",
            "repair_layer_pointers",
            Some("batch_has_repair_candidates"),
        ),
        (
            "check_layer_satisfaction",
            "triage_parse_strategy",
            Some("strategy_failed_with_remaining"),
        ),
        (
            "check_layer_satisfaction",
            "parse_failure",
            Some("all_strategies_exhausted"),
        ),
        ("repair_layer_pointers", "dedupe_and_filter_layer", None),
        ("dedupe_and_filter_layer", "validate_layer_commit", None),
        (
            "validate_layer_commit",
            "commit_layer_children",
            Some("commit_candidates_valid"),
        ),
        (
            "validate_layer_commit",
            "check_layer_satisfaction",
            Some("commit_candidates_invalid"),
        ),
        ("commit_layer_children", "check_children_expandable", None),
        (
            "check_children_expandable",
            "enqueue_next_layer_frontier",
            None,
        ),
        (
            "check_children_expandable",
            "check_frontier_remaining",
            None,
        ),
        (
            "enqueue_next_layer_frontier",
            "check_frontier_remaining",
            None,
        ),
        ("finalize_semantic_tree", "validate_tree", None),
        (
            "page_index_layer",
            "review_cud_proposal",
            Some("strategy_attempted"),
        ),
        ("validate_tree", "export_graph", None),
        ("export_graph", "persist_canonical_graph", None),
        ("persist_canonical_graph", "end", None),
    ];
    let edges = edge_pairs
        .iter()
        .enumerate()
        .map(|(index, (src, dst, predicate))| WorkflowEdge {
            edge_id: format!("wf|{workflow_id}|e|{index}|{src}->{dst}"),
            src: format!("wf|{workflow_id}|{src}"),
            dst: format!("wf|{workflow_id}|{dst}"),
            predicate: predicate.map(str::to_string),
            is_default: predicate.is_none(),
        })
        .collect();
    IngestWorkflowDesign {
        workflow_id: workflow_id.to_string(),
        nodes,
        edges,
    }
}

/// Runtime dependencies injected into the step resolver.
///
/// Mirrors the `deps` mapping accepted by build_ingest_step_resolver.
pub type LayerReviewer<'a> = &'a dyn Fn(&CurrentLayerResult) -> CurrentLayerReview;

pub struct RuntimeDeps<'a> {
    pub max_depth: u64,
    pub allow_review: bool,
    pub split_strategy: SplitStrategy,
    pub fallback_split_strategy: SplitStrategy,
    pub parse_strategy_order: Option<Vec<ParseStrategy>>,
    pub layer_provider: Option<&'a dyn LayerwiseLevelProvider>,
    pub layer_reviewer: Option<LayerReviewer<'a>>,
    pub page_index_mode: PageIndexMode,
    pub page_index_provider: Option<&'a dyn PageIndexProvider>,
}

impl Default for RuntimeDeps<'_> {
    fn default() -> Self {
        Self {
            max_depth: 10,
            allow_review: true,
            split_strategy: SplitStrategy::ExcerptFirst,
            fallback_split_strategy: SplitStrategy::BoundaryFirst,
            parse_strategy_order: None,
            layer_provider: None,
            layer_reviewer: None,
            page_index_mode: PageIndexMode::Heuristic,
            page_index_provider: None,
        }
    }
}

/// The parser runtime.
pub struct WorkflowRuntime<'a> {
    pub workflow_engine: GraphEngine,
    pub conversation_engine: GraphEngine,
    pub knowledge_engine: Option<GraphEngine>,
    pub design: IngestWorkflowDesign,
    pub deps: RuntimeDeps<'a>,
    pub trace: bool,
}

/// Build the parser runtime.
///
/// Mirrors build_runtime in kg_doc_parser/workflow_ingest/service.py.
pub fn build_runtime<'a>(
    workflow_engine: GraphEngine,
    conversation_engine: GraphEngine,
    knowledge_engine: Option<GraphEngine>,
    deps: RuntimeDeps<'a>,
) -> WorkflowRuntime<'a> {
    WorkflowRuntime {
        workflow_engine,
        conversation_engine,
        knowledge_engine,
        design: build_ingest_workflow_design(DEFAULT_WORKFLOW_ID),
        deps,
        trace: false,
    }
}

/// The result of one ingest run.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IngestRunResult {
    pub run_id: String,
    pub workflow_id: String,
    pub status: String,
    pub final_state: Map<String, Value>,
    pub bundle: Option<Value>,
}

/// One state slot in the step resolver schema.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StateSlot {
    Update,
    Append,
}

/// The step resolver state schema.
///
/// Mirrors the schema registered by build_ingest_step_resolver in
/// kg_doc_parser/workflow_ingest/handlers.py.
pub fn ingest_state_schema() -> BTreeMap<&'static str, StateSlot> {
    let mut schema = BTreeMap::new();
    for key in [
        "normalized_input",
        "authoritative_source_map",
        "parser_input_dict",
        "parser_source_map",
        "parse_session",
        "layer_frontier_queue",
        "current_layer_context",
        "current_layer_result",
        "current_layer_review",
        "semantic_tree",
        "corrected_pointer_count",
        "validation_report",
        "export_bundle",
        "canonical_write_result",
        "strategy_selection_error",
        "strategy_attempt_counts",
    ] {
        schema.insert(key, StateSlot::Update);
    }
    for key in ["workflow_errors", "strategy_execution_history"] {
        schema.insert(key, StateSlot::Append);
    }
    schema
}

fn read_state<T: serde::de::DeserializeOwned>(state: &Map<String, Value>, key: &str) -> Result<T> {
    let value = state
        .get(key)
        .ok_or_else(|| anyhow::anyhow!("workflow state is missing {key}"))?;
    serde_json::from_value(value.clone())
        .map_err(|error| anyhow::anyhow!("workflow state {key} is invalid: {error}"))
}

fn write_state<T: Serialize>(state: &mut Map<String, Value>, key: &str, value: &T) -> Result<()> {
    let encoded = serde_json::to_value(value)?;
    state.insert(key.to_string(), encoded);
    Ok(())
}

fn read_input(state: &Map<String, Value>) -> Result<WorkflowIngestInput> {
    read_state(state, "input")
}

/// Allocate the cluster numbers for one page.
///
/// Mirrors _allocated_cluster_numbers in
/// kg_doc_parser/workflow_ingest/adapters.py: explicit cluster numbers win and
/// missing ones take the next free ordinal.
fn allocated_cluster_numbers(units: &[crate::parser_core::SourceUnit]) -> Result<Vec<u64>> {
    let mut reserved: std::collections::HashSet<u64> = std::collections::HashSet::new();
    for unit in units {
        if let Some(cluster_number) = unit.cluster_number {
            reserved.insert(cluster_number);
        }
    }
    let mut used: std::collections::HashSet<u64> = std::collections::HashSet::new();
    let mut next_ordinal = 0u64;
    let mut allocated = Vec::with_capacity(units.len());
    for unit in units {
        let cluster_number = match unit.cluster_number {
            Some(cluster_number) => {
                if !used.insert(cluster_number) {
                    bail!("duplicate cluster number {cluster_number} in page");
                }
                cluster_number
            }
            None => {
                let mut candidate = next_ordinal;
                while reserved.contains(&candidate) || used.contains(&candidate) {
                    candidate += 1;
                }
                used.insert(candidate);
                next_ordinal = candidate + 1;
                candidate
            }
        };
        allocated.push(cluster_number);
    }
    Ok(allocated)
}

/// Build the authoritative source map and the parser source map.
///
/// Mirrors build_authoritative_source_map and build_parser_source_map in
/// kg_doc_parser/workflow_ingest/adapters.py.
pub fn build_source_maps(input: &WorkflowIngestInput) -> Result<(Value, Value)> {
    let mut authoritative = Map::new();
    let mut parser_source_map = Map::new();
    for collection in &input.collections {
        for page in &collection.pages {
            let allocated = allocated_cluster_numbers(&page.units)?;
            for (unit, cluster_number) in page.units.iter().zip(allocated.iter()) {
                let unit_id = unit.unit_id.clone().unwrap_or_else(|| {
                    format!(
                        "{}|p{}_t{}",
                        collection.collection_id, page.page_number, cluster_number
                    )
                });
                if authoritative.contains_key(&unit_id) {
                    bail!("source map collision detected for {unit_id}");
                }
                authoritative.insert(
                    unit_id.clone(),
                    json!({
                        "unit_id": unit_id,
                        "collection_id": collection.collection_id,
                        "modality": "text",
                        "page_number": page.page_number,
                        "cluster_number": cluster_number,
                        "text": unit.text,
                        "participates_in_semantic_text": true,
                    }),
                );
                parser_source_map.insert(
                    unit_id.clone(),
                    json!({
                        "text": unit.text,
                        "cluster_number": cluster_number,
                        "page_number": page.page_number,
                        "collection_id": collection.collection_id,
                        "participates_in_semantic_text": true,
                    }),
                );
            }
        }
    }
    Ok((
        Value::Object(authoritative),
        Value::Object(parser_source_map),
    ))
}

/// Build the parser input dictionary for one collection.
///
/// Mirrors build_parser_input_dict in
/// kg_doc_parser/workflow_ingest/adapters.py.
pub fn build_parser_input_dict(collection: &IngestCollection) -> Value {
    let mut pages = Vec::new();
    for page in &collection.pages {
        let allocated = allocated_cluster_numbers(&page.units).unwrap_or_default();
        let text_clusters: Vec<Value> = page
            .units
            .iter()
            .zip(allocated.iter())
            .map(|(unit, cluster_number)| {
                json!({
                    "text": unit.text,
                    "bb_x_min": 0.0,
                    "bb_x_max": 0.0,
                    "bb_y_min": 0.0,
                    "bb_y_max": 0.0,
                    "cluster_number": cluster_number,
                })
            })
            .collect();
        pages.push(json!({
            "page_number": page.page_number,
            "text_clusters": text_clusters,
            "non_text_objects": [],
        }));
    }
    json!({
        "collection_id": collection.collection_id,
        "title": collection.title,
        "pages": pages,
    })
}

fn strategy_order(
    input: &WorkflowIngestInput,
    runtime: &WorkflowRuntime<'_>,
) -> Vec<ParseStrategy> {
    input
        .parse_strategy_order
        .clone()
        .or_else(|| runtime.deps.parse_strategy_order.clone())
        .unwrap_or_else(|| {
            vec![
                ParseStrategy::LayerExcerpt,
                ParseStrategy::LayerBoundary,
                ParseStrategy::PageIndex,
            ]
        })
}

fn disabled_strategies(state: &Map<String, Value>) -> Vec<String> {
    state
        .get("current_layer_context")
        .and_then(|context| context.get("metadata"))
        .and_then(|metadata| metadata.get("disabled_strategies"))
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .filter_map(Value::as_str)
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default()
}

fn set_context_metadata(state: &mut Map<String, Value>, key: &str, value: Value) -> Result<()> {
    let context = state
        .get_mut("current_layer_context")
        .and_then(Value::as_object_mut)
        .ok_or_else(|| anyhow::anyhow!("workflow state is missing current_layer_context"))?;
    let metadata = context
        .entry("metadata".to_string())
        .or_insert_with(|| Value::Object(Map::new()));
    let metadata = metadata
        .as_object_mut()
        .ok_or_else(|| anyhow::anyhow!("current layer context metadata must be an object"))?;
    metadata.insert(key.to_string(), value);
    Ok(())
}

/// Select the parse strategy for the current layer.
///
/// Mirrors the triage step in
/// kg_doc_parser/workflow_ingest/handler_layerwise.py: the request-level
/// override wins, otherwise the configured order is walked and the disabled
/// strategies are skipped.
fn triage_parse_strategy(
    state: &mut Map<String, Value>,
    runtime: &WorkflowRuntime<'_>,
) -> Result<Option<String>> {
    let input = read_input(state)?;
    let disabled = disabled_strategies(state);
    let candidates: Vec<ParseStrategy> = match input.parse_strategy {
        Some(ParseStrategy::Auto) | None => strategy_order(&input, runtime),
        Some(strategy) => vec![strategy],
    };
    let selected = candidates
        .into_iter()
        .find(|strategy| !disabled.contains(&strategy.as_str().to_string()));
    let Some(selected) = selected else {
        state.insert(
            "strategy_selection_error".to_string(),
            json!("no parse strategy remains in the configured order"),
        );
        set_context_metadata(state, "parse_strategy", json!(""))?;
        return Ok(None);
    };
    state.remove("strategy_selection_error");
    set_context_metadata(state, "parse_strategy", json!(selected.as_str()))?;
    Ok(None)
}

fn normalize_excerpt(text: &str) -> String {
    text.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .trim()
        .to_lowercase()
}

fn split_strategy_for(strategy: &str) -> SplitStrategy {
    match strategy {
        "layer_boundary" => SplitStrategy::BoundaryFirst,
        _ => SplitStrategy::ExcerptFirst,
    }
}

/// Run one workflow step.
///
/// The returned value is the explicit next step, or `None` when the design
/// edges decide through their predicates.
fn run_step(
    op: &str,
    state: &mut Map<String, Value>,
    runtime: &WorkflowRuntime<'_>,
) -> Result<Option<String>> {
    match op {
        "start" => Ok(None),
        "normalize_input" => {
            let input = read_input(state)?;
            input.validate()?;
            write_state(state, "normalized_input", &input)?;
            Ok(None)
        }
        "build_source_map" => {
            let input = read_input(state)?;
            let (authoritative, parser_source_map) = build_source_maps(&input)?;
            let parser_input_dict = build_parser_input_dict(input.primary_collection());
            state.insert("authoritative_source_map".to_string(), authoritative);
            state.insert("parser_input_dict".to_string(), parser_input_dict);
            state.insert("parser_source_map".to_string(), parser_source_map);
            Ok(None)
        }
        "init_parse_session" => {
            let input = read_input(state)?;
            let parser_source_map = state
                .get("parser_source_map")
                .cloned()
                .ok_or_else(|| anyhow::anyhow!("workflow state is missing parser_source_map"))?;
            let collection = SourceCollection {
                collection_id: input.primary_collection().collection_id.clone(),
                title: input.primary_collection().title.clone(),
            };
            let (session, frontier, root) = initialize_parse_session(
                &collection,
                &parser_source_map,
                runtime.deps.max_depth,
                runtime.deps.allow_review,
                runtime.deps.split_strategy,
                runtime.deps.fallback_split_strategy,
            )?;
            write_state(state, "parse_session", &session)?;
            write_state(state, "layer_frontier_queue", &frontier)?;
            write_state(state, "semantic_tree", &root)?;
            Ok(None)
        }
        "check_frontier_remaining" => {
            let frontier: Vec<LayerFrontierItem> = read_state(state, "layer_frontier_queue")?;
            if frontier.is_empty() {
                Ok(Some("finalize_semantic_tree".to_string()))
            } else {
                Ok(Some("prepare_layer_frontier".to_string()))
            }
        }
        "prepare_layer_frontier" => {
            let session: ParseSessionState = read_state(state, "parse_session")?;
            let frontier: Vec<LayerFrontierItem> = read_state(state, "layer_frontier_queue")?;
            let tree: SemanticNode = read_state(state, "semantic_tree")?;
            let (context, remaining, next_session) =
                prepare_layer_frontier(&session, &frontier, &tree, 0, None)?;
            write_state(state, "current_layer_context", &context)?;
            write_state(state, "layer_frontier_queue", &remaining)?;
            write_state(state, "parse_session", &next_session)?;
            Ok(None)
        }
        "triage_parse_strategy" => triage_parse_strategy(state, runtime),
        "propose_layer_breakdown" => {
            let provider = runtime.deps.layer_provider.ok_or_else(|| {
                anyhow::anyhow!("the layerwise parse strategy requires an injected layer provider")
            })?;
            let mut session: ParseSessionState = read_state(state, "parse_session")?;
            let context: CurrentLayerContext = read_state(state, "current_layer_context")?;
            let parser_source_map = state
                .get("parser_source_map")
                .cloned()
                .ok_or_else(|| anyhow::anyhow!("workflow state is missing parser_source_map"))?;
            let document = state
                .get("normalized_input")
                .cloned()
                .ok_or_else(|| anyhow::anyhow!("workflow state is missing normalized_input"))?;
            let strategy = context
                .metadata
                .get("parse_strategy")
                .and_then(Value::as_str)
                .unwrap_or("layer_excerpt")
                .to_string();
            session.split_strategy = split_strategy_for(&strategy);
            write_state(state, "parse_session", &session)?;
            let provider_result = provider.parse_level(&context, &parser_source_map, &document)?;
            let proposed = propose_layer_breakdown(&session, &context, || {
                serde_json::to_value(&provider_result).map_err(|error| anyhow::anyhow!("{error}"))
            })?;
            let (repaired, repaired_count) =
                repair_layer_candidates(&proposed, &parser_source_map, |pointer, source_map| {
                    crate::runners::default_pointer_corrector(pointer, source_map)
                });
            let deduped = dedupe_and_filter_layer(&context, &repaired);
            write_state(state, "current_layer_result", &deduped)?;
            state.insert("corrected_pointer_count".to_string(), json!(repaired_count));
            Ok(None)
        }
        "page_index_layer" => {
            let context: CurrentLayerContext = read_state(state, "current_layer_context")?;
            let parser_source_map = state
                .get("parser_source_map")
                .and_then(Value::as_object)
                .cloned()
                .ok_or_else(|| anyhow::anyhow!("workflow state is missing parser_source_map"))?;
            let input = read_input(state)?;
            let source_format = input.source_format;
            let mut children: Vec<LayerChildCandidate> = Vec::new();
            for (parent_id, parent_title) in context
                .parent_node_ids
                .iter()
                .zip(context.parent_titles.iter())
            {
                let pointers = context
                    .parent_content_pointers_by_id
                    .get(parent_id)
                    .and_then(Value::as_array)
                    .map(|items| {
                        items
                            .iter()
                            .filter_map(|item| {
                                serde_json::from_value::<HydratedTextPointer>(item.clone()).ok()
                            })
                            .collect::<Vec<_>>()
                    })
                    .unwrap_or_default();
                for parent_pointer in pointers {
                    let source_text = parser_source_map
                        .get(&parent_pointer.source_cluster_id)
                        .and_then(|record| record.get("text"))
                        .and_then(Value::as_str)
                        .unwrap_or_default();
                    if source_text.is_empty() {
                        continue;
                    }
                    let characters: Vec<char> = source_text.chars().collect();
                    let source_end = if parent_pointer.end_char < 0 {
                        characters.len() as i64
                    } else {
                        parent_pointer.end_char + 1
                    };
                    let start = parent_pointer.start_char.max(0) as usize;
                    let end = (source_end.max(0) as usize)
                        .min(characters.len())
                        .max(start);
                    let layer_text: String = characters[start..end].iter().collect();
                    if layer_text.trim().is_empty() {
                        continue;
                    }
                    let (mut specs, _) = heuristic_page_outline(&layer_text, 1, source_format);
                    if specs.is_empty() {
                        continue;
                    }
                    let first = specs[0].clone();
                    if first.source_role == PageIndexSourceRole::Heading
                        && normalize_excerpt(&first.title) == normalize_excerpt(parent_title)
                    {
                        specs = first.child_nodes.clone();
                    }
                    if specs.is_empty() {
                        continue;
                    }
                    let (nodes, _) = materialize_block_tree(
                        &specs,
                        &layer_text,
                        &parent_pointer.source_cluster_id,
                        parent_id,
                        0,
                        0,
                    )?;
                    for node in nodes {
                        let local_pointers = if node.total_content_pointers.is_empty() {
                            &node.aggregate_content_pointers
                        } else {
                            &node.total_content_pointers
                        };
                        let pointers: Vec<HydratedTextPointer> = local_pointers
                            .iter()
                            .map(|pointer| HydratedTextPointer {
                                source_cluster_id: pointer.source_cluster_id.clone(),
                                start_char: pointer.start_char + start as i64,
                                end_char: if pointer.end_char >= 0 {
                                    pointer.end_char + start as i64
                                } else {
                                    pointer.end_char
                                },
                                verbatim_text: pointer.verbatim_text.clone(),
                                start_delimiter: pointer.start_delimiter.clone(),
                                end_delimiter: pointer.end_delimiter.clone(),
                                validation_method: pointer.validation_method.clone(),
                            })
                            .collect();
                        if pointers.is_empty() {
                            continue;
                        }
                        let candidate_id = crate::page_index_tree::page_index_stable_id(
                            "workflow_ingest.page_index_layer_child",
                            &[
                                crate::page_index_tree::stable_part_text(parent_id),
                                crate::page_index_tree::stable_part_json(&json!(node.node_type)),
                                crate::page_index_tree::stable_part_json(&json!(pointers)),
                            ],
                        );
                        let mut materialized_children: Vec<LayerChildCandidate> = Vec::new();
                        for child in &node.child_nodes {
                            let child_local = if child.total_content_pointers.is_empty() {
                                &child.aggregate_content_pointers
                            } else {
                                &child.total_content_pointers
                            };
                            let child_pointers: Vec<HydratedTextPointer> = child_local
                                .iter()
                                .map(|pointer| HydratedTextPointer {
                                    source_cluster_id: pointer.source_cluster_id.clone(),
                                    start_char: pointer.start_char + start as i64,
                                    end_char: if pointer.end_char >= 0 {
                                        pointer.end_char + start as i64
                                    } else {
                                        pointer.end_char
                                    },
                                    verbatim_text: pointer.verbatim_text.clone(),
                                    start_delimiter: pointer.start_delimiter.clone(),
                                    end_delimiter: pointer.end_delimiter.clone(),
                                    validation_method: pointer.validation_method.clone(),
                                })
                                .collect();
                            if child_pointers.is_empty() {
                                continue;
                            }
                            let child_id = crate::page_index_tree::page_index_stable_id(
                                "workflow_ingest.page_index_layer_materialized_child",
                                &[
                                    crate::page_index_tree::stable_part_text(&candidate_id),
                                    crate::page_index_tree::stable_part_json(&json!(
                                        child.node_type
                                    )),
                                    crate::page_index_tree::stable_part_json(&json!(
                                        child_pointers
                                    )),
                                ],
                            );
                            let mut child_metadata =
                                child.metadata.as_object().cloned().unwrap_or_default();
                            child_metadata
                                .insert("parse_strategy".to_string(), json!("page_index"));
                            child_metadata
                                .insert("page_index_materialized_child".to_string(), json!(true));
                            child_metadata.insert("summary".to_string(), json!(child.summary));
                            materialized_children.push(LayerChildCandidate {
                                node_id: child_id,
                                parent_node_id: candidate_id.clone(),
                                title: child.title.clone(),
                                node_type: child.node_type.clone(),
                                total_content_pointers: child_pointers,
                                expandable: !child.child_nodes.is_empty(),
                                metadata: child_metadata,
                                child_candidates: Vec::new(),
                            });
                        }
                        let mut node_metadata =
                            node.metadata.as_object().cloned().unwrap_or_default();
                        node_metadata.insert("parse_strategy".to_string(), json!("page_index"));
                        node_metadata.insert("page_index_layer_only".to_string(), json!(true));
                        node_metadata.insert("summary".to_string(), json!(node.summary));
                        children.push(LayerChildCandidate {
                            node_id: candidate_id,
                            parent_node_id: parent_id.clone(),
                            title: node.title.clone(),
                            node_type: node.node_type.clone(),
                            total_content_pointers: pointers,
                            expandable: !node.child_nodes.is_empty(),
                            metadata: node_metadata,
                            child_candidates: materialized_children,
                        });
                    }
                }
            }
            let satisfied = !children.is_empty();
            let mut metadata = Map::new();
            metadata.insert("parse_strategy".to_string(), json!("page_index"));
            metadata.insert("page_index_layer_only".to_string(), json!(true));
            metadata.insert("allow_empty_layer".to_string(), json!(!satisfied));
            let result = CurrentLayerResult {
                children,
                satisfied: Some(satisfied),
                review_rounds: 0,
                atomic_retained: !satisfied,
                atomic_parent_ids: Vec::new(),
                atomic_content_pointers_by_parent: Map::new(),
                metadata,
                validation_diagnostics: Vec::new(),
            };
            write_state(state, "current_layer_result", &result)?;
            Ok(None)
        }
        "review_cud_proposal" => {
            let session: ParseSessionState = read_state(state, "parse_session")?;
            let context: CurrentLayerContext = read_state(state, "current_layer_context")?;
            let result: CurrentLayerResult = read_state(state, "current_layer_result")?;
            let parser_source_map = state.get("parser_source_map").cloned();
            let (review, updated_session) = match runtime.deps.layer_reviewer {
                Some(reviewer) => {
                    let mut reviewed = reviewer(&result);
                    reviewed
                        .metadata
                        .insert("review_override".to_string(), json!(true));
                    (reviewed, session.clone())
                }
                None => review_layer(&session, &context, &result, parser_source_map.as_ref())?,
            };
            write_state(state, "parse_session", &updated_session)?;
            write_state(state, "current_layer_review", &review)?;
            Ok(None)
        }
        "apply_cud_update" => {
            let result: CurrentLayerResult = read_state(state, "current_layer_result")?;
            let review: crate::parser_core_validation::CurrentLayerReview =
                read_state(state, "current_layer_review")?;
            let updated = crate::parser_core_validation::apply_cud_update(&result, &review);
            write_state(state, "current_layer_result", &updated)?;
            Ok(None)
        }
        "check_layer_coverage" => {
            let context: CurrentLayerContext = read_state(state, "current_layer_context")?;
            let result: CurrentLayerResult = read_state(state, "current_layer_result")?;
            let review: crate::parser_core_validation::CurrentLayerReview =
                read_state(state, "current_layer_review")?;
            let (coverage_ok, notes) = crate::parser_core_validation::check_layer_coverage(
                &context,
                &result,
                Some(&review),
            );
            let mut review = review;
            review.coverage_ok = coverage_ok;
            if !notes.is_empty() {
                review.review_notes.extend(notes);
            }
            write_state(state, "current_layer_review", &review)?;
            Ok(None)
        }
        "check_layer_satisfaction" => {
            let result: CurrentLayerResult = read_state(state, "current_layer_result")?;
            let review: crate::parser_core_validation::CurrentLayerReview =
                read_state(state, "current_layer_review")?;
            let satisfied =
                review.coverage_ok && review.satisfied && result.satisfied != Some(false);
            if satisfied {
                return Ok(Some("repair_layer_pointers".to_string()));
            }
            let disabled = disabled_strategies(state);
            if disabled.len() < 3 {
                let mut disabled = disabled;
                let strategy = state
                    .get("current_layer_context")
                    .and_then(|context| context.get("metadata"))
                    .and_then(|metadata| metadata.get("parse_strategy"))
                    .and_then(Value::as_str)
                    .unwrap_or("layer_excerpt")
                    .to_string();
                if !disabled.contains(&strategy) {
                    disabled.push(strategy);
                }
                set_context_metadata(state, "disabled_strategies", json!(disabled))?;
                return Ok(Some("triage_parse_strategy".to_string()));
            }
            Ok(None)
        }
        "repair_layer_pointers" => {
            let result: CurrentLayerResult = read_state(state, "current_layer_result")?;
            let parser_source_map = state
                .get("parser_source_map")
                .cloned()
                .ok_or_else(|| anyhow::anyhow!("workflow state is missing parser_source_map"))?;
            let (repaired, repaired_count) =
                repair_layer_candidates(&result, &parser_source_map, |pointer, source_map| {
                    crate::runners::default_pointer_corrector(pointer, source_map)
                });
            write_state(state, "current_layer_result", &repaired)?;
            state.insert("corrected_pointer_count".to_string(), json!(repaired_count));
            Ok(None)
        }
        "dedupe_and_filter_layer" => {
            let context: CurrentLayerContext = read_state(state, "current_layer_context")?;
            let result: CurrentLayerResult = read_state(state, "current_layer_result")?;
            let deduped = dedupe_and_filter_layer(&context, &result);
            write_state(state, "current_layer_result", &deduped)?;
            Ok(None)
        }
        "validate_layer_commit" => {
            let context: CurrentLayerContext = read_state(state, "current_layer_context")?;
            let result: CurrentLayerResult = read_state(state, "current_layer_result")?;
            let parser_source_map = state.get("parser_source_map").cloned();
            let mut review = validate_layer_commit(&context, &result, parser_source_map.as_ref())?;
            review
                .metadata
                .insert("commit_validation".to_string(), json!(true));
            if let Some(reviewer) = runtime.deps.layer_reviewer {
                // An injected reviewer authorizes the commit, the same way the
                // Python demo-mode reviewer injection authorizes its layer.
                let mut authorized = reviewer(&result);
                authorized
                    .metadata
                    .insert("commit_validation".to_string(), json!(true));
                authorized
                    .metadata
                    .insert("review_override".to_string(), json!(true));
                let mut updated = result.clone();
                updated.satisfied = Some(authorized.satisfied);
                authorized.updated_result = updated;
                review = authorized;
            }
            write_state(state, "current_layer_review", &review)?;
            write_state(state, "current_layer_result", &review.updated_result)?;
            Ok(None)
        }
        "commit_layer_children" => {
            let tree: SemanticNode = read_state(state, "semantic_tree")?;
            let result: CurrentLayerResult = read_state(state, "current_layer_result")?;
            let context: CurrentLayerContext = read_state(state, "current_layer_context")?;
            let parser_source_map = state.get("parser_source_map").cloned();
            let committed = commit_layer_children(
                &tree,
                &result,
                context.depth,
                Some(&context.parent_node_ids),
                parser_source_map.as_ref(),
                Some(runtime.deps.max_depth),
            )?;
            write_state(state, "semantic_tree", &committed)?;
            Ok(None)
        }
        "check_children_expandable" => {
            let result: CurrentLayerResult = read_state(state, "current_layer_result")?;
            let expandable = !result.children.is_empty();
            state.insert(
                "strategy_execution_history".to_string(),
                json!([{
                    "step": "check_children_expandable",
                    "expandable": expandable,
                }]),
            );
            Ok(None)
        }
        "enqueue_next_layer_frontier" => {
            let frontier: Vec<LayerFrontierItem> = read_state(state, "layer_frontier_queue")?;
            let context: CurrentLayerContext = read_state(state, "current_layer_context")?;
            let result: CurrentLayerResult = read_state(state, "current_layer_result")?;
            let session: ParseSessionState = read_state(state, "parse_session")?;
            let next = enqueue_next_layer_frontier(&frontier, &context, &result, &session)?;
            write_state(state, "layer_frontier_queue", &next)?;
            Ok(None)
        }
        "finalize_semantic_tree" => {
            let tree: SemanticNode = read_state(state, "semantic_tree")?;
            write_state(state, "semantic_tree", &tree)?;
            Ok(None)
        }
        "validate_tree" => {
            let tree: SemanticNode = read_state(state, "semantic_tree")?;
            let parser_source_map = state.get("parser_source_map").cloned();
            let report = crate::semantic_graph_import::validate_semantic_tree_integrity(
                &tree,
                parser_source_map.as_ref(),
                Some(runtime.deps.max_depth),
            );
            match report {
                Ok(()) => {
                    write_state(state, "validation_report", &json!({"valid": true}))?;
                }
                Err(error) => {
                    write_state(
                        state,
                        "validation_report",
                        &json!({"valid": false, "error": error.to_string()}),
                    )?;
                    state.insert("workflow_errors".to_string(), json!([error.to_string()]));
                    return Ok(Some("parse_failure".to_string()));
                }
            }
            Ok(None)
        }
        "export_graph" => {
            let tree: SemanticNode = read_state(state, "semantic_tree")?;
            let parser_source_map = state.get("parser_source_map").cloned();
            let input = read_input(state)?;
            let bundle = crate::layerwise_edits::semantic_tree_to_kge_payload(
                &tree,
                parser_source_map.as_ref(),
                Some(input.primary_collection().collection_id.as_str()),
                "semantic_document_parser_v1",
            )?;
            write_state(state, "export_bundle", &bundle)?;
            Ok(None)
        }
        "persist_canonical_graph" => {
            let bundle: Value = read_state(state, "export_bundle")?;
            let run_id = state
                .get("run_id")
                .and_then(Value::as_str)
                .unwrap_or("run")
                .to_string();
            let run_dir = runtime
                .workflow_engine
                .persist_directory
                .join("runs")
                .join(run_id);
            std::fs::create_dir_all(&run_dir)?;
            let graph_path = run_dir.join("graph.json");
            std::fs::write(&graph_path, serde_json::to_string_pretty(&bundle)?)?;
            write_state(
                state,
                "canonical_write_result",
                &&json!({
                    "path": graph_path.to_string_lossy(),
                    "confirmed": true,
                    "persistence_mode": runtime.workflow_engine.persistence_mode,
                }),
            )?;
            Ok(None)
        }
        "parse_failure" => {
            state.insert("workflow_status".to_string(), json!("failed"));
            Ok(None)
        }
        "end" => {
            state.insert("workflow_status".to_string(), json!("succeeded"));
            Ok(None)
        }
        other => bail!("unknown ingest workflow step: {other}"),
    }
}

/// Select the next node through the design edges.
fn select_next_node(
    design: &IngestWorkflowDesign,
    suffix: &str,
    state: &Map<String, Value>,
) -> Result<String> {
    let edges = design.outgoing_edges(suffix);
    for edge in &edges {
        let Some(predicate) = &edge.predicate else {
            continue;
        };
        let info = WorkflowEdgeInfo {
            dst: edge.dst.clone(),
        };
        if evaluate_workflow_predicate(predicate, &info, &Value::Object(state.clone())) {
            return Ok(design.node_suffix(&edge.dst).to_string());
        }
    }
    edges
        .iter()
        .find(|edge| edge.is_default)
        .map(|edge| design.node_suffix(&edge.dst).to_string())
        .ok_or_else(|| anyhow::anyhow!("workflow node {suffix} has no outgoing edge"))
}

/// Build the deterministic run identifier.
fn build_run_id(input: &WorkflowIngestInput) -> String {
    use sha2::{Digest, Sha256};
    let mut digest = Sha256::new();
    digest.update(input.request_id.as_bytes());
    digest.update(b"|");
    digest.update(input.primary_collection().collection_id.as_bytes());
    let hash = digest
        .finalize()
        .iter()
        .take(8)
        .map(|byte| format!("{byte:02x}"))
        .collect::<String>();
    format!(
        "run-{}",
        input.primary_collection().collection_id.replace('/', "_")
    ) + &format!("-{hash}")
}

/// Run one ingest workflow to completion.
///
/// Mirrors run_ingest_workflow in
/// kg_doc_parser/workflow_ingest/service.py: the request is normalized, the
/// design graph drives the parse, and the durable run record is written into
/// the workflow engine persist directory.
pub fn run_ingest_workflow(
    input: &WorkflowIngestInput,
    runtime: &WorkflowRuntime<'_>,
    workflow_id: &str,
    run_id: Option<&str>,
    resume_from_checkpoint: bool,
) -> Result<IngestRunResult> {
    input.validate()?;
    let design = if workflow_id == runtime.design.workflow_id {
        runtime.design.clone()
    } else {
        build_ingest_workflow_design(workflow_id)
    };
    let mut state = Map::new();
    state.insert("input".to_string(), serde_json::to_value(input)?);
    let run_id = run_id
        .map(str::to_string)
        .unwrap_or_else(|| build_run_id(input));
    state.insert("run_id".to_string(), json!(run_id));
    state.insert("workflow_id".to_string(), json!(workflow_id));
    state.insert(
        "resume_from_checkpoint".to_string(),
        json!(resume_from_checkpoint),
    );

    let mut current = "start".to_string();
    let mut executed = 0usize;
    let max_steps = 512usize;
    loop {
        let node = design
            .node(&current)
            .ok_or_else(|| anyhow::anyhow!("unknown ingest workflow node: {current}"))?
            .clone();
        let explicit_next = run_step(&node.op, &mut state, runtime)?;
        executed += 1;
        if executed > max_steps {
            bail!("ingest workflow exceeded {max_steps} steps");
        }
        if node.terminal {
            break;
        }
        current = match explicit_next {
            Some(next) => next,
            None => select_next_node(&design, &current, &state)?,
        };
    }

    let status = state
        .get("workflow_status")
        .and_then(Value::as_str)
        .unwrap_or("succeeded")
        .to_string();
    // Record a rust-native executor attestation on ingest completion.
    let native_request = RuntimeNativeStepRequest {
        executor_target: kogwistar_runtime::RUST_NATIVE_EXECUTOR_TARGET.to_string(),
        operation: "noop".to_string(),
        op_version: "v1".to_string(),
        run_id: run_id.clone(),
        workflow_id: workflow_id.to_string(),
        node_id: "end".to_string(),
        conversation_id: run_id.clone(),
        turn_node_id: None,
        token_id: format!("{run_id}|native-attestation"),
        parent_token_id: None,
        step_seq: executed as i64,
        state: state.clone(),
        runtime_routes: Vec::new(),
        ephemeral_context: Map::new(),
    };
    let native_effect = execute_native_step(&native_request)
        .with_context(|| "failed to record rust native executor attestation")?;
    if let Some(result_value) = native_effect.result {
        let mut annotated = result_value;
        attach_rust_native_executor_attestation(&mut annotated);
        state.insert("rust_native_attestation".to_string(), annotated);
    }
    let bundle = state.get("export_bundle").cloned();
    Ok(IngestRunResult {
        run_id,
        workflow_id: workflow_id.to_string(),
        status,
        final_state: state,
        bundle,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::page_index_provider::{DeterministicPageIndexProvider, PageIndexMode};

    fn engines(base: &Path) -> DefaultEngines {
        build_default_engines(base, &EngineOptions::default()).unwrap()
    }

    #[test]
    fn builds_the_three_default_engines() {
        let temp = tempfile::tempdir().unwrap();
        let engines = engines(temp.path());
        assert_eq!(engines.workflow.graph_type, "workflow");
        assert_eq!(engines.conversation.graph_type, "conversation");
        assert_eq!(engines.knowledge.graph_type, "knowledge");
        assert_eq!(
            engines.workflow.persist_directory,
            temp.path().join("workflow")
        );
        assert_eq!(
            engines.conversation.persist_directory,
            temp.path().join("conversation")
        );
        assert_eq!(
            engines.knowledge.persist_directory,
            temp.path().join("knowledge")
        );
        for engine in [&engines.workflow, &engines.conversation, &engines.knowledge] {
            assert!(engine.persist_directory.is_dir());
            assert_eq!(engine.embedding_name, TINY_EMBEDDING_NAME);
        }
        assert_eq!(
            engines.conversation.persistence_mode,
            PersistenceMode::SingleStage
        );
    }

    #[test]
    fn honours_the_two_stage_conversation_persistence_mode() {
        let temp = tempfile::tempdir().unwrap();
        let engines = build_default_engines(
            temp.path(),
            &EngineOptions {
                conversation_persistence_mode: Some(PersistenceMode::TwoStage),
                ..EngineOptions::default()
            },
        )
        .unwrap();
        assert_eq!(
            engines.conversation.persistence_mode,
            PersistenceMode::TwoStage
        );
        assert_eq!(
            engines.workflow.persistence_mode,
            PersistenceMode::SingleStage
        );
    }

    #[test]
    fn tiny_embedding_matches_the_python_reference() {
        let embedding = TinyEmbeddingFunction::default();
        assert_eq!(embedding.name(), "kg-doc-parser-workflow-embedding-v1");
        let vectors = embedding.embed(&["abc".to_string(), String::new()]);
        assert_eq!(vectors[0], vec![4.0, 4.0]);
        assert_eq!(vectors[1], vec![1.0, 1.0]);
    }

    #[test]
    fn design_matches_the_python_ingest_design() {
        let design = build_ingest_workflow_design(DEFAULT_WORKFLOW_ID);
        assert_eq!(design.nodes.len(), 26);
        assert_eq!(design.edges.len(), 33);
        assert!(design.node("start").unwrap().start);
        assert!(design.node("end").unwrap().terminal);
        assert!(design.node("parse_failure").unwrap().terminal);
        assert_eq!(design.outgoing_edges("start").len(), 1);
        assert_eq!(design.outgoing_edges("triage_parse_strategy").len(), 4);
        assert_eq!(design.outgoing_edges("check_frontier_remaining").len(), 2);
    }

    #[test]
    fn state_schema_matches_the_python_resolver_schema() {
        let schema = ingest_state_schema();
        for key in [
            "normalized_input",
            "authoritative_source_map",
            "parser_input_dict",
            "parser_source_map",
            "parse_session",
            "layer_frontier_queue",
            "current_layer_context",
            "current_layer_result",
            "current_layer_review",
            "semantic_tree",
            "corrected_pointer_count",
            "validation_report",
            "export_bundle",
            "canonical_write_result",
            "workflow_errors",
            "strategy_selection_error",
            "strategy_attempt_counts",
            "strategy_execution_history",
        ] {
            assert!(schema.contains_key(key), "missing state key {key}");
        }
        assert_eq!(schema["workflow_errors"], StateSlot::Append);
        assert_eq!(schema["strategy_execution_history"], StateSlot::Append);
        assert_eq!(schema["semantic_tree"], StateSlot::Update);
    }

    #[test]
    fn validates_the_ingest_request() {
        let input = WorkflowIngestInput::from_text("doc", "text", None);
        input.validate().unwrap();

        let mut empty = input.clone();
        empty.collections.clear();
        assert!(empty.validate().is_err());

        let mut duplicate = input.clone();
        duplicate.collections.push(duplicate.collections[0].clone());
        assert!(duplicate.validate().is_err());

        let mut bad_order = input.clone();
        bad_order.parse_strategy_order = Some(vec![ParseStrategy::PageIndex]);
        assert!(bad_order.validate().is_err());

        let mut good_order = input;
        good_order.parse_strategy_order = Some(vec![
            ParseStrategy::LayerExcerpt,
            ParseStrategy::LayerBoundary,
            ParseStrategy::PageIndex,
        ]);
        good_order.validate().unwrap();
    }

    #[test]
    fn builds_the_source_map_with_allocated_cluster_numbers() {
        let input = WorkflowIngestInput::from_text(
            "doc",
            "first

second",
            None,
        );
        let (authoritative, parser_source_map) = build_source_maps(&input).unwrap();
        let authoritative = authoritative.as_object().unwrap();
        assert_eq!(authoritative.len(), 1);
        let record = authoritative.values().next().unwrap();
        assert_eq!(record["unit_id"], "doc|p1_t0");
        assert_eq!(record["cluster_number"], 0);
        assert_eq!(record["participates_in_semantic_text"], true);
        assert_eq!(
            parser_source_map
                .as_object()
                .unwrap()
                .values()
                .next()
                .unwrap()["cluster_number"],
            0
        );
    }

    #[test]
    fn runs_the_page_index_ingest_to_completion() {
        let temp = tempfile::tempdir().unwrap();
        let engines = engines(temp.path());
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
        let result =
            run_ingest_workflow(&input, &runtime, DEFAULT_WORKFLOW_ID, None, false).unwrap();
        assert_eq!(
            result.status,
            "succeeded",
            "state: {}",
            serde_json::to_string_pretty(&result.final_state).unwrap_or_default()
        );
        assert!(result.run_id.starts_with("run-doc-"));
        assert!(result.bundle.is_some());
        let tree: SemanticNode =
            serde_json::from_value(result.final_state["semantic_tree"].clone()).unwrap();
        assert_eq!(tree.node_type, "DOCUMENT_ROOT");
        let write = &result.final_state["canonical_write_result"];
        assert_eq!(write["confirmed"], true);
        let graph_path = write["path"].as_str().unwrap();
        assert!(std::path::Path::new(graph_path).is_file());
    }

    #[test]
    fn reports_a_failed_run_when_every_strategy_is_exhausted() {
        let temp = tempfile::tempdir().unwrap();
        let engines = engines(temp.path());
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
        let input = WorkflowIngestInput::from_text("doc", "Only one block.", Some("Document"));
        let result =
            run_ingest_workflow(&input, &runtime, DEFAULT_WORKFLOW_ID, None, false).unwrap();
        assert_eq!(result.status, "failed");
        assert_eq!(
            result.final_state["strategy_selection_error"],
            json!("no parse strategy remains in the configured order")
        );
    }

    #[test]
    fn derives_a_deterministic_run_id() {
        let input = WorkflowIngestInput::from_text("doc", "text", None);
        let first = build_run_id(&input);
        let second = build_run_id(&input);
        assert_eq!(first, second);
        let other = WorkflowIngestInput::from_text("other", "text", None);
        assert_ne!(first, build_run_id(&other));
    }
}






