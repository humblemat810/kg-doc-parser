//! Provider-backed page-index outline.
//!
//! Mirrors kg_doc_parser/workflow_ingest/page_index_provider.py: a provider
//! assigns one flat block list per page, the assignment is validated against
//! the whole-page rules, a bounded retry repairs the hierarchy, and every
//! failure ends in the deterministic assignment fallback.

use anyhow::{bail, Context, Result};
use serde_json::{json, Value};

use crate::page_index_candidates::{
    deterministic_block_assignments, extract_candidate_blocks, validate_block_assignments,
};
use crate::page_index_contracts::{
    BlockAssignment, CandidateBlock, PageIndexBlockSpec, PageIndexNodeType, PageIndexSourceFormat,
};
use crate::page_index_pipeline::assemble_page_index_blocks;
use crate::page_index_structure::{
    salvage_page_index_assignments, validate_page_index_block_structure,
};
use crate::providers::{
    default_api_key_env, invoke_provider_chat, ProviderChatMessage, ProviderEndpointConfig,
    ProviderTransport,
};

/// Page-index parse mode.
///
/// `Heuristic` is the deterministic offline path. Every other mode calls a
/// provider and is named after the provider that must serve the request, the
/// same way kg_doc_parser/workflow_ingest/page_index.py selects the mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PageIndexMode {
    Heuristic,
    Fake,
    Ollama,
    OpenAI,
    Azure,
    Gemini,
    Vertex,
    Codex,
}

impl PageIndexMode {
    pub const PROVIDER_MODES: [Self; 7] = [
        Self::Fake,
        Self::Ollama,
        Self::OpenAI,
        Self::Azure,
        Self::Gemini,
        Self::Vertex,
        Self::Codex,
    ];

    pub fn parse(value: &str) -> Result<Self> {
        match value.trim().to_lowercase().as_str() {
            "heuristic" => Ok(Self::Heuristic),
            "fake" => Ok(Self::Fake),
            "ollama" => Ok(Self::Ollama),
            "openai" => Ok(Self::OpenAI),
            "azure" => Ok(Self::Azure),
            "gemini" => Ok(Self::Gemini),
            "vertex" => Ok(Self::Vertex),
            "codex" => Ok(Self::Codex),
            other => bail!("unsupported page index mode: {other}"),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Heuristic => "heuristic",
            Self::Fake => "fake",
            Self::Ollama => "ollama",
            Self::OpenAI => "openai",
            Self::Azure => "azure",
            Self::Gemini => "gemini",
            Self::Vertex => "vertex",
            Self::Codex => "codex",
        }
    }

    pub fn is_provider_mode(self) -> bool {
        Self::PROVIDER_MODES.contains(&self)
    }

    /// Provider family that must serve this mode.
    pub fn provider_name(self) -> &'static str {
        match self {
            Self::Heuristic => "heuristic",
            Self::Fake => "fake",
            Self::Ollama => "ollama",
            Self::OpenAI => "openai",
            Self::Azure => "azure",
            Self::Gemini => "gemini",
            Self::Vertex => "vertex",
            Self::Codex => "codex",
        }
    }
}

/// Which repair prompt the provider is being asked for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PageIndexRetryKind {
    Assignment,
    Structure,
}

impl PageIndexRetryKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Assignment => "assignment",
            Self::Structure => "structure",
        }
    }
}

/// One page-index assignment request.
pub struct PageIndexAssignmentRequest<'a> {
    pub page_text: &'a str,
    pub page_number: u32,
    pub source_format: PageIndexSourceFormat,
    pub candidates: &'a [CandidateBlock],
    pub retry_summary: Option<String>,
    pub retry_kind: PageIndexRetryKind,
}

/// Assign one flat block list per page.
pub trait PageIndexProvider {
    fn provider_name(&self) -> &str;

    fn assign_blocks(
        &self,
        request: &PageIndexAssignmentRequest<'_>,
    ) -> Result<Vec<BlockAssignment>>;
}

/// Deterministic provider used by the `fake` mode and by tests.
pub struct DeterministicPageIndexProvider {
    pub provider_name: String,
}

impl Default for DeterministicPageIndexProvider {
    fn default() -> Self {
        Self {
            provider_name: "fake".to_string(),
        }
    }
}

impl PageIndexProvider for DeterministicPageIndexProvider {
    fn provider_name(&self) -> &str {
        &self.provider_name
    }

    fn assign_blocks(
        &self,
        request: &PageIndexAssignmentRequest<'_>,
    ) -> Result<Vec<BlockAssignment>> {
        Ok(deterministic_block_assignments(request.candidates))
    }
}

/// Provider-backed page-index assigner over the shared chat transport.
pub struct ProviderChatPageIndexProvider<'a> {
    pub config: ProviderEndpointConfig,
    pub transport: &'a dyn ProviderTransport,
    pub response_format: Option<Value>,
}

impl PageIndexProvider for ProviderChatPageIndexProvider<'_> {
    fn provider_name(&self) -> &str {
        &self.config.provider
    }

    fn assign_blocks(
        &self,
        request: &PageIndexAssignmentRequest<'_>,
    ) -> Result<Vec<BlockAssignment>> {
        let messages = build_page_index_assignment_messages(request);
        let content = invoke_provider_chat(
            &self.config,
            &messages,
            self.response_format.clone(),
            self.transport,
        )?;
        decode_block_assignment_batch(&content)
    }
}

/// Build the structured-output request body for one page-index assignment.
pub fn page_index_response_format() -> Value {
    json!({
        "type": "object",
        "properties": {
            "assignments": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "block_id": {"type": "string"},
                        "parent_id": {"type": ["string", "null"]},
                        "node_type": {
                            "type": "string",
                            "enum": [
                                "HEADING",
                                "PARAGRAPH",
                                "TERM",
                                "TABLE",
                                "TABLE_ROW_GROUP",
                                "TABLE_ROW"
                            ]
                        },
                        "title": {"type": "string"},
                        "summary": {"type": "string"}
                    },
                    "required": ["block_id", "node_type", "title"],
                    "additionalProperties": false
                }
            }
        },
        "required": ["assignments"],
        "additionalProperties": false
    })
}

/// Build the chat messages for one page-index assignment attempt.
pub fn build_page_index_assignment_messages(
    request: &PageIndexAssignmentRequest<'_>,
) -> Vec<ProviderChatMessage> {
    vec![
        ProviderChatMessage {
            role: "system".to_string(),
            content: "You are a grounded page-index block assigner.".to_string(),
        },
        ProviderChatMessage {
            role: "user".to_string(),
            content: page_index_assignment_prompt(request),
        },
    ]
}

/// Construct the structured-output prompt for a page-index assignment attempt.
pub fn page_index_assignment_prompt(request: &PageIndexAssignmentRequest<'_>) -> String {
    let candidates = serde_json::to_value(request.candidates).unwrap_or_else(|_| json!([]));
    let candidates = serde_json::to_string(&candidates).unwrap_or_else(|_| "[]".to_string());
    let mut prompt = format!(
        "You assign flat page-index blocks.\n\
         Return JSON matching the schema exactly.\n\
         Rules:\n\
         - assign every block exactly once\n\
         - use only the provided block_id values\n\
         - parent_id must be null or reference an earlier block_id\n\
         - preserve reading order\n\
         - do not invent excerpts\n\
         - do not create whole-page child blocks\n\
         - use HEADING, PARAGRAPH, TERM, TABLE, TABLE_ROW_GROUP, or TABLE_ROW\n\
         - provide a concise factual summary for every block; do not add facts absent from the block text\n\
         The recursive tree is assembled deterministically after validation.\n\
         Optional excerpt refinement is disabled by default.\n\
         Source format: {}\n\
         Page number: {}\n\
         Candidates: {}",
        source_format_name(request.source_format),
        request.page_number,
        candidates
    );
    if let Some(retry_summary) = &request.retry_summary {
        if request.retry_kind == PageIndexRetryKind::Structure {
            prompt.push_str(
                "\n\nPrevious structure build failed validation. Repair the block assignments using the compact failure summary below:\n",
            );
        } else {
            prompt.push_str(
                "\n\nPrevious attempt failed validation. Repair the structure using the compact failure summary below:\n",
            );
        }
        prompt.push_str(retry_summary);
        prompt.push('\n');
    }
    prompt
}

fn source_format_name(source_format: PageIndexSourceFormat) -> &'static str {
    match source_format {
        PageIndexSourceFormat::Text => "text",
        PageIndexSourceFormat::Markdown => "markdown",
    }
}

/// Decode a provider block-assignment payload.
pub fn decode_block_assignment_batch(content: &str) -> Result<Vec<BlockAssignment>> {
    let payload = decode_json_payload(content)?;
    let assignments = payload
        .get("assignments")
        .and_then(Value::as_array)
        .ok_or_else(|| anyhow::anyhow!("page index response has no assignments array"))?;
    assignments
        .iter()
        .map(decode_block_assignment)
        .collect::<Result<Vec<_>>>()
}

fn decode_json_payload(content: &str) -> Result<Value> {
    let trimmed = content.trim();
    let trimmed = trimmed
        .strip_prefix("```json")
        .or_else(|| trimmed.strip_prefix("```JSON"))
        .unwrap_or(trimmed)
        .trim();
    let trimmed = trimmed.strip_prefix("```").unwrap_or(trimmed).trim();
    let trimmed = trimmed.strip_suffix("```").unwrap_or(trimmed).trim();
    serde_json::from_str(trimmed)
        .map_err(|error| anyhow::anyhow!("page index response is not valid JSON: {error}"))
}

fn decode_block_assignment(value: &Value) -> Result<BlockAssignment> {
    let object = value
        .as_object()
        .ok_or_else(|| anyhow::anyhow!("page index assignment must be an object"))?;
    let block_id = object
        .get("block_id")
        .and_then(Value::as_str)
        .ok_or_else(|| anyhow::anyhow!("page index assignment has no block_id"))?
        .to_string();
    let parent_id = match object.get("parent_id") {
        None | Some(Value::Null) => None,
        Some(Value::String(parent_id)) => Some(parent_id.clone()),
        Some(_) => bail!("page index assignment parent_id must be a string or null"),
    };
    let node_type = object
        .get("node_type")
        .and_then(Value::as_str)
        .ok_or_else(|| anyhow::anyhow!("page index assignment has no node_type"))?;
    let node_type = parse_node_type(node_type)?;
    let title = object
        .get("title")
        .and_then(Value::as_str)
        .ok_or_else(|| anyhow::anyhow!("page index assignment has no title"))?
        .to_string();
    let summary = object
        .get("summary")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string();
    Ok(BlockAssignment {
        block_id,
        parent_id,
        node_type,
        title,
        summary,
    })
}

/// Map a provider node type onto the Rust contract.
///
/// Python still accepts the legacy SECTION and SUBSECTION labels for old
/// provider payloads; both carry heading semantics, so they map to HEADING.
pub fn parse_node_type(value: &str) -> Result<PageIndexNodeType> {
    match value.trim().to_uppercase().as_str() {
        "HEADING" | "SECTION" | "SUBSECTION" => Ok(PageIndexNodeType::Heading),
        "PARAGRAPH" => Ok(PageIndexNodeType::Paragraph),
        "TERM" => Ok(PageIndexNodeType::Term),
        "TABLE" => Ok(PageIndexNodeType::Table),
        "TABLE_ROW_GROUP" => Ok(PageIndexNodeType::TableRowGroup),
        "TABLE_ROW" => Ok(PageIndexNodeType::TableRow),
        other => bail!("unsupported page index node type: {other}"),
    }
}

/// Build a short repair note for a second-pass prompt.
pub fn page_index_retry_failure_summary(
    validation_errors: &[String],
    assignments: Option<&[BlockAssignment]>,
    parse_error: Option<&str>,
) -> String {
    let mut lines = vec![
        "First attempt failed. Repair the block hierarchy without inventing content.".to_string(),
    ];
    if let Some(parse_error) = parse_error {
        lines.push(format!("Parse error: {parse_error}"));
    }
    if !validation_errors.is_empty() {
        lines.push(format!(
            "Validation errors: {}",
            validation_errors
                .iter()
                .take(4)
                .cloned()
                .collect::<Vec<_>>()
                .join("; ")
        ));
    }
    if let Some(assignments) = assignments {
        lines.push(format!(
            "Rejected assignment snapshot: {}",
            serde_json::to_string(&assignment_debug_payload(
                &assignments[..assignments.len().min(8)]
            ))
            .unwrap_or_else(|_| "[]".to_string())
        ));
    }
    lines.push(
        "Fix guidance: preserve reading order, keep the same block_id values, and nest heading blocks under the correct earlier heading parent instead of flattening them."
            .to_string(),
    );
    lines.join("\n")
}

/// Build a compact repair note for an assembled tree validation failure.
pub fn page_index_structure_failure_summary(
    validation_errors: &[String],
    assignments: &[BlockAssignment],
    block_specs: &[PageIndexBlockSpec],
) -> String {
    let mut lines = vec![
        "Structure build failed. Repair the hierarchy while keeping every block grounded."
            .to_string(),
    ];
    if !validation_errors.is_empty() {
        lines.push(format!(
            "Structure validation errors: {}",
            validation_errors
                .iter()
                .take(4)
                .cloned()
                .collect::<Vec<_>>()
                .join("; ")
        ));
    }
    lines.push(format!(
        "Current assignment snapshot: {}",
        serde_json::to_string(&assignment_debug_payload(
            &assignments[..assignments.len().min(8)]
        ))
        .unwrap_or_else(|_| "[]".to_string())
    ));
    lines.push(format!(
        "Rejected tree snapshot: {}",
        serde_json::to_string(
            &block_spec_debug_payload(block_specs)
                [..block_spec_debug_payload(block_specs).len().min(4)]
        )
        .unwrap_or_else(|_| "[]".to_string())
    ));
    lines.push(
        "Fix guidance: reuse only existing block_id values, preserve reading order, nest child headings under their correct earlier heading parent, and avoid broad whole-page child blocks."
            .to_string(),
    );
    lines.join("\n")
}

fn assignment_debug_payload(assignments: &[BlockAssignment]) -> Vec<Value> {
    assignments
        .iter()
        .map(|assignment| {
            json!({
                "block_id": assignment.block_id,
                "parent_id": assignment.parent_id,
                "node_type": assignment.node_type,
                "title": assignment.title,
            })
        })
        .collect()
}

fn block_spec_debug_payload(block_specs: &[PageIndexBlockSpec]) -> Vec<Value> {
    fn walk(spec: &PageIndexBlockSpec, path: &str) -> Value {
        json!({
            "path": path,
            "title": spec.title,
            "node_type": spec.node_type,
            "excerpt": spec.excerpt,
            "display_excerpt": spec.display_excerpt,
            "child_count": spec.child_nodes.len(),
            "children": spec
                .child_nodes
                .iter()
                .enumerate()
                .map(|(index, child)| walk(child, &format!("{path}.{}", index + 1)))
                .collect::<Vec<_>>(),
        })
    }
    block_specs
        .iter()
        .enumerate()
        .map(|(index, spec)| walk(spec, &(index + 1).to_string()))
        .collect()
}

/// Mutable state carried through the bounded provider attempts.
#[derive(Debug, Clone, Default)]
struct OutlineState {
    assignment_attempt_count: usize,
    assignment_retry_used: bool,
    assignment_retry_succeeded: bool,
    first_validation_errors: Vec<String>,
    assignment_retry_validation_errors: Vec<String>,
    structure_validation_errors: Vec<String>,
    validation_warnings: Vec<String>,
    retry_prompt_summary: Option<String>,
    structure_retry_prompt_summary: Option<String>,
}

fn assignment_mode_prefix(provider_name: &str) -> &'static str {
    if provider_name == "ollama" {
        "ollama"
    } else {
        "llm"
    }
}

fn no_candidate_diagnostics() -> Value {
    json!({
        "assignment_mode": "deterministic_fallback",
        "candidate_count": 0,
        "assignment_count": 0,
        "assignment_attempt_count": 0,
        "assignment_retry_used": false,
        "assignment_retry_succeeded": false,
        "structure_retry_used": false,
        "structure_retry_succeeded": false,
        "retry_used": false,
        "retry_succeeded": false,
        "assignment_validation_errors": ["no candidate blocks extracted"],
        "structure_validation_errors": [],
        "first_validation_errors": ["no candidate blocks extracted"],
        "retry_validation_errors": [],
        "validation_errors": ["no candidate blocks extracted"],
        "validation_warnings": [],
        "fallback_reason": "no_candidates",
    })
}

fn fallback_outcome(
    candidates: &[CandidateBlock],
    state: &OutlineState,
    fallback_reason: &str,
) -> (Vec<PageIndexBlockSpec>, Value) {
    let fallback_assignments = deterministic_block_assignments(candidates);
    let fallback_block_specs = assemble_page_index_blocks(candidates, &fallback_assignments);
    let structure_retry_used = !state.structure_validation_errors.is_empty();
    let validation_errors = if !state.structure_validation_errors.is_empty() {
        state.structure_validation_errors.clone()
    } else if !state.assignment_retry_validation_errors.is_empty() {
        state.assignment_retry_validation_errors.clone()
    } else {
        state.first_validation_errors.clone()
    };
    let assignment_validation_errors = if state.assignment_retry_validation_errors.is_empty() {
        state.first_validation_errors.clone()
    } else {
        state.assignment_retry_validation_errors.clone()
    };
    let diagnostics = json!({
        "assignment_mode": "deterministic_fallback",
        "final_outcome": "deterministic_fallback",
        "candidate_count": candidates.len(),
        "assignment_count": fallback_assignments.len(),
        "assignment_attempt_count": state.assignment_attempt_count,
        "assignment_retry_used": state.assignment_retry_used,
        "assignment_retry_succeeded": false,
        "structure_retry_used": structure_retry_used,
        "structure_retry_succeeded": false,
        "retry_used": state.assignment_retry_used || structure_retry_used,
        "retry_succeeded": false,
        "assignment_validation_errors": assignment_validation_errors,
        "structure_validation_errors": state.structure_validation_errors,
        "first_validation_errors": state.first_validation_errors,
        "retry_validation_errors": state.assignment_retry_validation_errors,
        "validation_errors": validation_errors,
        "validation_warnings": state.validation_warnings,
        "fallback_reason": fallback_reason,
        "retry_prompt_summary": state.retry_prompt_summary,
        "structure_retry_prompt_summary": state.structure_retry_prompt_summary,
    });
    (fallback_block_specs, diagnostics)
}

fn branch_local_salvage_outcome(
    candidates: &[CandidateBlock],
    assignments: &[BlockAssignment],
    attempt_label: &str,
    state: &OutlineState,
    page_text: &str,
    provider_name: &str,
) -> Option<(Vec<PageIndexBlockSpec>, Value)> {
    let (salvaged, salvage_diagnostics) =
        salvage_page_index_assignments(candidates, assignments, page_text);
    let salvaged = salvaged?;
    let block_specs = assemble_page_index_blocks(candidates, &salvaged);
    let mut warnings = state.validation_warnings.clone();
    if let Some(Value::Array(items)) = salvage_diagnostics.get("validation_warnings") {
        warnings.extend(
            items
                .iter()
                .filter_map(|item| item.as_str().map(str::to_string))
                .collect::<Vec<_>>(),
        );
    }
    let diagnostics = json!({
        "assignment_mode": format!("{}_branch_local_salvage", assignment_mode_prefix(provider_name)),
        "final_outcome": "branch_local_salvage",
        "candidate_count": candidates.len(),
        "assignment_count": salvaged.len(),
        "assignment_attempt_count": state.assignment_attempt_count,
        "assignment_retry_used": state.assignment_attempt_count > 1,
        "assignment_retry_succeeded": false,
        "structure_retry_used": attempt_label == "structure_retry",
        "structure_retry_succeeded": false,
        "retry_used": state.assignment_attempt_count > 1,
        "retry_succeeded": false,
        "assignment_validation_errors": [],
        "structure_validation_errors": [],
        "first_validation_errors": [],
        "retry_validation_errors": [],
        "validation_errors": [],
        "validation_warnings": warnings,
        "fallback_reason": Value::Null,
        "branch_local_salvage": salvage_diagnostics,
        "retry_prompt_summary": state.retry_prompt_summary,
        "structure_retry_prompt_summary": state.structure_retry_prompt_summary,
    });
    Some((block_specs, diagnostics))
}

fn accepted_outcome(
    candidates: &[CandidateBlock],
    assignments: &[BlockAssignment],
    block_specs: &[PageIndexBlockSpec],
    state: &OutlineState,
    structure_warnings: &[String],
    provider_name: &str,
) -> (Vec<PageIndexBlockSpec>, Value) {
    let prefix = assignment_mode_prefix(provider_name);
    let (assignment_mode, final_outcome) = if state.assignment_retry_succeeded {
        (
            format!("{prefix}_flat_assignment_retry"),
            "assignment_retry_success",
        )
    } else {
        (format!("{prefix}_flat_assignment"), "first_pass_success")
    };
    let assignment_validation_errors = if state.assignment_retry_validation_errors.is_empty() {
        state.first_validation_errors.clone()
    } else {
        state.assignment_retry_validation_errors.clone()
    };
    let mut warnings = state.validation_warnings.clone();
    warnings.extend(structure_warnings.to_vec());
    let diagnostics = json!({
        "assignment_mode": assignment_mode,
        "final_outcome": final_outcome,
        "candidate_count": candidates.len(),
        "assignment_count": assignments.len(),
        "assignment_attempt_count": state.assignment_attempt_count,
        "assignment_retry_used": state.assignment_retry_used,
        "assignment_retry_succeeded": state.assignment_retry_succeeded,
        "structure_retry_used": false,
        "structure_retry_succeeded": false,
        "retry_used": state.assignment_retry_used,
        "retry_succeeded": state.assignment_retry_succeeded,
        "assignment_validation_errors": assignment_validation_errors,
        "structure_validation_errors": [],
        "first_validation_errors": state.first_validation_errors,
        "retry_validation_errors": state.assignment_retry_validation_errors,
        "validation_errors": [],
        "validation_warnings": warnings,
        "fallback_reason": Value::Null,
        "retry_prompt_summary": state.retry_prompt_summary,
        "structure_retry_prompt_summary": Value::Null,
    });
    (block_specs.to_vec(), diagnostics)
}

#[allow(clippy::too_many_arguments)]
fn accept_or_retry_structure(
    provider: &dyn PageIndexProvider,
    candidates: &[CandidateBlock],
    assignments: &[BlockAssignment],
    _attempt_label: &str,
    state: &OutlineState,
    page_text: &str,
    page_number: u32,
    source_format: PageIndexSourceFormat,
) -> (Vec<PageIndexBlockSpec>, Value) {
    let block_specs = assemble_page_index_blocks(candidates, assignments);
    let structure_validation =
        validate_page_index_block_structure(candidates, assignments, &block_specs, page_text);
    if structure_validation.valid {
        return accepted_outcome(
            candidates,
            assignments,
            &block_specs,
            state,
            &structure_validation.warnings,
            provider.provider_name(),
        );
    }

    let structure_errors = structure_validation.errors.clone();
    let structure_summary =
        page_index_structure_failure_summary(&structure_errors, assignments, &block_specs);
    let mut next_state = state.clone();
    next_state.assignment_attempt_count = state.assignment_attempt_count + 1;
    next_state.structure_validation_errors = structure_errors.clone();
    next_state.structure_retry_prompt_summary = Some(structure_summary.clone());
    next_state
        .validation_warnings
        .extend(structure_validation.warnings.clone());

    let request = PageIndexAssignmentRequest {
        page_text,
        page_number,
        source_format,
        candidates,
        retry_summary: Some(structure_summary),
        retry_kind: PageIndexRetryKind::Structure,
    };
    let structure_batch = match provider.assign_blocks(&request) {
        Ok(batch) => batch,
        Err(error) => {
            next_state
                .structure_validation_errors
                .push(error.to_string());
            return fallback_outcome(candidates, &next_state, "structure_validation_failed");
        }
    };
    let structure_assignment_validation =
        validate_block_assignments(candidates, &structure_batch, page_text);
    if !structure_assignment_validation.valid {
        if let Some(salvaged) = branch_local_salvage_outcome(
            candidates,
            &structure_batch,
            "structure_retry",
            &next_state,
            page_text,
            provider.provider_name(),
        ) {
            return salvaged;
        }
        next_state
            .structure_validation_errors
            .extend(structure_assignment_validation.errors.clone());
        return fallback_outcome(candidates, &next_state, "structure_validation_failed");
    }
    let repaired_block_specs = assemble_page_index_blocks(candidates, &structure_batch);
    let repaired_structure_validation = validate_page_index_block_structure(
        candidates,
        &structure_batch,
        &repaired_block_specs,
        page_text,
    );
    if !repaired_structure_validation.valid {
        if let Some(salvaged) = branch_local_salvage_outcome(
            candidates,
            &structure_batch,
            "structure_retry",
            &next_state,
            page_text,
            provider.provider_name(),
        ) {
            return salvaged;
        }
        next_state
            .structure_validation_errors
            .extend(repaired_structure_validation.errors.clone());
        return fallback_outcome(candidates, &next_state, "structure_validation_failed");
    }

    let mut warnings = next_state.validation_warnings.clone();
    warnings.extend(repaired_structure_validation.warnings.clone());
    let diagnostics = json!({
        "assignment_mode": format!("{}_flat_assignment_structure_retry", assignment_mode_prefix(provider.provider_name())),
        "final_outcome": "structure_retry_success",
        "candidate_count": candidates.len(),
        "assignment_count": structure_batch.len(),
        "assignment_attempt_count": next_state.assignment_attempt_count,
        "assignment_retry_used": next_state.assignment_retry_used,
        "assignment_retry_succeeded": next_state.assignment_retry_succeeded,
        "structure_retry_used": true,
        "structure_retry_succeeded": true,
        "retry_used": true,
        "retry_succeeded": true,
        "assignment_validation_errors": if next_state.assignment_retry_validation_errors.is_empty() {
            next_state.first_validation_errors.clone()
        } else {
            next_state.assignment_retry_validation_errors.clone()
        },
        "structure_validation_errors": structure_errors,
        "first_validation_errors": next_state.first_validation_errors,
        "retry_validation_errors": next_state.assignment_retry_validation_errors,
        "validation_errors": [],
        "validation_warnings": warnings,
        "fallback_reason": Value::Null,
        "retry_prompt_summary": next_state.retry_prompt_summary,
        "structure_retry_prompt_summary": next_state.structure_retry_prompt_summary,
    });
    (repaired_block_specs, diagnostics)
}

/// Produce one page outline through a provider, with the bounded repair ladder.
pub fn provider_page_outline(
    provider: &dyn PageIndexProvider,
    page_text: &str,
    page_number: u32,
    source_format: PageIndexSourceFormat,
) -> (Vec<PageIndexBlockSpec>, Value) {
    let candidates = extract_candidate_blocks(page_text, page_number, source_format);
    if candidates.is_empty() {
        return (Vec::new(), no_candidate_diagnostics());
    }

    let mut state = OutlineState {
        assignment_attempt_count: 1,
        ..OutlineState::default()
    };
    let first_request = PageIndexAssignmentRequest {
        page_text,
        page_number,
        source_format,
        candidates: &candidates,
        retry_summary: None,
        retry_kind: PageIndexRetryKind::Assignment,
    };
    let first_batch = provider.assign_blocks(&first_request);
    let mut first_error: Option<String> = None;
    let first_batch = match first_batch {
        Ok(batch) => Some(batch),
        Err(error) => {
            first_error = Some(error.to_string());
            None
        }
    };
    if let Some(batch) = &first_batch {
        let validation = validate_block_assignments(&candidates, batch, page_text);
        state.first_validation_errors = validation.errors.clone();
        state
            .validation_warnings
            .extend(validation.warnings.clone());
        if validation.valid {
            return accept_or_retry_structure(
                provider,
                &candidates,
                batch,
                "first",
                &state,
                page_text,
                page_number,
                source_format,
            );
        }
    } else {
        state.first_validation_errors = vec![first_error
            .clone()
            .unwrap_or_else(|| "unknown parse error".to_string())];
    }

    let retry_summary = page_index_retry_failure_summary(
        &state.first_validation_errors,
        first_batch.as_deref(),
        first_error.as_deref(),
    );
    state.retry_prompt_summary = Some(retry_summary.clone());

    let retry_request = PageIndexAssignmentRequest {
        page_text,
        page_number,
        source_format,
        candidates: &candidates,
        retry_summary: Some(retry_summary),
        retry_kind: PageIndexRetryKind::Assignment,
    };
    let retry_batch = provider.assign_blocks(&retry_request);
    let mut retry_error: Option<String> = None;
    let retry_batch = match retry_batch {
        Ok(batch) => Some(batch),
        Err(error) => {
            retry_error = Some(error.to_string());
            None
        }
    };
    state.assignment_attempt_count = 2;
    state.assignment_retry_used = true;
    if let Some(batch) = &retry_batch {
        let validation = validate_block_assignments(&candidates, batch, page_text);
        state.assignment_retry_validation_errors = validation.errors.clone();
        state
            .validation_warnings
            .extend(validation.warnings.clone());
        if validation.valid {
            state.assignment_retry_succeeded = true;
            return accept_or_retry_structure(
                provider,
                &candidates,
                batch,
                "retry",
                &state,
                page_text,
                page_number,
                source_format,
            );
        }
    } else {
        state.assignment_retry_validation_errors = vec![retry_error
            .clone()
            .unwrap_or_else(|| "unknown retry parse error".to_string())];
    }

    for (attempt_label, batch, attempt_count) in [
        ("retry", retry_batch.as_ref(), 2usize),
        ("first", first_batch.as_ref(), 1usize),
    ] {
        let Some(batch) = batch else { continue };
        let mut salvage_state = state.clone();
        salvage_state.assignment_attempt_count = attempt_count;
        if let Some(salvaged) = branch_local_salvage_outcome(
            &candidates,
            batch,
            attempt_label,
            &salvage_state,
            page_text,
            provider.provider_name(),
        ) {
            return salvaged;
        }
    }

    let fallback_reason = if first_batch.is_some() {
        "assignment_validation_failed"
    } else {
        "llm_unavailable_or_invalid"
    };
    fallback_outcome(&candidates, &state, fallback_reason)
}

/// Build the provider for one page-index mode.
pub fn build_page_index_provider<'a>(
    mode: PageIndexMode,
    config: &ProviderEndpointConfig,
    transport: &'a dyn ProviderTransport,
) -> Result<Box<dyn PageIndexProvider + 'a>> {
    match mode {
        PageIndexMode::Heuristic => bail!("heuristic page-index mode does not use a provider"),
        PageIndexMode::Fake => Ok(Box::new(DeterministicPageIndexProvider::default())),
        PageIndexMode::Ollama
        | PageIndexMode::OpenAI
        | PageIndexMode::Azure
        | PageIndexMode::Gemini
        | PageIndexMode::Vertex
        | PageIndexMode::Codex => {
            let mut config = config.clone();
            config.provider = mode.provider_name().to_string();
            if config
                .api_key_env
                .as_deref()
                .map(str::trim)
                .filter(|value| !value.is_empty())
                .is_none()
            {
                config.api_key_env = default_api_key_env(&config.provider).map(str::to_string);
            }
            Ok(Box::new(ProviderChatPageIndexProvider {
                config,
                transport,
                response_format: Some(page_index_response_format()),
            }))
        }
    }
}

/// Resolve the provider configuration for one page-index mode.
pub fn page_index_provider_config(mode: PageIndexMode) -> Result<ProviderEndpointConfig> {
    if mode == PageIndexMode::Heuristic {
        bail!("heuristic page-index mode does not use a provider configuration");
    }
    let mut config = ProviderEndpointConfig::from_env("parser")?;
    config.provider = mode.provider_name().to_string();
    Ok(config)
}

/// Decode a provider payload with a contextual error message.
pub fn decode_page_index_payload(content: &str) -> Result<Vec<BlockAssignment>> {
    decode_block_assignment_batch(content).with_context(|| "decoding page index provider payload")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::page_index_candidates::extract_candidate_blocks;
    use crate::page_index_contracts::CandidateBlock;
    use std::cell::RefCell;

    struct ScriptedProvider {
        responses: RefCell<Vec<Result<Vec<BlockAssignment>, String>>>,
        calls: RefCell<usize>,
    }

    impl ScriptedProvider {
        fn new(responses: Vec<Result<Vec<BlockAssignment>, String>>) -> Self {
            Self {
                responses: RefCell::new(responses),
                calls: RefCell::new(0),
            }
        }
    }

    impl PageIndexProvider for ScriptedProvider {
        fn provider_name(&self) -> &str {
            "ollama"
        }

        fn assign_blocks(
            &self,
            _request: &PageIndexAssignmentRequest<'_>,
        ) -> Result<Vec<BlockAssignment>> {
            let mut calls = self.calls.borrow_mut();
            let index = (*calls).min(self.responses.borrow().len().saturating_sub(1));
            *calls += 1;
            match self.responses.borrow()[index].clone() {
                Ok(assignments) => Ok(assignments),
                Err(message) => Err(anyhow::anyhow!(message)),
            }
        }
    }

    fn candidates(page_text: &str) -> Vec<CandidateBlock> {
        extract_candidate_blocks(page_text, 1, PageIndexSourceFormat::Markdown)
    }

    fn valid_assignments(page_text: &str) -> Vec<BlockAssignment> {
        let candidates = candidates(page_text);
        deterministic_block_assignments(&candidates)
            .into_iter()
            .map(|mut assignment| {
                assignment.title = format!("Provider {}", assignment.block_id);
                assignment.summary = "provider summary".to_string();
                assignment
            })
            .collect()
    }

    #[test]
    fn parses_every_page_index_mode_and_rejects_unknown() {
        for mode in [
            "heuristic",
            "fake",
            "ollama",
            "openai",
            "azure",
            "gemini",
            "vertex",
            "codex",
        ] {
            assert_eq!(PageIndexMode::parse(mode).unwrap().as_str(), mode);
        }
        assert!(PageIndexMode::parse("mystery").is_err());
        assert!(!PageIndexMode::Heuristic.is_provider_mode());
        assert!(PageIndexMode::Fake.is_provider_mode());
        assert!(PageIndexMode::Codex.is_provider_mode());
    }

    #[test]
    fn decodes_provider_assignments_and_legacy_heading_labels() {
        let payload = r#"{
            "assignments": [
                {"block_id": "b1", "parent_id": null, "node_type": "SECTION", "title": "One", "summary": "s"},
                {"block_id": "b2", "parent_id": "b1", "node_type": "PARAGRAPH", "title": "Two"}
            ]
        }"#;
        let assignments = decode_block_assignment_batch(payload).unwrap();
        assert_eq!(assignments.len(), 2);
        assert_eq!(assignments[0].node_type, PageIndexNodeType::Heading);
        assert_eq!(assignments[0].parent_id, None);
        assert_eq!(assignments[1].parent_id.as_deref(), Some("b1"));
        assert_eq!(assignments[1].summary, "");
    }

    #[test]
    fn decodes_fenced_provider_assignments() {
        let payload = "\x60\x60\x60json\n{\"assignments\":[{\"block_id\":\"b1\",\"node_type\":\"HEADING\",\"title\":\"One\"}]}\n\x60\x60\x60";
        let assignments = decode_block_assignment_batch(payload).unwrap();
        assert_eq!(assignments.len(), 1);
        assert_eq!(assignments[0].block_id, "b1");
    }

    #[test]
    fn rejects_invalid_provider_assignment_payloads() {
        assert!(decode_block_assignment_batch("not json").is_err());
        assert!(decode_block_assignment_batch("{}").is_err());
        assert!(decode_block_assignment_batch(r#"{"assignments":[{"block_id":"b1"}]}"#).is_err());
        assert!(decode_block_assignment_batch(
            r#"{"assignments":[{"block_id":"b1","node_type":"WIDGET","title":"x"}]}"#
        )
        .is_err());
    }

    #[test]
    fn assignment_prompt_carries_candidates_and_retry_guidance() {
        let page_text = "# Section One\n\nParagraph one.";
        let candidates = candidates(page_text);
        let request = PageIndexAssignmentRequest {
            page_text,
            page_number: 3,
            source_format: PageIndexSourceFormat::Markdown,
            candidates: &candidates,
            retry_summary: Some("repair this".to_string()),
            retry_kind: PageIndexRetryKind::Structure,
        };
        let prompt = page_index_assignment_prompt(&request);
        assert!(prompt.contains("Page number: 3"));
        assert!(prompt.contains("Source format: markdown"));
        assert!(prompt.contains(candidates[0].block_id.as_str()));
        assert!(prompt.contains("Previous structure build failed validation."));
        assert!(prompt.contains("repair this"));
    }

    #[test]
    fn provider_outline_accepts_a_valid_first_attempt() {
        let page_text = "# Section One\n\nParagraph one.";
        let assignments = valid_assignments(page_text);
        let provider = ScriptedProvider::new(vec![Ok(assignments)]);
        let (specs, diagnostics) =
            provider_page_outline(&provider, page_text, 1, PageIndexSourceFormat::Markdown);
        assert!(!specs.is_empty());
        assert_eq!(diagnostics["assignment_mode"], "ollama_flat_assignment");
        assert_eq!(diagnostics["final_outcome"], "first_pass_success");
        assert_eq!(diagnostics["assignment_attempt_count"], 1);
        assert_eq!(diagnostics["fallback_reason"], Value::Null);
        assert_eq!(*provider.calls.borrow(), 1);
    }

    #[test]
    fn provider_outline_retries_once_then_succeeds() {
        let page_text = "# Section One\n\nParagraph one.";
        let assignments = valid_assignments(page_text);
        let broken = vec![BlockAssignment {
            block_id: "missing".to_string(),
            parent_id: None,
            node_type: PageIndexNodeType::Paragraph,
            title: "Broken".to_string(),
            summary: String::new(),
        }];
        let provider = ScriptedProvider::new(vec![Ok(broken), Ok(assignments)]);
        let (_, diagnostics) =
            provider_page_outline(&provider, page_text, 1, PageIndexSourceFormat::Markdown);
        assert_eq!(diagnostics["final_outcome"], "assignment_retry_success");
        assert_eq!(diagnostics["assignment_attempt_count"], 2);
        assert_eq!(diagnostics["assignment_retry_used"], true);
        assert_eq!(*provider.calls.borrow(), 2);
    }

    #[test]
    fn provider_outline_falls_back_when_validation_keeps_failing() {
        let page_text = "# Section One\n\nParagraph one.";
        let broken = vec![BlockAssignment {
            block_id: "missing".to_string(),
            parent_id: None,
            node_type: PageIndexNodeType::Paragraph,
            title: "Broken".to_string(),
            summary: String::new(),
        }];
        let provider = ScriptedProvider::new(vec![Ok(broken.clone()), Ok(broken)]);
        let (specs, diagnostics) =
            provider_page_outline(&provider, page_text, 1, PageIndexSourceFormat::Markdown);
        assert!(!specs.is_empty());
        assert_eq!(diagnostics["assignment_mode"], "deterministic_fallback");
        assert_eq!(diagnostics["final_outcome"], "deterministic_fallback");
        assert_eq!(
            diagnostics["fallback_reason"],
            "assignment_validation_failed"
        );
        assert_eq!(diagnostics["assignment_attempt_count"], 2);
    }

    #[test]
    fn provider_outline_falls_back_when_the_provider_fails() {
        let page_text = "# Section One\n\nParagraph one.";
        let provider = ScriptedProvider::new(vec![Err("transport down".to_string())]);
        let (_, diagnostics) =
            provider_page_outline(&provider, page_text, 1, PageIndexSourceFormat::Markdown);
        assert_eq!(diagnostics["assignment_mode"], "deterministic_fallback");
        assert_eq!(diagnostics["fallback_reason"], "llm_unavailable_or_invalid");
    }

    #[test]
    fn provider_outline_reports_missing_candidates() {
        let provider = ScriptedProvider::new(vec![Ok(Vec::new())]);
        let (specs, diagnostics) =
            provider_page_outline(&provider, "", 1, PageIndexSourceFormat::Markdown);
        assert!(specs.is_empty());
        assert_eq!(diagnostics["fallback_reason"], "no_candidates");
        assert_eq!(diagnostics["candidate_count"], 0);
        assert_eq!(*provider.calls.borrow(), 0);
    }

    #[test]
    fn fake_mode_matches_the_heuristic_tree() {
        let page_text = "# Section One\n\nParagraph one.";
        let deterministic = DeterministicPageIndexProvider::default();
        let (fake_specs, fake_diagnostics) = provider_page_outline(
            &deterministic,
            page_text,
            1,
            PageIndexSourceFormat::Markdown,
        );
        let (heuristic_specs, _) = crate::page_index_pipeline::heuristic_page_outline(
            page_text,
            1,
            PageIndexSourceFormat::Markdown,
        );
        assert_eq!(fake_specs.len(), heuristic_specs.len());
        assert_eq!(
            fake_specs[0].title, heuristic_specs[0].title,
            "fake mode must reproduce the deterministic baseline"
        );
        assert_eq!(fake_diagnostics["assignment_mode"], "llm_flat_assignment");
    }

    #[test]
    fn azure_and_codex_build_provider_backed_runners() {
        let config = ProviderEndpointConfig {
            provider: "azure".to_string(),
            model: "model".to_string(),
            ..ProviderEndpointConfig::default()
        };
        let transport = crate::providers::UreqProviderTransport;
        for mode in [PageIndexMode::Azure, PageIndexMode::Codex] {
            let provider = build_page_index_provider(mode, &config, &transport).unwrap();
            assert_eq!(provider.provider_name(), mode.provider_name());
        }
    }

    #[test]
    fn codex_requires_an_explicit_api_key_env() {
        let config = ProviderEndpointConfig {
            provider: "codex".to_string(),
            model: "model".to_string(),
            base_url: Some("http://127.0.0.1:8787".to_string()),
            ..ProviderEndpointConfig::default()
        };
        let transport = crate::providers::UreqProviderTransport;
        let provider =
            build_page_index_provider(PageIndexMode::Codex, &config, &transport).unwrap();
        let request = crate::providers::build_codex_bridge_request(
            &ProviderEndpointConfig {
                provider: "codex".to_string(),
                model: "model".to_string(),
                base_url: Some("http://127.0.0.1:8787".to_string()),
                api_key_env: None,
                ..ProviderEndpointConfig::default()
            },
            &[],
            None,
        );
        assert!(request.is_err());
        assert!(request.err().unwrap().to_string().contains("api_key_env"));
        assert_eq!(provider.provider_name(), "codex");
    }
}
