use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};
use serde_json::Map;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use crate::layerwise_edits::{
    correct_and_validate_pointer, semantic_tree_to_kge_payload, LayerwisePointer,
};
use crate::layerwise_llm::{
    build_layerwise_llm_level_request, decode_layerwise_llm_level_response, LayerwiseLlmInvoker,
};
use crate::layerwise_parser::{layerwise_root_node, prepare_document_for_llm, stable_id};
use crate::ocr_artifacts::artifact_schema_error;
use crate::ocr_state_store::{
    DocumentIdentity, OcrAttemptRequest, OcrPagePublication, OcrWorkflowStateStore,
};
use crate::page_index_contracts::PageIndexSourceFormat;
use crate::page_index_pipeline::parse_page_index_document;
use crate::page_index_provider::{PageIndexMode, PageIndexProvider};
use crate::parser::ParsingMode;
use crate::parser_core::{
    commit_layer_children, enqueue_next_layer_frontier, prepare_layer_frontier,
    switch_split_strategy, CurrentLayerContext, CurrentLayerResult, LayerFrontierItem,
    ParseSessionState, SplitStrategy,
};
use crate::parser_core_validation::{
    dedupe_and_filter_layer, repair_layer_candidates, validate_layer_commit,
};
use crate::parser_core_validation::{propose_layer_breakdown, review_layer};
use crate::providers::WorkflowProviderSettings;
use crate::semantic::{HydratedTextPointer, SemanticNode};
use crate::source_text::source_map_entry_text;

pub type TemporaryEnvOverrides = BTreeMap<String, Option<String>>;

#[derive(Debug)]
pub struct TemporaryEnvGuard {
    previous: TemporaryEnvOverrides,
    restored: bool,
}

impl TemporaryEnvGuard {
    pub fn restore(mut self) {
        self.restored = true;
        let previous = std::mem::take(&mut self.previous);
        for (name, value) in previous {
            match value {
                Some(value) => std::env::set_var(name, value),
                None => std::env::remove_var(name),
            }
        }
    }
}

impl Drop for TemporaryEnvGuard {
    fn drop(&mut self) {
        if self.restored {
            return;
        }
        let previous = std::mem::take(&mut self.previous);
        for (name, value) in previous {
            match value {
                Some(value) => std::env::set_var(name, value),
                None => std::env::remove_var(name),
            }
        }
        self.restored = true;
    }
}

pub fn temporary_env(overrides: TemporaryEnvOverrides) -> Result<TemporaryEnvGuard> {
    let mut previous = TemporaryEnvOverrides::new();
    for (name, value) in overrides {
        previous.insert(name.clone(), std::env::var(&name).ok());
        match value {
            Some(value) => std::env::set_var(&name, value),
            None => std::env::remove_var(&name),
        }
    }
    Ok(TemporaryEnvGuard {
        previous,
        restored: false,
    })
}

pub fn build_legacy_parse_env_overrides(
    provider_settings: &WorkflowProviderSettings,
) -> TemporaryEnvOverrides {
    let parser = &provider_settings.parser;
    BTreeMap::from([
        (
            "KG_DOC_PARSER_PROVIDER".to_string(),
            Some(parser.provider.clone()),
        ),
        (
            "KG_DOC_PARSER_MODEL".to_string(),
            Some(parser.model.clone()),
        ),
        (
            "KG_DOC_PARSER_TEMPERATURE".to_string(),
            Some(parser.temperature.to_string()),
        ),
        (
            "KG_DOC_PARSER_BASE_URL".to_string(),
            parser.base_url.clone(),
        ),
        (
            "KG_DOC_PARSER_API_KEY_ENV".to_string(),
            parser.api_key_env.clone(),
        ),
        ("KG_DOC_PARSER_PROJECT".to_string(), parser.project.clone()),
        (
            "KG_DOC_PARSER_LOCATION".to_string(),
            parser.location.clone(),
        ),
        (
            "KG_DOC_PARSER_MAX_RETRIES".to_string(),
            Some(parser.max_retries.to_string()),
        ),
    ])
}

pub fn infer_page_index_source_format(
    source_path: &Path,
    requested: &str,
) -> Result<PageIndexSourceFormat> {
    match requested {
        "text" => Ok(PageIndexSourceFormat::Text),
        "markdown" => Ok(PageIndexSourceFormat::Markdown),
        "auto" => {
            let extension = source_path
                .extension()
                .and_then(std::ffi::OsStr::to_str)
                .map(|value| value.to_lowercase())
                .unwrap_or_default();
            if extension == "md" || extension == "markdown" {
                Ok(PageIndexSourceFormat::Markdown)
            } else {
                Ok(PageIndexSourceFormat::Text)
            }
        }
        other => {
            anyhow::bail!("page-index source format must be auto, text, or markdown: {other:?}")
        }
    }
}

fn walk_directory(
    directory: &Path,
    allowed_suffixes: &std::collections::HashSet<String>,
    recursive: bool,
    files: &mut Vec<PathBuf>,
) -> Result<()> {
    for entry in std::fs::read_dir(directory)? {
        let entry = entry?;
        let path = entry.path();
        if path.is_dir() && recursive {
            walk_directory(&path, allowed_suffixes, recursive, files)?;
        } else if path.is_file() {
            let suffix = path
                .extension()
                .and_then(std::ffi::OsStr::to_str)
                .map(|value| format!(".{}", value.to_lowercase()))
                .unwrap_or_default();
            if allowed_suffixes.contains(&suffix) {
                files.push(path);
            }
        }
    }
    Ok(())
}

pub fn discover_input_files(
    paths: &[PathBuf],
    allowed_suffixes: &[&str],
    recursive: bool,
) -> Result<Vec<PathBuf>> {
    let allowed_suffixes = allowed_suffixes
        .iter()
        .map(|suffix| suffix.to_lowercase())
        .collect::<std::collections::HashSet<_>>();
    let mut files = Vec::new();
    for raw_path in paths {
        let path = raw_path.as_path();
        if path.is_dir() {
            walk_directory(path, &allowed_suffixes, recursive, &mut files)?;
        } else {
            let suffix = path
                .extension()
                .and_then(std::ffi::OsStr::to_str)
                .map(|value| format!(".{}", value.to_lowercase()))
                .unwrap_or_default();
            if allowed_suffixes.contains(&suffix) {
                files.push(path.to_path_buf());
            }
        }
    }
    let mut unique = BTreeMap::new();
    for path in files {
        let key = path.canonicalize().unwrap_or_else(|_| path.clone());
        unique.insert(key, path);
    }
    let mut result = unique.into_values().collect::<Vec<_>>();
    result.sort_by_key(|path| path.to_string_lossy().to_string());
    Ok(result)
}

pub fn collision_safe_batch_identity(
    source_path: &Path,
    stem_counts: &BTreeMap<String, usize>,
) -> String {
    let stem = source_path
        .file_stem()
        .and_then(std::ffi::OsStr::to_str)
        .unwrap_or_default()
        .to_string();
    if stem_counts.get(&stem).copied().unwrap_or(0) <= 1 {
        return stem;
    }
    let resolved = source_path
        .canonicalize()
        .unwrap_or_else(|_| source_path.to_path_buf());
    let mut digest = Sha256::new();
    digest.update(resolved.to_string_lossy().as_bytes());
    let fingerprint = digest
        .finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect::<String>();
    format!("{stem}-{}", &fingerprint[..16])
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkflowCommandResult {
    pub kind: String,
    pub input_path: PathBuf,
    pub output_dir: PathBuf,
    pub status: String,
    pub probe_path: PathBuf,
    pub summary_path: PathBuf,
    pub extra: Value,
}

fn probe_event(path: &Path, kind: &str, payload: Value) -> Result<()> {
    use std::io::Write;
    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)?;
    writeln!(
        file,
        "{}",
        serde_json::to_string(&serde_json::json!({"event": kind, "payload": payload}))?
    )?;
    Ok(())
}

fn document_stem(path: &Path) -> String {
    path.file_stem()
        .and_then(std::ffi::OsStr::to_str)
        .unwrap_or("document")
        .to_string()
}

pub const OCR_FILE_SUFFIXES: [&str; 8] = [
    ".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff", ".pdf",
];
pub const OCR_IMAGE_SUFFIXES: [&str; 7] =
    [".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"];

pub trait OcrRunner {
    fn provider_name(&self) -> &str {
        "provider"
    }

    fn configuration_fingerprint(&self) -> &str {
        "provider-v1"
    }

    fn run_page(&self, image_path: &Path, page_number: u64) -> Result<Value>;
}

impl<F> OcrRunner for F
where
    F: Fn(&Path, u64) -> Result<Value>,
{
    fn run_page(&self, image_path: &Path, page_number: u64) -> Result<Value> {
        self(image_path, page_number)
    }
}

pub trait PdfRasterizer {
    fn identity(&self) -> &str {
        "render-v1"
    }

    fn render_pdf(&self, pdf_path: &Path, rendered_dir: &Path) -> Result<Vec<PathBuf>>;
}

pub struct StubPdfRasterizer;

/// A stub PDF rasterizer for environments without a real PDF rendering backend.
///
/// Returning an error keeps the CLI honest about missing PDF support instead of
/// silently dropping pages or crashing on None.
impl PdfRasterizer for StubPdfRasterizer {
    fn identity(&self) -> &str {
        "stub-v1"
    }

    fn render_pdf(&self, _pdf_path: &Path, _rendered_dir: &Path) -> Result<Vec<PathBuf>> {
        bail!("PDF OCR requires a real PDF rendering backend; StubPdfRasterizer is a placeholder")
    }
}

pub trait LayerwiseLevelProvider {
    fn provider_name(&self) -> &str {
        "layerwise-provider"
    }

    fn parse_level(
        &self,
        context: &CurrentLayerContext,
        source_map: &Value,
        document: &Value,
    ) -> Result<CurrentLayerResult>;
}

impl<F> LayerwiseLevelProvider for F
where
    F: Fn(&CurrentLayerContext, &Value, &Value) -> Result<CurrentLayerResult>,
{
    fn parse_level(
        &self,
        context: &CurrentLayerContext,
        source_map: &Value,
        document: &Value,
    ) -> Result<CurrentLayerResult> {
        self(context, source_map, document)
    }
}

pub struct LayerwiseLlmLevelProvider<'a> {
    pub doc_id: String,
    pub parsing_mode: ParsingMode,
    pub model_names: Vec<String>,
    pub invoker: &'a dyn LayerwiseLlmInvoker,
}

pub type PointerCorrector<'a> =
    &'a dyn Fn(&HydratedTextPointer, &Value) -> Result<Option<HydratedTextPointer>>;

pub fn default_pointer_corrector(
    pointer: &HydratedTextPointer,
    source_map: &Value,
) -> Result<Option<HydratedTextPointer>> {
    let legacy_pointer = LayerwisePointer {
        source_cluster_id: pointer.source_cluster_id.clone(),
        start_char: pointer.start_char,
        end_char: pointer.end_char,
        verbatim_text: pointer.verbatim_text.clone(),
        start_delimiter: pointer.start_delimiter.clone(),
        end_delimiter: pointer.end_delimiter.clone(),
        validation_method: pointer.validation_method.clone(),
    };
    Ok(
        correct_and_validate_pointer(&legacy_pointer, source_map).map(|fixed| {
            HydratedTextPointer {
                source_cluster_id: fixed.source_cluster_id,
                start_char: fixed.start_char,
                end_char: fixed.end_char,
                verbatim_text: fixed.verbatim_text,
                start_delimiter: fixed.start_delimiter,
                end_delimiter: fixed.end_delimiter,
                validation_method: fixed.validation_method,
            }
        }),
    )
}

fn normalized_layer_result<P>(
    provider: &P,
    parse_session: &ParseSessionState,
    context: &CurrentLayerContext,
    source_map: &Value,
    document: &Value,
    pointer_corrector: PointerCorrector,
) -> Result<(CurrentLayerResult, ParseSessionState)>
where
    P: LayerwiseLevelProvider + ?Sized,
{
    let provider_result = provider.parse_level(context, source_map, document)?;
    let proposed = propose_layer_breakdown(parse_session, context, || {
        serde_json::to_value(&provider_result).map_err(|error| anyhow::anyhow!("{error}"))
    })?;
    let (repaired, _repaired_count) =
        repair_layer_candidates(&proposed, source_map, |pointer, source_map| {
            pointer_corrector(pointer, source_map)
        });
    let deduped = dedupe_and_filter_layer(context, &repaired);
    let (review, updated_session) =
        review_layer(parse_session, context, &deduped, Some(source_map))?;
    if review.updated_result.children.is_empty() {
        return Ok((review.updated_result, updated_session));
    }
    let validated = validate_layer_commit(context, &review.updated_result, Some(source_map))?;
    Ok((validated.updated_result, updated_session))
}

impl LayerwiseLevelProvider for LayerwiseLlmLevelProvider<'_> {
    fn provider_name(&self) -> &str {
        "layerwise-llm"
    }

    fn parse_level(
        &self,
        context: &CurrentLayerContext,
        source_map: &Value,
        document: &Value,
    ) -> Result<CurrentLayerResult> {
        let full_document_json = serde_json::to_string(document)?;
        let request = build_layerwise_llm_level_request(
            &self.doc_id,
            context,
            source_map,
            &full_document_json,
            self.parsing_mode,
            &self.model_names,
        )?;
        let response = self.invoker.invoke(&request)?;
        decode_layerwise_llm_level_response(&response, context, context.depth)
    }
}

impl<F> PdfRasterizer for F
where
    F: Fn(&Path, &Path) -> Result<Vec<PathBuf>>,
{
    fn render_pdf(&self, pdf_path: &Path, rendered_dir: &Path) -> Result<Vec<PathBuf>> {
        self(pdf_path, rendered_dir)
    }
}

fn sha256_file(path: &Path) -> Result<String> {
    let contents = std::fs::read(path)?;
    let mut digest = Sha256::new();
    digest.update(contents);
    Ok(digest
        .finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect())
}

fn normalize_page_number(value: u64) -> Result<i64> {
    let value = i64::try_from(value)?;
    if value <= 0 {
        anyhow::bail!("OCR page numbers must be positive");
    }
    Ok(value)
}

fn validate_ocr_artifact(
    mut artifact: Value,
    image_path: &Path,
    page_number: u64,
    provider_name: &str,
    configuration_fingerprint: &str,
) -> Result<Value> {
    let object = artifact
        .as_object_mut()
        .ok_or_else(|| anyhow::anyhow!("OCR page artifact must be a JSON object"))?;
    let page_number = normalize_page_number(page_number)?;
    if !object.contains_key("pdf_page_num") {
        object.insert("pdf_page_num".to_string(), serde_json::json!(page_number));
    }
    let metadata = object
        .entry("metadata")
        .or_insert_with(|| serde_json::json!({}));
    let metadata = metadata
        .as_object_mut()
        .ok_or_else(|| anyhow::anyhow!("OCR page metadata must be a JSON object"))?;
    metadata
        .entry("ocr_provider".to_string())
        .or_insert_with(|| serde_json::json!(provider_name));
    metadata
        .entry("ocr_configuration_fingerprint".to_string())
        .or_insert_with(|| serde_json::json!(configuration_fingerprint));
    if !metadata.contains_key("source_image_sha256") {
        metadata.insert(
            "source_image_sha256".to_string(),
            serde_json::json!(sha256_file(image_path)?),
        );
    }
    if let Some(error) = artifact_schema_error(&artifact) {
        anyhow::bail!(error);
    }
    Ok(artifact)
}

fn semantic_tree_max_depth(root: &SemanticNode) -> usize {
    root.child_nodes
        .iter()
        .map(|child| 1 + semantic_tree_max_depth(child))
        .max()
        .unwrap_or(0)
}

pub fn run_page_index_source_workflow(
    source_path: &Path,
    output_dir: &Path,
    source_format: PageIndexSourceFormat,
    mode: PageIndexMode,
    provider: Option<&dyn PageIndexProvider>,
) -> Result<WorkflowCommandResult> {
    let output_dir = output_dir.to_path_buf();
    std::fs::create_dir_all(&output_dir)?;
    let probe_path = output_dir.join("workflow-events.jsonl");
    let raw_text = std::fs::read_to_string(source_path)?;
    probe_event(
        &probe_path,
        "workflow.file_started",
        serde_json::json!({
            "workflow_kind": "page_index",
            "source_path": source_path,
            "output_dir": output_dir,
        }),
    )?;
    let stem = document_stem(source_path);
    let result = parse_page_index_document(&stem, &stem, &raw_text, source_format, mode, provider)?;
    let page_count = result
        .diagnostics
        .get("page_count")
        .and_then(Value::as_u64)
        .unwrap_or(result.semantic_tree.child_nodes.len() as u64);
    let max_depth = semantic_tree_max_depth(&result.semantic_tree);
    let summary = serde_json::json!({
        "kind": "page_index",
        "source_path": source_path,
        "mode": mode.as_str(),
        "source_format": source_format,
        "page_count": page_count,
        "max_depth": max_depth,
        "diagnostics": result.diagnostics,
    });
    let summary_path = output_dir.join("page-index-summary.json");
    std::fs::write(&summary_path, serde_json::to_string_pretty(&summary)?)?;
    probe_event(
        &probe_path,
        "workflow.file_finished",
        serde_json::json!({
            "workflow_kind": "page_index",
            "source_path": source_path,
            "output_dir": output_dir,
            "status": "succeeded",
            "summary_path": summary_path,
        }),
    )?;
    Ok(WorkflowCommandResult {
        kind: "page_index".to_string(),
        input_path: source_path.to_path_buf(),
        output_dir,
        status: "succeeded".to_string(),
        probe_path,
        summary_path,
        extra: summary,
    })
}

pub fn run_layerwise_batch_workflow(
    source_paths: &[PathBuf],
    output_dir: &Path,
    parsing_mode: ParsingMode,
    max_depth: u64,
) -> Result<Vec<WorkflowCommandResult>> {
    let output_dir = output_dir.to_path_buf();
    std::fs::create_dir_all(&output_dir)?;
    let probe_path = output_dir.join("workflow-events.jsonl");
    let mut directories = source_paths
        .iter()
        .filter(|path| path.is_dir())
        .cloned()
        .collect::<Vec<PathBuf>>();
    directories.sort_by_key(|path| path.to_string_lossy().to_string());
    probe_event(
        &probe_path,
        "workflow.batch_started",
        serde_json::json!({
            "workflow_kind": "layerwise",
            "file_count": directories.len(),
            "output_dir": output_dir,
        }),
    )?;
    let results = directories
        .iter()
        .map(|source_path| {
            run_layerwise_source_workflow(
                source_path,
                &output_dir.join(
                    source_path
                        .file_name()
                        .and_then(std::ffi::OsStr::to_str)
                        .unwrap_or("document"),
                ),
                parsing_mode,
                max_depth,
            )
        })
        .collect::<Result<Vec<_>>>()?;
    probe_event(
        &probe_path,
        "workflow.batch_finished",
        serde_json::json!({
            "workflow_kind": "layerwise",
            "file_count": results.len(),
            "output_dir": output_dir,
        }),
    )?;
    Ok(results)
}

pub fn run_ocr_source_workflow(
    source_path: &Path,
    output_dir: &Path,
    runner: &dyn OcrRunner,
    rasterizer: Option<&dyn PdfRasterizer>,
    probe_path: &Path,
) -> Result<WorkflowCommandResult> {
    std::fs::create_dir_all(output_dir)?;
    let document_id = document_stem(source_path);
    let extension = source_path
        .extension()
        .and_then(std::ffi::OsStr::to_str)
        .map(|extension| format!(".{}", extension.to_lowercase()))
        .unwrap_or_default();
    let rendered_dir = output_dir.join("rendered_pages");
    let mut page_sources = Vec::new();
    let (source_kind, render_configuration_fingerprint) = if extension == ".pdf" {
        if !source_path.is_file() {
            anyhow::bail!("OCR source must be an existing image or PDF");
        }
        let Some(rasterizer) = rasterizer else {
            anyhow::bail!("PDF OCR workflow requires a PDF rasterizer");
        };
        let rendered_dir = output_dir.join("rendered_pages");
        std::fs::create_dir_all(&rendered_dir)?;
        let rendered_paths = rasterizer.render_pdf(source_path, &rendered_dir)?;
        if rendered_paths.is_empty() {
            anyhow::bail!("PDF rasterizer produced no pages");
        }
        for (index, image_path) in rendered_paths.iter().enumerate() {
            let image_extension = image_path
                .extension()
                .and_then(std::ffi::OsStr::to_str)
                .map(|extension| format!(".{}", extension.to_lowercase()))
                .unwrap_or_default();
            if !OCR_IMAGE_SUFFIXES.contains(&image_extension.as_str()) {
                anyhow::bail!("unsupported rendered OCR image: {}", image_path.display());
            }
            page_sources.push(((index + 1) as u64, image_path.clone()));
        }
        ("pdf", rasterizer.identity().to_string())
    } else {
        if !OCR_IMAGE_SUFFIXES.contains(&extension.as_str()) {
            anyhow::bail!("OCR source must be an image or PDF");
        }
        if !source_path.is_file() {
            anyhow::bail!("OCR source must be an existing image or PDF");
        }
        std::fs::create_dir_all(&rendered_dir)?;
        let rendered_path = rendered_dir.join(format!("page_1{}", extension));
        std::fs::copy(source_path, &rendered_path)?;
        page_sources.push((1, rendered_path));
        ("image", "image-materialize-v1".to_string())
    };
    let input_fingerprint = sha256_file(source_path)?;
    let legacy_dir = output_dir.join("legacy_split_pages");
    let state_db_path = output_dir.join("ocr-state.sqlite");
    std::fs::create_dir_all(&legacy_dir)?;
    let store = OcrWorkflowStateStore::open(&state_db_path)?;
    let configuration_fingerprint = format!(
        "{}:{}:{}",
        runner.provider_name(),
        runner.configuration_fingerprint(),
        render_configuration_fingerprint
    );
    let identity = DocumentIdentity {
        document_id: document_id.clone(),
        title: document_id.clone(),
        source_kind: source_kind.to_string(),
        input_fingerprint: input_fingerprint.clone(),
        total_pages: page_sources.len() as i64,
    };
    store.rebuild_from_artifacts(
        &identity,
        &rendered_dir,
        &legacy_dir,
        &render_configuration_fingerprint,
    )?;
    probe_event(
        probe_path,
        "workflow.file_started",
        serde_json::json!({
            "workflow_kind": "ocr",
            "source_path": source_path,
            "output_dir": output_dir,
            "document_id": document_id,
        }),
    )?;
    let mut pages = Vec::with_capacity(page_sources.len());
    for (page_number, image_path) in page_sources {
        let artifact_path = legacy_dir.join(format!("page_{page_number}.json"));
        let content_hash = sha256_file(&image_path)?;
        let page_number_i64 = page_number as i64;
        if store.should_skip_page(
            &document_id,
            page_number_i64,
            crate::ocr_state_store::OcrStage::Ocr,
            &content_hash,
            Some(&artifact_path),
            &[configuration_fingerprint.as_str()],
        )? {
            pages.push(serde_json::json!({
                "page_number": page_number,
                "image_path": image_path,
                "json_path": artifact_path,
                "status": "completed",
            }));
            continue;
        }
        let attempt_index = store.record_attempt(
            &document_id,
            page_number_i64,
            crate::ocr_state_store::OcrStage::Ocr,
            &OcrAttemptRequest {
                content_hash: Some(content_hash.clone()),
                model_name: format!(
                    "{}-{}",
                    runner.provider_name(),
                    runner.configuration_fingerprint()
                ),
                artifact_path: Some(artifact_path.clone()),
                config_fingerprint: Some(configuration_fingerprint.clone()),
            },
        )?;
        let artifact = runner.run_page(&image_path, page_number)?;
        let artifact = validate_ocr_artifact(
            artifact,
            &image_path,
            page_number,
            runner.provider_name(),
            &configuration_fingerprint,
        )?;
        let accepted = store.publish_ocr_page(
            &document_id,
            &OcrPagePublication {
                page_number: page_number_i64,
                content_hash: &content_hash,
                artifact_path: &artifact_path,
                payload: artifact,
                model_name: runner.provider_name(),
                attempt_index,
                config_fingerprint: &configuration_fingerprint,
            },
        )?;
        if !accepted {
            anyhow::bail!("failed to publish OCR page {page_number} for {document_id}");
        }
        pages.push(serde_json::json!({
            "page_number": page_number,
            "image_path": image_path,
            "json_path": artifact_path,
            "status": "completed",
        }));
    }
    let progress = serde_json::json!({
        "document_id": document_id,
        "title": document_id,
        "source_kind": source_kind,
        "input_fingerprint": input_fingerprint,
        "render_configuration_fingerprint": render_configuration_fingerprint,
        "total_pages": pages.len(),
        "pages": pages,
        "is_completed": store.refresh_document_completion(&document_id)?,
        "state_db_path": state_db_path,
    });
    let progress_path = output_dir.join("ocr-progress.json");
    std::fs::write(&progress_path, serde_json::to_string_pretty(&progress)?)?;
    let summary = serde_json::json!({
        "kind": "ocr",
        "source_path": source_path,
        "document_id": document_id,
        "title": document_id,
        "source_kind": source_kind,
        "input_fingerprint": input_fingerprint,
        "page_count": pages.len(),
        "render_configuration_fingerprint": render_configuration_fingerprint,
        "legacy_dir": legacy_dir,
        "rendered_dir": rendered_dir,
        "progress_path": progress_path,
        "state_db_path": state_db_path,
        "is_completed": store.refresh_document_completion(&document_id)?,
    });
    let summary_path = output_dir.join("ocr-summary.json");
    std::fs::write(&summary_path, serde_json::to_string_pretty(&summary)?)?;
    probe_event(
        probe_path,
        "workflow.file_finished",
        serde_json::json!({
            "workflow_kind": "ocr",
            "source_path": source_path,
            "output_dir": output_dir,
            "document_id": document_id,
            "status": "succeeded",
            "summary_path": summary_path,
        }),
    )?;
    Ok(WorkflowCommandResult {
        kind: "ocr".to_string(),
        input_path: source_path.to_path_buf(),
        output_dir: output_dir.to_path_buf(),
        status: "succeeded".to_string(),
        probe_path: probe_path.to_path_buf(),
        summary_path,
        extra: summary,
    })
}

pub fn run_ocr_batch_workflow(
    source_paths: &[PathBuf],
    output_dir: &Path,
    runner: &dyn OcrRunner,
    rasterizer: Option<&dyn PdfRasterizer>,
) -> Result<Vec<WorkflowCommandResult>> {
    std::fs::create_dir_all(output_dir)?;
    let probe_path = output_dir.join("workflow-events.jsonl");
    let files = discover_input_files(source_paths, &OCR_FILE_SUFFIXES, true)?;
    let mut stem_counts: BTreeMap<String, usize> = BTreeMap::new();
    for source_path in &files {
        let stem = document_stem(source_path);
        *stem_counts.entry(stem).or_insert(0) += 1;
    }
    probe_event(
        &probe_path,
        "workflow.batch_started",
        serde_json::json!({
            "workflow_kind": "ocr",
            "file_count": files.len(),
            "output_dir": output_dir,
        }),
    )?;
    let results = files
        .iter()
        .map(|source_path| {
            let batch_identity = collision_safe_batch_identity(source_path, &stem_counts);
            run_ocr_source_workflow(
                source_path,
                &output_dir.join(&batch_identity),
                runner,
                rasterizer,
                &probe_path,
            )
        })
        .collect::<Result<Vec<_>>>()?;
    probe_event(
        &probe_path,
        "workflow.batch_finished",
        serde_json::json!({
            "workflow_kind": "ocr",
            "file_count": results.len(),
            "output_dir": output_dir,
        }),
    )?;
    Ok(results)
}

pub fn run_page_index_batch_workflow(
    paths: &[PathBuf],
    output_dir: &Path,
    source_format: PageIndexSourceFormat,
    mode: PageIndexMode,
    provider: Option<&dyn PageIndexProvider>,
) -> Result<Vec<WorkflowCommandResult>> {
    let output_dir = output_dir.to_path_buf();
    std::fs::create_dir_all(&output_dir)?;
    let probe_path = output_dir.join("workflow-events.jsonl");
    let files = discover_input_files(paths, &[".md", ".txt", ".markdown"], true)?;
    probe_event(
        &probe_path,
        "workflow.batch_started",
        serde_json::json!({
            "workflow_kind": "page_index",
            "file_count": files.len(),
            "output_dir": output_dir,
        }),
    )?;
    let results = files
        .iter()
        .map(|source_path| {
            run_page_index_source_workflow(
                source_path,
                &output_dir.join(document_stem(source_path)),
                source_format,
                mode,
                provider,
            )
        })
        .collect::<Result<Vec<_>>>()?;
    probe_event(
        &probe_path,
        "workflow.batch_finished",
        serde_json::json!({
            "workflow_kind": "page_index",
            "file_count": results.len(),
            "output_dir": output_dir,
        }),
    )?;
    Ok(results)
}

fn read_legacy_ocr_pages(source_path: &Path) -> Result<(String, Vec<Value>)> {
    if !source_path.is_dir() {
        anyhow::bail!("layerwise workflow expects a directory of legacy OCR page artifacts");
    }
    let mut page_files = Vec::new();
    for entry in std::fs::read_dir(source_path)? {
        let path = entry?.path();
        let Some(filename) = path.file_name().and_then(std::ffi::OsStr::to_str) else {
            continue;
        };
        let Some(stem) = filename.strip_suffix(".json") else {
            continue;
        };
        let Some(page_number) = stem.strip_prefix("page_") else {
            continue;
        };
        page_files.push((page_number.parse::<u32>()?, path));
    }
    if page_files.is_empty() {
        anyhow::bail!("legacy OCR folder contains no page_*.json files");
    }
    page_files.sort_by_key(|(left, _)| *left);
    let pages = page_files
        .iter()
        .map(|(_, path)| Ok(serde_json::from_str(&std::fs::read_to_string(path)?)?))
        .collect::<Result<Vec<Value>>>()?;
    let name = source_path
        .file_name()
        .and_then(std::ffi::OsStr::to_str)
        .unwrap_or("legacy-document")
        .to_string();
    Ok((name, pages))
}

fn offline_layerwise_tree(name: &str, raw_document: &Value) -> Result<(SemanticNode, Value)> {
    let prepared = prepare_document_for_llm(raw_document)?;
    let source_map = serde_json::to_value(prepared.source_map.clone())?;
    let cluster_ids = prepared.source_map.keys().cloned().collect::<Vec<String>>();
    let root_id = stable_id("legacy.root_node", &[name, &cluster_ids.join("|")]);
    let mut child_nodes = Vec::new();
    for cluster_id in &cluster_ids {
        let source = prepared.source_map.get(cluster_id).expect("cluster exists");
        let text = source_map_entry_text(source);
        if text.is_empty() {
            continue;
        }
        let end_char = text.chars().count().saturating_sub(1) as i64;
        let title = text
            .split_whitespace()
            .take(8)
            .collect::<Vec<_>>()
            .join(" ");
        child_nodes.push(
            SemanticNode {
                node_id: None,
                parent_id: Some(root_id.clone()),
                node_type: "TEXT_FLOW".to_string(),
                title: if title.is_empty() {
                    "Untitled".to_string()
                } else {
                    title
                },
                summary: String::new(),
                total_content_pointers: vec![HydratedTextPointer {
                    source_cluster_id: cluster_id.clone(),
                    start_char: 0,
                    end_char,
                    verbatim_text: text,
                    start_delimiter: None,
                    end_delimiter: None,
                    validation_method: None,
                }],
                aggregate_content_pointers: Vec::new(),
                child_nodes: Vec::new(),
                level_from_root: 1,
                metadata: serde_json::json!({"offline_fallback": true}),
            }
            .with_stable_id(Some(&root_id)),
        );
    }
    let root = SemanticNode {
        node_id: Some(root_id),
        parent_id: None,
        node_type: "DOCUMENT_ROOT".to_string(),
        title: name.to_string(),
        summary: String::new(),
        total_content_pointers: child_nodes
            .iter()
            .flat_map(|child| child.total_content_pointers.clone())
            .collect(),
        aggregate_content_pointers: Vec::new(),
        child_nodes,
        level_from_root: 0,
        metadata: serde_json::json!({"offline_fallback": true}),
    };
    Ok((root, source_map))
}

pub fn run_layerwise_source_workflow(
    source_path: &Path,
    output_dir: &Path,
    parsing_mode: ParsingMode,
    max_depth: u64,
) -> Result<WorkflowCommandResult> {
    let _ = (parsing_mode, max_depth);
    let output_dir = output_dir.to_path_buf();
    std::fs::create_dir_all(&output_dir)?;
    let probe_path = output_dir.join("workflow-events.jsonl");
    let (name, pages) = read_legacy_ocr_pages(source_path)?;
    let raw_document = serde_json::json!({name.clone(): pages});
    probe_event(
        &probe_path,
        "workflow.file_started",
        serde_json::json!({
            "workflow_kind": "layerwise",
            "source_path": source_path,
            "output_dir": output_dir,
            "parsing_mode": match parsing_mode {
                ParsingMode::Snippet => "snippet",
                ParsingMode::Delimiter => "delimiter",
            },
        }),
    )?;
    let (tree, source_map) = offline_layerwise_tree(&name, &raw_document)?;
    let graph_payload = semantic_tree_to_kge_payload(
        &tree,
        Some(&source_map),
        Some(&name),
        "semantic_document_parser_v1",
    )?;
    let graph_path = output_dir.join("layerwise-graph.json");
    std::fs::write(&graph_path, serde_json::to_string_pretty(&graph_payload)?)?;
    let summary = serde_json::json!({
        "kind": "layerwise",
        "source_path": source_path,
        "node_count": graph_payload["nodes"].as_array().map(Vec::len).unwrap_or(0),
        "edge_count": graph_payload["edges"].as_array().map(Vec::len).unwrap_or(0),
        "source_count": source_map.as_object().map(Map::len).unwrap_or(0),
        "graph_path": graph_path,
    });
    let summary_path = output_dir.join("layerwise-summary.json");
    std::fs::write(&summary_path, serde_json::to_string_pretty(&summary)?)?;
    probe_event(
        &probe_path,
        "workflow.file_finished",
        serde_json::json!({
            "workflow_kind": "layerwise",
            "source_path": source_path,
            "output_dir": output_dir,
            "status": "succeeded",
            "summary_path": summary_path,
        }),
    )?;
    Ok(WorkflowCommandResult {
        kind: "layerwise".to_string(),
        input_path: source_path.to_path_buf(),
        output_dir,
        status: "succeeded".to_string(),
        probe_path,
        summary_path,
        extra: summary,
    })
}

pub fn run_layerwise_recursive_workflow(
    source_path: &Path,
    output_dir: &Path,
    max_depth: u64,
    provider: &dyn LayerwiseLevelProvider,
    pointer_corrector: PointerCorrector,
) -> Result<WorkflowCommandResult> {
    run_layerwise_recursive_workflow_with_strategies(
        source_path,
        output_dir,
        max_depth,
        SplitStrategy::ExcerptFirst,
        SplitStrategy::BoundaryFirst,
        provider,
        pointer_corrector,
    )
}

pub fn run_layerwise_recursive_workflow_with_strategies(
    source_path: &Path,
    output_dir: &Path,
    max_depth: u64,
    initial_strategy: SplitStrategy,
    fallback_strategy: SplitStrategy,
    provider: &dyn LayerwiseLevelProvider,
    pointer_corrector: PointerCorrector,
) -> Result<WorkflowCommandResult> {
    let output_dir = output_dir.to_path_buf();
    std::fs::create_dir_all(&output_dir)?;
    let probe_path = output_dir.join("workflow-events.jsonl");
    let (name, pages) = read_legacy_ocr_pages(source_path)?;
    let raw_document = serde_json::json!({name.clone(): pages});
    probe_event(
        &probe_path,
        "workflow.file_started",
        serde_json::json!({
            "workflow_kind": "layerwise",
            "source_path": source_path,
            "output_dir": output_dir,
            "builder": provider.provider_name(),
        }),
    )?;
    let mut failure_stage = "prepare_document";
    let outcome = (|| -> Result<WorkflowCommandResult> {
        let prepared = prepare_document_for_llm(&raw_document)?;
        let source_map = Value::Object(prepared.source_map.clone());
        let root_value = layerwise_root_node(&name, &prepared.source_map);
        let mut tree = serde_json::from_value::<SemanticNode>(root_value.clone())?;
        let mut session = ParseSessionState {
            collection_id: name.clone(),
            root_node_id: tree
                .node_id
                .clone()
                .ok_or_else(|| anyhow::anyhow!("layerwise root node is missing an id"))?,
            current_depth: 0,
            max_depth,
            allow_review: true,
            split_strategy: initial_strategy,
            fallback_split_strategy: fallback_strategy,
            strategy_history: vec![initial_strategy],
            strategy_switch_count: 0,
            mode: "workflow_layered".to_string(),
            layer_attempts: Map::new(),
            last_review: Map::new(),
            compat_full_tree: None,
            metadata: Map::new(),
        };
        session.metadata.insert(
            "source_map_fingerprint".to_string(),
            json!(crate::parser_core::source_map_fingerprint(&source_map)),
        );
        let mut frontier = vec![LayerFrontierItem {
            parent_node_id: session.root_node_id.clone(),
            depth: 0,
            order: 0,
        }];
        let mut visited_depth = 0;
        while !frontier.is_empty() && visited_depth < max_depth {
            failure_stage = "prepare_layer";
            let (context, remaining, next_session) =
                prepare_layer_frontier(&session, &frontier, &tree, max_depth, None)?;
            failure_stage = "parse_layer";
            let (mut result, _attempted_session) = normalized_layer_result(
                provider,
                &session,
                &context,
                &source_map,
                &raw_document,
                pointer_corrector,
            )?;
            if result.satisfied != Some(true) {
                failure_stage = "fallback_parse_layer";
                let (switched_session, switched_context) =
                    switch_split_strategy(&session, &context)?;
                let (retry_result, _retry_session) = normalized_layer_result(
                    provider,
                    &switched_session,
                    &switched_context,
                    &source_map,
                    &raw_document,
                    pointer_corrector,
                )?;
                failure_stage = "validate_fallback_layer";
                anyhow::ensure!(
                    retry_result.satisfied == Some(true),
                    "fallback layer commit validation failed"
                );
                result = retry_result;
            }
            failure_stage = "commit_layer";
            tree = commit_layer_children(
                &tree,
                &result,
                context.depth,
                Some(&context.parent_node_ids),
                Some(&source_map),
                Some(max_depth),
            )?;
            frontier = enqueue_next_layer_frontier(&remaining, &context, &result, &next_session)?;
            visited_depth = visited_depth.max(context.depth + 1);
        }
        failure_stage = "serialize_graph";
        let graph_payload = semantic_tree_to_kge_payload(
            &tree,
            Some(&source_map),
            Some(&name),
            "semantic_document_parser_v1",
        )?;
        let graph_path = output_dir.join("layerwise-graph.json");
        failure_stage = "write_graph";
        std::fs::write(&graph_path, serde_json::to_string_pretty(&graph_payload)?)?;
        let summary = serde_json::json!({
            "kind": "layerwise",
            "builder": provider.provider_name(),
            "recursive": true,
            "source_path": source_path,
            "node_count": graph_payload["nodes"].as_array().map(Vec::len).unwrap_or(0),
            "edge_count": graph_payload["edges"].as_array().map(Vec::len).unwrap_or(0),
            "source_count": source_map.as_object().map(Map::len).unwrap_or(0),
            "visited_depth": visited_depth,
            "graph_path": graph_path,
        });
        let summary_path = output_dir.join("layerwise-summary.json");
        failure_stage = "write_summary";
        std::fs::write(&summary_path, serde_json::to_string_pretty(&summary)?)?;
        failure_stage = "finish_trace";
        probe_event(
            &probe_path,
            "workflow.file_finished",
            serde_json::json!({
                "workflow_kind": "layerwise",
                "source_path": source_path,
                "output_dir": output_dir,
                "builder": provider.provider_name(),
                "status": "succeeded",
                "summary_path": summary_path,
            }),
        )?;
        Ok(WorkflowCommandResult {
            kind: "layerwise".to_string(),
            input_path: source_path.to_path_buf(),
            output_dir: output_dir.clone(),
            status: "succeeded".to_string(),
            probe_path: probe_path.clone(),
            summary_path,
            extra: summary,
        })
    })();
    if outcome.is_err() {
        let _ = probe_event(
            &probe_path,
            "workflow.file_failed",
            serde_json::json!({
                "workflow_kind": "layerwise",
                "source_path": source_path,
                "output_dir": output_dir,
                "builder": provider.provider_name(),
                "status": "failed",
                "failure_stage": failure_stage,
            }),
        );
    }
    outcome
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    #[test]
    fn discovers_and_deduplicates_input_files() {
        let temp = tempfile::tempdir().unwrap();
        let nested = temp.path().join("nested");
        std::fs::create_dir_all(&nested).unwrap();
        let alpha = temp.path().join("alpha.md");
        let beta = nested.join("beta.txt");
        std::fs::write(&alpha, "alpha").unwrap();
        std::fs::write(&beta, "beta").unwrap();
        let files = discover_input_files(
            &[temp.path().to_path_buf(), alpha.clone()],
            &[".md", ".txt"],
            true,
        )
        .unwrap();
        assert_eq!(files.len(), 2);
        assert!(files.contains(&alpha));
        assert!(files.contains(&beta));
        let shallow =
            discover_input_files(&[temp.path().to_path_buf()], &[".md", ".txt"], false).unwrap();
        assert_eq!(shallow, vec![alpha]);
    }

    #[test]
    fn applies_and_restores_temporary_environment() {
        let set_name = "KG_DOC_PARSER_TEMPORARY_ENV_SET".to_string();
        let removed_name = "KG_DOC_PARSER_TEMPORARY_ENV_REMOVED".to_string();
        std::env::set_var(&removed_name, "old");
        let guard = temporary_env(BTreeMap::from([
            (set_name.clone(), Some("new".to_string())),
            (removed_name.clone(), None),
        ]))
        .unwrap();

        assert_eq!(std::env::var(&set_name).unwrap(), "new");
        assert!(std::env::var(&removed_name).is_err());
        drop(guard);

        assert!(std::env::var(&set_name).is_err());
        assert_eq!(std::env::var(&removed_name).unwrap(), "old");
    }

    #[test]
    fn builds_legacy_parse_provider_environment() {
        let settings = serde_json::from_value(json!({
            "parser": {
                "provider": "ollama",
                "model": "gemma4:e2b",
                "temperature": 0.2,
                "base_url": "http://127.0.0.1:11434",
                "max_retries": 1
            }
        }))
        .unwrap();
        let overrides = build_legacy_parse_env_overrides(&settings);

        assert_eq!(
            overrides["KG_DOC_PARSER_PROVIDER"],
            Some("ollama".to_string())
        );
        assert_eq!(
            overrides["KG_DOC_PARSER_MODEL"],
            Some("gemma4:e2b".to_string())
        );
        assert_eq!(
            overrides["KG_DOC_PARSER_TEMPERATURE"],
            Some("0.2".to_string())
        );
        assert_eq!(
            overrides["KG_DOC_PARSER_BASE_URL"],
            Some("http://127.0.0.1:11434".to_string())
        );
        assert_eq!(
            overrides["KG_DOC_PARSER_MAX_RETRIES"],
            Some("1".to_string())
        );
    }

    #[test]
    fn preserves_unique_stems_and_hashes_collisions() {
        let unique = collision_safe_batch_identity(
            Path::new("inputs/unique.md"),
            &BTreeMap::from([("unique".to_string(), 1)]),
        );
        assert_eq!(unique, "unique");
        let identity = collision_safe_batch_identity(
            Path::new("inputs/one/duplicate.md"),
            &BTreeMap::from([("duplicate".to_string(), 2)]),
        );
        assert_ne!(identity, "duplicate");
        assert!(identity.starts_with("duplicate-"));
        assert_eq!(identity.len(), "duplicate-".len() + 16);
    }

    #[test]
    fn runs_page_index_source_and_batch_workflows() {
        let temp = tempfile::tempdir().unwrap();
        let input = temp.path().join("page-index.md");
        std::fs::write(&input, "# Section One\n\nParagraph one.").unwrap();
        let result = run_page_index_source_workflow(
            &input,
            &temp.path().join("single"),
            PageIndexSourceFormat::Markdown,
            PageIndexMode::Heuristic,
            None,
        )
        .unwrap();
        assert_eq!(result.status, "succeeded");
        assert_eq!(
            result.extra["page_count"],
            json!(result.extra["diagnostics"]["page_count"])
        );
        assert!(result.summary_path.exists());
        assert!(result.probe_path.exists());

        let results = run_page_index_batch_workflow(
            &[temp.path().to_path_buf()],
            &temp.path().join("batch"),
            PageIndexSourceFormat::Markdown,
            PageIndexMode::Heuristic,
            None,
        )
        .unwrap();
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].input_path, input);
        assert!(results[0].summary_path.exists());
    }

    #[test]
    fn infers_page_index_source_format() {
        let markdown = Path::new("inputs/page-index.md");
        let text = Path::new("inputs/page-index.txt");
        assert_eq!(
            infer_page_index_source_format(markdown, "auto").unwrap(),
            PageIndexSourceFormat::Markdown
        );
        assert_eq!(
            infer_page_index_source_format(text, "auto").unwrap(),
            PageIndexSourceFormat::Text
        );
        assert_eq!(
            infer_page_index_source_format(text, "markdown").unwrap(),
            PageIndexSourceFormat::Markdown
        );
        assert!(infer_page_index_source_format(text, "json").is_err());
    }

    #[test]
    fn discovers_nested_page_index_files_for_batch_workflows() {
        let temp = tempfile::tempdir().unwrap();
        let nested = temp.path().join("nested");
        std::fs::create_dir_all(&nested).unwrap();
        let alpha = temp.path().join("alpha.md");
        let beta = nested.join("beta.txt");
        std::fs::write(&alpha, "# Alpha\n\nAlpha paragraph.").unwrap();
        std::fs::write(&beta, "Beta\n\nBeta paragraph.").unwrap();
        let results = run_page_index_batch_workflow(
            &[temp.path().to_path_buf()],
            &temp.path().join("output"),
            PageIndexSourceFormat::Text,
            PageIndexMode::Heuristic,
            None,
        )
        .unwrap();
        assert_eq!(results.len(), 2);
        let input_paths = results
            .iter()
            .map(|result| result.input_path.clone())
            .collect::<Vec<_>>();
        assert!(input_paths.contains(&alpha));
        assert!(input_paths.contains(&beta));
    }

    #[test]
    fn runs_layerwise_source_and_batch_workflows() {
        let temp = tempfile::tempdir().unwrap();
        let document = temp.path().join("legacy-doc");
        std::fs::create_dir_all(&document).unwrap();
        std::fs::write(
            document.join("page_2.json"),
            serde_json::json!({"pdf_page_num": 2, "OCR_text_clusters": [{"text": "Beta page"}], "non_text_objects": []}).to_string(),
        )
        .unwrap();
        std::fs::write(
            document.join("page_1.json"),
            serde_json::json!({"pdf_page_num": 1, "OCR_text_clusters": [{"text": "Alpha page"}], "non_text_objects": []}).to_string(),
        )
        .unwrap();
        let result = run_layerwise_source_workflow(
            &document,
            &temp.path().join("single"),
            ParsingMode::Snippet,
            10,
        )
        .unwrap();
        assert_eq!(result.status, "succeeded");
        assert_eq!(result.extra["source_count"], 2);
        let graph = serde_json::from_str::<Value>(
            &std::fs::read_to_string(result.extra["graph_path"].as_str().unwrap()).unwrap(),
        )
        .unwrap();
        assert_eq!(graph["nodes"].as_array().unwrap().len(), 3);
        assert_eq!(graph["edges"].as_array().unwrap().len(), 2);

        let results = run_layerwise_batch_workflow(
            std::slice::from_ref(&document),
            &temp.path().join("batch"),
            ParsingMode::Snippet,
            10,
        )
        .unwrap();
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].input_path, document);
        assert!(results[0].summary_path.exists());
    }

    #[test]
    fn runs_layerwise_recursive_provider_workflow() {
        let temp = tempfile::tempdir().unwrap();
        let document = temp.path().join("legacy-doc");
        std::fs::create_dir_all(&document).unwrap();
        std::fs::write(
            document.join("page_1.json"),
            serde_json::json!({"pdf_page_num": 1, "OCR_text_clusters": [{"text": "Alpha page"}], "non_text_objects": []}).to_string(),
        )
        .unwrap();
        let calls = std::sync::atomic::AtomicUsize::new(0);
        let provider = |context: &CurrentLayerContext,
                        _source_map: &Value,
                        _document: &Value|
         -> Result<CurrentLayerResult> {
            calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            anyhow::ensure!(!context.parent_node_ids.is_empty());
            let children = ["A", "B"]
                .iter()
                .enumerate()
                .map(|(index, title)| {
                    let (start, end) = if index == 0 { (0, 4) } else { (6, 9) };
                    crate::parser_core::LayerChildCandidate {
                        node_id: format!("child-{index}"),
                        parent_node_id: context.parent_node_ids[0].clone(),
                        title: title.to_string(),
                        node_type: "TEXT_FLOW".to_string(),
                        total_content_pointers: vec![HydratedTextPointer {
                            source_cluster_id: "p1_c0".to_string(),
                            start_char: start,
                            end_char: end,
                            verbatim_text: if index == 0 {
                                "Alpha".to_string()
                            } else {
                                "page".to_string()
                            },
                            start_delimiter: None,
                            end_delimiter: None,
                            validation_method: None,
                        }],
                        expandable: false,
                        metadata: Map::new(),
                        child_candidates: Vec::new(),
                    }
                })
                .collect();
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
        };
        let result = run_layerwise_recursive_workflow(
            &document,
            &temp.path().join("recursive"),
            2,
            &provider,
            &default_pointer_corrector,
        )
        .unwrap();
        assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 1);
        assert_eq!(result.extra["recursive"], true);
        assert_eq!(result.extra["visited_depth"], 1);
        assert_eq!(result.extra["node_count"], 3);
        assert_eq!(result.extra["edge_count"], 2);
        assert!(result.summary_path.exists());
    }

    #[test]
    fn recursive_workflow_accepts_boundary_first_as_initial_strategy() {
        let temp = tempfile::tempdir().unwrap();
        let document = temp.path().join("legacy-doc");
        std::fs::create_dir_all(&document).unwrap();
        std::fs::write(
            document.join("page_1.json"),
            serde_json::json!({"pdf_page_num": 1, "OCR_text_clusters": [{"text": "Alpha page"}], "non_text_objects": []}).to_string(),
        )
        .unwrap();
        let observed = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let observed_by_provider = observed.clone();
        let provider = move |context: &CurrentLayerContext,
                             _source_map: &Value,
                             _document: &Value|
              -> Result<CurrentLayerResult> {
            observed_by_provider
                .lock()
                .unwrap()
                .push(context.split_strategy);
            let children = [("child-1", "Alpha", 0, 4), ("child-2", "page", 6, 9)]
                .into_iter()
                .map(|(node_id, title, start_char, end_char)| {
                    crate::parser_core::LayerChildCandidate {
                        node_id: node_id.to_string(),
                        parent_node_id: context.parent_node_ids[0].clone(),
                        title: title.to_string(),
                        node_type: "TEXT_FLOW".to_string(),
                        total_content_pointers: vec![HydratedTextPointer {
                            source_cluster_id: "p1_c0".to_string(),
                            start_char,
                            end_char,
                            verbatim_text: title.to_string(),
                            start_delimiter: None,
                            end_delimiter: None,
                            validation_method: None,
                        }],
                        expandable: false,
                        metadata: Map::new(),
                        child_candidates: Vec::new(),
                    }
                })
                .collect();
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
        };

        run_layerwise_recursive_workflow_with_strategies(
            &document,
            &temp.path().join("boundary-first"),
            1,
            SplitStrategy::BoundaryFirst,
            SplitStrategy::ExcerptFirst,
            &provider,
            &default_pointer_corrector,
        )
        .unwrap();

        assert_eq!(
            *observed.lock().unwrap(),
            vec![SplitStrategy::BoundaryFirst]
        );
    }

    #[test]
    fn records_layerwise_provider_failure_in_workflow_trace() {
        let temp = tempfile::tempdir().unwrap();
        let document = temp.path().join("legacy-doc");
        std::fs::create_dir_all(&document).unwrap();
        std::fs::write(
            document.join("page_1.json"),
            serde_json::json!({
                "pdf_page_num": 1,
                "OCR_text_clusters": [{"text": "Alpha page"}],
                "non_text_objects": []
            })
            .to_string(),
        )
        .unwrap();
        let provider =
            |_: &CurrentLayerContext, _: &Value, _: &Value| -> Result<CurrentLayerResult> {
                anyhow::bail!("provider response rejected")
            };
        let output = temp.path().join("failed-workflow");

        let error = run_layerwise_recursive_workflow(
            &document,
            &output,
            1,
            &provider,
            &default_pointer_corrector,
        )
        .unwrap_err();

        assert!(error.to_string().contains("provider response rejected"));
        let trace = std::fs::read_to_string(output.join("workflow-events.jsonl")).unwrap();
        let events = trace
            .lines()
            .map(|line| serde_json::from_str::<Value>(line).unwrap())
            .collect::<Vec<_>>();
        assert_eq!(events.len(), 2);
        assert_eq!(events[0]["event"], "workflow.file_started");
        assert_eq!(events[1]["event"], "workflow.file_failed");
        assert_eq!(events[1]["payload"]["status"], "failed");
        assert_eq!(events[1]["payload"]["failure_stage"], "parse_layer");
    }

    #[test]
    fn normalizes_commit_layer_candidates() {
        let temp = tempfile::tempdir().unwrap();
        let document = temp.path().join("legacy-doc");
        std::fs::create_dir_all(&document).unwrap();
        std::fs::write(
            document.join("page_1.json"),
            serde_json::json!({"pdf_page_num": 1, "OCR_text_clusters": [{"text": "Alpha page"}], "non_text_objects": []}).to_string(),
        )
        .unwrap();
        let provider = |context: &CurrentLayerContext,
                        _source_map: &Value,
                        _document: &Value|
         -> Result<CurrentLayerResult> {
            let parent = context.parent_node_ids[0].clone();
            let pointer = |start: i64, end: i64, text: &str| HydratedTextPointer {
                source_cluster_id: "p1_c0".to_string(),
                start_char: start,
                end_char: end,
                verbatim_text: text.to_string(),
                start_delimiter: None,
                end_delimiter: None,
                validation_method: None,
            };
            let child =
                |node_id: &str, title: &str, parent_id: &str, start: i64, end: i64, text: &str| {
                    crate::parser_core::LayerChildCandidate {
                        node_id: node_id.to_string(),
                        parent_node_id: parent_id.to_string(),
                        title: title.to_string(),
                        node_type: "TEXT_FLOW".to_string(),
                        total_content_pointers: vec![pointer(start, end, text)],
                        expandable: false,
                        metadata: Map::new(),
                        child_candidates: Vec::new(),
                    }
                };
            Ok(CurrentLayerResult {
                children: vec![
                    child("child-a", "Alpha", &parent, 0, 4, "Alpha"),
                    child("child-b", "Page", &parent, 6, 9, "page"),
                    child("child-duplicate", "alpha", &parent, 0, 4, "Alpha"),
                    child("child-foreign", "Foreign", "foreign-parent", 0, 4, "Alpha"),
                ],
                satisfied: Some(true),
                review_rounds: 0,
                atomic_retained: false,
                atomic_parent_ids: Vec::new(),
                atomic_content_pointers_by_parent: Map::new(),
                metadata: Map::new(),
                validation_diagnostics: Vec::new(),
            })
        };
        let result = run_layerwise_recursive_workflow(
            &document,
            &temp.path().join("normalized"),
            1,
            &provider,
            &default_pointer_corrector,
        )
        .unwrap();
        let graph = serde_json::from_str::<Value>(
            &std::fs::read_to_string(result.extra["graph_path"].as_str().unwrap()).unwrap(),
        )
        .unwrap();
        assert_eq!(graph["nodes"].as_array().unwrap().len(), 3);
        assert_eq!(graph["edges"].as_array().unwrap().len(), 2);
    }

    #[test]
    fn repairs_recursive_layer_pointers() {
        let temp = tempfile::tempdir().unwrap();
        let document = temp.path().join("legacy-doc");
        std::fs::create_dir_all(&document).unwrap();
        std::fs::write(
            document.join("page_1.json"),
            serde_json::json!({"pdf_page_num": 1, "OCR_text_clusters": [{"text": "Alpha page"}], "non_text_objects": []}).to_string(),
        )
        .unwrap();
        let provider = |context: &CurrentLayerContext,
                        _source_map: &Value,
                        _document: &Value|
         -> Result<CurrentLayerResult> {
            Ok(CurrentLayerResult {
                children: vec![
                    crate::parser_core::LayerChildCandidate {
                        node_id: "child-alpha".to_string(),
                        parent_node_id: context.parent_node_ids[0].clone(),
                        title: "Alpha".to_string(),
                        node_type: "TEXT_FLOW".to_string(),
                        total_content_pointers: vec![HydratedTextPointer {
                            source_cluster_id: "p1_c0".to_string(),
                            start_char: 0,
                            end_char: 4,
                            verbatim_text: "Alpha".to_string(),
                            start_delimiter: None,
                            end_delimiter: None,
                            validation_method: None,
                        }],
                        expandable: false,
                        metadata: Map::new(),
                        child_candidates: Vec::new(),
                    },
                    crate::parser_core::LayerChildCandidate {
                        node_id: "child-repair".to_string(),
                        parent_node_id: context.parent_node_ids[0].clone(),
                        title: "Repair".to_string(),
                        node_type: "TEXT_FLOW".to_string(),
                        total_content_pointers: vec![HydratedTextPointer {
                            source_cluster_id: "p1_c0".to_string(),
                            start_char: 8,
                            end_char: 12,
                            verbatim_text: "page".to_string(),
                            start_delimiter: None,
                            end_delimiter: None,
                            validation_method: None,
                        }],
                        expandable: false,
                        metadata: Map::new(),
                        child_candidates: Vec::new(),
                    },
                ],
                satisfied: Some(true),
                review_rounds: 0,
                atomic_retained: false,
                atomic_parent_ids: Vec::new(),
                atomic_content_pointers_by_parent: Map::new(),
                metadata: Map::new(),
                validation_diagnostics: Vec::new(),
            })
        };
        let result = run_layerwise_recursive_workflow(
            &document,
            &temp.path().join("repair"),
            1,
            &provider,
            &default_pointer_corrector,
        )
        .unwrap();
        let graph = serde_json::from_str::<Value>(
            &std::fs::read_to_string(result.extra["graph_path"].as_str().unwrap()).unwrap(),
        )
        .unwrap();
        let child = graph["nodes"]
            .as_array()
            .unwrap()
            .iter()
            .find(|node| node["label"] == "Repair")
            .unwrap();
        let pointer = &child["metadata"]["pointers"][0];
        assert_eq!(pointer["start_char"], 6);
        assert_eq!(pointer["end_char"], 9);
    }

    #[test]
    fn retries_layer_with_fallback_strategy() {
        let temp = tempfile::tempdir().unwrap();
        let document = temp.path().join("legacy-doc");
        std::fs::create_dir_all(&document).unwrap();
        std::fs::write(
            document.join("page_1.json"),
            serde_json::json!({"pdf_page_num": 1, "OCR_text_clusters": [{"text": "Alpha page"}], "non_text_objects": []}).to_string(),
        )
        .unwrap();
        let calls = std::sync::atomic::AtomicUsize::new(0);
        let strategies = std::sync::Mutex::new(Vec::new());
        let provider = |context: &CurrentLayerContext,
                        _source_map: &Value,
                        _document: &Value|
         -> Result<CurrentLayerResult> {
            strategies.lock().unwrap().push(context.split_strategy);
            let invocation = calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            if invocation == 0 {
                return Ok(CurrentLayerResult {
                    children: vec![crate::parser_core::LayerChildCandidate {
                        node_id: "unrecoverable".to_string(),
                        parent_node_id: context.parent_node_ids[0].clone(),
                        title: "Unrecoverable".to_string(),
                        node_type: "TEXT_FLOW".to_string(),
                        total_content_pointers: vec![HydratedTextPointer {
                            source_cluster_id: "p1_c0".to_string(),
                            start_char: 0,
                            end_char: 0,
                            verbatim_text: "missing text".to_string(),
                            start_delimiter: None,
                            end_delimiter: None,
                            validation_method: None,
                        }],
                        expandable: false,
                        metadata: Map::new(),
                        child_candidates: Vec::new(),
                    }],
                    satisfied: Some(true),
                    review_rounds: 0,
                    atomic_retained: false,
                    atomic_parent_ids: Vec::new(),
                    atomic_content_pointers_by_parent: Map::new(),
                    metadata: Map::new(),
                    validation_diagnostics: Vec::new(),
                });
            }
            Ok(CurrentLayerResult {
                children: vec![
                    crate::parser_core::LayerChildCandidate {
                        node_id: "child-a".to_string(),
                        parent_node_id: context.parent_node_ids[0].clone(),
                        title: "A".to_string(),
                        node_type: "TEXT_FLOW".to_string(),
                        total_content_pointers: vec![HydratedTextPointer {
                            source_cluster_id: "p1_c0".to_string(),
                            start_char: 0,
                            end_char: 4,
                            verbatim_text: "Alpha".to_string(),
                            start_delimiter: None,
                            end_delimiter: None,
                            validation_method: None,
                        }],
                        expandable: false,
                        metadata: Map::new(),
                        child_candidates: Vec::new(),
                    },
                    crate::parser_core::LayerChildCandidate {
                        node_id: "child-b".to_string(),
                        parent_node_id: context.parent_node_ids[0].clone(),
                        title: "B".to_string(),
                        node_type: "TEXT_FLOW".to_string(),
                        total_content_pointers: vec![HydratedTextPointer {
                            source_cluster_id: "p1_c0".to_string(),
                            start_char: 6,
                            end_char: 9,
                            verbatim_text: "page".to_string(),
                            start_delimiter: None,
                            end_delimiter: None,
                            validation_method: None,
                        }],
                        expandable: false,
                        metadata: Map::new(),
                        child_candidates: Vec::new(),
                    },
                ],
                satisfied: Some(true),
                review_rounds: 0,
                atomic_retained: false,
                atomic_parent_ids: Vec::new(),
                atomic_content_pointers_by_parent: Map::new(),
                metadata: Map::new(),
                validation_diagnostics: Vec::new(),
            })
        };
        let result = run_layerwise_recursive_workflow(
            &document,
            &temp.path().join("fallback"),
            1,
            &provider,
            &default_pointer_corrector,
        )
        .unwrap();
        let observed = strategies.lock().unwrap().clone();
        assert_eq!(
            observed,
            vec![SplitStrategy::ExcerptFirst, SplitStrategy::BoundaryFirst]
        );
        assert_eq!(result.extra["visited_depth"], 1);
    }

    #[test]
    fn invokes_layerwise_llm_provider_across_frontiers() {
        let temp = tempfile::tempdir().unwrap();
        let document = temp.path().join("legacy-doc");
        std::fs::create_dir_all(&document).unwrap();
        std::fs::write(
            document.join("page_1.json"),
            serde_json::json!({"pdf_page_num": 1, "OCR_text_clusters": [{"text": "Alpha page"}], "non_text_objects": []}).to_string(),
        )
        .unwrap();
        let calls = std::sync::atomic::AtomicUsize::new(0);
        let invoker = |request: &crate::layerwise_llm::LayerwiseLlmLevelRequest| -> Result<Value> {
            let invocation = calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst) + 1;
            anyhow::ensure!(request.doc_id == "legacy-doc");
            anyhow::ensure!(!request.model_names.is_empty());
            if invocation == 1 {
                anyhow::ensure!(request.parent_sections.len() == 1);
                anyhow::ensure!(request.parent_sections[0]
                    .text_to_analyze
                    .contains("Alpha page"));
                return Ok(serde_json::json!({
                    "children": [
                        {"parent_node_id": request.parent_sections[0].parent_node_id, "node_type": "TEXT_FLOW", "title": "A", "pointers": [{"source_cluster_id": "p1_c0", "start_char": 0, "end_char": 4, "verbatim_text": "Alpha"}]},
                        {"parent_node_id": request.parent_sections[0].parent_node_id, "node_type": "TEXT_FLOW", "title": "B", "pointers": [{"source_cluster_id": "p1_c0", "start_char": 6, "end_char": 9, "verbatim_text": "page"}]}
                    ]
                }));
            }
            anyhow::ensure!(request.parent_sections.len() == 2);
            Ok(serde_json::json!({"children": []}))
        };
        let provider = LayerwiseLlmLevelProvider {
            doc_id: "legacy-doc".to_string(),
            parsing_mode: ParsingMode::Snippet,
            model_names: vec!["parser-model".to_string()],
            invoker: &invoker,
        };
        let result = run_layerwise_recursive_workflow(
            &document,
            &temp.path().join("llm"),
            2,
            &provider,
            &default_pointer_corrector,
        )
        .unwrap();
        assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 2);
        assert_eq!(result.extra["builder"], "layerwise-llm");
        assert_eq!(result.extra["visited_depth"], 2);
        assert_eq!(result.extra["node_count"], 3);
    }

    #[test]
    fn runs_ocr_image_source_workflow() {
        let temp = tempfile::tempdir().unwrap();
        let source = temp.path().join("sample.png");
        std::fs::write(&source, b"fake image").unwrap();
        let runner = |_image_path: &Path, page_number: u64| -> Result<Value> {
            Ok(serde_json::json!({
                "metadata": {"ocr_json_version": "0.1", "ocr_model_name": "fake"},
                "pdf_page_num": page_number,
                "OCR_text_clusters": [{"text": format!("page {page_number}")}],
                "non_text_objects": []
            }))
        };
        let output = temp.path().join("single");
        let result = run_ocr_source_workflow(
            &source,
            &output,
            &runner,
            None,
            &output.join("workflow-events.jsonl"),
        )
        .unwrap();
        assert_eq!(result.status, "succeeded");
        assert_eq!(result.extra["page_count"], 1);
        assert!(output.join("legacy_split_pages/page_1.json").exists());
        assert!(output.join("ocr-summary.json").exists());
        assert!(output.join("ocr-progress.json").exists());
    }

    #[test]
    fn resumes_ocr_image_workflow_from_durable_state() {
        let temp = tempfile::tempdir().unwrap();
        let source = temp.path().join("sample.png");
        std::fs::write(&source, b"fake image").unwrap();
        let calls = std::sync::atomic::AtomicUsize::new(0);
        let runner = |_image_path: &Path, page_number: u64| -> Result<Value> {
            calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            Ok(serde_json::json!({
                "metadata": {"ocr_json_version": "0.1", "ocr_model_name": "fake"},
                "pdf_page_num": page_number,
                "OCR_text_clusters": [{"text": format!("page {page_number}")}],
                "non_text_objects": []
            }))
        };
        let output = temp.path().join("single");
        let first = run_ocr_source_workflow(
            &source,
            &output,
            &runner,
            None,
            &output.join("workflow-events.jsonl"),
        )
        .unwrap();
        assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 1);
        assert_eq!(first.extra["is_completed"], true);
        assert!(output.join("ocr-state.sqlite").exists());
        let second = run_ocr_source_workflow(
            &source,
            &output,
            &runner,
            None,
            &output.join("workflow-events.jsonl"),
        )
        .unwrap();
        assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 1);
        assert_eq!(second.extra["is_completed"], true);
    }

    #[test]
    fn runs_ocr_pdf_and_batch_workflows() {
        let temp = tempfile::tempdir().unwrap();
        let pdf = temp.path().join("report.pdf");
        std::fs::write(&pdf, b"fake pdf").unwrap();
        let runner = |_image_path: &Path, page_number: u64| -> Result<Value> {
            Ok(serde_json::json!({
                "metadata": {"ocr_json_version": "0.1", "ocr_model_name": "fake"},
                "pdf_page_num": page_number,
                "OCR_text_clusters": [{"text": format!("page {page_number}")}],
                "non_text_objects": []
            }))
        };
        let rasterizer = |_pdf_path: &Path, rendered_dir: &Path| -> Result<Vec<PathBuf>> {
            let first = rendered_dir.join("page_1.png");
            let second = rendered_dir.join("page_2.png");
            std::fs::write(&first, b"one").unwrap();
            std::fs::write(&second, b"two").unwrap();
            Ok(vec![first, second])
        };
        let output = temp.path().join("single");
        let result = run_ocr_source_workflow(
            &pdf,
            &output,
            &runner,
            Some(&rasterizer),
            &output.join("workflow-events.jsonl"),
        )
        .unwrap();
        assert_eq!(result.extra["page_count"], 2);
        assert!(output.join("legacy_split_pages/page_1.json").exists());
        assert!(output.join("legacy_split_pages/page_2.json").exists());

        let batch_input = temp.path().join("batch-inputs");
        std::fs::create_dir_all(&batch_input).unwrap();
        std::fs::write(batch_input.join("sample.png"), b"one").unwrap();
        std::fs::write(batch_input.join("sample.jpg"), b"two").unwrap();
        let batch_output = temp.path().join("batch");
        let results = run_ocr_batch_workflow(&[batch_input], &batch_output, &runner, None).unwrap();
        assert_eq!(results.len(), 2);
        assert!(results.iter().all(|result| result.status == "succeeded"));
    }
}
