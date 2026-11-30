use anyhow::{bail, Result};
use kg_doc_parser::demo_harness::{
    prepare_demo_artifacts, write_demo_summary, DemoHarnessConfig, DemoParserMode,
};
use kg_doc_parser::ocr_runner_factory::build_ocr_runner;
use kg_doc_parser::page_index_contracts::PageIndexSourceFormat;
use kg_doc_parser::page_index_pipeline::parse_page_index_document;
use kg_doc_parser::page_index_provider::{
    build_page_index_provider, page_index_provider_config, PageIndexMode, PageIndexProvider,
};
use kg_doc_parser::parser::{parse_file, ParsingMode};
use kg_doc_parser::pdf_rasterizer::{build_pdf_rasterizer, PdfRasterizerBackend};
use kg_doc_parser::providers::{ProviderEndpointConfig, UreqProviderTransport};
use kg_doc_parser::runners::infer_page_index_source_format;
use kg_doc_parser::runners::run_layerwise_batch_workflow;
use kg_doc_parser::runners::run_layerwise_source_workflow;
use kg_doc_parser::runners::run_ocr_batch_workflow;
use kg_doc_parser::runners::run_ocr_source_workflow;
use kg_doc_parser::runners::run_page_index_batch_workflow;
use kg_doc_parser::runners::run_page_index_source_workflow;
use kg_doc_parser::smoke_assets::generate_ocr_smoke_assets;
use serde_json::Value;
use std::path::PathBuf;

fn usage() -> ! {
    eprintln!(
        "usage: kg-doc-parser <parse|page-index|page-index-workflow|layerwise-workflow|ocr-workflow|ocr-smoke-assets|demo-summary> [--input <path>] [--output <path>] [--output-dir <dir>] [--mode snippet|delimiter|markdown|text] [--max-depth <depth>] [--page-index-mode heuristic|fake|ollama|openai|azure|gemini|vertex|codex] [--ocr-provider <name>] [--ocr-model <name>] [--ocr-base-url <url>] [--ocr-api-key-env <name>] [--pdf-renderer poppler] [--batch]"
    );
    std::process::exit(2);
}

struct PageIndexOverrides {
    mode: Option<String>,
    provider: Option<String>,
    model: Option<String>,
    base_url: Option<String>,
    api_key_env: Option<String>,
}

fn resolve_page_index_config(
    mode: PageIndexMode,
    overrides: &PageIndexOverrides,
) -> Result<(ProviderEndpointConfig, Option<String>)> {
    if mode == PageIndexMode::Heuristic {
        return Ok((ProviderEndpointConfig::from_env("parser")?, None));
    }
    let mut config = page_index_provider_config(mode)?;
    if let Some(provider) = overrides.provider.as_deref() {
        let provider = provider.trim().to_lowercase();
        if provider != mode.provider_name() {
            bail!(
                "page-index mode {} requires parser provider={:?}; got {provider:?}",
                mode.as_str(),
                mode.provider_name()
            );
        }
    }
    if let Some(model) = overrides.model.as_deref() {
        config.model = model.to_string();
    }
    if let Some(base_url) = overrides.base_url.as_deref() {
        config.base_url = Some(base_url.to_string());
    }
    if let Some(api_key_env) = overrides.api_key_env.as_deref() {
        config.api_key_env = Some(api_key_env.to_string());
    }
    Ok((config, None))
}

struct OcrOverrides {
    provider: Option<String>,
    model: Option<String>,
    base_url: Option<String>,
    api_key_env: Option<String>,
}

fn resolve_ocr_config(overrides: &OcrOverrides) -> Result<ProviderEndpointConfig> {
    let mut config = ProviderEndpointConfig::from_env("ocr")?;
    if let Some(provider) = overrides.provider.as_deref() {
        config.provider = provider.trim().to_lowercase();
    }
    if let Some(model) = overrides.model.as_deref() {
        config.model = model.to_string();
    }
    if let Some(base_url) = overrides.base_url.as_deref() {
        config.base_url = Some(base_url.to_string());
    }
    if let Some(api_key_env) = overrides.api_key_env.as_deref() {
        config.api_key_env = Some(api_key_env.to_string());
    }
    Ok(config)
}

fn main() -> Result<()> {
    let arguments = std::env::args().skip(1).collect::<Vec<_>>();
    let command = arguments.first().map(String::as_str).unwrap_or_default();
    if command != "parse"
        && command != "page-index"
        && command != "page-index-workflow"
        && command != "layerwise-workflow"
        && command != "ocr-workflow"
        && command != "ocr-smoke-assets"
        && command != "demo-summary"
    {
        usage();
    }
    let mut input = None;
    let mut output = "-";
    let mut output_dir = None;
    let mut mode = if command == "page-index" {
        "markdown".to_string()
    } else {
        "snippet".to_string()
    };
    let mut max_depth = 10;
    let mut batch = false;
    let mut title: Option<String> = None;
    let mut text: Option<String> = None;
    let mut pdf_renderer = PdfRasterizerBackend::Poppler;
    let mut ocr = OcrOverrides {
        provider: None,
        model: None,
        base_url: None,
        api_key_env: None,
    };
    let mut page_index = PageIndexOverrides {
        mode: None,
        provider: None,
        model: None,
        base_url: None,
        api_key_env: None,
    };
    let mut index = 1;
    while index < arguments.len() {
        match arguments[index].as_str() {
            "--input" => {
                input = Some(PathBuf::from(
                    arguments
                        .get(index + 1)
                        .ok_or_else(|| anyhow::anyhow!("--input requires a path"))?,
                ));
                index += 2;
            }
            "--output" => {
                output = arguments
                    .get(index + 1)
                    .map(String::as_str)
                    .ok_or_else(|| anyhow::anyhow!("--output requires a path"))?;
                index += 2;
            }
            "--output-dir" => {
                output_dir =
                    Some(PathBuf::from(arguments.get(index + 1).ok_or_else(
                        || anyhow::anyhow!("--output-dir requires a path"),
                    )?));
                index += 2;
            }
            "--mode" => {
                mode = arguments
                    .get(index + 1)
                    .ok_or_else(|| anyhow::anyhow!("--mode requires a value"))?
                    .to_string();
                index += 2;
            }
            "--max-depth" => {
                max_depth = arguments
                    .get(index + 1)
                    .ok_or_else(|| anyhow::anyhow!("--max-depth requires a value"))?
                    .parse()?;
                index += 2;
            }
            "--batch" => {
                batch = true;
                index += 1;
            }
            "--title" => {
                title = Some(
                    arguments
                        .get(index + 1)
                        .ok_or_else(|| anyhow::anyhow!("--title requires a value"))?
                        .to_string(),
                );
                index += 2;
            }
            "--text" => {
                text = Some(
                    arguments
                        .get(index + 1)
                        .ok_or_else(|| anyhow::anyhow!("--text requires a value"))?
                        .to_string(),
                );
                index += 2;
            }
            "--page-index-mode" => {
                page_index.mode = Some(
                    arguments
                        .get(index + 1)
                        .ok_or_else(|| anyhow::anyhow!("--page-index-mode requires a value"))?
                        .to_string(),
                );
                index += 2;
            }
            "--page-index-provider" => {
                page_index.provider = Some(
                    arguments
                        .get(index + 1)
                        .ok_or_else(|| anyhow::anyhow!("--page-index-provider requires a value"))?
                        .to_string(),
                );
                index += 2;
            }
            "--page-index-model" => {
                page_index.model = Some(
                    arguments
                        .get(index + 1)
                        .ok_or_else(|| anyhow::anyhow!("--page-index-model requires a value"))?
                        .to_string(),
                );
                index += 2;
            }
            "--page-index-base-url" => {
                page_index.base_url = Some(
                    arguments
                        .get(index + 1)
                        .ok_or_else(|| anyhow::anyhow!("--page-index-base-url requires a value"))?
                        .to_string(),
                );
                index += 2;
            }
            "--page-index-api-key-env" => {
                page_index.api_key_env = Some(
                    arguments
                        .get(index + 1)
                        .ok_or_else(|| {
                            anyhow::anyhow!("--page-index-api-key-env requires a value")
                        })?
                        .to_string(),
                );
                index += 2;
            }
            "--provider" | "--ocr-provider" => {
                ocr.provider = Some(
                    arguments
                        .get(index + 1)
                        .ok_or_else(|| anyhow::anyhow!("--ocr-provider requires a value"))?
                        .to_string(),
                );
                index += 2;
            }
            "--ocr-model" => {
                ocr.model = Some(
                    arguments
                        .get(index + 1)
                        .ok_or_else(|| anyhow::anyhow!("--ocr-model requires a value"))?
                        .to_string(),
                );
                index += 2;
            }
            "--ocr-base-url" => {
                ocr.base_url = Some(
                    arguments
                        .get(index + 1)
                        .ok_or_else(|| anyhow::anyhow!("--ocr-base-url requires a value"))?
                        .to_string(),
                );
                index += 2;
            }
            "--ocr-api-key-env" => {
                ocr.api_key_env = Some(
                    arguments
                        .get(index + 1)
                        .ok_or_else(|| anyhow::anyhow!("--ocr-api-key-env requires a value"))?
                        .to_string(),
                );
                index += 2;
            }
            "--pdf-renderer" => {
                pdf_renderer = PdfRasterizerBackend::parse(
                    arguments
                        .get(index + 1)
                        .ok_or_else(|| anyhow::anyhow!("--pdf-renderer requires a value"))?,
                )?;
                index += 2;
            }
            _ => bail!("unknown argument: {}", arguments[index]),
        }
    }
    if command == "ocr-smoke-assets" {
        let Some(output_dir) = output_dir else {
            bail!("ocr-smoke-assets requires --output-dir");
        };
        let outputs = generate_ocr_smoke_assets(output_dir.as_path())?;
        println!("{}", serde_json::to_string_pretty(&outputs)?);
        return Ok(());
    }
    let Some(input) = input else {
        usage();
    };
    if command == "ocr-workflow" {
        let Some(output_dir) = output_dir else {
            bail!("ocr-workflow requires --output-dir");
        };
        let config = resolve_ocr_config(&ocr)?;
        let transport = UreqProviderTransport;
        let runner = build_ocr_runner(&config, &transport)?;
        let rasterizer = build_pdf_rasterizer(pdf_renderer)?;
        if batch {
            let results = run_ocr_batch_workflow(
                std::slice::from_ref(&input),
                output_dir.as_path(),
                runner.as_ref(),
                Some(rasterizer.as_ref()),
            )?;
            let payload = serde_json::to_value(&results)?;
            println!("{}", serde_json::to_string_pretty(&payload)?);
        } else {
            let result = run_ocr_source_workflow(
                &input,
                output_dir.as_path(),
                runner.as_ref(),
                Some(rasterizer.as_ref()),
                &output_dir.join("workflow-events.jsonl"),
            )?;
            println!("{}", serde_json::to_string_pretty(&result.extra)?);
        }
        return Ok(());
    }
    if command == "page-index-workflow" {
        let source_format = infer_page_index_source_format(&input, &mode)?;
        let Some(output_dir) = output_dir else {
            bail!("page-index-workflow requires --output-dir");
        };
        let page_index_mode = match page_index.mode.as_deref() {
            Some(value) => PageIndexMode::parse(value)?,
            None => PageIndexMode::Heuristic,
        };
        let transport = UreqProviderTransport;
        let provider: Option<Box<dyn PageIndexProvider + '_>> =
            if page_index_mode.is_provider_mode() {
                let (config, _) = resolve_page_index_config(page_index_mode, &page_index)?;
                Some(build_page_index_provider(
                    page_index_mode,
                    &config,
                    &transport,
                )?)
            } else {
                None
            };
        if batch {
            let results = run_page_index_batch_workflow(
                &[input],
                output_dir.as_path(),
                source_format,
                page_index_mode,
                provider.as_deref(),
            )?;
            let payload = serde_json::to_value(&results)?;
            println!("{}", serde_json::to_string_pretty(&payload)?);
        } else {
            let result = run_page_index_source_workflow(
                &input,
                output_dir.as_path(),
                source_format,
                page_index_mode,
                provider.as_deref(),
            )?;
            println!("{}", serde_json::to_string_pretty(&result.extra)?);
        }
        return Ok(());
    }
    if command == "layerwise-workflow" {
        let parsing_mode = ParsingMode::parse(&mode)?;
        let Some(output_dir) = output_dir else {
            bail!("layerwise-workflow requires --output-dir");
        };
        if batch {
            let results = run_layerwise_batch_workflow(
                &[input],
                output_dir.as_path(),
                parsing_mode,
                max_depth,
            )?;
            let payload = serde_json::to_value(&results)?;
            println!("{}", serde_json::to_string_pretty(&payload)?);
        } else {
            let result = run_layerwise_source_workflow(
                &input,
                output_dir.as_path(),
                parsing_mode,
                max_depth,
            )?;
            println!("{}", serde_json::to_string_pretty(&result.extra)?);
        }
        return Ok(());
    }
    if command == "demo-summary" {
        let Some(output_dir) = output_dir else {
            bail!("demo-summary requires --output-dir");
        };
        let mut config = DemoHarnessConfig {
            output_dir,
            ..Default::default()
        };
        config.document_id = input
            .file_stem()
            .and_then(std::ffi::OsStr::to_str)
            .unwrap_or("demo-doc")
            .to_string();
        if let Some(title) = title {
            config.title = title;
        }
        if let Some(text) = text {
            config.text = text;
        }
        config.parser_mode = match mode.as_str() {
            "fake_layered" => DemoParserMode::FakeLayered,
            "legacy_cached" => DemoParserMode::LegacyCached,
            _ => bail!("demo-summary mode must be fake_layered or legacy_cached"),
        };
        let artifacts = prepare_demo_artifacts(&config)?;
        write_demo_summary(&artifacts, &config, "children")?;
        let summary = serde_json::to_string_pretty(&artifacts.summary_path)?;
        println!("{summary}");
        return Ok(());
    }
    let payload: Value = if command == "page-index" {
        let source_format = match mode.as_str() {
            "auto" => {
                if input
                    .extension()
                    .and_then(|extension| extension.to_str())
                    .map(|extension| extension.to_lowercase())
                    == Some("md".to_string())
                {
                    PageIndexSourceFormat::Markdown
                } else {
                    PageIndexSourceFormat::Text
                }
            }
            "markdown" => PageIndexSourceFormat::Markdown,
            "text" => PageIndexSourceFormat::Text,
            _ => bail!("page-index mode must be auto, markdown, or text"),
        };
        let text = std::fs::read_to_string(&input)?;
        let document_id = input
            .file_stem()
            .and_then(|stem| stem.to_str())
            .unwrap_or("document");
        let result = parse_page_index_document(
            document_id,
            "Document",
            &text,
            source_format,
            PageIndexMode::Heuristic,
            None,
        )?;
        serde_json::json!({
            "semantic_tree": result.semantic_tree,
            "diagnostics": result.diagnostics,
        })
    } else {
        let parsing_mode = ParsingMode::parse(&mode)?;
        let result = parse_file(&input, parsing_mode, max_depth)?;
        serde_json::json!({
            "document_tree": result.document_tree,
            "source_map": result.source_map,
        })
    };
    let encoded = serde_json::to_string_pretty(&payload)?;
    if output == "-" {
        println!("{encoded}");
    } else {
        std::fs::write(output, encoded)?;
    }
    Ok(())
}
