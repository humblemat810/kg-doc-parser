use anyhow::Result;
use kg_doc_parser::layerwise_llm::ProviderChatLayerwiseLlmInvoker;
use kg_doc_parser::parser::ParsingMode;
use kg_doc_parser::providers::{
    ProviderEndpointConfig, ProviderHttpRequest, ProviderHttpResponse, ProviderTransport,
    UreqProviderTransport,
};
use kg_doc_parser::runners::{
    default_pointer_corrector, run_layerwise_recursive_workflow, LayerwiseLlmLevelProvider,
};
use serde_json::{json, Value};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

struct TraceTransport {
    inner: UreqProviderTransport,
    trace_path: PathBuf,
    sequence: Mutex<u64>,
}

impl TraceTransport {
    fn record(&self, event: Value) -> Result<()> {
        let mut file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.trace_path)?;
        writeln!(file, "{}", serde_json::to_string(&event)?)?;
        Ok(())
    }
}

impl ProviderTransport for TraceTransport {
    fn send(&self, request: &ProviderHttpRequest) -> Result<ProviderHttpResponse> {
        let sequence = {
            let mut sequence = self.sequence.lock().expect("trace sequence lock");
            *sequence += 1;
            *sequence
        };
        let started = Instant::now();
        self.record(json!({
            "event": "provider.request.started",
            "sequence": sequence,
            "endpoint": "loopback",
            "path": "/v1/chat/completions",
            "model": request.body.get("model"),
        }))?;
        match self.inner.send(request) {
            Ok(response) => {
                let payload: Value = serde_json::from_str(&response.body).unwrap_or(Value::Null);
                let choice = payload.pointer("/choices/0").unwrap_or(&Value::Null);
                let message = choice.get("message").unwrap_or(&Value::Null);
                let content = message
                    .get("content")
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                let trimmed_content = content.trim_start();
                self.record(json!({
                    "event": "provider.request.completed",
                    "sequence": sequence,
                    "http_status": response.status,
                    "elapsed_ms": started.elapsed().as_millis(),
                    "response_bytes": response.body.len(),
                    "finish_reason": choice.get("finish_reason"),
                    "content_chars": message.get("content").and_then(Value::as_str).map(str::len),
                    "content_starts_with_object": trimmed_content.starts_with('{'),
                    "content_ends_with_object": trimmed_content.ends_with('}'),
                    "content_has_children_key": content.contains("\"children\""),
                    "reasoning_chars": message
                        .get("reasoning_content")
                        .or_else(|| message.get("reasoning"))
                        .and_then(Value::as_str)
                        .map(str::len),
                    "completion_tokens": payload.pointer("/usage/completion_tokens"),
                }))?;
                Ok(response)
            }
            Err(error) => {
                self.record(json!({
                    "event": "provider.request.failed",
                    "sequence": sequence,
                    "elapsed_ms": started.elapsed().as_millis(),
                    "error_kind": "transport",
                }))?;
                Err(error)
            }
        }
    }
}

fn main() -> Result<()> {
    let run_id = SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs();
    let root = PathBuf::from(format!("target/real-bonsai2-smoke-{run_id}"));
    let input = root.join("ocr-input");
    let output = root.join("parse-output");
    std::fs::create_dir_all(&input)?;
    std::fs::write(
        input.join("page_1.json"),
        serde_json::to_vec(&json!({
            "pdf_page_num": 1,
            "OCR_text_clusters": [{
                "text": "Quarterly Revenue\nRevenue for 2024 was 42 million dollars."
            }],
            "non_text_objects": []
        }))?,
    )?;

    // The smoke endpoint is loopback-only and has no auth; never change this to a remote URL.
    std::env::set_var("KG_DOC_BONSAI_LOCAL_SMOKE_TOKEN", "local-loopback-only");
    let config: ProviderEndpointConfig = serde_json::from_value(json!({
        "provider": "bonsai",
        "model": "Ternary-Bonsai-2-27B-PTQ1_0",
        "base_url": "http://127.0.0.1:8182/v1",
        "api_key_env": "KG_DOC_BONSAI_LOCAL_SMOKE_TOKEN",
        "temperature": 0.0,
        "max_retries": 0,
        "max_output_tokens": 2048,
        "timeout_seconds": 150.0
    }))?;
    let transport = TraceTransport {
        inner: UreqProviderTransport,
        trace_path: root.join("provider-trace.jsonl"),
        sequence: Mutex::new(0),
    };
    let _ = std::fs::remove_file(&transport.trace_path);
    let invoker = ProviderChatLayerwiseLlmInvoker {
        config,
        transport: &transport,
        response_format: Some(json!({"type": "json_object"})),
    };
    let provider = LayerwiseLlmLevelProvider {
        doc_id: "bonsai2-smoke".to_string(),
        parsing_mode: ParsingMode::Snippet,
        model_names: vec!["Ternary-Bonsai-2-27B-PTQ1_0".to_string()],
        invoker: &invoker,
    };

    let result = run_layerwise_recursive_workflow(
        Path::new(&input),
        Path::new(&output),
        1,
        &provider,
        &default_pointer_corrector,
    )?;
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "status": result.status,
            "summary": result.extra,
            "workflow_trace": result.probe_path,
            "provider_trace": root.join("provider-trace.jsonl"),
            "graph": output.join("layerwise-graph.json"),
        }))?
    );
    Ok(())
}
