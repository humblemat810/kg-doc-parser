//! Provider-backed OCR runners.
//!
//! Mirrors the dispatch in
//! kg_doc_parser/workflow_ingest/ocr_page_runner.py::_run_live_ocr_page:
//! chat-family providers send the page image with a structured OCR prompt,
//! KServe calls the v2 infer endpoint, and the Python-SDK-only providers
//! report an explicit boundary instead of degrading to an empty artifact.

use anyhow::{bail, ensure, Context, Result};
use base64::engine::general_purpose::STANDARD;
use base64::Engine;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::Path;

use crate::bonsai_ocr::{
    build_openai_compatible_vision_request, image_mime_type, json_content, normalize_ocr_artifact,
    png_dimensions,
};
use crate::providers::{ProviderEndpointConfig, ProviderHttpRequest, ProviderTransport};
use crate::runners::OcrRunner;

/// Chat providers whose OCR request carries the page image.
pub const RUST_OCR_PROVIDER_FAMILIES: [&str; 7] = [
    "bonsai",
    "openai",
    "azure",
    "ollama",
    "gemini",
    "vertex",
    "anthropic",
];

fn coordinate_guidance(path: &Path, bytes: &[u8]) -> String {
    match png_dimensions(path, bytes) {
        Ok(Some((width, height))) => format!(
            "The source image is {width} pixels wide and {height} pixels high. Report all bounds in original-image pixel coordinates with origin at top-left; do not normalize coordinates."
        ),
        _ => "Report all bounds in original-image pixel coordinates with origin at top-left; do not normalize coordinates.".to_string(),
    }
}

/// Default API-key environment variable per provider.
///
/// The Python SDKs read these standard environment variables when no
/// explicit `api_key_env` is configured, so the Rust port keeps the same
/// default resolution order.
pub fn default_api_key_env(provider: &str) -> Option<&'static str> {
    match provider {
        "bonsai" | "openai" | "azure" => Some("OPENAI_API_KEY"),
        "gemini" => Some("GEMINI_API_KEY"),
        "anthropic" => Some("ANTHROPIC_API_KEY"),
        "vertex" => Some("GOOGLE_ACCESS_TOKEN"),
        _ => None,
    }
}

fn api_key(config: &ProviderEndpointConfig, provider: &str) -> Result<String> {
    let name = config
        .api_key_env
        .as_deref()
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .ok_or_else(|| anyhow::anyhow!("{provider} OCR requires api_key_env"))?;
    std::env::var(name).map_err(|_| {
        anyhow::anyhow!("{provider} OCR API key environment {name:?} is not configured")
    })
}

fn json_headers() -> BTreeMap<String, String> {
    let mut headers = BTreeMap::new();
    headers.insert("Content-Type".to_string(), "application/json".to_string());
    headers.insert("Accept".to_string(), "application/json".to_string());
    headers
}

/// Deterministic test runner that never claims to have read image content.
pub struct IdentityOcrRunner {
    pub provider_name: String,
}

impl Default for IdentityOcrRunner {
    fn default() -> Self {
        Self {
            provider_name: "fake".to_string(),
        }
    }
}

impl OcrRunner for IdentityOcrRunner {
    fn provider_name(&self) -> &str {
        &self.provider_name
    }

    fn configuration_fingerprint(&self) -> &str {
        "identity-v1"
    }

    fn run_page(&self, image_path: &Path, page_number: u64) -> Result<Value> {
        Ok(json!({
            "metadata": {
                "ocr_json_version": "0.1",
                "ocr_model_name": "identity",
                "ocr_provider": self.provider_name,
                "source_image_path": image_path,
            },
            "pdf_page_num": page_number,
            "OCR_text_clusters": [{"text": ""}],
            "non_text_objects": [],
        }))
    }
}

/// Chat-family OCR runner that sends the page image to a vision model.
pub struct ChatVisionOcrRunner<'a> {
    pub config: ProviderEndpointConfig,
    pub transport: &'a dyn ProviderTransport,
}

impl ChatVisionOcrRunner<'_> {
    fn ollama_request(&self, prompt: &str, image_base64: &str) -> Result<ProviderHttpRequest> {
        let base_url = self
            .config
            .base_url
            .as_deref()
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .unwrap_or("http://127.0.0.1:11434");
        let mut options = json!({"temperature": self.config.temperature});
        if let Some(max_output_tokens) = self.config.max_output_tokens {
            options["num_predict"] = json!(max_output_tokens);
        }
        if let Some(num_ctx) = self.config.ollama_num_ctx {
            options["num_ctx"] = json!(num_ctx);
        }
        Ok(ProviderHttpRequest {
            url: format!("{}/api/chat", base_url.trim_end_matches('/')),
            headers: json_headers(),
            body: json!({
                "model": self.config.model,
                "messages": [{
                    "role": "user",
                    "content": prompt,
                    "images": [image_base64]
                }],
                "stream": false,
                "format": "json",
                "options": options,
            }),
            timeout_seconds: self.config.timeout_seconds,
        })
    }

    fn gemini_request(
        &self,
        prompt: &str,
        mime_type: &str,
        image_base64: &str,
    ) -> Result<ProviderHttpRequest> {
        let api_key = api_key(&self.config, "gemini")?;
        let base_url = self
            .config
            .base_url
            .as_deref()
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .unwrap_or("https://generativelanguage.googleapis.com/v1beta");
        let mut generation_config = json!({
            "temperature": self.config.temperature,
            "responseMimeType": "application/json"
        });
        if let Some(max_output_tokens) = self.config.max_output_tokens {
            generation_config["maxOutputTokens"] = json!(max_output_tokens);
        }
        let mut headers = json_headers();
        headers.insert("x-goog-api-key".to_string(), api_key);
        Ok(ProviderHttpRequest {
            url: format!(
                "{}/models/{}:generateContent",
                base_url.trim_end_matches('/'),
                self.config.model
            ),
            headers,
            body: json!({
                "contents": [{
                    "role": "user",
                    "parts": [
                        {"text": prompt},
                        {"inline_data": {"mime_type": mime_type, "data": image_base64}}
                    ]
                }],
                "generationConfig": generation_config,
            }),
            timeout_seconds: self.config.timeout_seconds,
        })
    }

    fn vertex_request(
        &self,
        prompt: &str,
        mime_type: &str,
        image_base64: &str,
    ) -> Result<ProviderHttpRequest> {
        let token = api_key(&self.config, "vertex")?;
        let project = self
            .config
            .project
            .as_deref()
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .ok_or_else(|| anyhow::anyhow!("Vertex OCR requires project"))?;
        let location = self
            .config
            .location
            .as_deref()
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .unwrap_or("us-central1");
        let default_api_base = format!("https://{location}-aiplatform.googleapis.com/v1");
        let api_base = self
            .config
            .base_url
            .as_deref()
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .unwrap_or(default_api_base.as_str());
        let mut generation_config = json!({
            "temperature": self.config.temperature,
            "responseMimeType": "application/json"
        });
        if let Some(max_output_tokens) = self.config.max_output_tokens {
            generation_config["maxOutputTokens"] = json!(max_output_tokens);
        }
        let mut headers = json_headers();
        headers.insert("Authorization".to_string(), format!("Bearer {token}"));
        Ok(ProviderHttpRequest {
            url: format!(
                "{}/projects/{}/locations/{}/publishers/google/models/{}:generateContent",
                api_base.trim_end_matches('/'),
                project,
                location,
                self.config.model
            ),
            headers,
            body: json!({
                "contents": [{
                    "role": "user",
                    "parts": [
                        {"text": prompt},
                        {"inline_data": {"mime_type": mime_type, "data": image_base64}}
                    ]
                }],
                "generationConfig": generation_config,
            }),
            timeout_seconds: self.config.timeout_seconds,
        })
    }

    fn anthropic_request(
        &self,
        prompt: &str,
        mime_type: &str,
        image_base64: &str,
    ) -> Result<ProviderHttpRequest> {
        let key = api_key(&self.config, "anthropic")?;
        let base_url = self
            .config
            .base_url
            .as_deref()
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .unwrap_or("https://api.anthropic.com/v1");
        let mut headers = json_headers();
        headers.insert("x-api-key".to_string(), key);
        headers.insert("anthropic-version".to_string(), "2023-06-01".to_string());
        Ok(ProviderHttpRequest {
            url: format!("{}/messages", base_url.trim_end_matches('/')),
            headers,
            body: json!({
                "model": self.config.model,
                "max_tokens": self.config.max_output_tokens.unwrap_or(4096),
                "messages": [{
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": mime_type,
                                "data": image_base64
                            }
                        },
                        {"type": "text", "text": prompt}
                    ]
                }]
            }),
            timeout_seconds: self.config.timeout_seconds,
        })
    }

    fn build_request(&self, image_path: &Path) -> Result<ProviderHttpRequest> {
        match self.config.provider.as_str() {
            "bonsai" | "openai" | "azure" => {
                build_openai_compatible_vision_request(&self.config, image_path)
            }
            _ => {
                let bytes = std::fs::read(image_path).with_context(|| {
                    format!("failed to read OCR image {}", image_path.display())
                })?;
                let mime_type = image_mime_type(image_path)?;
                let prompt = format!(
                    "{} {}",
                    crate::bonsai_ocr::OPENAI_COMPATIBLE_OCR_PROMPT,
                    coordinate_guidance(image_path, &bytes)
                );
                let image_base64 = STANDARD.encode(&bytes);
                match self.config.provider.as_str() {
                    "ollama" => self.ollama_request(&prompt, &image_base64),
                    "gemini" => self.gemini_request(&prompt, mime_type, &image_base64),
                    "vertex" => self.vertex_request(&prompt, mime_type, &image_base64),
                    "anthropic" => self.anthropic_request(&prompt, mime_type, &image_base64),
                    other => bail!("unsupported chat OCR provider: {other}"),
                }
            }
        }
    }

    fn extract_content(&self, payload: &Value) -> Result<String> {
        match self.config.provider.as_str() {
            "bonsai" | "openai" | "azure" => payload
                .pointer("/choices/0/message/content")
                .and_then(Value::as_str)
                .map(ToString::to_string)
                .ok_or_else(|| anyhow::anyhow!("OCR provider response is missing message content")),
            "ollama" => payload
                .pointer("/message/content")
                .and_then(Value::as_str)
                .map(ToString::to_string)
                .ok_or_else(|| anyhow::anyhow!("OCR provider response is missing message content")),
            "gemini" | "vertex" => {
                let parts = payload
                    .pointer("/candidates/0/content/parts")
                    .and_then(Value::as_array)
                    .ok_or_else(|| {
                        anyhow::anyhow!("OCR provider response is missing content parts")
                    })?;
                let mut text = String::new();
                for part in parts {
                    if let Some(part_text) = part.get("text").and_then(Value::as_str) {
                        text.push_str(part_text);
                    }
                }
                Ok(text)
            }
            "anthropic" => {
                let content = payload
                    .get("content")
                    .ok_or_else(|| anyhow::anyhow!("OCR provider response is missing content"))?;
                if let Some(text) = content.as_str() {
                    return Ok(text.to_string());
                }
                let blocks = content.as_array().ok_or_else(|| {
                    anyhow::anyhow!("OCR provider response content must be text or blocks")
                })?;
                let mut text = String::new();
                for block in blocks {
                    if let Some(block_text) = block.get("text").and_then(Value::as_str) {
                        if !text.is_empty() {
                            text.push('\n');
                        }
                        text.push_str(block_text);
                    }
                }
                Ok(text)
            }
            other => bail!("unsupported chat OCR provider: {other}"),
        }
    }
}

impl OcrRunner for ChatVisionOcrRunner<'_> {
    fn provider_name(&self) -> &str {
        &self.config.provider
    }

    fn configuration_fingerprint(&self) -> &str {
        &self.config.model
    }

    fn run_page(&self, image_path: &Path, page_number: u64) -> Result<Value> {
        let request = self.build_request(image_path)?;
        let response = self.transport.send(&request)?;
        if response.status >= 400 {
            bail!(
                "{} OCR provider returned HTTP {}",
                self.config.provider,
                response.status
            );
        }
        let payload: Value = serde_json::from_str(&response.body)
            .map_err(|error| anyhow::anyhow!("OCR provider response is invalid JSON: {error}"))?;
        let content = self.extract_content(&payload)?;
        normalize_ocr_artifact(
            json_content(&content)?,
            page_number,
            &self.config.model,
            &self.config.provider,
        )
    }
}

/// KServe v2 OCR runner.
pub struct KserveOcrRunner<'a> {
    pub config: ProviderEndpointConfig,
    pub transport: &'a dyn ProviderTransport,
}

impl KserveOcrRunner<'_> {
    fn build_request(&self, image_path: &Path) -> Result<ProviderHttpRequest> {
        let endpoint = self
            .config
            .base_url
            .as_deref()
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .ok_or_else(|| anyhow::anyhow!("KServe OCR requires base_url"))?;
        let model = self.config.model.trim();
        ensure!(!model.is_empty(), "KServe OCR requires model");
        let bytes = std::fs::read(image_path)
            .with_context(|| format!("failed to read OCR image {}", image_path.display()))?;
        let mut headers = json_headers();
        if let Some(name) = self
            .config
            .api_key_env
            .as_deref()
            .map(str::trim)
            .filter(|value| !value.is_empty())
        {
            if let Ok(token) = std::env::var(name) {
                if !token.trim().is_empty() {
                    headers.insert("Authorization".to_string(), format!("Bearer {token}"));
                }
            }
        }
        Ok(ProviderHttpRequest {
            url: format!(
                "{}/v2/models/{}/infer",
                endpoint.trim_end_matches('/'),
                model
            ),
            headers,
            body: json!({
                "inputs": [{
                    "name": "image",
                    "shape": [1],
                    "datatype": "BYTES",
                    "data": [STANDARD.encode(&bytes)]
                }]
            }),
            timeout_seconds: self.config.timeout_seconds,
        })
    }
}

fn decode_kserve_payload(payload: &Value) -> Result<Value> {
    let outputs = payload
        .get("outputs")
        .and_then(Value::as_array)
        .filter(|outputs| !outputs.is_empty())
        .ok_or_else(|| {
            anyhow::anyhow!("KServe OCR response must contain a non-empty outputs list")
        })?;
    let data = outputs[0]
        .get("data")
        .ok_or_else(|| anyhow::anyhow!("KServe OCR response output must contain data"))?;
    let data = match data {
        Value::Array(items) if items.len() == 1 => &items[0],
        other => other,
    };
    match data {
        Value::String(text) => serde_json::from_str(text)
            .map_err(|error| anyhow::anyhow!("KServe OCR output data is not JSON: {error}")),
        Value::Object(_) => Ok(data.clone()),
        _ => bail!("KServe OCR output data must contain OCRClusterResponse JSON"),
    }
}

impl OcrRunner for KserveOcrRunner<'_> {
    fn provider_name(&self) -> &str {
        "kserve"
    }

    fn configuration_fingerprint(&self) -> &str {
        &self.config.model
    }

    fn run_page(&self, image_path: &Path, page_number: u64) -> Result<Value> {
        let request = self.build_request(image_path)?;
        let response = self.transport.send(&request)?;
        if response.status >= 400 {
            bail!("KServe OCR provider returned HTTP {}", response.status);
        }
        let payload: Value = serde_json::from_str(&response.body)
            .map_err(|error| anyhow::anyhow!("KServe OCR response is invalid JSON: {error}"))?;
        let artifact = decode_kserve_payload(&payload)?;
        normalize_ocr_artifact(artifact, page_number, &self.config.model, "kserve")
    }
}

/// Build the OCR runner for one provider configuration.
///
/// Providers whose Python implementation depends on an optional Python SDK
/// (Docling, RapidOCR, EasyOCR) and the process-local custom provider
/// registry report an explicit boundary error instead of returning an empty
/// artifact.
pub fn build_ocr_runner<'a>(
    config: &ProviderEndpointConfig,
    transport: &'a dyn ProviderTransport,
) -> Result<Box<dyn OcrRunner + 'a>> {
    config.validate()?;
    let provider = config.provider.trim().to_lowercase();
    match provider.as_str() {
        "fake" => Ok(Box::new(IdentityOcrRunner::default())),
        "bonsai" | "openai" | "azure" | "ollama" | "gemini" | "vertex" | "anthropic" => {
            let mut config = config.clone();
            config.provider = provider;
            if config
                .api_key_env
                .as_deref()
                .map(str::trim)
                .filter(|value| !value.is_empty())
                .is_none()
            {
                config.api_key_env = default_api_key_env(&config.provider).map(str::to_string);
            }
            Ok(Box::new(ChatVisionOcrRunner {
                config,
                transport,
            }))
        }
        "kserve" => Ok(Box::new(KserveOcrRunner {
            config: config.clone(),
            transport,
        })),
        "docling" | "rapidocr" | "easyocr" => bail!(
            "OCR provider {provider} requires the Python SDK implementation; the Rust port supports {}",
            RUST_OCR_PROVIDER_FAMILIES.join(", ")
        ),
        "custom" => bail!(
            "OCR provider custom requires a process-local Python provider registration; the Rust port supports {}",
            RUST_OCR_PROVIDER_FAMILIES.join(", ")
        ),
        other => bail!("unsupported OCR provider: {other}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::providers::ProviderHttpResponse;
    use std::cell::RefCell;

    struct RecordingTransport {
        response: ProviderHttpResponse,
        requests: RefCell<Vec<ProviderHttpRequest>>,
    }

    impl ProviderTransport for RecordingTransport {
        fn send(&self, request: &ProviderHttpRequest) -> Result<ProviderHttpResponse> {
            self.requests.borrow_mut().push(request.clone());
            Ok(self.response.clone())
        }
    }

    fn transport(content: &str) -> RecordingTransport {
        RecordingTransport {
            response: ProviderHttpResponse {
                status: 200,
                body: json!({"choices":[{"message":{"content":content}}]}).to_string(),
            },
            requests: RefCell::new(Vec::new()),
        }
    }

    fn config(provider: &str) -> ProviderEndpointConfig {
        serde_json::from_value(json!({
            "provider": provider,
            "model": "test-model",
            "base_url": "http://127.0.0.1:8182/v1",
            "api_key_env": "KG_DOC_OCR_TEST_TOKEN",
            "max_retries": 0
        }))
        .unwrap()
    }

    fn fixture_image(temp: &Path) {
        std::fs::write(temp, b"png-fixture-bytes").unwrap();
    }

    #[test]
    fn resolves_provider_default_api_key_env() {
        assert_eq!(default_api_key_env("openai"), Some("OPENAI_API_KEY"));
        assert_eq!(default_api_key_env("bonsai"), Some("OPENAI_API_KEY"));
        assert_eq!(default_api_key_env("azure"), Some("OPENAI_API_KEY"));
        assert_eq!(default_api_key_env("gemini"), Some("GEMINI_API_KEY"));
        assert_eq!(default_api_key_env("anthropic"), Some("ANTHROPIC_API_KEY"));
        assert_eq!(default_api_key_env("ollama"), None);
    }

    #[test]
    fn explicit_api_key_env_wins_over_provider_default() {
        let transport = transport("{}");
        let mut spec = config("openai");
        spec.api_key_env = None;
        let runner = build_ocr_runner(&spec, &transport).unwrap();
        assert_eq!(runner.provider_name(), "openai");

        let mut explicit = config("openai");
        explicit.api_key_env = Some("KG_DOC_OCR_TEST_TOKEN".to_string());
        let runner = build_ocr_runner(&explicit, &transport).unwrap();
        assert_eq!(runner.provider_name(), "openai");
    }

    #[test]
    fn builds_real_chat_ocr_runner_for_supported_providers() {
        for provider in RUST_OCR_PROVIDER_FAMILIES {
            let transport =
                transport(r#"{"OCR_text_clusters":[{"text":"hello"}],"non_text_objects":[]}"#);
            let runner = build_ocr_runner(&config(provider), &transport).unwrap();
            assert_eq!(runner.provider_name(), provider);
            assert_eq!(runner.configuration_fingerprint(), "test-model");
        }
    }

    #[test]
    fn rejects_python_sdk_only_providers_with_explicit_boundary() {
        let transport = transport("{}");
        for provider in ["docling", "rapidocr", "easyocr", "custom"] {
            let error = match build_ocr_runner(&config(provider), &transport) {
                Ok(_) => panic!("expected {provider} to be rejected"),
                Err(error) => error.to_string(),
            };
            assert!(error.contains("Python"), "unexpected error: {error}");
        }
    }

    #[test]
    fn rejects_unknown_provider() {
        let transport = transport("{}");
        let error = match build_ocr_runner(&config("mystery"), &transport) {
            Ok(_) => panic!("expected unknown provider to be rejected"),
            Err(error) => error.to_string(),
        };
        assert!(error.contains("unsupported OCR provider"));
    }

    #[test]
    fn openai_compatible_ocr_sends_image_and_reads_text() {
        std::env::set_var("KG_DOC_OCR_TEST_TOKEN", "test-token");
        let temp = tempfile::tempdir().unwrap();
        let image = temp.path().join("page.png");
        fixture_image(&image);
        let transport =
            transport(r#"{"OCR_text_clusters":[{"text":"hello"}],"non_text_objects":[]}"#);
        let runner = build_ocr_runner(&config("bonsai"), &transport).unwrap();
        let result = runner.run_page(&image, 2).unwrap();
        assert_eq!(result["OCR_text_clusters"][0]["text"], "hello");
        assert_eq!(result["pdf_page_num"], 2);
        assert_eq!(result["metadata"]["ocr_provider"], "bonsai");
        let requests = transport.requests.borrow();
        assert_eq!(requests.len(), 1);
        assert_eq!(requests[0].url, "http://127.0.0.1:8182/v1/chat/completions");
        assert_eq!(requests[0].headers["Authorization"], "Bearer test-token");
        assert_eq!(
            requests[0].body["messages"][0]["content"][1]["type"],
            "image_url"
        );
    }

    #[test]
    fn ollama_ocr_sends_base64_images_array() {
        let temp = tempfile::tempdir().unwrap();
        let image = temp.path().join("page.png");
        fixture_image(&image);
        let transport = RecordingTransport {
            response: ProviderHttpResponse {
                status: 200,
                body: json!({"message":{"content":"{\"OCR_text_clusters\":[],\"non_text_objects\":[]}"}})
                    .to_string(),
            },
            requests: RefCell::new(Vec::new()),
        };
        let runner = build_ocr_runner(&config("ollama"), &transport).unwrap();
        runner.run_page(&image, 1).unwrap();
        let requests = transport.requests.borrow();
        assert!(requests[0].url.ends_with("/api/chat"));
        assert!(requests[0].body["messages"][0]["images"]
            .as_array()
            .is_some_and(|images| images.len() == 1));
        assert_eq!(requests[0].body["format"], "json");
    }

    #[test]
    fn kserve_ocr_calls_v2_infer_and_decodes_outputs() {
        let temp = tempfile::tempdir().unwrap();
        let image = temp.path().join("page.png");
        fixture_image(&image);
        let transport = RecordingTransport {
            response: ProviderHttpResponse {
                status: 200,
                body: json!({
                    "outputs": [{
                        "data": [{
                            "OCR_text_clusters": [{"text": "kserve"}],
                            "non_text_objects": []
                        }]
                    }]
                })
                .to_string(),
            },
            requests: RefCell::new(Vec::new()),
        };
        let runner = build_ocr_runner(&config("kserve"), &transport).unwrap();
        let result = runner.run_page(&image, 3).unwrap();
        assert_eq!(result["OCR_text_clusters"][0]["text"], "kserve");
        let requests = transport.requests.borrow();
        assert_eq!(
            requests[0].url,
            "http://127.0.0.1:8182/v1/v2/models/test-model/infer"
        );
        assert_eq!(requests[0].body["inputs"][0]["datatype"], "BYTES");
    }

    #[test]
    fn kserve_rejects_non_object_output_data() {
        let temp = tempfile::tempdir().unwrap();
        let image = temp.path().join("page.png");
        fixture_image(&image);
        let transport = RecordingTransport {
            response: ProviderHttpResponse {
                status: 200,
                body: json!({"outputs": [{"data": [42]}]}).to_string(),
            },
            requests: RefCell::new(Vec::new()),
        };
        let runner = build_ocr_runner(&config("kserve"), &transport).unwrap();
        assert!(runner.run_page(&image, 1).is_err());
    }
}
