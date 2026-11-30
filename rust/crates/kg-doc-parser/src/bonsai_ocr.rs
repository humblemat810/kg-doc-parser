//! OpenAI-compatible vision OCR runner.
//!
//! The Bonsai deployment speaks the OpenAI chat-completions protocol, so this
//! runner is also the shared implementation for the openai and azure OCR
//! families.

use anyhow::{bail, ensure, Result};
use base64::engine::general_purpose::STANDARD;
use base64::Engine;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::Path;

use crate::providers::{ProviderEndpointConfig, ProviderHttpRequest, ProviderTransport};
use crate::runners::OcrRunner;

pub const OPENAI_COMPATIBLE_OCR_PROMPT: &str = "Read all visible text in reading order. Return only a JSON object with pdf_page_num, OCR_text_clusters, and non_text_objects. Every text cluster must contain text and bb_x_min, bb_y_min, bb_x_max, bb_y_max. Every non-text object must contain type and the same bounds. Report all bounds in original-image pixel coordinates with origin at top-left; do not normalize coordinates. Preserve table cell text as individual text clusters and include a table region. Do not invent text. Do not wrap JSON in markdown.";

pub struct BonsaiOcrRunner<'a> {
    pub config: ProviderEndpointConfig,
    pub transport: &'a dyn ProviderTransport,
}

pub(crate) fn image_mime_type(path: &Path) -> Result<&'static str> {
    match path
        .extension()
        .and_then(std::ffi::OsStr::to_str)
        .unwrap_or_default()
        .to_ascii_lowercase()
        .as_str()
    {
        "png" => Ok("image/png"),
        "jpg" | "jpeg" => Ok("image/jpeg"),
        "webp" => Ok("image/webp"),
        "bmp" => Ok("image/bmp"),
        "tif" | "tiff" => Ok("image/tiff"),
        _ => bail!("unsupported Bonsai OCR image type"),
    }
}

pub(crate) fn png_dimensions(image_path: &Path, bytes: &[u8]) -> Result<Option<(u32, u32)>> {
    if image_path
        .extension()
        .and_then(std::ffi::OsStr::to_str)
        .is_none_or(|extension| !extension.eq_ignore_ascii_case("png"))
        || !bytes.starts_with(b"\x89PNG\r\n\x1a\n")
    {
        return Ok(None);
    }
    let decoder = png::Decoder::new(std::io::Cursor::new(bytes));
    let reader = decoder.read_info()?;
    Ok(Some((reader.info().width, reader.info().height)))
}

pub(crate) fn json_content(content: &str) -> Result<Value> {
    let content = content.trim();
    let content = content
        .strip_prefix("\u{60}\u{60}\u{60}json")
        .or_else(|| content.strip_prefix("\u{60}\u{60}\u{60}JSON"))
        .unwrap_or(content)
        .trim();
    let content = content
        .strip_prefix("\u{60}\u{60}\u{60}")
        .unwrap_or(content)
        .trim();
    let content = content
        .strip_suffix("\u{60}\u{60}\u{60}")
        .unwrap_or(content)
        .trim();
    serde_json::from_str(content)
        .map_err(|error| anyhow::anyhow!("Bonsai OCR response is not valid JSON: {error}"))
}

pub(crate) fn normalize_ocr_artifact(
    mut artifact: Value,
    page_number: u64,
    model: &str,
    provider: &str,
) -> Result<Value> {
    let object = artifact
        .as_object_mut()
        .ok_or_else(|| anyhow::anyhow!("Bonsai OCR response must be a JSON object"))?;
    let clusters = object
        .get_mut("OCR_text_clusters")
        .and_then(Value::as_array_mut)
        .ok_or_else(|| anyhow::anyhow!("Bonsai OCR response has no OCR_text_clusters array"))?;
    for (index, cluster) in clusters.iter_mut().enumerate() {
        let cluster = cluster
            .as_object_mut()
            .ok_or_else(|| anyhow::anyhow!("Bonsai OCR text cluster must be an object"))?;
        ensure!(
            cluster.get("text").and_then(Value::as_str).is_some(),
            "Bonsai OCR text cluster has no text"
        );
        cluster
            .entry("cluster_number".to_string())
            .or_insert_with(|| json!(index));
    }
    let text_cluster_count = clusters.len();
    let objects = object
        .entry("non_text_objects".to_string())
        .or_insert_with(|| json!([]));
    let objects = objects
        .as_array_mut()
        .ok_or_else(|| anyhow::anyhow!("Bonsai OCR non_text_objects must be an array"))?;
    for (index, item) in objects.iter_mut().enumerate() {
        let item = item
            .as_object_mut()
            .ok_or_else(|| anyhow::anyhow!("Bonsai OCR non-text object must be an object"))?;
        item.entry("cluster_number".to_string())
            .or_insert_with(|| json!(text_cluster_count + index));
    }
    object.insert("pdf_page_num".to_string(), json!(page_number));
    let metadata = object
        .entry("metadata".to_string())
        .or_insert_with(|| json!({}));
    let metadata = metadata
        .as_object_mut()
        .ok_or_else(|| anyhow::anyhow!("Bonsai OCR metadata must be an object"))?;
    metadata.insert("ocr_json_version".to_string(), json!("0.1"));
    metadata.insert("ocr_provider".to_string(), json!(provider));
    metadata.insert("ocr_model_name".to_string(), json!(model));
    Ok(artifact)
}

/// Build the OpenAI-compatible vision request for one page image.
pub(crate) fn build_openai_compatible_vision_request(
    config: &ProviderEndpointConfig,
    image_path: &Path,
) -> Result<ProviderHttpRequest> {
    ensure!(
        matches!(config.provider.as_str(), "bonsai" | "openai" | "azure"),
        "OpenAI-compatible OCR requires provider=bonsai, openai, or azure"
    );
    config.validate()?;
    let base_url = config
        .base_url
        .as_deref()
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .ok_or_else(|| anyhow::anyhow!("OpenAI-compatible OCR requires base_url"))?;
    let key_env = config
        .api_key_env
        .as_deref()
        .filter(|value| !value.trim().is_empty())
        .ok_or_else(|| anyhow::anyhow!("OpenAI-compatible OCR requires api_key_env"))?;
    let api_key = std::env::var(key_env)
        .map_err(|_| anyhow::anyhow!("OCR API key environment is not configured"))?;
    let bytes = std::fs::read(image_path)?;
    let dimensions = png_dimensions(image_path, &bytes)?;
    let data_url = format!(
        "data:{};base64,{}",
        image_mime_type(image_path)?,
        STANDARD.encode(bytes)
    );
    let coordinate_guidance = match dimensions {
        Some((width, height)) => format!(
            "The source image is {width} pixels wide and {height} pixels high. Report all bounds in original-image pixel coordinates with origin at top-left; do not normalize coordinates."
        ),
        None => "Report all bounds in original-image pixel coordinates with origin at top-left; do not normalize coordinates.".to_string(),
    };
    let mut body = json!({
        "model": config.model,
        "temperature": config.temperature,
        "response_format": {"type": "json_object"},
        "messages": [{
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": format!("{OPENAI_COMPATIBLE_OCR_PROMPT} {coordinate_guidance}")
                },
                {"type": "image_url", "image_url": {"url": data_url}}
            ]
        }]
    });
    if let Some(max_tokens) = config.max_output_tokens {
        body["max_tokens"] = json!(max_tokens);
    }
    let mut headers = BTreeMap::new();
    headers.insert("Content-Type".to_string(), "application/json".to_string());
    headers.insert("Accept".to_string(), "application/json".to_string());
    headers.insert("Authorization".to_string(), format!("Bearer {api_key}"));
    Ok(ProviderHttpRequest {
        url: format!("{}/chat/completions", base_url.trim_end_matches('/')),
        headers,
        body,
        timeout_seconds: config.timeout_seconds,
    })
}

impl OcrRunner for BonsaiOcrRunner<'_> {
    fn provider_name(&self) -> &str {
        "bonsai"
    }

    fn configuration_fingerprint(&self) -> &str {
        &self.config.model
    }

    fn run_page(&self, image_path: &Path, page_number: u64) -> Result<Value> {
        let request = build_openai_compatible_vision_request(&self.config, image_path)?;
        let response = self.transport.send(&request)?;
        if response.status >= 400 {
            bail!("Bonsai OCR provider returned HTTP {}", response.status);
        }
        let payload: Value = serde_json::from_str(&response.body).map_err(|error| {
            anyhow::anyhow!("Bonsai OCR provider response is invalid JSON: {error}")
        })?;
        let content = payload
            .pointer("/choices/0/message/content")
            .and_then(Value::as_str)
            .ok_or_else(|| {
                anyhow::anyhow!("Bonsai OCR provider response has no message content")
            })?;
        normalize_ocr_artifact(
            json_content(content)?,
            page_number,
            &self.config.model,
            "bonsai",
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::providers::{ProviderHttpResponse, ProviderTransport};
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

    fn config() -> ProviderEndpointConfig {
        serde_json::from_value(json!({
            "provider": "bonsai",
            "model": "local-bonsai",
            "base_url": "http://127.0.0.1:8182/v1",
            "api_key_env": "BONSAI_TEST_TOKEN",
            "max_retries": 0
        }))
        .unwrap()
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

    #[test]
    fn bonsai_ocr_request_sends_inline_image_and_json_contract() {
        std::env::set_var("BONSAI_TEST_TOKEN", "test-token");
        let transport = transport(
            r#"{"pdf_page_num":1,"OCR_text_clusters":[{"text":"hello","bb_x_min":1,"bb_y_min":2,"bb_x_max":3,"bb_y_max":4}],"non_text_objects":[]}"#,
        );
        let runner = BonsaiOcrRunner {
            config: config(),
            transport: &transport,
        };
        let image = std::env::temp_dir().join(format!("bonsai-ocr-{}.png", std::process::id()));
        std::fs::write(&image, b"png-fixture-bytes").unwrap();
        let result = runner.run_page(&image, 1).unwrap();
        let _ = std::fs::remove_file(&image);

        assert_eq!(result["OCR_text_clusters"][0]["text"], "hello");
        assert_eq!(result["metadata"]["ocr_provider"], "bonsai");
        let requests = transport.requests.borrow();
        let request = &requests[0];
        assert_eq!(request.url, "http://127.0.0.1:8182/v1/chat/completions");
        assert_eq!(request.headers["Authorization"], "Bearer test-token");
        assert_eq!(request.body["response_format"]["type"], "json_object");
        assert!(request.body["messages"][0]["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("original-image pixel coordinates"));
        assert_eq!(
            request.body["messages"][0]["content"][1]["type"],
            "image_url"
        );
        assert!(
            request.body["messages"][0]["content"][1]["image_url"]["url"]
                .as_str()
                .unwrap()
                .starts_with("data:image/png;base64,")
        );
    }

    #[test]
    fn bonsai_ocr_accepts_fenced_json_but_rejects_missing_clusters() {
        std::env::set_var("BONSAI_TEST_TOKEN", "test-token");
        let image =
            std::env::temp_dir().join(format!("bonsai-ocr-invalid-{}.png", std::process::id()));
        std::fs::write(&image, b"png-fixture-bytes").unwrap();

        let valid_transport = transport(
            "\u{60}\u{60}\u{60}json\n{\"OCR_text_clusters\":[{\"text\":\"x\",\"bb_x_min\":1,\"bb_x_max\":2,\"bb_y_min\":1,\"bb_y_max\":2}],\"non_text_objects\":[{\"type\":\"table\",\"bb_x_min\":1,\"bb_y_min\":2,\"bb_x_max\":3,\"bb_y_max\":4}]}\n\u{60}\u{60}\u{60}",
        );
        let valid_runner = BonsaiOcrRunner {
            config: config(),
            transport: &valid_transport,
        };
        let accepted = valid_runner.run_page(&image, 4).unwrap();
        assert_eq!(accepted["pdf_page_num"], 4);
        assert_eq!(accepted["OCR_text_clusters"][0]["cluster_number"], 0);
        assert_eq!(accepted["non_text_objects"][0]["cluster_number"], 1);

        let invalid_transport = transport(r#"{"text":"not an OCR artifact"}"#);
        let invalid_runner = BonsaiOcrRunner {
            config: config(),
            transport: &invalid_transport,
        };
        assert!(invalid_runner.run_page(&image, 4).is_err());
        let _ = std::fs::remove_file(image);
    }

    #[test]
    fn png_prompt_uses_original_image_pixel_dimensions() {
        let image = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../tests/fixtures/ocr_ground_truth/codex_ocr_layout_page.png");
        let bytes = std::fs::read(&image).unwrap();
        assert_eq!(png_dimensions(&image, &bytes).unwrap(), Some((1600, 1200)));
    }
}
