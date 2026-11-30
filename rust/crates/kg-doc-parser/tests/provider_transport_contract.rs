use kg_doc_parser::providers::{
    build_azure_chat_request, build_codex_bridge_request, default_api_key_env,
    resolve_azure_api_version, ProviderChatMessage, ProviderEndpointConfig,
};

fn config(provider: &str) -> ProviderEndpointConfig {
    config_with_token_env(provider, "KG_DOC_TRANSPORT_TEST_TOKEN")
}

fn config_with_token_env(provider: &str, token_env: &str) -> ProviderEndpointConfig {
    ProviderEndpointConfig {
        provider: provider.to_string(),
        model: "demo-model".to_string(),
        base_url: Some("https://example.invalid".to_string()),
        api_key_env: Some(token_env.to_string()),
        api_version: Some("2024-06-01".to_string()),
        max_retries: 0,
        ..ProviderEndpointConfig::default()
    }
}

fn messages() -> Vec<ProviderChatMessage> {
    vec![ProviderChatMessage {
        role: "system".to_string(),
        content: "You are a grounded page-index block assigner.".to_string(),
    }]
}

#[test]
fn resolves_provider_default_api_key_env() {
    assert_eq!(default_api_key_env("openai"), Some("OPENAI_API_KEY"));
    assert_eq!(default_api_key_env("bonsai"), Some("OPENAI_API_KEY"));
    assert_eq!(default_api_key_env("azure"), Some("AZURE_OPENAI_API_KEY"));
    assert_eq!(default_api_key_env("gemini"), Some("GEMINI_API_KEY"));
    assert_eq!(default_api_key_env("anthropic"), Some("ANTHROPIC_API_KEY"));
    assert_eq!(default_api_key_env("vertex"), Some("GOOGLE_ACCESS_TOKEN"));
    assert_eq!(default_api_key_env("codex"), None);
    assert_eq!(default_api_key_env("ollama"), None);
}

#[test]
fn azure_request_targets_the_deployment_path() {
    std::env::set_var("KG_DOC_TRANSPORT_TEST_AZURE_TOKEN", "azure-secret");
    let request = build_azure_chat_request(
        &config_with_token_env("azure", "KG_DOC_TRANSPORT_TEST_AZURE_TOKEN"),
        &messages(),
        Some(serde_json::json!({"type": "object", "properties": {}})),
    )
    .unwrap();
    assert_eq!(
        request.url,
        "https://example.invalid/openai/deployments/demo-model/chat/completions?api-version=2024-06-01"
    );
    assert_eq!(request.headers.get("api-key").unwrap(), "azure-secret");
    assert!(!request.headers.contains_key("Authorization"));
    let response_format = &request.body["response_format"];
    assert_eq!(response_format["type"], "json_schema");
    assert_eq!(response_format["json_schema"]["schema"]["type"], "object");
}

#[test]
fn azure_api_version_falls_back_to_the_environment() {
    let mut spec = config("azure");
    spec.api_version = None;
    std::env::set_var("OPENAI_API_VERSION", "2099-01-01");
    assert_eq!(resolve_azure_api_version(&spec).unwrap(), "2099-01-01");
    std::env::remove_var("OPENAI_API_VERSION");
    std::env::set_var("AZURE_OPENAI_API_VERSION", "2099-02-02");
    assert_eq!(resolve_azure_api_version(&spec).unwrap(), "2099-02-02");
    std::env::remove_var("AZURE_OPENAI_API_VERSION");
    assert!(resolve_azure_api_version(&spec).is_err());
}

#[test]
fn codex_bridge_request_targets_the_structured_endpoint() {
    std::env::set_var("KG_DOC_TRANSPORT_TEST_CODEX_TOKEN", "bridge-secret");
    let request = build_codex_bridge_request(
        &config_with_token_env("codex", "KG_DOC_TRANSPORT_TEST_CODEX_TOKEN"),
        &messages(),
        Some(serde_json::json!({"type": "object"})),
    )
    .unwrap();
    assert_eq!(request.url, "https://example.invalid/v1/structured");
    assert_eq!(
        request.headers.get("Authorization").unwrap(),
        "Bearer bridge-secret"
    );
    assert_eq!(request.body["model"], "demo-model");
    assert_eq!(request.body["response_schema"]["type"], "object");
    assert_eq!(request.body["messages"][0]["role"], "system");
}

#[test]
fn codex_bridge_requires_a_base_url_and_token_env() {
    let mut spec = config("codex");
    spec.base_url = None;
    assert!(build_codex_bridge_request(&spec, &messages(), None)
        .unwrap_err()
        .to_string()
        .contains("base_url"));
    let mut spec = config("codex");
    spec.api_key_env = None;
    assert!(build_codex_bridge_request(&spec, &messages(), None)
        .unwrap_err()
        .to_string()
        .contains("api_key_env"));
}
