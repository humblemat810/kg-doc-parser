use std::process::Command;

#[test]
fn ocr_workflow_cli_writes_source_artifacts() {
    let temp = tempfile::tempdir().unwrap();
    let input = temp.path().join("sample.png");
    std::fs::write(&input, b"fake image").unwrap();
    let output_dir = temp.path().join("workflow");
    let status = Command::new(env!("CARGO_BIN_EXE_kg-doc-parser"))
        .args([
            "ocr-workflow",
            "--input",
            input.to_str().unwrap(),
            "--output-dir",
            output_dir.to_str().unwrap(),
            "--ocr-provider",
            "fake",
        ])
        .status()
        .unwrap();
    assert!(status.success());
    assert!(output_dir.join("ocr-summary.json").exists());
    assert!(output_dir.join("ocr-progress.json").exists());
    assert!(output_dir.join("legacy_split_pages/page_1.json").exists());
}

#[test]
fn ocr_workflow_cli_rejects_unsupported_provider() {
    let temp = tempfile::tempdir().unwrap();
    let input = temp.path().join("sample.png");
    std::fs::write(&input, b"fake image").unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_kg-doc-parser"))
        .args([
            "ocr-workflow",
            "--input",
            input.to_str().unwrap(),
            "--output-dir",
            temp.path().join("workflow").to_str().unwrap(),
            "--ocr-provider",
            "unknown",
        ])
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("unsupported OCR provider"));
}

#[test]
fn ocr_workflow_cli_reports_python_sdk_boundary_for_docling() {
    let temp = tempfile::tempdir().unwrap();
    let input = temp.path().join("sample.png");
    std::fs::write(&input, b"fake image").unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_kg-doc-parser"))
        .args([
            "ocr-workflow",
            "--input",
            input.to_str().unwrap(),
            "--output-dir",
            temp.path().join("workflow").to_str().unwrap(),
            "--ocr-provider",
            "docling",
        ])
        .output()
        .unwrap();
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("requires the Python SDK implementation"),
        "{stderr}"
    );
}

#[test]
fn ocr_workflow_cli_accepts_real_provider_and_fails_on_transport() {
    let temp = tempfile::tempdir().unwrap();
    let input = temp.path().join("sample.png");
    std::fs::write(&input, b"fake image").unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_kg-doc-parser"))
        .args([
            "ocr-workflow",
            "--input",
            input.to_str().unwrap(),
            "--output-dir",
            temp.path().join("workflow").to_str().unwrap(),
            "--ocr-provider",
            "bonsai",
            "--ocr-model",
            "bonsai-ocr",
            "--ocr-base-url",
            "http://127.0.0.1:1/v1",
            "--ocr-api-key-env",
            "KG_DOC_OCR_CLI_TEST_TOKEN",
        ])
        .env("KG_DOC_OCR_CLI_TEST_TOKEN", "token")
        .output()
        .unwrap();
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(!stderr.contains("unsupported OCR provider"), "{stderr}");
}

#[test]
fn ocr_workflow_cli_reports_missing_pdf_rasterizer_backend() {
    let temp = tempfile::tempdir().unwrap();
    let input = temp.path().join("sample.png");
    std::fs::write(&input, b"fake image").unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_kg-doc-parser"))
        .args([
            "ocr-workflow",
            "--input",
            input.to_str().unwrap(),
            "--output-dir",
            temp.path().join("workflow").to_str().unwrap(),
            "--pdf-renderer",
            "imagemagick",
        ])
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("unsupported PDF rasterizer backend"));
}
