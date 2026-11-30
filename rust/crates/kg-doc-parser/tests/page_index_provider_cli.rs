use std::process::Command;

fn cli() -> Command {
    Command::new(env!("CARGO_BIN_EXE_kg-doc-parser"))
}

#[test]
fn page_index_workflow_cli_runs_the_fake_provider_mode() {
    let temp = tempfile::tempdir().unwrap();
    let input = temp.path().join("page-index.md");
    std::fs::write(&input, "# Section One\n\nParagraph one.").unwrap();
    let output_dir = temp.path().join("workflow");
    let output = cli()
        .args([
            "page-index-workflow",
            "--input",
            input.to_str().unwrap(),
            "--output-dir",
            output_dir.to_str().unwrap(),
            "--mode",
            "markdown",
            "--page-index-mode",
            "fake",
        ])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let summary: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(output_dir.join("page-index-summary.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(summary["mode"], "fake");
    assert_eq!(summary["page_count"], 1);
    assert_eq!(
        summary["diagnostics"]["assignment_mode"], "fake",
        "the fake mode must be reported in the workflow diagnostics"
    );
}

#[test]
fn page_index_workflow_cli_falls_back_when_the_provider_cannot_be_reached() {
    let temp = tempfile::tempdir().unwrap();
    let input = temp.path().join("page-index.md");
    std::fs::write(&input, "# Section One\n\nParagraph one.").unwrap();
    let output_dir = temp.path().join("workflow");
    let output = cli()
        .args([
            "page-index-workflow",
            "--input",
            input.to_str().unwrap(),
            "--output-dir",
            output_dir.to_str().unwrap(),
            "--mode",
            "markdown",
            "--page-index-mode",
            "azure",
        ])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let summary: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(output_dir.join("page-index-summary.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(summary["mode"], "azure");
    assert_eq!(
        summary["diagnostics"]["page_diagnostics"][0]["fallback_reason"],
        "llm_unavailable_or_invalid",
        "an unreachable provider must fall back to the deterministic assignments"
    );
}

#[test]
fn page_index_workflow_cli_rejects_an_unknown_page_index_mode() {
    let temp = tempfile::tempdir().unwrap();
    let input = temp.path().join("page-index.md");
    std::fs::write(&input, "# Section One\n\nParagraph one.").unwrap();
    let output_dir = temp.path().join("workflow");
    let output = cli()
        .args([
            "page-index-workflow",
            "--input",
            input.to_str().unwrap(),
            "--output-dir",
            output_dir.to_str().unwrap(),
            "--mode",
            "markdown",
            "--page-index-mode",
            "mystery",
        ])
        .output()
        .unwrap();
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("unsupported page index mode"),
        "unexpected stderr: {stderr}"
    );
}
