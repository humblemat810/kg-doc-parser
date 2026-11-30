use std::process::Command;

#[test]
fn demo_summary_cli_writes_artifacts() {
    let temp = tempfile::tempdir().unwrap();
    let output_dir = temp.path().join("demo");
    let input = temp.path().join("demo-doc.txt");
    std::fs::write(&input, "Alpha clause\nBeta clause\nGamma clause").unwrap();
    let status = Command::new(env!("CARGO_BIN_EXE_kg-doc-parser"))
        .args([
            "demo-summary",
            "--input",
            input.to_str().unwrap(),
            "--output-dir",
            output_dir.to_str().unwrap(),
            "--mode",
            "fake_layered",
        ])
        .status()
        .unwrap();
    assert!(status.success());
    assert!(output_dir.join("demo-summary.json").exists());
    assert!(output_dir.join("engines").exists());
    assert!(output_dir.join("server-data").exists());
    let summary: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(output_dir.join("demo-summary.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(
        summary["status"],
        serde_json::Value::String("succeeded".to_string()),
        "the demo harness must record the ingest status"
    );
    assert!(
        summary["run_id"]
            .as_str()
            .is_some_and(|run_id| run_id.starts_with("run-demo-doc-")),
        "the demo harness must record the ingest run id"
    );
    assert_eq!(summary["canonical_write_confirmed"], true);
    assert_eq!(summary["persistence_mode"], "single_stage");
    assert_eq!(summary["kg_authority"], "kg-doc-parser-rust-runtime");
    let probe = std::fs::read_to_string(output_dir.join("probe-events.jsonl")).unwrap();
    assert!(probe.contains("demo.started"));
    assert!(probe.contains("demo.server_started"));
    assert!(probe.contains("demo.document_seeded"));
    assert!(probe.contains("demo.finished"));
}

#[test]
fn demo_summary_cli_uses_custom_title_and_text() {
    let temp = tempfile::tempdir().unwrap();
    let output_dir = temp.path().join("demo");
    let status = Command::new(env!("CARGO_BIN_EXE_kg-doc-parser"))
        .args([
            "demo-summary",
            "--input",
            temp.path().join("doc").to_str().unwrap(),
            "--output-dir",
            output_dir.to_str().unwrap(),
            "--title",
            "Custom Demo",
            "--mode",
            "fake_layered",
            "--text",
            "Custom alpha\nCustom beta",
        ])
        .status()
        .unwrap();
    assert!(status.success());
    let summary: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(output_dir.join("demo-summary.json")).unwrap(),
    )
    .unwrap();
    assert!(summary.is_object());
}
