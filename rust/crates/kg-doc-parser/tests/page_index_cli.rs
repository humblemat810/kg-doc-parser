use std::process::Command;

#[test]
fn page_index_cli_emits_semantic_tree() {
    let temp = tempfile::tempdir().unwrap();
    let input = temp.path().join("page-index.md");
    std::fs::write(&input, "# Section One\n\nParagraph one.").unwrap();
    let output = temp.path().join("page-index.json");
    let status = Command::new(env!("CARGO_BIN_EXE_kg-doc-parser"))
        .args([
            "page-index",
            "--input",
            input.to_str().unwrap(),
            "--output",
            output.to_str().unwrap(),
        ])
        .status()
        .unwrap();
    assert!(status.success());
    let payload: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(output).unwrap()).unwrap();
    assert_eq!(payload["semantic_tree"]["node_type"], "DOCUMENT_ROOT");
    // The Python port normalizes the unary PAGE wrapper, so the document root
    // owns the heading text leaf and the paragraph directly.
    let children = payload["semantic_tree"]["child_nodes"]
        .as_array()
        .expect("semantic tree children");
    assert_eq!(children.len(), 2);
    assert_eq!(children[0]["node_type"], "HEADING_TEXT");
    assert_eq!(children[0]["title"], "Section One");
    assert_eq!(children[1]["node_type"], "PARAGRAPH");
}
