use crate::page_index_contracts::{PageIndexBlockSpec, PageIndexSourceRole};
use crate::pointer_matching::soft_exact_positions;
use crate::semantic::{HydratedTextPointer, SemanticNode};
use serde_json::{json, Value};

pub fn page_index_normalize_text(text: &str) -> String {
    text.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
}

pub fn make_semantic_node(
    title: &str,
    node_type: &str,
    parent_id: Option<&str>,
    level_from_root: u64,
    pointers: Vec<HydratedTextPointer>,
    summary: &str,
    metadata: Option<Value>,
) -> SemanticNode {
    SemanticNode {
        node_id: None,
        parent_id: parent_id.map(str::to_string),
        node_type: node_type.to_string(),
        title: title.to_string(),
        summary: summary.to_string(),
        total_content_pointers: pointers,
        aggregate_content_pointers: Vec::new(),
        child_nodes: Vec::new(),
        level_from_root,
        metadata: metadata.unwrap_or_else(|| json!({})),
    }
}

pub fn resolve_pointer(
    unit_id: &str,
    page_text: &str,
    excerpt: &str,
    start_at: usize,
) -> anyhow::Result<HydratedTextPointer> {
    let needle = if excerpt.trim().is_empty() {
        page_text.trim()
    } else {
        excerpt.trim()
    };
    if !needle.is_empty() {
        if let Some(found) = page_text[start_at.min(page_text.len())..].find(needle) {
            let start_char = start_at.min(page_text.len()) + found;
            let end_char = start_char + needle.chars().count() - 1;
            return Ok(HydratedTextPointer {
                source_cluster_id: unit_id.to_string(),
                start_char: start_char as i64,
                end_char: end_char as i64,
                verbatim_text: page_text[start_char..start_char + needle.len()].to_string(),
                start_delimiter: None,
                end_delimiter: None,
                validation_method: None,
            });
        }
    }
    let (matches, diagnostic) = soft_exact_positions(page_text, needle, None, 0.25, 0.10);
    if matches.is_empty() || diagnostic.is_none() {
        anyhow::bail!("unable to resolve excerpt against page text for {unit_id:?}: {needle:?}");
    }
    let (start_char, end_char) = matches[0];
    Ok(HydratedTextPointer {
        source_cluster_id: unit_id.to_string(),
        start_char: start_char as i64,
        end_char: end_char as i64,
        verbatim_text: page_text
            .chars()
            .skip(start_char)
            .take(end_char - start_char + 1)
            .collect(),
        start_delimiter: None,
        end_delimiter: None,
        validation_method: None,
    })
}

fn materialize_block_tree_inner(
    block_specs: &[PageIndexBlockSpec],
    page_text: &str,
    unit_id: &str,
    parent_id: &str,
    level_from_root: u64,
    start_at: usize,
) -> anyhow::Result<(Vec<SemanticNode>, usize)> {
    let mut nodes = Vec::new();
    let mut cursor = start_at;
    for spec in block_specs {
        let pointer = resolve_pointer(unit_id, page_text, &spec.excerpt, cursor)?;
        cursor = (pointer.end_char as usize) + 1;
        let is_heading = spec.source_role == PageIndexSourceRole::Heading;
        let mut node = make_semantic_node(
            &spec.title,
            match spec.node_type {
                crate::page_index_contracts::PageIndexNodeType::Heading => "HEADING",
                crate::page_index_contracts::PageIndexNodeType::Paragraph => "PARAGRAPH",
                crate::page_index_contracts::PageIndexNodeType::Term => "TERM",
                crate::page_index_contracts::PageIndexNodeType::Table => "TABLE",
                crate::page_index_contracts::PageIndexNodeType::TableRowGroup => "TABLE_ROW_GROUP",
                crate::page_index_contracts::PageIndexNodeType::TableRow => "TABLE_ROW",
            },
            Some(parent_id),
            level_from_root,
            if is_heading {
                Vec::new()
            } else {
                vec![pointer.clone()]
            },
            spec.summary.trim(),
            Some(json!({
                "page_index_role": if is_heading { "heading_container" } else { "content" },
                "semantic_kind": if is_heading { "heading" } else { "content" },
                "summary_unavailable": spec.summary.trim().is_empty(),
            })),
        );
        let mut heading_leaf = None;
        if is_heading {
            let mut leaf = make_semantic_node(
                &spec.title,
                "HEADING_TEXT",
                node.node_id.as_deref(),
                level_from_root + 1,
                vec![pointer.clone()],
                spec.summary.trim(),
                Some(json!({
                    "page_index_role": "heading_text",
                    "semantic_kind": "heading_text",
                    "summary_unavailable": spec.summary.trim().is_empty(),
                })),
            );
            leaf = leaf.with_stable_id(node.node_id.as_deref());
            heading_leaf = Some(leaf);
        }
        let parent_for_children = node
            .node_id
            .clone()
            .unwrap_or_else(|| parent_id.to_string());
        let (child_nodes, next_cursor) = materialize_block_tree_inner(
            &spec.child_nodes,
            page_text,
            unit_id,
            &parent_for_children,
            level_from_root + 1,
            cursor,
        )?;
        cursor = next_cursor;
        if is_heading {
            let aggregate_end = (pointer.end_char as usize).max(cursor.saturating_sub(1));
            node.aggregate_content_pointers = vec![HydratedTextPointer {
                source_cluster_id: pointer.source_cluster_id.clone(),
                start_char: pointer.start_char,
                end_char: aggregate_end as i64,
                verbatim_text: page_text
                    .chars()
                    .skip(pointer.start_char as usize)
                    .take(aggregate_end - pointer.start_char as usize + 1)
                    .collect(),
                start_delimiter: None,
                end_delimiter: None,
                validation_method: None,
            }];
        }
        if let Some(leaf) = heading_leaf {
            if !child_nodes.is_empty() {
                node.child_nodes.push(leaf);
            } else {
                node.total_content_pointers = vec![pointer];
                if let Value::Object(metadata) = &mut node.metadata {
                    metadata.insert(
                        "page_index_role".to_string(),
                        Value::String("heading_leaf".to_string()),
                    );
                    metadata.insert("atomic_retained".to_string(), Value::Bool(true));
                }
            }
        }
        node.child_nodes.extend(child_nodes);
        node = node.with_stable_id(Some(parent_id));
        nodes.push(node);
    }
    Ok((nodes, cursor))
}

pub fn materialize_block_tree(
    block_specs: &[PageIndexBlockSpec],
    page_text: &str,
    unit_id: &str,
    parent_id: &str,
    level_from_root: u64,
    start_at: usize,
) -> anyhow::Result<(Vec<SemanticNode>, usize)> {
    materialize_block_tree_inner(
        block_specs,
        page_text,
        unit_id,
        parent_id,
        level_from_root,
        start_at,
    )
}

/// Deterministic page-index identifier.
///
/// The Python port uses the shared Kogwistar uuid5 stable id. The Rust port
/// uses the same opaque, deterministic digest convention as the rest of the
/// Rust semantic-node identifiers.
pub fn page_index_stable_id(kind: &str, parts: &[String]) -> String {
    use sha2::{Digest, Sha256};
    let mut digest = Sha256::new();
    digest.update(kind.as_bytes());
    for part in parts {
        digest.update([0x1f]);
        digest.update(part.as_bytes());
    }
    digest
        .finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

/// Stable textual part of a page-index identifier input.
pub fn stable_part_text(value: &str) -> String {
    value.to_string()
}

/// Stable JSON part of a page-index identifier input.
pub fn stable_part_json(value: &Value) -> String {
    serde_json::to_string(value).unwrap_or_default()
}

/// Rebase every descendant after removing a structural wrapper.
///
/// Mirrors rebase_page_index_subtree in
/// kg_doc_parser/workflow_ingest/page_index_tree.py.
pub fn rebase_page_index_subtree(
    children: Vec<SemanticNode>,
    parent_id: Option<&str>,
    level_from_root: u64,
) -> Vec<SemanticNode> {
    fn walk(
        children: Vec<SemanticNode>,
        parent_id: Option<String>,
        level: u64,
    ) -> Vec<SemanticNode> {
        children
            .into_iter()
            .map(|child| {
                let node_id = child.node_id.clone();
                let child_level = level + 1;
                let child_nodes = walk(child.child_nodes.clone(), node_id, child_level);
                let mut rebased = child.clone();
                rebased.parent_id = parent_id.clone();
                rebased.level_from_root = level;
                rebased.child_nodes = child_nodes;
                rebased
            })
            .collect()
    }
    walk(children, parent_id.map(str::to_string), level_from_root)
}

/// Normalize unary PageIndex shapes without discarding source ownership.
///
/// Mirrors normalize_page_index_unary_nodes in
/// kg_doc_parser/workflow_ingest/page_index_tree.py.
pub fn normalize_page_index_unary_nodes(node: &SemanticNode) -> anyhow::Result<SemanticNode> {
    fn walk(node: &SemanticNode) -> anyhow::Result<SemanticNode> {
        let normalized_children = node
            .child_nodes
            .iter()
            .map(walk)
            .collect::<anyhow::Result<Vec<_>>>()?;
        let mut current = node.clone();
        current.child_nodes = normalized_children;
        if current.child_nodes.len() != 1 {
            return Ok(current);
        }
        let child = current.child_nodes[0].clone();
        let role = current
            .metadata
            .get("page_index_role")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string();
        let child_role = child
            .metadata
            .get("page_index_role")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string();
        let is_document_wrapper = current.node_type == "DOCUMENT_ROOT" || role == "DOCUMENT_ROOT";
        let is_section_wrapper =
            current.node_type == "PAGE" || role == "page" || role == "heading_container";
        let owns_content = !(is_document_wrapper || current.node_type == "PAGE" || role == "page");
        let child_owns_content = !child.total_content_pointers.is_empty()
            && !(child.node_type == "DOCUMENT_ROOT"
                || child.node_type == "PAGE"
                || child_role == "page");
        if (is_document_wrapper || is_section_wrapper)
            && (!owns_content || current.total_content_pointers.is_empty())
            && !child_owns_content
            && child.child_nodes.len() >= 2
        {
            current.child_nodes = rebase_page_index_subtree(
                child.child_nodes.clone(),
                current.node_id.as_deref(),
                current.level_from_root + 1,
            );
            return Ok(current);
        }
        if owns_content && !current.total_content_pointers.is_empty() {
            let owned_content_id = page_index_stable_id(
                "workflow_ingest.page_index.owned_content",
                &[stable_part_text(
                    current.node_id.as_deref().unwrap_or_default(),
                )],
            );
            let own_content = SemanticNode {
                node_id: Some(owned_content_id),
                parent_id: current.node_id.clone(),
                node_type: if current.node_type == "HEADING" {
                    "HEADING_TEXT".to_string()
                } else {
                    current.node_type.clone()
                },
                title: current.title.clone(),
                summary: current.summary.clone(),
                total_content_pointers: current.total_content_pointers.clone(),
                aggregate_content_pointers: Vec::new(),
                child_nodes: Vec::new(),
                level_from_root: current.level_from_root + 1,
                metadata: json!({"page_index_role": "owned_content"}),
            };
            current.total_content_pointers = Vec::new();
            current.child_nodes = vec![own_content, child];
            return Ok(current);
        }
        if !child.child_nodes.is_empty() {
            anyhow::bail!(
                "cannot losslessly normalize unary PageIndex subtree at {:?}",
                current.node_id
            );
        }
        let mut metadata = current.metadata.as_object().cloned().unwrap_or_default();
        metadata.insert("atomic_retained".to_string(), json!(true));
        metadata.insert("unary_normalization".to_string(), json!("atomic_retained"));
        let total_pointers = if !child.total_content_pointers.is_empty() {
            child.total_content_pointers.clone()
        } else if !current.total_content_pointers.is_empty() {
            current.total_content_pointers.clone()
        } else if !current.aggregate_content_pointers.is_empty() {
            current.aggregate_content_pointers.clone()
        } else {
            child.aggregate_content_pointers.clone()
        };
        metadata.insert(
            "atomic_retained_child".to_string(),
            json!({
                "node_id": child.node_id,
                "title": child.title,
                "node_type": child.node_type,
            }),
        );
        current.total_content_pointers = total_pointers;
        current.child_nodes = Vec::new();
        current.metadata = Value::Object(metadata);
        Ok(current)
    }
    walk(node)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::page_index_contracts::{PageIndexNodeType, PageIndexSourceRole};

    #[test]
    fn resolves_exact_and_whitespace_normalized_pointers() {
        let pointer = resolve_pointer("unit", "alpha\n\tbeta", "alpha beta", 0).unwrap();
        assert_eq!(pointer.start_char, 0);
        assert_eq!(pointer.end_char, 10);
        assert_eq!(pointer.verbatim_text, "alpha\n\tbeta");
    }

    #[test]
    fn materializes_heading_and_paragraph_block_specs() {
        let block_specs = vec![PageIndexBlockSpec {
            title: "Section One".to_string(),
            node_type: PageIndexNodeType::Heading,
            excerpt: "Section One".to_string(),
            display_excerpt: None,
            summary: String::new(),
            source_role: PageIndexSourceRole::Heading,
            child_nodes: vec![PageIndexBlockSpec {
                title: "Paragraph one".to_string(),
                node_type: PageIndexNodeType::Paragraph,
                excerpt: "Paragraph one.".to_string(),
                display_excerpt: None,
                summary: String::new(),
                source_role: PageIndexSourceRole::Content,
                child_nodes: Vec::new(),
            }],
        }];
        let page_text = "Section One\n\nParagraph one.";
        let (nodes, cursor) =
            materialize_block_tree(&block_specs, page_text, "unit", "root", 1, 0).unwrap();
        assert_eq!(cursor, page_text.chars().count());
        assert_eq!(nodes.len(), 1);
        assert_eq!(nodes[0].node_type, "HEADING");
        assert_eq!(nodes[0].aggregate_content_pointers.len(), 1);
        assert_eq!(nodes[0].child_nodes.len(), 2);
    }
}
