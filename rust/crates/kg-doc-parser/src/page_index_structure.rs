//! Page-index structure validation and branch-local salvage.
//!
//! Mirrors `_validate_page_index_block_structure` and
//! `_salvage_page_index_assignments` in
//! kg_doc_parser/workflow_ingest/page_index_candidates.py.

use serde_json::{json, Value};
use std::collections::{BTreeMap, HashMap, HashSet};

use crate::page_index_candidates::{
    candidate_heading_evidence, candidate_term_evidence, deterministic_block_assignments,
    validate_block_assignments,
};
use crate::page_index_contracts::{
    BlockAssignment, CandidateBlock, PageIndexBlockSpec, PageIndexNodeType,
    PageIndexValidationResult,
};
use crate::page_index_pipeline::{
    assemble_page_index_blocks, repair_block_assignments_for_assembly,
};

fn normalize_page_index_excerpt(text: &str) -> String {
    text.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .trim()
        .to_lowercase()
}

fn flatten_page_index_spec_paths(specs: &[PageIndexBlockSpec]) -> Vec<Vec<usize>> {
    fn walk(items: &[PageIndexBlockSpec], path: &mut Vec<usize>, flattened: &mut Vec<Vec<usize>>) {
        for (index, item) in items.iter().enumerate() {
            path.push(index);
            flattened.push(path.clone());
            walk(&item.child_nodes, path, flattened);
            path.pop();
        }
    }
    let mut flattened = Vec::new();
    let mut path = Vec::new();
    walk(specs, &mut path, &mut flattened);
    flattened
}

/// Keep the legacy predicate: grounded extents have no page-relative cap.
fn page_index_block_exceeds_excerpt_budget(_spec: &PageIndexBlockSpec) -> bool {
    false
}

fn page_index_block_is_too_generic(spec: &PageIndexBlockSpec) -> bool {
    let excerpt_norm = normalize_page_index_excerpt(&spec.excerpt);
    if excerpt_norm.is_empty() {
        return true;
    }
    if spec.child_nodes.len() > 1 {
        let child_norms: Vec<String> = spec
            .child_nodes
            .iter()
            .map(|child| normalize_page_index_excerpt(&child.excerpt))
            .filter(|value| !value.is_empty())
            .collect();
        if child_norms.len() != spec.child_nodes.len() {
            return true;
        }
        if child_norms.iter().collect::<HashSet<_>>().len() == 1 {
            return true;
        }
    }
    false
}

/// Validate the assembled tree shape before accepting a provider assignment.
pub fn validate_page_index_block_structure(
    candidates: &[CandidateBlock],
    assignments: &[BlockAssignment],
    block_specs: &[PageIndexBlockSpec],
    page_text: &str,
) -> PageIndexValidationResult {
    let mut errors: Vec<String> = Vec::new();
    let warnings: Vec<String> = Vec::new();
    if !candidates.is_empty() && block_specs.is_empty() {
        errors.push("block tree is empty".to_string());
    }

    let normalized_page_text = normalize_page_index_excerpt(page_text);
    let flattened_paths = flatten_page_index_spec_paths(block_specs);
    let candidate_by_path: Option<HashMap<Vec<usize>, usize>> =
        if flattened_paths.len() == candidates.len() {
            Some(
                flattened_paths
                    .into_iter()
                    .enumerate()
                    .map(|(index, path)| (path, index))
                    .collect(),
            )
        } else {
            None
        };

    let candidate_by_id: HashMap<&str, &CandidateBlock> = candidates
        .iter()
        .map(|candidate| (candidate.block_id.as_str(), candidate))
        .collect();
    let baseline_assignments = deterministic_block_assignments(candidates);
    let baseline_nested_heading_count = baseline_assignments
        .iter()
        .filter(|assignment| {
            assignment.parent_id.is_some()
                && candidate_by_id
                    .get(assignment.block_id.as_str())
                    .is_some_and(|candidate| candidate_heading_evidence(candidate))
        })
        .count();
    let repaired_assignments = repair_block_assignments_for_assembly(candidates, assignments);
    let repaired_nested_heading_count = repaired_assignments
        .iter()
        .filter(|assignment| {
            assignment.parent_id.is_some()
                && candidate_by_id
                    .get(assignment.block_id.as_str())
                    .is_some_and(|candidate| candidate_heading_evidence(candidate))
        })
        .count();
    if baseline_nested_heading_count > 0 && repaired_nested_heading_count == 0 {
        errors.push("assembled heading structure was flattened".to_string());
    }

    validate_siblings(
        block_specs,
        &[],
        &normalized_page_text,
        candidate_by_path.as_ref(),
        candidates,
        &mut errors,
    );

    PageIndexValidationResult {
        valid: errors.is_empty(),
        fallback_reason: if errors.is_empty() {
            None
        } else {
            Some("structure_validation_failed".to_string())
        },
        errors,
        warnings,
    }
}

fn validate_siblings(
    siblings: &[PageIndexBlockSpec],
    parent_path: &[usize],
    normalized_page_text: &str,
    candidate_by_path: Option<&HashMap<Vec<usize>, usize>>,
    candidates: &[CandidateBlock],
    errors: &mut Vec<String>,
) {
    let mut child_paths: Vec<Vec<usize>> = Vec::with_capacity(siblings.len());
    for index in 0..siblings.len() {
        let mut path = parent_path.to_vec();
        path.push(index);
        child_paths.push(path);
    }
    for (index, spec) in siblings.iter().enumerate() {
        let current_path = &child_paths[index];
        let display_path = if parent_path.is_empty() {
            (index + 1).to_string()
        } else {
            let rendered = current_path
                .iter()
                .map(|part| (part + 1).to_string())
                .collect::<Vec<_>>()
                .join(".");
            rendered
        };
        let normalized_excerpt = normalize_page_index_excerpt(&spec.excerpt);
        if normalized_excerpt.is_empty() {
            errors.push(format!("block {display_path} has empty excerpt"));
        }
        if let Some(display_excerpt) = &spec.display_excerpt {
            let display_excerpt = display_excerpt.trim();
            if display_excerpt.is_empty() {
                errors.push(format!("block {display_path} has an empty display excerpt"));
            } else if !spec.excerpt.contains(display_excerpt) {
                errors.push(format!(
                    "block {display_path} display excerpt is not an exact substring of its grounded excerpt"
                ));
            }
        }
        if normalized_excerpt == normalized_page_text && candidates.len() > 1 {
            errors.push(format!("block {display_path} duplicates the whole page"));
        }
        if page_index_block_exceeds_excerpt_budget(spec) {
            errors.push(format!("block {display_path} excerpt is too broad"));
        }
        if page_index_block_is_too_generic(spec) {
            errors.push(format!("block {display_path} excerpt is too generic"));
        }
        validate_siblings(
            &spec.child_nodes,
            current_path,
            normalized_page_text,
            candidate_by_path,
            candidates,
            errors,
        );
    }
    for left_index in 0..siblings.len() {
        for right_index in (left_index + 1)..siblings.len() {
            let left_candidate = candidate_by_path
                .and_then(|map| map.get(&child_paths[left_index]))
                .and_then(|index| candidates.get(*index));
            let right_candidate = candidate_by_path
                .and_then(|map| map.get(&child_paths[right_index]))
                .and_then(|index| candidates.get(*index));
            match (left_candidate, right_candidate) {
                (Some(left_candidate), Some(right_candidate)) => {
                    if left_candidate.end_char < right_candidate.start_char
                        || right_candidate.end_char < left_candidate.start_char
                    {
                        continue;
                    }
                    errors.push(format!(
                        "block siblings at {} reuse overlapping source occurrences",
                        sibling_scope(parent_path)
                    ));
                }
                _ => {
                    if candidate_by_path.is_none()
                        && normalize_page_index_excerpt(&siblings[left_index].excerpt)
                            == normalize_page_index_excerpt(&siblings[right_index].excerpt)
                    {
                        errors.push(format!(
                            "block siblings at {} repeat the same excerpt",
                            sibling_scope(parent_path)
                        ));
                    }
                }
            }
        }
    }
}

fn sibling_scope(parent_path: &[usize]) -> String {
    if parent_path.is_empty() {
        "root".to_string()
    } else {
        parent_path
            .iter()
            .map(|part| (part + 1).to_string())
            .collect::<Vec<_>>()
            .join(".")
    }
}

/// Keep valid provider branches while replacing locally invalid blocks.
///
/// Salvage is deliberately conservative: the assignment set must still cover
/// every candidate in reading order, and the merged result must pass the same
/// whole-page validators used by the normal provider path.
pub fn salvage_page_index_assignments(
    candidates: &[CandidateBlock],
    assignments: &[BlockAssignment],
    page_text: &str,
) -> (Option<Vec<BlockAssignment>>, Value) {
    let candidate_ids: Vec<&str> = candidates
        .iter()
        .map(|candidate| candidate.block_id.as_str())
        .collect();
    let assignment_ids: Vec<&str> = assignments
        .iter()
        .map(|assignment| assignment.block_id.as_str())
        .collect();
    if assignment_ids != candidate_ids
        || assignment_ids.iter().collect::<HashSet<_>>().len() != assignment_ids.len()
    {
        return (
            None,
            json!({"reason": "assignment_set_not_complete_or_ordered"}),
        );
    }

    let candidate_by_id: HashMap<&str, &CandidateBlock> = candidates
        .iter()
        .map(|candidate| (candidate.block_id.as_str(), candidate))
        .collect();
    let baseline = deterministic_block_assignments(candidates);
    let baseline_by_id: HashMap<&str, &BlockAssignment> = baseline
        .iter()
        .map(|assignment| (assignment.block_id.as_str(), assignment))
        .collect();
    let index_by_id: HashMap<&str, usize> = candidates
        .iter()
        .enumerate()
        .map(|(index, candidate)| (candidate.block_id.as_str(), index))
        .collect();
    let parent_by_id: HashMap<&str, Option<String>> = assignments
        .iter()
        .map(|assignment| (assignment.block_id.as_str(), assignment.parent_id.clone()))
        .collect();
    let mut children_by_id: HashMap<&str, usize> = HashMap::new();
    for assignment in assignments {
        if let Some(parent_id) = &assignment.parent_id {
            *children_by_id.entry(parent_id.as_str()).or_insert(0) += 1;
        }
    }

    let mut invalid_ids: HashSet<String> = HashSet::new();
    let mut reasons: BTreeMap<String, Vec<String>> = BTreeMap::new();

    for assignment in assignments {
        let Some(candidate) = candidate_by_id.get(assignment.block_id.as_str()) else {
            continue;
        };
        let parent_id = assignment.parent_id.as_deref();
        if let Some(parent_id) = parent_id {
            match index_by_id.get(parent_id) {
                None => mark_invalid(
                    &assignment.block_id,
                    "unknown_parent",
                    &mut invalid_ids,
                    &mut reasons,
                ),
                Some(parent_index) => {
                    if *parent_index >= index_by_id[assignment.block_id.as_str()] {
                        mark_invalid(
                            &assignment.block_id,
                            "forward_or_self_parent",
                            &mut invalid_ids,
                            &mut reasons,
                        );
                    }
                }
            }
        }
        if assignment.node_type == PageIndexNodeType::Heading
            && !candidate_heading_evidence(candidate)
            && children_by_id
                .get(assignment.block_id.as_str())
                .copied()
                .unwrap_or(0)
                == 0
        {
            mark_invalid(
                &assignment.block_id,
                "heading_without_heading_evidence",
                &mut invalid_ids,
                &mut reasons,
            );
        }
        if assignment.node_type == PageIndexNodeType::Term && !candidate_term_evidence(candidate) {
            mark_invalid(
                &assignment.block_id,
                "term_without_term_evidence",
                &mut invalid_ids,
                &mut reasons,
            );
        }

        let mut seen: HashSet<String> = HashSet::new();
        let mut probe = parent_id.map(str::to_string);
        while let Some(current) = probe {
            if seen.contains(&current) || current == assignment.block_id {
                mark_invalid(
                    &assignment.block_id,
                    "parent_cycle",
                    &mut invalid_ids,
                    &mut reasons,
                );
                for cycle_id in &seen {
                    mark_invalid(cycle_id, "parent_cycle", &mut invalid_ids, &mut reasons);
                }
                break;
            }
            seen.insert(current.clone());
            probe = parent_by_id.get(current.as_str()).cloned().flatten();
        }
    }

    let mut merged: Vec<BlockAssignment> = Vec::with_capacity(assignments.len());
    for assignment in assignments {
        if invalid_ids.contains(&assignment.block_id) {
            if let Some(baseline_assignment) = baseline_by_id.get(assignment.block_id.as_str()) {
                merged.push((*baseline_assignment).clone());
            }
        } else {
            merged.push(assignment.clone());
        }
    }

    let baseline_heading_parents: HashMap<&str, Option<String>> = baseline
        .iter()
        .filter(|assignment| assignment.node_type == PageIndexNodeType::Heading)
        .map(|assignment| (assignment.block_id.as_str(), assignment.parent_id.clone()))
        .collect();
    let merged_heading_count = merged
        .iter()
        .filter(|assignment| {
            assignment.node_type == PageIndexNodeType::Heading && assignment.parent_id.is_some()
        })
        .count();
    if merged_heading_count == 0
        && baseline_heading_parents
            .values()
            .any(|parent| parent.is_some())
    {
        for assignment in &mut merged {
            if assignment.node_type == PageIndexNodeType::Heading {
                if let Some(Some(parent_id)) =
                    baseline_heading_parents.get(assignment.block_id.as_str())
                {
                    assignment.parent_id = Some(parent_id.clone());
                }
            }
        }
    }

    let assignment_validation = validate_block_assignments(candidates, &merged, page_text);
    if !assignment_validation.valid {
        return (
            None,
            json!({
                "reason": "merged_assignment_validation_failed",
                "errors": assignment_validation.errors,
                "invalid_block_ids": sorted_invalid_ids(&invalid_ids),
            }),
        );
    }
    let block_specs = assemble_page_index_blocks(candidates, &merged);
    let structure_validation =
        validate_page_index_block_structure(candidates, &merged, &block_specs, page_text);
    if !structure_validation.valid {
        return (
            None,
            json!({
                "reason": "merged_structure_validation_failed",
                "errors": structure_validation.errors,
                "invalid_block_ids": sorted_invalid_ids(&invalid_ids),
            }),
        );
    }
    let repair_reasons: serde_json::Map<String, Value> = reasons
        .into_iter()
        .map(|(block_id, items)| (block_id, json!(items)))
        .collect();
    (
        Some(merged),
        json!({
            "invalid_block_ids": sorted_invalid_ids(&invalid_ids),
            "repaired_block_count": invalid_ids.len(),
            "repair_reasons": Value::Object(repair_reasons),
            "validation_warnings": structure_validation.warnings,
        }),
    )
}

fn mark_invalid(
    block_id: &str,
    reason: &str,
    invalid_ids: &mut HashSet<String>,
    reasons: &mut BTreeMap<String, Vec<String>>,
) {
    invalid_ids.insert(block_id.to_string());
    reasons
        .entry(block_id.to_string())
        .or_default()
        .push(reason.to_string());
}

fn sorted_invalid_ids(invalid_ids: &HashSet<String>) -> Vec<String> {
    let mut ids: Vec<String> = invalid_ids.iter().cloned().collect();
    ids.sort();
    ids
}
