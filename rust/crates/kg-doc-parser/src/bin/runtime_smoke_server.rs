use std::{net::SocketAddr, sync::Arc};

use kogwistar_api::{
    router_with_application, ApiState, ApplicationService, AuthConfig, HealthSnapshot,
    ImplementationSnapshot, SqliteRunApplicationService,
};
use kogwistar_runtime::{
    NativeOperationOutput, NativeOperationRegistry, RecordedStateUpdate,
    RuntimeNativeExecutionError,
};
use serde_json::{Map, Value};

fn register_parser_normalize(
    registry: &mut NativeOperationRegistry,
) -> Result<(), Box<dyn std::error::Error>> {
    registry.register("kg-doc-parser/page-index-normalize", "v1", |request| {
        let text = request
            .state
            .get("normalized_input")
            .and_then(|input| input.get("collections"))
            .and_then(Value::as_array)
            .and_then(|collections| collections.first())
            .and_then(|collection| collection.get("pages"))
            .and_then(Value::as_array)
            .and_then(|pages| pages.first())
            .and_then(|page| page.get("units"))
            .and_then(Value::as_array)
            .and_then(|units| units.first())
            .and_then(|unit| unit.get("text"))
            .and_then(Value::as_str)
            .ok_or_else(|| RuntimeNativeExecutionError::OperationFailed {
                operation: "kg-doc-parser/page-index-normalize".to_owned(),
                reason: "state.normalized_input must contain a first text unit".to_owned(),
            })?;
        let normalized = kg_doc_parser::page_index_tree::page_index_normalize_text(text);
        let mut update = Map::new();
        update.insert("parser_normalized".to_owned(), Value::String(normalized));
        Ok(NativeOperationOutput {
            state_update: vec![RecordedStateUpdate::Pair(("u".to_owned(), update))],
            result: None,
        })
    })?;
    Ok(())
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let database = args
        .next()
        .ok_or("usage: smoke-server <sqlite-path> <bind-address>")?;
    let bind: SocketAddr = args
        .next()
        .ok_or("usage: smoke-server <sqlite-path> <bind-address>")?
        .parse()?;

    let mut registry = NativeOperationRegistry::default();
    register_parser_normalize(&mut registry)?;
    let application =
        SqliteRunApplicationService::open(&database)?.with_native_operations(registry);
    let implementation = ImplementationSnapshot {
        mode: "parser-runtime-smoke".to_owned(),
        contract_version: 1,
        schema_version: 1,
        frozen_route_operations: 0,
        implemented_route_operations: 0,
        runtime_cutover_ready: false,
        server_cutover_ready: false,
    };
    let state = ApiState {
        health: HealthSnapshot {
            backend: "sqlite".to_owned(),
            persist_directory: database.clone(),
            conversation_persist_directory: database.clone(),
            workflow_persist_directory: database.clone(),
            wisdom_persist_directory: database,
            pg_schema_base: None,
        },
        required_roles: Vec::new(),
        implementation,
        auth: AuthConfig::from_environment(),
    };
    let listener = tokio::net::TcpListener::bind(bind).await?;
    println!("{}", listener.local_addr()?);
    axum::serve(
        listener,
        router_with_application(state, Arc::new(application) as Arc<dyn ApplicationService>),
    )
    .await?;
    Ok(())
}
