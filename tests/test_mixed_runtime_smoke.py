from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import socket
import sqlite3
import subprocess
import time
from pathlib import Path

import httpx
import pytest
from kogwistar.runtime import StepContext
from kogwistar.runtime.models import RunSuccess
from kogwistar.runtime.rust_worker import RustRuntimeWorker

from kg_doc_parser.workflow_ingest.handlers import build_ingest_step_resolver
from kg_doc_parser.workflow_ingest.models import WorkflowIngestInput

pytestmark = [pytest.mark.manual, pytest.mark.integration]

PARSER_ROOT = Path(__file__).resolve().parents[1]
RUST_WORKSPACE = PARSER_ROOT / "rust"
NATIVE_OPERATION = "kg-doc-parser/page-index-normalize"


def _jwt(secret: str, claims: dict[str, object]) -> str:
    def encode(value: object) -> str:
        raw = json.dumps(value, separators=(",", ":"), sort_keys=True).encode()
        return base64.urlsafe_b64encode(raw).rstrip(b"=").decode()

    signed = f'{encode({"alg": "HS256", "typ": "JWT"})}.{encode(claims)}'
    digest = hmac.new(secret.encode(), signed.encode(), hashlib.sha256).digest()
    return f"{signed}.{base64.urlsafe_b64encode(digest).rstrip(b'=').decode()}"


def _stop(process: subprocess.Popen[str]) -> None:
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=10)


def _start_server(
    binary: Path, database: Path, port: int, env: dict[str, str]
) -> subprocess.Popen[str]:
    return subprocess.Popen(
        [str(binary), str(database), f"127.0.0.1:{port}"],
        cwd=RUST_WORKSPACE,
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )


def _wait_ready(process: subprocess.Popen[str], base_url: str) -> None:
    for _ in range(120):
        if process.poll() is not None:
            stderr = process.stderr.read() if process.stderr is not None else ""
            raise AssertionError(f"parser smoke server exited: {stderr}")
        try:
            if httpx.get(f"{base_url}/health", timeout=0.5).status_code == 200:
                return
        except httpx.HTTPError:
            time.sleep(0.05)
    raise AssertionError("parser smoke server did not become ready")


def test_parser_python_rust_python_runtime_smoke_reopens_durable_checkpoint(
    tmp_path: Path,
) -> None:
    build = subprocess.run(
        [
            "cargo",
            "build",
            "--manifest-path",
            str(RUST_WORKSPACE / "Cargo.toml"),
            "-p",
            "kg-doc-parser",
            "--features",
            "runtime-smoke",
            "--bin",
            "kg-doc-parser-runtime-smoke-server",
        ],
        cwd=RUST_WORKSPACE,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert build.returncode == 0, build.stderr
    executable = RUST_WORKSPACE / "target" / "debug" / (
        "kg-doc-parser-runtime-smoke-server.exe"
        if os.name == "nt"
        else "kg-doc-parser-runtime-smoke-server"
    )
    assert executable.is_file(), f"native smoke server not built at {executable}"

    port_socket = socket.socket()
    port_socket.bind(("127.0.0.1", 0))
    port = int(port_socket.getsockname()[1])
    port_socket.close()

    database = tmp_path / "parser-runtime.sqlite3"
    auth_database = tmp_path / "parser-auth.sqlite3"
    secret = f"parser-runtime-{os.urandom(24).hex()}"
    env = os.environ.copy()
    env.update(
        {
            "AUTH_MODE": "jwt",
            "AUTH_DB_URL": f"sqlite:///{auth_database.as_posix()}",
            "JWT_SECRET": secret,
            "JWT_ALG": "HS256",
            "KOGWISTAR_SERVER_REQUIRED_ROLES": "reader",
        }
    )
    with sqlite3.connect(auth_database) as auth_db:
        auth_db.executescript(
            """CREATE TABLE users (
                user_id VARCHAR(64) NOT NULL PRIMARY KEY,
                email VARCHAR(255) NOT NULL UNIQUE,
                display_name VARCHAR(255),
                is_active BOOLEAN NOT NULL,
                global_role VARCHAR(32),
                global_ns VARCHAR(255),
                created_at DATETIME NOT NULL,
                last_login_at DATETIME
            );
            CREATE TABLE workflow_acl (
                workflow_id VARCHAR(255) NOT NULL,
                user_id VARCHAR(64) NOT NULL,
                role VARCHAR(32) NOT NULL,
                PRIMARY KEY (workflow_id, user_id),
                FOREIGN KEY(user_id) REFERENCES users (user_id)
            );"""
        )
        auth_db.execute(
            "INSERT INTO users (user_id, email, is_active, created_at) "
            "VALUES (?, ?, 1, CURRENT_TIMESTAMP)",
            ("parser-runtime-smoke", "parser-runtime-smoke@example.test"),
        )
        auth_db.execute(
            "INSERT INTO workflow_acl (workflow_id, user_id, role) "
            "VALUES (?, ?, 'rw')",
            ("kg-doc-parser.runtime-smoke.v1", "parser-runtime-smoke"),
        )

    token = _jwt(
        secret,
        {
            "sub": "parser-runtime-smoke",
            "user_id": "parser-runtime-smoke",
            "role": "rw",
            "roles": ["reader", "rw"],
            "ns": ["workflow", "conversation"],
            "capabilities": [
                "spawn_process",
                "workflow.run.read",
                "workflow.run.write",
            ],
            "exp": int(time.time()) + 3600,
        },
    )
    headers = {"authorization": f"Bearer {token}"}
    base_url = f"http://127.0.0.1:{port}"
    process = _start_server(executable, database, port, env)
    journal = tmp_path / "python-worker-journal.sqlite3"
    run_id = "parser-python-rust-python-smoke"
    workflow_id = "kg-doc-parser.runtime-smoke.v1"
    try:
        _wait_ready(process, base_url)
        request = WorkflowIngestInput.from_text(
            document_id="mixed-language-smoke-doc",
            text="  Alpha   BETA\nGamma  ",
        )
        response = httpx.post(
            f"{base_url}/api/workflow/runs",
            headers=headers,
            json={
                "run_id": run_id,
                "workflow_id": workflow_id,
                "conversation_id": "mixed-language-smoke-conversation",
                "initial_state": {
                    "input": request.model_dump(
                        field_mode="backend", dump_format="json"
                    )
                },
                "runtime_kind": "sync",
                "start_node_id": "parser-normalize-input",
                "node_ops": {
                    "parser-normalize-input": "normalize_input",
                    "parser-rust-normalize": NATIVE_OPERATION,
                    "parser-build-source-map": "build_source_map",
                    "parser-smoke-verify": "parser.runtime_smoke.verify",
                },
                "node_executor_targets": {"parser-rust-normalize": "rust-native"},
                "runtime_routes": [
                    {
                        "source_node_id": "parser-normalize-input",
                        "target_node_id": "parser-rust-normalize",
                        "aliases": ["build_source_map"],
                        "join_mask": 0,
                    },
                    {
                        "source_node_id": "parser-rust-normalize",
                        "target_node_id": "parser-build-source-map",
                        "join_mask": 0,
                    },
                    {
                        "source_node_id": "parser-build-source-map",
                        "target_node_id": "parser-smoke-verify",
                        "aliases": ["init_parse_session"],
                        "join_mask": 0,
                    },
                ],
            },
            timeout=10,
        )
        assert response.status_code == 202, response.text

        resolver = build_ingest_step_resolver()
        verification_calls: list[str] = []

        @resolver.register("parser.runtime_smoke.verify")
        def verify_parser_state(ctx: StepContext) -> RunSuccess:
            assert ctx.state_view["parser_normalized"] == "alpha beta gamma"
            assert ctx.state_view["parser_input_dict"]
            assert ctx.state_view["authoritative_source_map"]
            verification_calls.append("verified")
            return RunSuccess(conversation_node_id=None, state_update=[])

        with RustRuntimeWorker.from_step_resolver(
            base_url=base_url,
            worker_id="parser-python-worker",
            journal_path=journal,
            step_resolver=resolver,
            headers=headers,
        ) as worker:
            before = worker.claim(run_id=run_id)
            assert len(before) == 1
            assert before[0]["step_id"] == "parser-normalize-input"
            worker.process(before[0])

        native_claim = httpx.post(
            f"{base_url}/internal/runtime/claim",
            headers=headers,
            json={
                "claimed_by": "rust-native-worker",
                "limit": 1,
                "lease_seconds": 60,
                "recipient_ids": ["rust-native-worker"],
                "run_id": run_id,
            },
            timeout=10,
        )
        assert native_claim.status_code == 200, native_claim.text
        native_work = native_claim.json()["work"]
        assert len(native_work) == 1
        native_item = native_work[0]
        assert native_item["step_id"] == "parser-rust-normalize"
        assert native_item["payload"]["executor_target"] == "rust-native"
        assert native_item["payload"]["state"]["normalized_input"]
        native_result = httpx.post(
            f"{base_url}/internal/runtime/native/execute",
            headers=headers,
            json={
                "handoff": {
                    key: native_item[key]
                    for key in ("message_id", "claimed_by", "run_id", "step_id", "correlation_id")
                },
                "payload": native_item["payload"],
            },
            timeout=10,
        )
        assert native_result.status_code == 200, native_result.text

        # Reopen the Rust authority after its native result is durable but before
        # the final Python parser operation is acknowledged.
        _stop(process)
        process = _start_server(executable, database, port, env)
        _wait_ready(process, base_url)

        with RustRuntimeWorker.from_step_resolver(
            base_url=base_url,
            worker_id="parser-python-worker-restarted",
            journal_path=journal,
            step_resolver=resolver,
            headers=headers,
        ) as worker:
            duplicate_native = httpx.post(
                f"{base_url}/internal/runtime/claim",
                headers=headers,
                json={
                    "claimed_by": "rust-native-worker",
                    "limit": 1,
                    "lease_seconds": 60,
                    "recipient_ids": ["rust-native-worker"],
                    "run_id": run_id,
                },
                timeout=10,
            )
            assert duplicate_native.status_code == 200, duplicate_native.text
            assert duplicate_native.json()["work"] == []
            after = worker.claim(run_id=run_id)
            assert len(after) == 1
            assert after[0]["step_id"] == "parser-build-source-map"
            state_after_native = after[0]["payload"]["state"]
            assert state_after_native["parser_normalized"] == "alpha beta gamma"
            source_map_result = worker.process(after[0])
            assert source_map_result["event_seq"] > 0
            verify = worker.claim(run_id=run_id)
            assert len(verify) == 1
            assert verify[0]["step_id"] == "parser-smoke-verify"
            verified_result = worker.process(verify[0])
            assert verified_result["event_seq"] > 0

        assert verification_calls == ["verified"]

        run = httpx.get(f"{base_url}/api/workflow/runs/{run_id}", headers=headers)
        assert run.status_code == 200, run.text
        assert run.json()["status"] == "succeeded", run.text
        checkpoints = httpx.get(
            f"{base_url}/api/workflow/runs/{run_id}/checkpoints", headers=headers
        )
        assert checkpoints.status_code == 200, checkpoints.text
        final_state = checkpoints.json()["checkpoints"][-1]["state"]
        assert final_state["parser_normalized"] == "alpha beta gamma"
        assert final_state["parser_input_dict"]
        assert final_state["authoritative_source_map"]
        events = httpx.get(
            f"{base_url}/api/workflow/runs/{run_id}/events?after_seq=0",
            headers=headers,
            timeout=10,
        )
        assert events.status_code == 200, events.text
        native_trace_frames = [
            frame
            for frame in events.text.split("\n\n")
            if '"event":"runtime.native.step.completed"' in frame
        ]
        assert len(native_trace_frames) == 1
        assert NATIVE_OPERATION in native_trace_frames[0]
    finally:
        _stop(process)
