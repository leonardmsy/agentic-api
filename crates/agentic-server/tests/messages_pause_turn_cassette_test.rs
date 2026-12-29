//! Replay a real vLLM search trail that needs more rounds than one Messages request runs.
#[allow(dead_code)]
mod common;

use std::collections::HashMap;
use std::sync::Arc;

use agentic_core::executor::ExecutionContext;
use axum::extract::{Query, State};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde_json::{Value, json};
use tokio::net::TcpListener;
use tokio::sync::Mutex;

const CASSETTES: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../agentic-server-core/tests/cassettes/messages/pause-turn"
);

#[derive(Clone)]
struct Replay {
    turns: Arc<Vec<Value>>,
    clues: Arc<HashMap<String, String>>,
    requests: Arc<Mutex<Vec<Value>>>,
}

async fn infer(State(state): State<Replay>, Json(request): Json<Value>) -> Response {
    let mut requests = state.requests.lock().await;
    let response = &state.turns[requests.len()]["response"];
    requests.push(request);
    let Some(lines) = response["sse"].as_array() else {
        return Json(response["body"].clone()).into_response();
    };
    let body: String = lines.iter().map(|line| line.as_str().unwrap()).collect();
    ([("content-type", "text/event-stream")], body).into_response()
}

async fn search(State(state): State<Replay>, Query(query): Query<HashMap<String, String>>) -> Json<Value> {
    Json(json!({"results":{"web":[{
        "url":"https://example.com/clue", "title":"clue", "description":state.clues[&query["query"]]
    }]}}))
}

fn stop_reason(body: &str, stream: bool) -> Value {
    if !stream {
        return serde_json::from_str::<Value>(body).unwrap()["stop_reason"].clone();
    }
    body.lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .map(|data| serde_json::from_str::<Value>(data).unwrap())
        .find(|event| event["type"] == "message_delta")
        .unwrap()["delta"]["stop_reason"]
        .clone()
}

async fn replay(stream: bool) {
    let suffix = if stream { "streaming" } else { "nonstreaming" };
    let recording = format!("{CASSETTES}/messages-pause-turn-Qwen-Qwen3-30B-A3B-GPTQ-Int4-{suffix}.yaml");
    let cassette: Value = serde_yml::from_str(&std::fs::read_to_string(recording).unwrap()).unwrap();
    let clues = std::fs::read_to_string(format!("{CASSETTES}/clues.json")).unwrap();
    let upstream = Replay {
        turns: Arc::new(cassette["turns"].as_array().unwrap().clone()),
        clues: Arc::new(serde_json::from_str(&clues).unwrap()),
        requests: Arc::default(),
    };
    let app = Router::new()
        .route("/v1/messages", post(infer))
        .route("/v1/search", get(search))
        .with_state(upstream.clone());
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let provider = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    let mut config = common::test_config(&url);
    config.tools.web_search.api_key = Some("local-key".to_owned());
    config.tools.web_search.base_url = Some(url);
    let mut state = common::test_state(&config).await;
    state.exec_ctx = Arc::new(ExecutionContext::from_config(&config).await.unwrap());
    let (url, gateway) = common::spawn_gateway(state).await;

    let recorded: Vec<_> = upstream.turns.iter().map(|turn| &turn["request"]["body"]).collect();
    let mut request = recorded[0].clone();
    request["tools"] = json!([{"type":"web_search_20250305","name":"web_search"}]);
    let mut contents = Vec::new();
    for expected_stop in ["pause_turn", "end_turn"] {
        let response = reqwest::Client::new()
            .post(format!("{url}/v1/messages"))
            .json(&request)
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), http::StatusCode::OK);
        let body = response.text().await.unwrap();
        assert_eq!(stop_reason(&body, stream), expected_stop, "{body}");
        let content = common::assembled_messages_content(&body, stream);
        request["messages"]
            .as_array_mut()
            .unwrap()
            .push(json!({"role":"assistant","content":content}));
        contents.push(content);
    }

    let searches = |content: &Value| {
        let blocks = content.as_array().unwrap();
        blocks.iter().filter(|block| block["type"] == "server_tool_use").count()
    };
    assert_eq!(searches(&contents[0]), 10);
    assert_eq!(searches(&contents[0]) + searches(&contents[1]), upstream.clues.len());
    assert!(contents[1].to_string().contains("TREASURE_PROOF_雪"));
    let requests = upstream.requests.lock().await;
    assert_eq!(
        requests.iter().collect::<Vec<_>>(),
        recorded,
        "the model sees every earlier round again, exactly as recorded"
    );
    gateway.abort();
    provider.abort();
}

#[tokio::test]
async fn recorded_paused_turn_continues_over_json() {
    replay(false).await;
}

#[tokio::test]
async fn recorded_paused_turn_continues_over_sse() {
    replay(true).await;
}
