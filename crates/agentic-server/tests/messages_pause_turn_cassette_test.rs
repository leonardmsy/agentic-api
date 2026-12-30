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

fn load(recording: &str) -> Vec<Value> {
    let text = std::fs::read_to_string(format!("{CASSETTES}/messages-pause-turn-{recording}.yaml")).unwrap();
    let mut cassette: Value = serde_yaml::from_str(&text).unwrap();
    serde_json::from_value(cassette["turns"].take()).unwrap()
}

fn sse(lines: &Value) -> Option<String> {
    let lines = lines.as_array()?;
    Some(lines.iter().map(|line| line.as_str().unwrap()).collect())
}

async fn infer(State(state): State<Replay>, Json(request): Json<Value>) -> Response {
    let mut requests = state.requests.lock().await;
    let response = &state.turns[requests.len()]["response"];
    requests.push(request);
    match sse(&response["sse"]) {
        Some(body) => ([("content-type", "text/event-stream")], body).into_response(),
        None => Json(response["body"].clone()).into_response(),
    }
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

fn count(content: &Value, kind: &str) -> usize {
    let blocks = content.as_array().unwrap();
    blocks.iter().filter(|block| block["type"] == kind).count()
}

async fn replay(stream: bool) {
    let suffix = if stream { "streaming" } else { "nonstreaming" };
    let clues = std::fs::read_to_string(format!("{CASSETTES}/clues.json")).unwrap();
    let upstream = Replay {
        turns: Arc::new(load(&format!("Qwen-Qwen3-30B-A3B-GPTQ-Int4-{suffix}"))),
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

    assert_eq!(count(&contents[0], "server_tool_use"), 10);
    assert_eq!(count(&contents[0], "web_search_tool_result"), 10);
    assert_eq!(count(&contents[1], "server_tool_use"), upstream.clues.len() - 10);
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

/// Anthropic also pauses after ten searches and takes the content back unchanged. Its content ends
/// with the next call, which the continuation runs first; the gateway's ends with the last result.
#[test]
fn recorded_anthropic_turn_pauses_after_ten_searches() {
    for (suffix, stream) in [("nonstreaming", false), ("streaming", true)] {
        let turns = load(&format!("anthropic-{suffix}"));
        let bodies: Vec<_> = turns
            .iter()
            .map(|turn| sse(&turn["response"]["sse"]).unwrap_or_else(|| turn["response"]["body"].to_string()))
            .collect();
        let [paused, finished] = &bodies[..] else {
            panic!("one pause and its continuation");
        };
        assert_eq!(stop_reason(paused, stream), "pause_turn");
        assert_eq!(stop_reason(finished, stream), "end_turn");

        let content = common::assembled_messages_content(paused, stream);
        assert_eq!(count(&content, "web_search_tool_result"), 10);
        let pending = content.as_array().unwrap().last().unwrap();
        assert_eq!(pending["type"], "server_tool_use");
        let resumed = common::assembled_messages_content(finished, stream);
        assert_eq!(resumed[0]["tool_use_id"], pending["id"]);

        let sent_back = turns[1]["request"]["body"]["messages"].as_array().unwrap();
        assert_eq!(sent_back.len(), 2, "no new user message");
        assert_eq!(sent_back[1], json!({"role":"assistant","content":content}));
    }
}
