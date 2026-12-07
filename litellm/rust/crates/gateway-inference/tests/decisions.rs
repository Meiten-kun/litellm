mod support;

use rstest::rstest;
use serde_json::{Value, json};
use wiremock::{
    Mock, MockServer, ResponseTemplate,
    matchers::{body_json, header, method, path},
};

fn systemone_body() -> Value {
    json!({
        "model": "public/model",
        "state": "the ticket",
        "questions": {"urgent": {"type": "noul", "instructions": "Is it urgent?"}},
    })
}

#[rstest]
#[case::versioned("/v1/systemone")]
#[case::bare("/systemone")]
#[tokio::test]
async fn a_system_one_call_reaches_the_deployment_and_answers_in_system_one(#[case] route: &str) {
    let upstream = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/systemone"))
        .and(header("authorization", "Bearer test-key"))
        .and(body_json(json!({
            "model": "judge-1",
            "state": "the ticket",
            "questions": {"urgent": {"type": "noul", "instructions": "Is it urgent?"}},
        })))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "model": "judge-1",
            "answers": {"urgent": {"type": "noul", "noul": 0.8}},
            "usage": {"input_tokens": 9, "output_tokens": 2},
        })))
        .expect(1)
        .mount(&upstream)
        .await;

    let response = support::post(
        support::app("hosted_vllm/judge-1", &upstream.uri()),
        route,
        systemone_body(),
    )
    .await;

    assert_eq!(response.status(), 200);
    assert_eq!(
        support::json(response).await["answers"],
        json!({"urgent": {"type": "noul", "noul": 0.8}})
    );
}

#[rstest]
#[case::versioned("/v1/decisions")]
#[case::bare("/decisions")]
#[tokio::test]
async fn an_openai_call_answers_in_the_openai_format(#[case] route: &str) {
    let upstream = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/decisions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "model": "gpt-decide",
            "answers": [{"type": "predicate", "probability": 0.75}],
            "usage": {"input_tokens": 4, "output_tokens": 1, "total_tokens": 5},
        })))
        .expect(1)
        .mount(&upstream)
        .await;

    let response = support::post(
        support::app("openai/gpt-decide", &upstream.uri()),
        route,
        json!({
            "model": "public/model",
            "input": "the ticket",
            "questions": [{"type": "predicate", "instructions": "Is it urgent?"}],
        }),
    )
    .await;

    assert_eq!(response.status(), 200);
    assert_eq!(
        support::json(response).await["answers"][0]["probability"],
        json!(0.75)
    );
}

#[rstest]
#[case::stream(json!({"model": "public/model", "state": "s", "questions": {"q": {"type": "noul", "instructions": "?"}}, "stream": true}))]
#[case::no_questions(json!({"model": "public/model", "state": "s", "questions": {}}))]
#[case::unreadable(json!({"model": "public/model", "questions": "none"}))]
#[tokio::test]
async fn an_invalid_decisions_request_is_a_400_without_a_provider_call(#[case] body: Value) {
    let upstream = MockServer::start().await;

    let response = support::post(
        support::app("hosted_vllm/judge-1", &upstream.uri()),
        "/v1/systemone",
        body,
    )
    .await;

    assert_eq!(response.status(), 400);
    assert!(support::json(response).await["error"]["message"].is_string());
    assert!(upstream.received_requests().await.unwrap().is_empty());
}

#[tokio::test]
async fn an_upstream_failure_keeps_its_status_in_an_openai_envelope() {
    let upstream = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(503).set_body_string("down"))
        .mount(&upstream)
        .await;

    let response = support::post(
        support::app("hosted_vllm/judge-1", &upstream.uri()),
        "/v1/systemone",
        systemone_body(),
    )
    .await;

    assert_eq!(response.status(), 503);
    assert_eq!(support::json(response).await["error"]["code"], 503);
}
