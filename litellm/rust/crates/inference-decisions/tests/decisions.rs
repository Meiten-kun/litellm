//! Decisions calls through the route, against a scripted upstream

use std::sync::Arc;

use litellm_http::media::MediaFetcher;
use litellm_inference_decisions::{
    DecisionsRoute, Error,
    types::{
        CatalogFacts, DecisionsBody, DecisionsReply, DecisionsRequest, DecisionsResponseBody,
        DeploymentCapabilities,
    },
};
use litellm_inference_testing::{RecordingSecrets, http_config, provider_http, resources};
use litellm_llms::{
    ErrorDetail,
    base_llm::decisions::error::{DecisionsRefusal, RequestFault},
};
use rstest::{fixture, rstest};
use serde_json::{Value, json};
use wiremock::{Mock, MockServer, Request, ResponseTemplate, matchers::any};

const UNREACHABLE_BASE: &str = "http://127.0.0.1:1";

fn route(secrets: RecordingSecrets) -> DecisionsRoute {
    let resources = resources();
    let http = provider_http(&resources, &http_config());
    DecisionsRoute::new(
        http.clone(),
        MediaFetcher::for_test(http),
        Arc::new(secrets),
    )
}

async fn upstream(response: ResponseTemplate) -> MockServer {
    let server = MockServer::start().await;
    Mock::given(any())
        .respond_with(response)
        .mount(&server)
        .await;
    server
}

async fn sent(server: &MockServer) -> Vec<Request> {
    server.received_requests().await.unwrap()
}

fn systemone(body: Value) -> DecisionsBody {
    DecisionsBody::SystemOne(serde_json::from_value(body).unwrap())
}

fn openai(body: Value) -> DecisionsBody {
    DecisionsBody::OpenAi(serde_json::from_value(body).unwrap())
}

#[fixture]
fn call() -> DecisionsRequest {
    DecisionsRequest {
        body: systemone(json!({
            "model": "judge",
            "state": "the ticket",
            "questions": {"urgent": {"type": "noul", "instructions": "Is it urgent?"}},
        })),
        model: "hosted_vllm/judge-1".to_owned(),
        custom_llm_provider: None,
        api_base: Some(UNREACHABLE_BASE.to_owned()),
        api_key: Some("sk-test".to_owned()),
        extra_headers: Vec::new(),
        timeout: None,
        caller_drop_params: false,
        drop_params: false,
        deployment: DeploymentCapabilities::default(),
        catalog: CatalogFacts::default(),
    }
}

async fn decide(request: DecisionsRequest) -> Result<DecisionsReply, Error> {
    route(RecordingSecrets::empty()).execute(request, &()).await
}

fn refusal(error: Error) -> DecisionsRefusal {
    match error {
        Error::Llm(litellm_llms::Error::InvalidRequest(ErrorDetail::Decisions(refusal))) => refusal,
        other => panic!("expected a refusal, got {other:?}"),
    }
}

fn systemone_answers(answers: Value) -> ResponseTemplate {
    ResponseTemplate::new(200).set_body_json(json!({
        "model": "judge-1",
        "answers": answers,
        "usage": {"input_tokens": 12, "output_tokens": 3},
    }))
}

#[rstest]
#[tokio::test]
async fn a_system_one_call_is_sent_on_and_answered_in_system_one(mut call: DecisionsRequest) {
    let server = upstream(systemone_answers(
        json!({"urgent": {"type": "noul", "noul": 0.9}}),
    ))
    .await;
    call.api_base = Some(format!("{}/v1", server.uri()));
    call.extra_headers = vec![("x-trace".to_owned(), " 7 ".to_owned())];

    let reply = decide(call).await.unwrap();

    let [request] = <[Request; 1]>::try_from(sent(&server).await).unwrap();
    assert_eq!(request.url.path(), "/v1/systemone");
    assert_eq!(request.headers["authorization"], "Bearer sk-test");
    assert_eq!(request.headers["x-trace"], "7");
    assert_eq!(
        serde_json::from_slice::<Value>(&request.body).unwrap(),
        json!({
            "model": "judge-1",
            "state": "the ticket",
            "questions": {"urgent": {"type": "noul", "instructions": "Is it urgent?"}},
        })
    );
    let DecisionsResponseBody::SystemOne(body) = &reply.body else {
        panic!("expected a System One response");
    };
    assert_eq!(
        serde_json::to_value(body).unwrap(),
        json!({"model": "judge-1", "answers": {"urgent": {"type": "noul", "noul": 0.9}}, "usage": {"input_tokens": 12, "output_tokens": 3}})
    );
    assert_eq!(
        (reply.custom_llm_provider, reply.model.as_str()),
        ("hosted_vllm", "judge-1")
    );
}

#[rstest]
#[tokio::test]
async fn an_openai_call_is_answered_in_the_openai_format(mut call: DecisionsRequest) {
    let server = upstream(ResponseTemplate::new(200).set_body_json(json!({
        "model": "gpt-decide",
        "answers": [{"type": "predicate", "probability": 0.25}],
        "usage": {"input_tokens": 5, "output_tokens": 1, "total_tokens": 6},
    })))
    .await;
    call.model = "openai/gpt-decide".to_owned();
    call.api_base = Some(server.uri());
    call.body = openai(json!({
        "model": "decider",
        "input": "the ticket",
        "questions": [{"type": "predicate", "instructions": "Is it urgent?"}],
    }));

    let reply = decide(call).await.unwrap();

    let [request] = <[Request; 1]>::try_from(sent(&server).await).unwrap();
    assert_eq!(request.url.path(), "/v1/decisions");
    let DecisionsResponseBody::OpenAi(body) = &reply.body else {
        panic!("expected an OpenAI response");
    };
    assert_eq!(
        serde_json::to_value(&body.answers).unwrap()[0]["probability"],
        json!(0.25)
    );
}

#[rstest]
#[tokio::test]
async fn a_box_question_the_deployment_cannot_answer_is_refused(mut call: DecisionsRequest) {
    call.body = systemone(json!({
        "model": "judge",
        "state": "s",
        "questions": {"where": {"type": "box", "instructions": "Find the logo"}},
    }));

    let error = decide(call).await.unwrap_err();

    assert_eq!(
        refusal(error),
        DecisionsRefusal::UnsupportedParams {
            provider: "hosted_vllm".to_owned(),
            model: "hosted_vllm/judge-1".to_owned(),
            names: vec!["box questions"],
        }
    );
}

#[rstest]
#[tokio::test]
async fn with_drop_params_a_dropped_question_is_answered_with_a_refusal(
    mut call: DecisionsRequest,
) {
    let server = upstream(systemone_answers(
        json!({"urgent": {"type": "noul", "noul": 0.5}}),
    ))
    .await;
    call.api_base = Some(server.uri());
    call.drop_params = true;
    call.body = systemone(json!({
        "model": "judge",
        "state": "s",
        "questions": {
            "where": {"type": "box", "instructions": "Find the logo"},
            "urgent": {"type": "noul", "instructions": "Is it urgent?"},
        },
    }));

    let reply = decide(call).await.unwrap();

    let [request] = <[Request; 1]>::try_from(sent(&server).await).unwrap();
    let sent_questions =
        serde_json::from_slice::<Value>(&request.body).unwrap()["questions"].clone();
    assert_eq!(
        sent_questions,
        json!({"urgent": {"type": "noul", "instructions": "Is it urgent?"}})
    );
    let DecisionsResponseBody::SystemOne(body) = &reply.body else {
        panic!("expected a System One response");
    };
    assert_eq!(
        serde_json::to_value(&body.answers).unwrap(),
        json!({"urgent": {"type": "noul", "noul": 0.5}})
    );
}

#[rstest]
#[tokio::test]
async fn with_drop_params_dropping_every_question_is_refused(mut call: DecisionsRequest) {
    call.drop_params = true;
    call.body = systemone(json!({
        "model": "judge",
        "state": "s",
        "questions": {"where": {"type": "box", "instructions": "Find the logo"}},
    }));

    let error = decide(call).await.unwrap_err();

    assert!(matches!(
        refusal(error),
        DecisionsRefusal::NothingLeftAfterDrop {
            missing: "questions to answer",
            ..
        }
    ));
}

#[rstest]
#[case::catalog_says_yes(None, true, true)]
#[case::deployment_says_no(Some(false), true, false)]
#[case::deployment_says_yes(Some(true), false, true)]
#[tokio::test]
async fn box_support_comes_from_the_deployment_then_the_catalog(
    mut call: DecisionsRequest,
    #[case] deployment: Option<bool>,
    #[case] catalog: bool,
    #[case] sent_on: bool,
) {
    let server = upstream(systemone_answers(json!({"where": {"type": "box", "box": {"top": 0, "bottom": 1, "left": 0, "right": 1}, "confidence": 0.5}}))).await;
    call.api_base = Some(server.uri());
    call.deployment.supports_box_questions = deployment;
    call.catalog.supports_box_questions = catalog;
    call.body = systemone(json!({
        "model": "judge",
        "state": "s",
        "questions": {"where": {"type": "box", "instructions": "Find the logo"}},
    }));

    let result = decide(call).await;

    assert_eq!(result.is_ok(), sent_on);
    assert_eq!(sent(&server).await.len(), usize::from(sent_on));
}

#[rstest]
#[tokio::test]
async fn an_invalid_header_is_refused_without_drop_params(mut call: DecisionsRequest) {
    call.extra_headers = vec![("x bad".to_owned(), "1".to_owned())];

    let error = decide(call).await.unwrap_err();

    assert_eq!(
        refusal(error),
        DecisionsRefusal::Invalid(RequestFault::Header {
            name: "x".to_owned()
        })
    );
}

#[rstest]
#[case::unknown_provider("gemini/gemini-decide")]
#[case::no_provider("judge")]
#[tokio::test]
async fn a_provider_not_ported_is_declined(mut call: DecisionsRequest, #[case] model: &str) {
    call.model = model.to_owned();

    let error = decide(call).await.unwrap_err();

    assert!(error.as_declined().is_some(), "got {error:?}");
}

#[rstest]
#[tokio::test]
async fn the_key_comes_from_the_environment_and_is_required(mut call: DecisionsRequest) {
    call.model = "eu_jev/judge-1".to_owned();
    call.api_key = None;

    let missing = decide(call.clone()).await.unwrap_err();
    let server = upstream(systemone_answers(
        json!({"urgent": {"type": "noul", "noul": 0.9}}),
    ))
    .await;
    call.api_base = Some(server.uri());
    let found = route(RecordingSecrets::new([("EU_JEV_API_KEY", "env-key")]))
        .execute(call, &())
        .await;

    assert!(matches!(
        missing,
        Error::Auth(litellm_auth::Error::MissingApiKey { .. })
    ));
    assert!(found.is_ok());
    let [request] = <[Request; 1]>::try_from(sent(&server).await).unwrap();
    assert_eq!(request.headers["authorization"], "Bearer env-key");
}

#[rstest]
#[tokio::test]
async fn an_upstream_failure_keeps_its_status(mut call: DecisionsRequest) {
    let server = upstream(ResponseTemplate::new(429).set_body_string("slow down")).await;
    call.api_base = Some(server.uri());

    let error = decide(call).await.unwrap_err();

    assert_eq!(error.upstream_response(), Some((429, "slow down")));
}

#[rstest]
#[tokio::test]
async fn a_response_missing_confidence_is_an_invalid_response(mut call: DecisionsRequest) {
    let server = upstream(systemone_answers(
        json!({"pick": {"type": "choice", "choice": "a"}}),
    ))
    .await;
    call.api_base = Some(server.uri());
    call.body = systemone(json!({
        "model": "judge",
        "state": "s",
        "questions": {"pick": {"type": "choice", "criteria": {"a": null, "b": null}}},
    }));

    let error = decide(call).await.unwrap_err();

    assert!(
        matches!(error, Error::Llm(litellm_llms::Error::InvalidResponse(_))),
        "got {error:?}"
    );
}

#[rstest]
#[tokio::test]
async fn a_remote_image_is_sent_inline_to_a_provider_that_needs_it(mut call: DecisionsRequest) {
    let server = MockServer::start().await;
    Mock::given(wiremock::matchers::path("/cat.png"))
        .respond_with(
            ResponseTemplate::new(200).set_body_raw(vec![0x89, b'P', b'N', b'G'], "image/png"),
        )
        .mount(&server)
        .await;
    Mock::given(wiremock::matchers::path("/v1/systemone"))
        .respond_with(systemone_answers(
            json!({"urgent": {"type": "noul", "noul": 0.1}}),
        ))
        .mount(&server)
        .await;
    call.api_base = Some(server.uri());
    call.body = systemone(json!({
        "model": "judge",
        "state": "s",
        "images": [format!("{}/cat.png", server.uri())],
        "questions": {"urgent": {"type": "noul", "instructions": "Is it urgent?"}},
    }));

    decide(call).await.unwrap();

    let requests = sent(&server).await;
    let decision = requests
        .iter()
        .find(|request| request.url.path() == "/v1/systemone")
        .unwrap();
    assert_eq!(
        serde_json::from_slice::<Value>(&decision.body).unwrap()["images"],
        json!(["data:image/png;base64,iVBORw=="])
    );
}
