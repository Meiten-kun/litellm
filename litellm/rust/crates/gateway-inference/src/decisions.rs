//! The Decisions routes: `/v1/decisions` in the OpenAI format and `/v1/systemone` in the System One
//! format, each served by the Rust Decisions route through router-core

use std::marker::PhantomData;

use axum::{
    Json,
    response::{IntoResponse, Response},
};
use litellm_inference::Error as InferenceError;
use litellm_inference_decisions::{
    DecisionsRoute, PricingIdentity,
    types::{
        CatalogFacts, DecisionsBody, DecisionsReply, DecisionsRequest, DecisionsResponseBody,
        DeploymentCapabilities,
    },
};
use litellm_llms::ErrorDetail;
use litellm_llms_types::formats::chat_completions::ChatCompletionsUsage;
use litellm_model_catalog::Catalog;
use litellm_router_core::{Attempt, Deployment, Op};
use serde_json::{Map, Value};

use crate::{
    CallType, Checked, Error, Gateway,
    error::ErrorFormat,
    messages::{is_on, is_set},
    model_restamp::ReportedModel,
    pricing,
    record::Recorder,
    request::JsonObject,
    routing::{self, Host, Prompt, RouteAttempt},
    serve::{self, Call, Endpoint},
    stream_event::Counts,
};

/// What tells the two Decisions routes apart: the format a caller writes and what the proxy calls
/// the route
pub(crate) trait Format: Send + Sync + 'static {
    const CALL_TYPE: CallType;
    const OP: Op;
    const PATH: &'static str;

    fn body(body: Value) -> Result<DecisionsBody, serde_json::Error>;
}

pub(crate) struct OpenAi;

impl Format for OpenAi {
    const CALL_TYPE: CallType = CallType::Adecisions;
    const OP: Op = Op::DECISIONS;
    const PATH: &'static str = "/v1/decisions";

    fn body(body: Value) -> Result<DecisionsBody, serde_json::Error> {
        serde_json::from_value(body).map(DecisionsBody::OpenAi)
    }
}

pub(crate) struct SystemOne;

impl Format for SystemOne {
    const CALL_TYPE: CallType = CallType::Asystemone;
    const OP: Op = Op::SYSTEMONE;
    const PATH: &'static str = "/v1/systemone";

    fn body(body: Value) -> Result<DecisionsBody, serde_json::Error> {
        serde_json::from_value(body).map(DecisionsBody::SystemOne)
    }
}

pub(crate) async fn create<H: Host, F: Format>(
    Checked { call, body }: Checked<H, JsonObject>,
) -> Response {
    serve::run(&call, body.map(|JsonObject(body)| body), |body| {
        DecisionsAttempt::<H, F>::new(&call, body)
    })
    .await
}

struct DecisionsAttempt<'a, H, F> {
    gateway: &'a Gateway<H>,
    body: Map<String, Value>,
    decisions: DecisionsBody,
    forwarded_headers: Option<&'a Map<String, Value>>,
    format: PhantomData<fn() -> F>,
}

impl<'a, H: Host, F: Format> DecisionsAttempt<'a, H, F> {
    fn new(call: &'a Call<H>, body: Map<String, Value>) -> Result<Self, Error> {
        if routing::is_stream_requested(&body) {
            return Err(invalid(ErrorDetail::Expected {
                subject: "stream",
                expected: "false, since Decisions answers in one response",
            }));
        }
        let decisions = F::body(Value::Object(without_call_settings(&body)))
            .map_err(|error| invalid(ErrorDetail::invalid("Decisions request", error)))?;
        Ok(Self {
            gateway: &call.gateway,
            body,
            decisions,
            forwarded_headers: call.forwarded_headers.as_ref(),
            format: PhantomData,
        })
    }

    fn request(&self, attempt: &Attempt) -> DecisionsRequest {
        let deployment = &attempt.deployment;
        let params = &deployment.params;
        let body = routing::attempt_body(&self.body, attempt);
        let global = self.gateway.messages_settings.global_drop_params;
        let caller_drop_params = body.get("drop_params").is_some_and(is_on);
        let drop_params = global
            || match body.get("drop_params") {
                Some(requested) => is_on(requested),
                None => is_set(params.drop_params.as_ref()),
            };
        let cost_map = self.gateway.cost_map();
        DecisionsRequest {
            body: self.decisions.clone(),
            model: params.model.clone(),
            custom_llm_provider: params.custom_llm_provider.clone(),
            api_base: params.api_base.clone(),
            api_key: routing::api_key(deployment),
            extra_headers: extra_headers(&body, self.forwarded_headers),
            timeout: routing::timeout(deployment, attempt.timeout, false, None),
            caller_drop_params,
            drop_params,
            deployment: deployment_capabilities(deployment),
            catalog: catalog_facts(
                cost_map.catalog(),
                &params.model,
                params.custom_llm_provider.as_deref(),
            ),
            pricing: pricing::identity(deployment, cost_map.catalog(), &|_| None).map(|identity| {
                PricingIdentity {
                    deployment_id: identity.deployment_id,
                    base_model: identity.base_model,
                    data_residency: identity.data_residency,
                }
            }),
        }
    }
}

fn invalid(detail: ErrorDetail) -> Error {
    Error::Route(InferenceError::invalid_request(detail))
}

/// The body without the settings that steer the call rather than say what to decide
fn without_call_settings(body: &Map<String, Value>) -> Map<String, Value> {
    body.iter()
        .filter(|(name, _)| !CALL_SETTINGS.contains(&name.as_str()))
        .map(|(name, value)| (name.clone(), value.clone()))
        .collect()
}

const CALL_SETTINGS: [&str; 6] = [
    "drop_params",
    "extra_headers",
    "metadata",
    "stream",
    "timeout",
    "user",
];

/// The client headers the gateway forwards, then the request's own `extra_headers`. A value that
/// is not text is passed as its JSON so the route's header check refuses it
fn extra_headers(
    body: &Map<String, Value>,
    forwarded: Option<&Map<String, Value>>,
) -> Vec<(String, String)> {
    let text = |value: &Value| match value {
        Value::String(text) => text.clone(),
        other => other.to_string(),
    };
    forwarded
        .into_iter()
        .flatten()
        .chain(
            body.get("extra_headers")
                .and_then(Value::as_object)
                .into_iter()
                .flatten(),
        )
        .map(|(name, value)| (name.clone(), text(value)))
        .collect()
}

fn deployment_capabilities(deployment: &Deployment) -> DeploymentCapabilities {
    let raw = &deployment.model_info.raw;
    let flag = |name: &str| raw.get(name).and_then(Value::as_bool);
    DeploymentCapabilities {
        mode: raw.get("mode").and_then(Value::as_str).map(str::to_owned),
        supports_box_questions: flag("supports_box_questions"),
        supports_audio_input: flag("supports_audio_input"),
        supports_video_input: flag("supports_video_input"),
    }
}

/// What the model catalog says about the deployment's model, read under `provider/model` first
/// and the bare model second, as Python's model info lookup reads it
fn catalog_facts(catalog: &Catalog, model: &str, provider: Option<&str>) -> CatalogFacts {
    let bare = model
        .split_once('/')
        .filter(|(prefix, _)| Some(*prefix) == provider)
        .map_or(model, |(_, rest)| rest);
    let Some(fields) = provider
        .and_then(|provider| catalog.get(&format!("{provider}/{bare}")))
        .or_else(|| catalog.get(model))
    else {
        return CatalogFacts::default();
    };
    let flag = |name: &str| fields.get(name).and_then(Value::as_bool).unwrap_or(false);
    CatalogFacts {
        decisions_mode: fields
            .get("mode")
            .and_then(Value::as_str)
            .map(|mode| matches!(mode, "decisions" | "evaluation")),
        supports_box_questions: flag("supports_box_questions"),
        supports_audio_input: flag("supports_audio_input"),
        supports_video_input: flag("supports_video_input"),
    }
}

impl<H: Host, F: Format> Endpoint for DecisionsAttempt<'_, H, F> {
    const CALL_TYPE: CallType = F::CALL_TYPE;
    const OP: Op = F::OP;
    const PATH: &'static str = F::PATH;
    const ERRORS: ErrorFormat = ErrorFormat::OpenAi;

    fn usage(_counts: Counts) -> Option<ChatCompletionsUsage> {
        None
    }

    fn response_id(_output: &DecisionsReply) -> Option<String> {
        None
    }

    fn is_streaming(_body: &Map<String, Value>) -> bool {
        false
    }

    fn render(output: DecisionsReply, _reported: ReportedModel<'_>) -> Result<Response, Error> {
        Ok(match output.body {
            DecisionsResponseBody::SystemOne(body) => Json(body).into_response(),
            DecisionsResponseBody::OpenAi(body) => Json(body).into_response(),
        })
    }
}

impl<H: Host, F: Format> RouteAttempt for DecisionsAttempt<'_, H, F> {
    type Output = DecisionsReply;

    fn prompt(&self) -> Option<Prompt<'_>> {
        None
    }

    async fn run(&self, attempt: &Attempt) -> Result<DecisionsReply, Error> {
        let route: &DecisionsRoute = &self.gateway.decisions;
        Ok(route.execute(self.request(attempt), &Recorder).await?)
    }

    fn counts(output: &DecisionsReply) -> Option<Counts> {
        let usage = output.usage.as_ref()?;
        Some(Counts {
            input_tokens: Some(usage.input_tokens),
            output_tokens: Some(usage.output_tokens),
            cache_creation_input_tokens: Some(usage.cache_write_tokens),
            cache_read_input_tokens: Some(usage.cached_tokens),
        })
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;
    use serde_json::json;

    use super::*;

    fn catalog(rows: Value) -> Catalog {
        Catalog::parse(rows.to_string().as_bytes()).unwrap().value
    }

    #[rstest]
    #[case::provider_row("judge", Some("hosted_vllm"), Some(true), true)]
    #[case::prefixed_model("hosted_vllm/judge", Some("hosted_vllm"), Some(true), true)]
    #[case::bare_row("bare-judge", None, Some(false), false)]
    #[case::unlisted("other", Some("hosted_vllm"), None, false)]
    fn the_catalog_is_read_under_provider_then_bare_model(
        #[case] model: &str,
        #[case] provider: Option<&str>,
        #[case] decisions_mode: Option<bool>,
        #[case] supports_box_questions: bool,
    ) {
        let catalog = catalog(json!({
            "hosted_vllm/judge": {"litellm_provider": "hosted_vllm", "mode": "decisions", "supports_box_questions": true},
            "bare-judge": {"litellm_provider": "openai", "mode": "chat"},
        }));

        let facts = catalog_facts(&catalog, model, provider);

        assert_eq!(facts.decisions_mode, decisions_mode);
        assert_eq!(facts.supports_box_questions, supports_box_questions);
    }

    #[rstest]
    fn forwarded_headers_come_before_the_requests_own() {
        let forwarded: Map<String, Value> =
            serde_json::from_value(json!({"x-client": "a"})).unwrap();
        let body: Map<String, Value> =
            serde_json::from_value(json!({"extra_headers": {"x-trace": "1", "x-count": 2}}))
                .unwrap();

        assert_eq!(
            extra_headers(&body, Some(&forwarded)),
            vec![
                ("x-client".to_owned(), "a".to_owned()),
                ("x-trace".to_owned(), "1".to_owned()),
                ("x-count".to_owned(), "2".to_owned()),
            ]
        );
    }

    #[rstest]
    #[case::openai(json!({"model": "m", "input": "x", "questions": [{"type": "predicate", "instructions": "?"}], "drop_params": true, "metadata": {"a": 1}}), true)]
    #[case::systemone_as_openai(json!({"model": "m", "state": "x", "questions": {"q": {"type": "noul", "instructions": "?"}}}), false)]
    fn call_settings_are_not_read_as_decisions_fields(#[case] body: Value, #[case] reads: bool) {
        let Value::Object(body) = body else {
            unreachable!()
        };

        assert_eq!(
            OpenAi::body(Value::Object(without_call_settings(&body))).is_ok(),
            reads
        );
    }
}
