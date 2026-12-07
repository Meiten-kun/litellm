//! Port of `prepare_call`: everything checked and resolved before the provider is called

use std::str::FromStr;
use std::time::Duration;

use litellm_core_utils::{decline::Decline, get_llm_provider_logic::get_custom_llm_provider};
use litellm_env::Lookup;
use litellm_llms::base_llm::decisions::{
    error::{DecisionsRefusal, RequestFault},
    transformation::{
        BaseDecisionsConfig, has_json_input, image_param, input_images, systemone_request_to_ir,
        with_images_where, without_json_input, without_prompt_cache_breakpoints,
    },
};
use litellm_llms::openai::decisions::transformation::openai_request_to_ir;
use litellm_llms_types::formats::decisions::{
    DecisionsIRInput, DecisionsIRQuestion, DecisionsIRRequest, OpenAIDecisionRequest,
    OpenAIDecisionRole, SystemOneRequest,
};
use serde_json::Value;

use crate::{
    Error,
    pricing::PricingIdentity,
    provider::DecisionsProvider,
    types::{CatalogFacts, DecisionsBody, DecisionsRequest, DeploymentCapabilities},
    validate,
};

const MAX_PROMPT_CACHE_KEY_CHARS: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CallerFormat {
    SystemOne,
    OpenAi,
}

/// A call that passed every check and knows where it goes
pub(crate) struct PreparedCall {
    pub provider: DecisionsProvider,
    pub config: &'static dyn BaseDecisionsConfig,
    pub format: CallerFormat,
    pub model: String,
    pub requested_model: String,
    pub request: DecisionsIRRequest,
    pub caller_questions: Vec<DecisionsIRQuestion>,
    pub api_base: String,
    pub api_key: Option<String>,
    pub headers: Vec<(String, String)>,
    pub timeout: Option<Duration>,
    pub drop_params: bool,
    pub pricing: Option<PricingIdentity>,
}

impl PreparedCall {
    pub fn provider_name(&self) -> &'static str {
        self.provider.into()
    }
}

pub(crate) fn refuse(refusal: DecisionsRefusal) -> Error {
    Error::invalid_request(litellm_llms::ErrorDetail::Decisions(refusal))
}

/// The provider a request goes to. A provider this crate has not ported is declined, so the
/// host can hand the request to Python
pub(crate) fn provider(request: &DecisionsRequest) -> Result<DecisionsProvider, Error> {
    let named = get_custom_llm_provider(&request.model, request.custom_llm_provider.as_deref())
        .ok_or(Error::Declined(Decline::new(
            "decisions provider not resolved",
        )))?;
    DecisionsProvider::from_str(named.custom_llm_provider)
        .map_err(|_| Error::Declined(Decline::new("decisions provider not ported")))
}

pub(crate) fn prepare(
    request: DecisionsRequest,
    provider: DecisionsProvider,
    secrets: &dyn Lookup,
) -> Result<PreparedCall, Error> {
    let provider_name: &'static str = provider.into();
    let upstream_model = get_custom_llm_provider(&request.model, Some(provider_name))
        .map(|named| named.model.to_owned())
        .unwrap_or_default();
    let (format, config) = match &request.body {
        DecisionsBody::SystemOne(_) => (
            CallerFormat::SystemOne,
            provider
                .config()
                .systemone_config()
                .unwrap_or(provider.config()),
        ),
        DecisionsBody::OpenAi(_) => (CallerFormat::OpenAi, provider.config()),
    };
    if upstream_model.is_empty() {
        return Err(refuse(DecisionsRefusal::MissingModel));
    }
    let model = config.canonical_model(&upstream_model).map_err(|error| {
        refuse(DecisionsRefusal::Model {
            reason: error.reason,
        })
    })?;
    let invalid = |fault| refuse(DecisionsRefusal::Invalid(fault));
    let headers = outbound_headers(&request.extra_headers, request.drop_params).map_err(invalid)?;
    let support = Support::resolve(config, &request.deployment, &request.catalog, &request.body);
    let body =
        checked_body(request.body, config, &support, request.drop_params).map_err(invalid)?;

    let (api_base, api_key) = config
        .resolve_connection(
            request.api_base.as_deref(),
            request.api_key.as_deref(),
            secrets,
        )
        .map_err(|error| {
            refuse(DecisionsRefusal::Connection {
                reason: error.reason,
            })
        })?;
    let api_base = api_base.ok_or_else(|| {
        refuse(DecisionsRefusal::MissingApiBase {
            message: config.missing_api_base_message(provider_name),
        })
    })?;
    if api_key.is_none() && config.api_key_required() {
        return Err(Error::Auth(litellm_auth::Error::MissingApiKey {
            provider: provider_name,
            environment_variable: config.api_key_env().first().copied().unwrap_or_default(),
        }));
    }

    let caller_request = without_malformed_images(
        caller_ir(body, config, request.caller_drop_params),
        request.drop_params,
    )
    .map_err(invalid)?;
    let caller_questions = caller_request.questions.clone();
    let provider_request = provider_ir(
        caller_request,
        config,
        &support,
        request.drop_params,
        provider_name,
        &request.model,
    )
    .map_err(refuse)?;
    Ok(PreparedCall {
        provider,
        config,
        format,
        model,
        requested_model: request.model,
        request: provider_request,
        caller_questions,
        api_base,
        api_key,
        headers,
        timeout: request.timeout,
        drop_params: request.drop_params,
        pricing: request.pricing,
    })
}

/// The caller's headers. With `drop_params`, a header that is not a valid one is left out
fn outbound_headers(
    headers: &[(String, String)],
    drop_params: bool,
) -> Result<Vec<(String, String)>, RequestFault> {
    headers
        .iter()
        .filter_map(|(name, value)| match validate::header(name, value) {
            Some(header) => Some(Ok(header)),
            None if drop_params => None,
            None => Some(Err(RequestFault::Header {
                name: header_label(name).to_owned(),
            })),
        })
        .collect()
}

fn header_label(name: &str) -> &str {
    name.split(|char: char| char.is_whitespace() || char == ':')
        .next()
        .unwrap_or(name)
}

/// What the deployment takes, from its own flags first and the model catalog second
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Support {
    pub box_questions: bool,
    pub audio: bool,
    pub videos: bool,
}

impl Support {
    fn resolve(
        config: &dyn BaseDecisionsConfig,
        deployment: &DeploymentCapabilities,
        catalog: &CatalogFacts,
        body: &DecisionsBody,
    ) -> Self {
        let (audio, videos) = match body {
            DecisionsBody::SystemOne(body) => (!body.audio.is_empty(), !body.videos.is_empty()),
            DecisionsBody::OpenAi(body) => (!body.audio.is_empty(), !body.videos.is_empty()),
        };
        let media_flag = |flag: Option<bool>| {
            let is_decisions_mode = match &deployment.mode {
                Some(mode) => Some(matches!(mode.as_str(), "decisions" | "evaluation")),
                None => catalog.decisions_mode,
            };
            flag.filter(|_| is_decisions_mode != Some(false))
        };
        Self {
            box_questions: config.supports_box_questions(
                deployment.supports_box_questions,
                catalog.supports_box_questions,
            ),
            audio: audio
                && config.supports_audio_input(
                    media_flag(deployment.supports_audio_input),
                    catalog.supports_audio_input,
                ),
            videos: videos
                && config.supports_video_input(
                    media_flag(deployment.supports_video_input),
                    catalog.supports_video_input,
                ),
        }
    }
}

/// The body after the format's own checks. With `drop_params`, media the deployment does not take
/// and malformed images, assets and prompt cache settings are left out instead of refused
fn checked_body(
    body: DecisionsBody,
    config: &dyn BaseDecisionsConfig,
    support: &Support,
    drop_params: bool,
) -> Result<DecisionsBody, RequestFault> {
    match body {
        DecisionsBody::SystemOne(body) => {
            checked_systemone(body, support, drop_params).map(DecisionsBody::SystemOne)
        }
        DecisionsBody::OpenAi(body) => {
            checked_openai(body, config, support, drop_params).map(DecisionsBody::OpenAi)
        }
    }
}

fn checked_systemone(
    mut body: SystemOneRequest,
    support: &Support,
    drop_params: bool,
) -> Result<SystemOneRequest, RequestFault> {
    if drop_params {
        drop_unsupported_media(&mut body.audio, &mut body.videos, support);
        body.images = body
            .images
            .map(|images| {
                images
                    .into_iter()
                    .filter(validate::is_well_formed_image)
                    .collect::<Vec<_>>()
            })
            .filter(|images| !images.is_empty());
        body.assets = body
            .assets
            .map(|assets| {
                assets
                    .into_iter()
                    .filter(|(reference, asset)| validate::asset(reference, asset).is_ok())
                    .collect::<indexmap::IndexMap<_, _>>()
            })
            .filter(|assets| !assets.is_empty());
    } else {
        let images = body.images.as_deref().unwrap_or_default();
        let malformed = images
            .iter()
            .filter(|image| !validate::is_well_formed_image(image))
            .count();
        if malformed > 0 {
            return Err(RequestFault::MalformedImages { count: malformed });
        }
        for (reference, asset) in body.assets.iter().flatten() {
            validate::asset(reference, asset)?;
        }
    }
    validate::systemone_request(&body)?;
    Ok(body)
}

fn checked_openai(
    mut body: OpenAIDecisionRequest,
    config: &dyn BaseDecisionsConfig,
    support: &Support,
    drop_params: bool,
) -> Result<OpenAIDecisionRequest, RequestFault> {
    if drop_params {
        drop_unsupported_media(&mut body.audio, &mut body.videos, support);
        body.prompt_cache_key = body
            .prompt_cache_key
            .filter(|key| key.chars().count() <= MAX_PROMPT_CACHE_KEY_CHARS);
    } else if body
        .prompt_cache_key
        .as_ref()
        .is_some_and(|key| key.chars().count() > MAX_PROMPT_CACHE_KEY_CHARS)
    {
        return Err(RequestFault::PromptCacheKey {
            max: MAX_PROMPT_CACHE_KEY_CHARS,
        });
    }
    if !config.supports_prompt_cache() {
        body.input = strip_breakpoints(body.input);
    }
    validate::openai_request(&body)?;
    Ok(body)
}

fn strip_breakpoints(
    input: litellm_llms_types::formats::decisions::OpenAIDecisionInput,
) -> litellm_llms_types::formats::decisions::OpenAIDecisionInput {
    use litellm_llms_types::formats::decisions::OpenAIDecisionInput;
    match input {
        OpenAIDecisionInput::Messages(messages) => {
            match without_prompt_cache_breakpoints(&DecisionsIRInput::Messages(messages)) {
                DecisionsIRInput::Messages(messages) => OpenAIDecisionInput::Messages(messages),
                DecisionsIRInput::State { .. } => unreachable!("messages stay messages"),
            }
        }
        OpenAIDecisionInput::Text(_) => input,
    }
}

fn drop_unsupported_media<T>(audio: &mut Vec<T>, videos: &mut Vec<T>, support: &Support) {
    if !support.audio {
        audio.clear();
    }
    if !support.videos {
        videos.clear();
    }
}

fn caller_ir(
    body: DecisionsBody,
    config: &dyn BaseDecisionsConfig,
    caller_drop_params: bool,
) -> DecisionsIRRequest {
    let mut request = match body {
        DecisionsBody::SystemOne(mut body) => {
            let safety_identifier = match body.extra.remove("safety_identifier") {
                Some(Value::String(identifier)) => Some(identifier),
                _ => None,
            };
            DecisionsIRRequest {
                safety_identifier,
                ..systemone_request_to_ir(body)
            }
        }
        DecisionsBody::OpenAi(body) => openai_request_to_ir(body),
    };
    request.drop_params = caller_drop_params;
    if !config.supports_prompt_cache() {
        request.input = without_prompt_cache_breakpoints(&request.input);
    }
    request
}

fn without_malformed_images(
    mut request: DecisionsIRRequest,
    drop_params: bool,
) -> Result<DecisionsIRRequest, RequestFault> {
    let malformed = input_images(&request.input)
        .iter()
        .filter(|image| !validate::is_well_formed_image(image))
        .count();
    if malformed == 0 {
        return Ok(request);
    }
    let well_formed = with_images_where(&request.input, validate::is_well_formed_image);
    if !drop_params || leaves_no_input(&well_formed) {
        return Err(RequestFault::MalformedImages { count: malformed });
    }
    request.input = well_formed;
    Ok(request)
}

pub(crate) fn leaves_no_input(input: &DecisionsIRInput) -> bool {
    matches!(input, DecisionsIRInput::Messages(messages) if messages.is_empty())
}

fn has_developer_or_system_message(input: &DecisionsIRInput) -> bool {
    matches!(input, DecisionsIRInput::Messages(messages)
        if messages.iter().any(|message| message.role != OpenAIDecisionRole::User))
}

fn unsupported_params(
    request: &DecisionsIRRequest,
    config: &dyn BaseDecisionsConfig,
    support: &Support,
) -> Vec<&'static str> {
    let has_box_question = request
        .questions
        .iter()
        .any(|question| matches!(question, DecisionsIRQuestion::Box(_)));
    let refused_image_param = if config.supports_images_in(&request.input) {
        None
    } else {
        image_param(&request.input)
    };
    [
        (
            request.safety_identifier.is_some() && !config.supports_safety_identifier(),
            "safety_identifier",
        ),
        (
            refused_image_param.is_some(),
            refused_image_param.unwrap_or_default(),
        ),
        (
            !request.assets.is_empty() && !config.supports_assets(),
            "assets",
        ),
        (has_box_question && !support.box_questions, "box questions"),
        (!request.audio.is_empty() && !support.audio, "audio"),
        (!request.videos.is_empty() && !support.videos, "videos"),
        (
            has_developer_or_system_message(&request.input)
                && !config.supports_developer_and_system_messages(),
            "developer and system messages",
        ),
        (
            request.prompt_cache_key.is_some() && !config.supports_prompt_cache(),
            "prompt_cache_key",
        ),
        (
            request.prompt_cache_options.is_some() && !config.supports_prompt_cache(),
            "prompt_cache_options",
        ),
        (
            has_json_input(&request.input) && !config.supports_json_input(),
            "input_json",
        ),
    ]
    .into_iter()
    .filter_map(|(refused, name)| refused.then_some(name))
    .collect()
}

pub(crate) fn supported_input(
    input: &DecisionsIRInput,
    config: &dyn BaseDecisionsConfig,
) -> DecisionsIRInput {
    let messages = match input {
        DecisionsIRInput::Messages(messages)
            if !config.supports_developer_and_system_messages() =>
        {
            DecisionsIRInput::Messages(
                messages
                    .iter()
                    .filter(|message| message.role == OpenAIDecisionRole::User)
                    .cloned()
                    .collect(),
            )
        }
        _ => input.clone(),
    };
    let supported = if config.supports_json_input() {
        messages
    } else {
        without_json_input(&messages)
    };
    if config.supports_images_in(&supported) {
        supported
    } else {
        with_images_where(&supported, |_| false)
    }
}

fn provider_ir(
    request: DecisionsIRRequest,
    config: &dyn BaseDecisionsConfig,
    support: &Support,
    drop_params: bool,
    provider: &str,
    model: &str,
) -> Result<DecisionsIRRequest, DecisionsRefusal> {
    let names = unsupported_params(&request, config, support);
    if names.is_empty() {
        return Ok(request);
    }
    if !drop_params {
        return Err(DecisionsRefusal::UnsupportedParams {
            provider: provider.to_owned(),
            model: model.to_owned(),
            names,
        });
    }
    let supported = DecisionsIRRequest {
        input: supported_input(&request.input, config),
        safety_identifier: request
            .safety_identifier
            .filter(|_| config.supports_safety_identifier()),
        prompt_cache_key: request
            .prompt_cache_key
            .filter(|_| config.supports_prompt_cache()),
        prompt_cache_options: request
            .prompt_cache_options
            .filter(|_| config.supports_prompt_cache()),
        assets: if config.supports_assets() {
            request.assets
        } else {
            Default::default()
        },
        questions: request
            .questions
            .into_iter()
            .filter(|question| {
                support.box_questions || !matches!(question, DecisionsIRQuestion::Box(_))
            })
            .collect(),
        ..request
    };
    let nothing_left = |missing| DecisionsRefusal::NothingLeftAfterDrop {
        provider: provider.to_owned(),
        model: model.to_owned(),
        names: names.clone(),
        missing,
    };
    if leaves_no_input(&supported.input) {
        return Err(nothing_left("input to decide on"));
    }
    if supported.questions.is_empty() {
        return Err(nothing_left("questions to answer"));
    }
    Ok(supported)
}
