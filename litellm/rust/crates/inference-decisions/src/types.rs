use std::time::Duration;

use litellm_llms_types::formats::decisions::{
    DecisionsIRUsage, OpenAIDecisionRequest, OpenAIDecisionResponse, SystemOneRequest,
    SystemOneResponse,
};

/// The request as the caller sent it, in one of the two formats
#[derive(Clone, Debug, PartialEq)]
pub enum DecisionsBody {
    SystemOne(SystemOneRequest),
    OpenAi(OpenAIDecisionRequest),
}

impl DecisionsBody {
    pub fn model(&self) -> &str {
        match self {
            Self::SystemOne(request) => &request.model,
            Self::OpenAi(request) => &request.model,
        }
    }
}

/// A deployment's own `model_info` flags, which win over the model catalog
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DeploymentCapabilities {
    pub mode: Option<String>,
    pub supports_box_questions: Option<bool>,
    pub supports_audio_input: Option<bool>,
    pub supports_video_input: Option<bool>,
}

/// What the model catalog says about the deployment's model
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CatalogFacts {
    /// The catalog lists the model with a decisions mode
    pub decisions_mode: Option<bool>,
    pub supports_box_questions: bool,
    pub supports_audio_input: bool,
    pub supports_video_input: bool,
}

/// One Decisions call: the caller's body and the deployment it goes to
#[derive(Clone, Debug, PartialEq)]
pub struct DecisionsRequest {
    pub body: DecisionsBody,
    /// The deployment's model, which may carry its provider as a `provider/` prefix
    pub model: String,
    pub custom_llm_provider: Option<String>,
    pub api_base: Option<String>,
    pub api_key: Option<String>,
    pub extra_headers: Vec<(String, String)>,
    pub timeout: Option<Duration>,
    /// The caller's own `drop_params`, which a LiteLLM proxy hop passes on
    pub caller_drop_params: bool,
    /// `drop_params` from the caller or from the proxy's settings
    pub drop_params: bool,
    pub deployment: DeploymentCapabilities,
    pub catalog: CatalogFacts,
    /// What the call is priced with, `None` for a call Python prices another way
    pub pricing: Option<crate::PricingIdentity>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum DecisionsResponseBody {
    SystemOne(SystemOneResponse),
    OpenAi(OpenAIDecisionResponse),
}

/// The response for the caller and what the call cost and used
#[derive(Clone, Debug, PartialEq)]
pub struct DecisionsReply {
    pub body: DecisionsResponseBody,
    pub custom_llm_provider: &'static str,
    /// The model the call was sent to, after the provider's own naming
    pub model: String,
    /// The model the provider says served the call
    pub response_model: Option<String>,
    pub usage: Option<DecisionsIRUsage>,
    /// What the provider says the call cost, when it says so
    pub provider_cost: Option<f64>,
}
