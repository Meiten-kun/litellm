//! Decisions calls in Rust: the port of `litellm/decisions/call.py`

pub mod types;
pub use litellm_inference::Error;
pub use pricing::{Pricing, PricingIdentity};
pub use provider::DecisionsProvider;

mod handler;
mod images;
mod prepare;
mod pricing;
mod provider;
mod validate;

use std::sync::Arc;

use litellm_host::interceptors::Interceptors;
use litellm_http::media::MediaFetcher;
use litellm_secrets::source::SecretSource;

use crate::types::{DecisionsReply, DecisionsRequest};

#[derive(Clone)]
pub struct DecisionsRoute {
    http: litellm_http::Client,
    media: MediaFetcher,
    secrets: Arc<dyn SecretSource>,
    pricing: Option<Arc<dyn Pricing>>,
}

impl DecisionsRoute {
    pub fn new(
        http: litellm_http::Client,
        media: MediaFetcher,
        secrets: Arc<dyn SecretSource>,
    ) -> Self {
        Self {
            http,
            media,
            secrets,
            pricing: None,
        }
    }

    /// Prices each call that carries a pricing identity
    pub fn with_pricing(self, pricing: Arc<dyn Pricing>) -> Self {
        Self {
            pricing: Some(pricing),
            ..self
        }
    }

    #[tracing::instrument(name = "litellm.route", skip_all, fields(
        route = "decisions",
        model = request.model,
        provider,
        resolved_model,
        stream = false,
        outcome
    ))]
    pub async fn execute(
        &self,
        request: DecisionsRequest,
        interceptors: &impl Interceptors<Error>,
    ) -> Result<DecisionsReply, Error> {
        litellm_inference::diagnostic::unary(async {
            let provider = prepare::provider(&request)?;
            let secrets = self.secrets.resolve(&provider.secret_names()).await?;
            let call = prepare::prepare(request, provider, &*secrets)?;
            litellm_inference::diagnostic::record_provider(&call.model, call.provider_name());
            let call = images::checked(call, &self.media).await?;
            handler::send(&self.http, interceptors, self.pricing.as_deref(), call).await
        })
        .await
    }
}
