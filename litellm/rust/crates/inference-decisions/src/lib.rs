//! Decisions calls in Rust: the port of `litellm/decisions/call.py`

pub mod types;
pub use litellm_inference::Error;
pub use provider::DecisionsProvider;

mod handler;
mod images;
mod prepare;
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
            handler::send(&self.http, interceptors, call).await
        })
        .await
    }
}
