//! The self-hosted Laya and Bespoke decision servers: which models they serve, and the server
//! root and key a call reaches them with

use litellm_env::Lookup;
use url::Url;

use crate::base_llm::decisions::transformation::UnsupportedDecisionsRequest;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OssDecisionProvider {
    Laya,
    Bespoke,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OssDecisionConnection {
    pub api_base: String,
    pub api_key: Option<String>,
}

impl OssDecisionProvider {
    fn name(self) -> &'static str {
        match self {
            Self::Laya => "laya",
            Self::Bespoke => "bespoke",
        }
    }

    fn env_prefix(self) -> &'static str {
        match self {
            Self::Laya => "LAYA",
            Self::Bespoke => "BESPOKE",
        }
    }

    pub fn models(self) -> &'static [&'static str] {
        match self {
            Self::Laya => &["english", "multilingual", "typed-decisions"],
            Self::Bespoke => &["nimble-latest", "nimble", "bespokelabs/Bespoke-Nimble-9B"],
        }
    }
}

pub fn validate_oss_model(
    provider: OssDecisionProvider,
    model: &str,
) -> Result<String, UnsupportedDecisionsRequest> {
    if provider.models().contains(&model) {
        return Ok(model.to_owned());
    }
    Err(refused(format!(
        "{} model must be one of {}",
        provider.name(),
        provider.models().join(", ")
    )))
}

/// The server root (without a trailing `/v1`) and the key to send it. The environment key is
/// sent only to the environment's own server
pub fn oss_connection(
    provider: OssDecisionProvider,
    api_base: Option<&str>,
    api_key: Option<&str>,
    secrets: &dyn Lookup,
) -> Result<OssDecisionConnection, UnsupportedDecisionsRequest> {
    let prefix = provider.env_prefix();
    let env_base = secrets.get(&format!("{prefix}_API_BASE"));
    let base = api_base
        .map(str::to_owned)
        .or_else(|| env_base.clone())
        .filter(|base| !base.is_empty())
        .ok_or_else(|| {
            refused(format!(
                "{} requires api_base or {prefix}_API_BASE pointing to its server",
                provider.name()
            ))
        })?;
    let server = server_root(provider, &base)?;
    let is_env_server = env_base
        .filter(|base| !base.is_empty())
        .and_then(|base| server_root(provider, &base).ok())
        .is_some_and(|env_server| env_server == server);
    let env_key = is_env_server
        .then(|| secrets.get(&format!("{prefix}_API_KEY")))
        .flatten();
    Ok(OssDecisionConnection {
        api_base: server,
        api_key: api_key
            .map(str::to_owned)
            .filter(|key| !key.is_empty())
            .or(env_key)
            .filter(|key| !key.is_empty()),
    })
}

fn refused(reason: String) -> UnsupportedDecisionsRequest {
    UnsupportedDecisionsRequest { reason }
}

fn server_root(
    provider: OssDecisionProvider,
    base: &str,
) -> Result<String, UnsupportedDecisionsRequest> {
    let url = Url::parse(base)
        .ok()
        .filter(|url| matches!(url.scheme(), "http" | "https") && url.has_host())
        .ok_or_else(|| {
            refused(format!(
                "{} api_base must be an HTTP or HTTPS server URL",
                provider.name()
            ))
        })?;
    if !url.username().is_empty()
        || url.password().is_some()
        || url.query().is_some()
        || url.fragment().is_some()
    {
        return Err(refused(format!(
            "{} api_base must not contain credentials, a query, or a fragment",
            provider.name()
        )));
    }
    let root = url.as_str().trim_end_matches('/');
    Ok(root.strip_suffix("/v1").unwrap_or(root).to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    use rstest::rstest;

    fn env(name: &str) -> Option<String> {
        match name {
            "LAYA_API_BASE" => Some("http://laya.internal:8000/v1/".to_owned()),
            "LAYA_API_KEY" => Some("env-key".to_owned()),
            _ => None,
        }
    }

    #[rstest]
    #[case::env_server(None, None, "http://laya.internal:8000", Some("env-key"))]
    #[case::same_server_given(
        Some("http://laya.internal:8000"),
        None,
        "http://laya.internal:8000",
        Some("env-key")
    )]
    #[case::other_server(Some("https://other.example/v1"), None, "https://other.example", None)]
    #[case::own_key(
        Some("https://other.example"),
        Some("mine"),
        "https://other.example",
        Some("mine")
    )]
    fn the_environment_key_goes_only_to_the_environment_server(
        #[case] api_base: Option<&str>,
        #[case] api_key: Option<&str>,
        #[case] server: &str,
        #[case] key: Option<&str>,
    ) {
        let connection =
            oss_connection(OssDecisionProvider::Laya, api_base, api_key, &env).unwrap();

        assert_eq!(connection.api_base, server);
        assert_eq!(connection.api_key.as_deref(), key);
    }

    #[rstest]
    #[case::not_http("ftp://laya.internal")]
    #[case::credentials("http://user:pass@laya.internal")]
    #[case::query("http://laya.internal/?a=1")]
    #[case::fragment("http://laya.internal/#a")]
    #[case::not_a_url("laya.internal")]
    fn an_api_base_that_is_not_a_plain_server_url_is_refused(#[case] api_base: &str) {
        assert!(oss_connection(OssDecisionProvider::Laya, Some(api_base), None, &env).is_err());
    }

    #[rstest]
    fn a_missing_api_base_is_refused() {
        assert!(oss_connection(OssDecisionProvider::Bespoke, None, None, &|_: &str| None).is_err());
    }

    #[rstest]
    #[case::listed(OssDecisionProvider::Bespoke, "nimble", true)]
    #[case::other_providers(OssDecisionProvider::Bespoke, "english", false)]
    fn only_the_providers_own_models_are_accepted(
        #[case] provider: OssDecisionProvider,
        #[case] model: &str,
        #[case] accepted: bool,
    ) {
        assert_eq!(validate_oss_model(provider, model).is_ok(), accepted);
    }
}
