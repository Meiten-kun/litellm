use indexmap::IndexMap;
use serde_json::{Map, Value};

use litellm_env::Lookup;
use litellm_llms_types::formats::decisions::{ChoiceQuestion, SystemOneQuestion};

use crate::base_llm::decisions::transformation::{BaseDecisionsConfig, PLACEHOLDER_API_KEY};

pub struct HostedVllmDecisionsConfig;

pub const HOSTED_VLLM_DECISIONS_CONFIG: HostedVllmDecisionsConfig = HostedVllmDecisionsConfig;

impl BaseDecisionsConfig for HostedVllmDecisionsConfig {
    fn api_key_env(&self) -> &'static [&'static str] {
        &["HOSTED_VLLM_API_KEY"]
    }

    fn api_base_env(&self) -> &'static [&'static str] {
        &["HOSTED_VLLM_API_BASE"]
    }

    fn api_key_required(&self) -> bool {
        false
    }

    fn supports_images(&self) -> bool {
        true
    }

    fn inlines_remote_images(&self) -> bool {
        true
    }

    fn health_check_questions(&self) -> IndexMap<String, SystemOneQuestion> {
        IndexMap::from([(
            "reachable".to_owned(),
            SystemOneQuestion::Choice(ChoiceQuestion {
                instructions: Some(Value::String("Is the service reachable?".to_owned())),
                criteria: IndexMap::from([("yes".to_owned(), None), ("no".to_owned(), None)]),
                extra: Map::new(),
            }),
        )])
    }

    fn resolve_api_key(&self, api_key: Option<&str>, secrets: &dyn Lookup) -> Option<String> {
        api_key
            .filter(|key| !key.is_empty())
            .map(str::to_owned)
            .or_else(|| {
                self.api_key_env()
                    .iter()
                    .find_map(|name| secrets.get(name).filter(|value| !value.is_empty()))
            })
            .filter(|key| key != PLACEHOLDER_API_KEY)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use rstest::rstest;

    #[rstest]
    #[case::given(Some("key"), None, Some("key"))]
    #[case::placeholder_given(Some(PLACEHOLDER_API_KEY), None, None)]
    #[case::placeholder_in_env(None, Some(PLACEHOLDER_API_KEY), None)]
    #[case::env(None, Some("env"), Some("env"))]
    fn the_placeholder_key_means_no_key(
        #[case] api_key: Option<&str>,
        #[case] env: Option<&'static str>,
        #[case] resolved: Option<&str>,
    ) {
        let secrets = |name: &str| {
            (name == "HOSTED_VLLM_API_KEY")
                .then_some(env)
                .flatten()
                .map(str::to_owned)
        };

        assert_eq!(
            HostedVllmDecisionsConfig
                .resolve_api_key(api_key, &secrets)
                .as_deref(),
            resolved
        );
    }
}
