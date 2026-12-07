use litellm_env::Lookup;

use crate::base_llm::decisions::transformation::{BaseDecisionsConfig, PLACEHOLDER_API_KEY};

pub struct OllamaDecisionsConfig;

pub const OLLAMA_DECISIONS_CONFIG: OllamaDecisionsConfig = OllamaDecisionsConfig;

impl BaseDecisionsConfig for OllamaDecisionsConfig {
    fn api_key_env(&self) -> &'static [&'static str] {
        &["OLLAMA_API_KEY"]
    }

    fn api_base_env(&self) -> &'static [&'static str] {
        &["OLLAMA_API_BASE"]
    }

    fn api_key_required(&self) -> bool {
        false
    }

    fn get_default_api_base(&self, _secrets: &dyn Lookup) -> Option<String> {
        Some("http://localhost:11434".to_owned())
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
            (name == "OLLAMA_API_KEY")
                .then_some(env)
                .flatten()
                .map(str::to_owned)
        };

        assert_eq!(
            OllamaDecisionsConfig
                .resolve_api_key(api_key, &secrets)
                .as_deref(),
            resolved
        );
    }
}
