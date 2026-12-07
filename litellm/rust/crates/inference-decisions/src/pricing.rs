//! Pricing a finished Decisions call in Rust, as Python's `completion_cost` prices one: a provider's own figure wins,
//! and otherwise the usage, read the way `decisions_usage` turns it into a `Usage`, is priced over the host's price
//! table on the Decisions channel, so a row's `_decisions` rates are read over its plain ones. A call the route
//! cannot price settles `Deferred`, and the host prices it the old way

use litellm_cost::candidates::{AdjustFacts, CallIdentity, Named, TokenCall};
use litellm_cost::price::Channel;
use litellm_cost::query::{CacheReads, CacheWrites, Modalities, TokenUsage};
use litellm_cost::receipt::Receipt;
use litellm_host::interceptors::{Cost, PricedCost};
use litellm_llms_types::formats::decisions::DecisionsIRUsage;

use crate::prepare::CallerFormat;

/// Prices a finished call over the host's price table, `None` when no row prices it
pub trait Pricing: Send + Sync {
    fn price(&self, call: TokenCall) -> Option<Receipt>;
}

/// The deployment facts Python prices a call with. A host sends none for a call Python prices another way (custom
/// pricing, a pricing provider override), and the route then leaves it `Deferred`
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PricingIdentity {
    /// The router deployment's `model_info.id`, which keys the row the router registered for it
    pub deployment_id: Option<String>,
    pub base_model: Option<String>,
    pub data_residency: Option<String>,
}

/// One finished call to price
pub(crate) struct PricedDecision<'a> {
    pub(crate) provider: &'a str,
    /// The model the route sent
    pub(crate) request_model: &'a str,
    /// The model the logged response names
    pub(crate) response_model: Option<&'a str>,
    pub(crate) identity: &'a PricingIdentity,
    pub(crate) usage: &'a DecisionsIRUsage,
    pub(crate) format: CallerFormat,
}

impl PricedDecision<'_> {
    /// What the call cost, `Deferred` when nothing here prices it
    pub(crate) fn cost(&self, pricing: &dyn Pricing, at: jiff::Timestamp) -> Cost {
        pricing
            .price(self.token_call(at))
            .map_or(Cost::Deferred, |receipt| {
                Cost::Priced(Box::new(PricedCost {
                    receipt,
                    service_tier: None,
                    data_residency: self.identity.data_residency.clone(),
                    output_tokens: None,
                }))
            })
    }

    fn token_call(&self, at: jiff::Timestamp) -> TokenCall {
        let identity = self.identity;
        TokenCall {
            named: Named::Call(CallIdentity {
                provider: self.provider.to_owned(),
                request_model: Some(self.request_model.to_owned()),
                response_model: self.response_model.map(str::to_owned),
                base_model: identity.base_model.clone(),
                deployment_id: identity.deployment_id.clone(),
                ..CallIdentity::default()
            }),
            usage: token_usage(self.usage, self.format),
            requested_model: Some(self.request_model.into()),
            service_tier: None,
            data_residency: identity.data_residency.clone(),
            vertex_location: None,
            at,
            adjust: Some(AdjustFacts {
                provider: Some(self.provider.into()),
                model: None,
                region: None,
            }),
            channel: Channel::Decisions,
        }
    }
}

/// The billed quantities of `usage`, as `billed_usage` reads the `Usage` that `decisions_usage` builds: the input
/// tokens are the prompt with the cache reads and writes in it, and the output tokens are all text. Only the OpenAI
/// shape reports the lifetime of its cache writes: the 30 minute ones bill at the default write rate and the 12 hour
/// ones at their own
pub(crate) fn token_usage(usage: &DecisionsIRUsage, format: CallerFormat) -> TokenUsage {
    let twelve_hours = match (format, &usage.cache_write_tokens_details) {
        (CallerFormat::OpenAi, Some(details)) => details.ttl_12h_tokens,
        _ => 0,
    };
    TokenUsage {
        prompt_tokens: usage.input_tokens,
        input: Modalities {
            text: usage
                .input_tokens
                .saturating_sub(usage.cached_tokens)
                .saturating_sub(usage.cache_write_tokens),
            ..Modalities::default()
        },
        cache_read: CacheReads {
            text: usage.cached_tokens,
            ..CacheReads::default()
        },
        cache_write: CacheWrites {
            default: usage.cache_write_tokens.saturating_sub(twelve_hours),
            one_hour: 0,
            twelve_hours,
        },
        output: Modalities {
            text: usage.output_tokens,
            ..Modalities::default()
        },
        ..TokenUsage::default()
    }
}

#[cfg(test)]
mod tests {
    use litellm_llms_types::formats::decisions::OpenAIDecisionCacheWriteTokensDetails;
    use rstest::rstest;

    use super::*;

    fn usage() -> DecisionsIRUsage {
        DecisionsIRUsage {
            input_tokens: 1000,
            output_tokens: 20,
            cached_tokens: 300,
            cache_write_tokens: 200,
            cache_write_tokens_details: Some(OpenAIDecisionCacheWriteTokensDetails {
                ttl_30m_tokens: 50,
                ttl_12h_tokens: 120,
                extra: Default::default(),
            }),
            reasoning_tokens: 7,
            extra: Default::default(),
        }
    }

    #[rstest]
    #[case::openai_reads_write_lifetimes(CallerFormat::OpenAi, 80, 120)]
    #[case::system_one_reports_none(CallerFormat::SystemOne, 200, 0)]
    fn the_usage_bills_as_python_reads_it(
        #[case] format: CallerFormat,
        #[case] default_writes: u64,
        #[case] twelve_hour_writes: u64,
    ) {
        let billed = token_usage(&usage(), format);

        assert_eq!(billed.prompt_tokens, 1000);
        assert_eq!(billed.input.text, 500);
        assert_eq!(billed.cache_read.text, 300);
        assert_eq!(billed.cache_write.default, default_writes);
        assert_eq!(billed.cache_write.twelve_hours, twelve_hour_writes);
        assert_eq!(billed.output.text, 20);
        assert_eq!(billed.reasoning, 0);
    }

    #[rstest]
    fn reads_and_writes_beyond_the_prompt_leave_no_input() {
        let billed = token_usage(
            &DecisionsIRUsage {
                input_tokens: 100,
                cached_tokens: 90,
                cache_write_tokens: 30,
                ..DecisionsIRUsage::default()
            },
            CallerFormat::SystemOne,
        );

        assert_eq!(billed.input.text, 0);
    }
}
