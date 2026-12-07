use indexmap::IndexMap;
use serde_json::{Map, Value};

use super::media::{DecisionsAsset, DecisionsBox, DecisionsClip, DecisionsImage, null_as_empty};

/// The two keys a noul question's criteria may describe
#[macro_rules_attribute::apply(crate::wire_type)]
#[derive(Copy, Eq, Hash)]
#[serde(rename_all = "lowercase")]
pub enum NoulCriterion {
    True,
    False,
}

pub type NoulCriteria = IndexMap<NoulCriterion, Option<Value>>;

#[macro_rules_attribute::apply(crate::wire_type)]
pub struct NoulQuestion {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub instructions: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub criteria: Option<NoulCriteria>,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

#[macro_rules_attribute::apply(crate::wire_type)]
pub struct ChoiceQuestion {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub instructions: Option<Value>,
    pub criteria: IndexMap<String, Option<Value>>,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

#[macro_rules_attribute::apply(crate::wire_type)]
pub struct ScoreQuestion {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub instructions: Option<Value>,
    pub criteria: Vec<Value>,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

#[macro_rules_attribute::apply(crate::wire_type)]
pub struct BoxQuestion {
    pub instructions: Value,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

#[macro_rules_attribute::apply(crate::wire_type)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum SystemOneQuestion {
    Noul(NoulQuestion),
    Choice(ChoiceQuestion),
    Score(ScoreQuestion),
    Box(BoxQuestion),
}

/// A System One request, as callers send it to `/v1/systemone` and as providers receive it
#[macro_rules_attribute::apply(crate::wire_type)]
pub struct SystemOneRequest {
    pub model: String,
    pub state: Value,
    #[serde(
        default,
        deserialize_with = "null_as_empty",
        skip_serializing_if = "Vec::is_empty"
    )]
    pub audio: Vec<DecisionsClip>,
    #[serde(
        default,
        deserialize_with = "null_as_empty",
        skip_serializing_if = "Vec::is_empty"
    )]
    pub videos: Vec<DecisionsClip>,
    pub questions: IndexMap<String, SystemOneQuestion>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub images: Option<Vec<DecisionsImage>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub assets: Option<IndexMap<String, DecisionsAsset>>,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

#[macro_rules_attribute::apply(crate::wire_type)]
pub struct NoulAnswer {
    pub noul: f64,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

#[macro_rules_attribute::apply(crate::wire_type)]
pub struct ChoiceAnswer {
    pub choice: String,
    #[serde(default)]
    pub confidence: Option<f64>,
    pub probabilities: IndexMap<String, f64>,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

#[macro_rules_attribute::apply(crate::wire_type)]
pub struct ScoreAnswer {
    pub score: f64,
    #[serde(default)]
    pub confidence: Option<f64>,
    pub legend: IndexMap<String, Value>,
    pub probabilities: IndexMap<String, f64>,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

#[macro_rules_attribute::apply(crate::wire_type)]
pub struct BoxAnswer {
    #[serde(rename = "box")]
    pub region: DecisionsBox,
    /// Required, though it may be null, as in Python's `BoxAnswer`
    #[serde(deserialize_with = "Option::deserialize")]
    pub confidence: Option<f64>,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

#[macro_rules_attribute::apply(crate::wire_type)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum SystemOneAnswer {
    Noul(NoulAnswer),
    Choice(ChoiceAnswer),
    Score(ScoreAnswer),
    Box(BoxAnswer),
}

/// Token counts. The cache counts are read from providers but never written to callers
#[macro_rules_attribute::apply(crate::wire_type)]
#[derive(Default)]
pub struct DecisionsUsage {
    #[serde(default)]
    pub input_tokens: u64,
    #[serde(default)]
    pub output_tokens: u64,
    #[serde(default, skip_serializing)]
    pub cached_tokens: u64,
    #[serde(default, skip_serializing)]
    pub cache_write_tokens: u64,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

/// A System One response: one answer per question name, a refused question left out
#[macro_rules_attribute::apply(crate::wire_type)]
pub struct SystemOneResponse {
    #[serde(default)]
    pub model: Option<String>,
    pub answers: IndexMap<String, SystemOneAnswer>,
    #[serde(default)]
    pub usage: Option<DecisionsUsage>,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

#[cfg(test)]
mod tests {
    use super::*;

    use rstest::rstest;
    use serde_json::json;

    #[rstest]
    #[case::noul(json!({"type": "noul", "instructions": "Is it spam?", "criteria": {"true": "ads", "false": null}, "weight": 2}))]
    #[case::choice(json!({"type": "choice", "instructions": {"ask": "which"}, "criteria": {"a": null, "b": "the b one"}}))]
    #[case::score(json!({"type": "score", "criteria": ["low", {"level": "high"}]}))]
    #[case::box_question(json!({"type": "box", "instructions": "the mug in `photo`"}))]
    fn a_question_reads_and_writes_back_unchanged(#[case] question: Value) {
        let read: SystemOneQuestion = serde_json::from_value(question.clone()).unwrap();

        assert_eq!(serde_json::to_value(read).unwrap(), question);
    }

    #[rstest]
    fn a_noul_criterion_other_than_true_or_false_is_refused() {
        let read = serde_json::from_value::<SystemOneQuestion>(
            json!({"type": "noul", "criteria": {"maybe": "x"}}),
        );

        assert!(read.is_err());
    }

    #[rstest]
    #[case::missing(json!({"model": "m", "state": "s", "questions": {}}))]
    #[case::null(json!({"model": "m", "state": "s", "questions": {}, "audio": null, "videos": null}))]
    fn null_or_missing_clips_mean_none(#[case] request: Value) {
        let read: SystemOneRequest = serde_json::from_value(request).unwrap();

        assert!(read.audio.is_empty() && read.videos.is_empty());
    }

    #[rstest]
    fn a_request_writes_its_keys_in_python_order() {
        let request: SystemOneRequest = serde_json::from_value(json!({
            "assets": {"photo": {"format": "png", "data_base64": "AAAA"}},
            "images": ["https://example.com/a.png"],
            "questions": {"spam": {"type": "noul", "instructions": "Spam?"}},
            "videos": ["data:video/mp4;base64,AAAA"],
            "audio": [{"content_type": "audio/wav", "base64": "AAAA"}],
            "state": "hello",
            "model": "m",
        }))
        .unwrap();

        let keys: Vec<String> = serde_json::to_value(request)
            .unwrap()
            .as_object()
            .unwrap()
            .keys()
            .cloned()
            .collect();

        assert_eq!(
            keys,
            [
                "model",
                "state",
                "audio",
                "videos",
                "questions",
                "images",
                "assets"
            ]
        );
    }

    #[rstest]
    fn a_response_writes_what_python_writes() {
        let response: SystemOneResponse = serde_json::from_value(json!({
            "x": 1,
            "answers": {
                "a": {"type": "choice", "choice": "b", "probabilities": {"b": 1.0}, "z": 2},
                "s": {"type": "score", "score": 1, "legend": {"0": "x"}, "probabilities": {"0": 1}},
            },
            "usage": {"input_tokens": 1, "cached_tokens": 3, "cost": 0.1},
        }))
        .unwrap();

        assert_eq!(
            serde_json::to_string(&response).unwrap(),
            r#"{"model":null,"answers":{"a":{"type":"choice","choice":"b","confidence":null,"probabilities":{"b":1.0},"z":2},"s":{"type":"score","score":1.0,"confidence":null,"legend":{"0":"x"},"probabilities":{"0":1.0}}},"usage":{"input_tokens":1,"output_tokens":0,"cost":0.1},"x":1}"#
        );
    }

    #[rstest]
    #[case::missing(json!({"type": "box", "box": {"top": 0, "bottom": 1, "left": 0, "right": 1}}), false)]
    #[case::null(json!({"type": "box", "box": {"top": 0, "bottom": 1, "left": 0, "right": 1}, "confidence": null}), true)]
    fn a_box_answer_needs_its_confidence_key(#[case] answer: Value, #[case] reads: bool) {
        assert_eq!(
            serde_json::from_value::<SystemOneAnswer>(answer).is_ok(),
            reads
        );
    }
}
