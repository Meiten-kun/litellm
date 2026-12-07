use serde::Deserialize;
use serde_json::Value;

/// An image given by URL or data URL, or as a media type and base64 bytes
#[macro_rules_attribute::apply(crate::wire_type)]
#[serde(untagged)]
pub enum DecisionsImage {
    Url(String),
    Base64(DecisionsBase64Media),
}

/// Embedded bytes and their `image/*`, `audio/*` or `video/*` media type
#[macro_rules_attribute::apply(crate::wire_type)]
#[serde(deny_unknown_fields)]
pub struct DecisionsBase64Media {
    pub content_type: String,
    pub base64: String,
}

/// An audio clip or a video, as a data URL or as a media type and base64 bytes
#[macro_rules_attribute::apply(crate::wire_type)]
#[serde(untagged)]
pub enum DecisionsClip {
    DataUrl(String),
    Base64(DecisionsBase64Media),
}

#[macro_rules_attribute::apply(crate::wire_type)]
#[serde(rename_all = "lowercase")]
pub enum DecisionsAssetFormat {
    Png,
    Jpg,
    Jpeg,
}

/// A TypeSafe image keyed by the reference the state names it by
#[macro_rules_attribute::apply(crate::wire_type)]
#[serde(deny_unknown_fields)]
pub struct DecisionsAsset {
    #[serde(rename = "type", default, skip_serializing_if = "Option::is_none")]
    pub kind: Option<DecisionsAssetKind>,
    pub format: DecisionsAssetFormat,
    pub data_base64: String,
}

#[macro_rules_attribute::apply(crate::wire_type)]
#[serde(rename_all = "lowercase")]
pub enum DecisionsAssetKind {
    Image,
}

#[macro_rules_attribute::apply(crate::wire_type)]
pub struct DecisionsBox {
    pub top: f64,
    pub bottom: f64,
    pub left: f64,
    pub right: f64,
    #[serde(flatten)]
    pub extra: serde_json::Map<String, Value>,
}

/// A value the caller may give as text or as any JSON object or array, never a number, a boolean
/// or null
pub fn is_decisions_json(value: &Value) -> bool {
    matches!(value, Value::String(_) | Value::Object(_) | Value::Array(_))
}

/// The text of a value, JSON written the way Python's `json.dumps` writes it
pub fn decisions_text(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        other => String::from_utf8(
            litellm_python_compat::json::dumps_serde(other).expect("JSON values serialize"),
        )
        .expect("json.dumps writes ASCII"),
    }
}

/// Reads `null` as no clips, as Python's `_null_means_no_clips` does
pub(crate) fn null_as_empty<'de, D, T>(deserializer: D) -> Result<Vec<T>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: serde::Deserialize<'de>,
{
    Ok(Option::<Vec<T>>::deserialize(deserializer)?.unwrap_or_default())
}
