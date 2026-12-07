//! The Decisions format's own rules, which Python's pydantic models check when they read a
//! request

use std::collections::HashSet;

use litellm_llms::base_llm::decisions::error::RequestFault;
use litellm_llms_types::formats::decisions::{
    DecisionsAsset, DecisionsBase64Media, DecisionsClip, DecisionsImage, OpenAIDecisionInput,
    OpenAIDecisionQuestion, OpenAIDecisionRequest, OpenAIDecisionRole, SystemOneQuestion,
    SystemOneRequest,
};

const MAX_QUESTIONS: usize = 128;
const MAX_ASSET_REFERENCE_BYTES: usize = 1024;
const MAX_AUDIO: usize = 4;
const MAX_VIDEOS: usize = 2;

pub(crate) fn systemone_request(request: &SystemOneRequest) -> Result<(), RequestFault> {
    if request.questions.is_empty() {
        return Err(RequestFault::NoQuestions);
    }
    for (name, question) in &request.questions {
        systemone_question(name, question)?;
    }
    clips(&request.audio, "audio", "audio", MAX_AUDIO)?;
    clips(&request.videos, "videos", "video", MAX_VIDEOS)
}

pub(crate) fn openai_request(request: &OpenAIDecisionRequest) -> Result<(), RequestFault> {
    if request.questions.is_empty() {
        return Err(RequestFault::NoQuestions);
    }
    if request.questions.len() > MAX_QUESTIONS {
        return Err(RequestFault::TooManyQuestions { max: MAX_QUESTIONS });
    }
    for (index, question) in request.questions.iter().enumerate() {
        openai_question(index, question)?;
    }
    if let OpenAIDecisionInput::Messages(messages) = &request.input
        && let Some(message) = messages
            .iter()
            .find(|message| !message.has_only_text_where_required())
    {
        return Err(RequestFault::TextOnlyRole {
            role: role_name(message.role),
        });
    }
    clips(&request.audio, "audio", "audio", MAX_AUDIO)?;
    clips(&request.videos, "videos", "video", MAX_VIDEOS)
}

fn role_name(role: OpenAIDecisionRole) -> &'static str {
    match role {
        OpenAIDecisionRole::User => "user",
        OpenAIDecisionRole::Developer => "developer",
        OpenAIDecisionRole::System => "system",
    }
}

/// A data URL of an image, an `http(s)` URL, or a media type with base64 bytes
pub(crate) fn is_well_formed_image(image: &DecisionsImage) -> bool {
    match image {
        DecisionsImage::Url(url) => is_image_data_url(url) || is_http_url(url),
        DecisionsImage::Base64(media) => is_base64_media(media, "image"),
    }
}

pub(crate) fn asset(reference: &str, asset: &DecisionsAsset) -> Result<(), RequestFault> {
    if reference.trim().is_empty() || reference.len() > MAX_ASSET_REFERENCE_BYTES {
        return Err(RequestFault::AssetReference {
            max: MAX_ASSET_REFERENCE_BYTES,
        });
    }
    if !is_padded_base64(&asset.data_base64, false) {
        return Err(RequestFault::AssetData {
            reference: reference.to_owned(),
        });
    }
    Ok(())
}

/// An RFC 9110 token name and a visible-ASCII value, the value's surrounding spaces and tabs
/// trimmed
pub(crate) fn header(name: &str, value: &str) -> Option<(String, String)> {
    let is_token_char =
        |char: char| char.is_ascii_alphanumeric() || "!#$%&'*+-.^_`|~".contains(char);
    let is_value_char = |char: char| char == '\t' || (' '..='~').contains(&char);
    (!name.is_empty() && name.chars().all(is_token_char) && value.chars().all(is_value_char))
        .then(|| (name.to_owned(), value.trim_matches([' ', '\t']).to_owned()))
}

fn systemone_question(name: &str, question: &SystemOneQuestion) -> Result<(), RequestFault> {
    if name.is_empty() {
        return Err(RequestFault::EmptyQuestionName);
    }
    match question {
        SystemOneQuestion::Noul(question)
            if question.instructions.is_none() && question.criteria.is_none() =>
        {
            Err(RequestFault::NoulWithoutInstructions {
                name: name.to_owned(),
            })
        }
        SystemOneQuestion::Choice(question) => {
            option_count(name, "criteria", question.criteria.len(), 1, 255)
        }
        SystemOneQuestion::Score(question) => {
            option_count(name, "criteria", question.criteria.len(), 1, 10)
        }
        SystemOneQuestion::Noul(_) | SystemOneQuestion::Box(_) => Ok(()),
    }
}

fn openai_question(index: usize, question: &OpenAIDecisionQuestion) -> Result<(), RequestFault> {
    let name = index.to_string();
    match question {
        OpenAIDecisionQuestion::Choice(question) => {
            option_count(&name, "choices", question.choices.len(), 2, 255)?;
            let keys: HashSet<&str> = question
                .choices
                .iter()
                .map(|option| option.value.systemone_key())
                .collect();
            if keys.len() != question.choices.len() {
                return Err(RequestFault::DuplicateChoice { name });
            }
            Ok(())
        }
        OpenAIDecisionQuestion::Score(question) => {
            option_count(&name, "levels", question.levels.len(), 2, 10)
        }
        OpenAIDecisionQuestion::Predicate(_) | OpenAIDecisionQuestion::Box(_) => Ok(()),
    }
}

fn option_count(
    name: &str,
    field: &'static str,
    got: usize,
    min: usize,
    max: usize,
) -> Result<(), RequestFault> {
    if (min..=max).contains(&got) {
        return Ok(());
    }
    Err(RequestFault::OptionCount {
        name: name.to_owned(),
        field,
        min,
        max,
        got,
    })
}

fn clips(
    clips: &[DecisionsClip],
    field: &'static str,
    kind: &'static str,
    max: usize,
) -> Result<(), RequestFault> {
    if clips.len() > max {
        return Err(RequestFault::TooManyClips { field, max });
    }
    let well_formed = |clip: &DecisionsClip| match clip {
        DecisionsClip::DataUrl(url) => is_clip_data_url(url, kind),
        DecisionsClip::Base64(media) => is_base64_media(media, kind),
    };
    if clips.iter().all(well_formed) {
        return Ok(());
    }
    Err(RequestFault::Clip { field, kind })
}

fn is_media_type_of(content_type: &str, kind: &str) -> bool {
    content_type
        .strip_prefix(kind)
        .and_then(|rest| rest.strip_prefix('/'))
        .is_some_and(|subtype| !subtype.is_empty() && !subtype.contains(char::is_whitespace))
}

fn is_base64_media(media: &DecisionsBase64Media, kind: &str) -> bool {
    is_media_type_of(&media.content_type, kind) && !media.base64.is_empty()
}

fn is_http_url(url: &str) -> bool {
    let lower = url.get(..8).unwrap_or(url).to_ascii_lowercase();
    let rest = if lower.starts_with("https://") {
        &url[8..]
    } else if lower.starts_with("http://") {
        &url[7..]
    } else {
        return false;
    };
    !rest.is_empty() && !rest.contains(char::is_whitespace)
}

fn is_image_data_url(url: &str) -> bool {
    let Some(prefix) = url.get(..11) else {
        return false;
    };
    if !prefix.eq_ignore_ascii_case("data:image/") {
        return false;
    }
    let Some(marker) = url.to_ascii_lowercase().find(";base64,") else {
        return false;
    };
    let (media, data) = (&url[11..marker], &url[marker + 8..]);
    let mut parts = media.split(';');
    let is_param = |part: &str| {
        !part.is_empty() && !part.contains(|char: char| char == ',' || char.is_whitespace())
    };
    parts.next().is_some_and(is_param) && parts.all(is_param) && is_padded_base64(data, true)
}

fn is_clip_data_url(url: &str, kind: &str) -> bool {
    let Some(rest) = url
        .strip_prefix("data:")
        .and_then(|rest| rest.strip_prefix(kind))
        .and_then(|rest| rest.strip_prefix('/'))
    else {
        return false;
    };
    let Some((subtype, data)) = rest.split_once(";base64,") else {
        return false;
    };
    !subtype.is_empty()
        && !subtype.contains(|char: char| char == ';' || char == ',' || char.is_whitespace())
        && !data.is_empty()
}

fn is_padded_base64(data: &str, url_safe: bool) -> bool {
    let body = data.trim_end_matches('=');
    let padding = data.len() - body.len();
    let is_alphabet = |char: char| {
        char.is_ascii_alphanumeric()
            || matches!(char, '+' | '/')
            || (url_safe && matches!(char, '_' | '-'))
    };
    !body.is_empty() && padding <= 2 && body.chars().all(is_alphabet)
}

#[cfg(test)]
mod tests {
    use super::*;

    use rstest::rstest;
    use serde_json::{Value, json};

    #[rstest]
    #[case::data_url("data:image/png;base64,AAAA", true)]
    #[case::data_url_any_case("DATA:IMAGE/PNG;charset=x;BASE64,AA-_==", true)]
    #[case::https("https://example.com/a.png", true)]
    #[case::http_upper("HTTP://example.com/a.png", true)]
    #[case::ftp("ftp://example.com/a.png", false)]
    #[case::not_an_image("data:text/plain;base64,AAAA", false)]
    #[case::no_data("data:image/png;base64,", false)]
    #[case::space_in_url("https://example.com/a b.png", false)]
    fn an_image_url_is_a_data_url_or_http(#[case] url: &str, #[case] well_formed: bool) {
        assert_eq!(
            is_well_formed_image(&DecisionsImage::Url(url.to_owned())),
            well_formed
        );
    }

    fn systemone(body: Value) -> SystemOneRequest {
        serde_json::from_value(body).unwrap()
    }

    #[rstest]
    #[case::no_questions(json!({}), RequestFault::NoQuestions)]
    #[case::noul_without_instructions(
        json!({"q": {"type": "noul"}}),
        RequestFault::NoulWithoutInstructions { name: "q".to_owned() }
    )]
    #[case::too_many_levels(
        json!({"q": {"type": "score", "criteria": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]}}),
        RequestFault::OptionCount { name: "q".to_owned(), field: "criteria", min: 1, max: 10, got: 11 }
    )]
    #[case::empty_name(json!({"": {"type": "box", "instructions": "x"}}), RequestFault::EmptyQuestionName)]
    fn a_system_one_question_must_be_answerable(
        #[case] questions: Value,
        #[case] fault: RequestFault,
    ) {
        let request = systemone(json!({"model": "m", "state": "s", "questions": questions}));

        assert_eq!(systemone_request(&request), Err(fault));
    }

    #[rstest]
    #[case::too_many(json!(["data:audio/wav;base64,A", "data:audio/wav;base64,A", "data:audio/wav;base64,A", "data:audio/wav;base64,A", "data:audio/wav;base64,A"]), false)]
    #[case::video_as_audio(json!(["data:video/mp4;base64,A"]), false)]
    #[case::wrong_media_type(json!([{"content_type": "video/mp4", "base64": "A"}]), false)]
    #[case::well_formed(json!(["data:audio/wav;base64,A", {"content_type": "audio/mpeg", "base64": "A"}]), true)]
    fn audio_clips_must_be_audio(#[case] audio: Value, #[case] accepted: bool) {
        let request = systemone(json!({
            "model": "m",
            "state": "s",
            "questions": {"q": {"type": "box", "instructions": "x"}},
            "audio": audio,
        }));

        assert_eq!(systemone_request(&request).is_ok(), accepted);
    }

    fn openai(questions: Value, input: Value) -> OpenAIDecisionRequest {
        serde_json::from_value(json!({"model": "m", "input": input, "questions": questions}))
            .unwrap()
    }

    #[rstest]
    #[case::one_choice(json!([{"type": "choice", "instructions": "?", "choices": [{"value": "a"}]}]), false)]
    #[case::bool_and_text_clash(json!([{"type": "choice", "instructions": "?", "choices": [{"value": true}, {"value": "true"}]}]), false)]
    #[case::two_choices(json!([{"type": "choice", "instructions": "?", "choices": [{"value": true}, {"value": "maybe"}]}]), true)]
    #[case::one_level(json!([{"type": "score", "instructions": "?", "levels": [{"label": "a"}]}]), false)]
    #[case::none(json!([]), false)]
    fn openai_questions_follow_the_format(#[case] questions: Value, #[case] accepted: bool) {
        assert_eq!(
            openai_request(&openai(questions, json!("x"))).is_ok(),
            accepted
        );
    }

    #[rstest]
    fn a_system_message_with_an_image_is_refused() {
        let request = openai(
            json!([{"type": "predicate", "instructions": "?"}]),
            json!([{"role": "system", "content": [{"type": "input_image", "image_url": "https://a/b.png"}]}]),
        );

        assert_eq!(
            openai_request(&request),
            Err(RequestFault::TextOnlyRole { role: "system" })
        );
    }

    #[rstest]
    #[case::trimmed("x-trace", " 1\t", Some(("x-trace", "1")))]
    #[case::space_in_name("x trace", "1", None)]
    #[case::newline_in_value("x-trace", "1\n2", None)]
    fn a_header_needs_a_token_name_and_a_visible_value(
        #[case] name: &str,
        #[case] value: &str,
        #[case] kept: Option<(&str, &str)>,
    ) {
        assert_eq!(
            header(name, value),
            kept.map(|(name, value)| (name.to_owned(), value.to_owned()))
        );
    }

    #[rstest]
    #[case::well_formed("photo", "AAAA", true)]
    #[case::blank_reference(" ", "AAAA", false)]
    #[case::data_url("photo", "data:image/png;base64,AAAA", false)]
    fn an_asset_needs_a_reference_and_bare_base64(
        #[case] reference: &str,
        #[case] data: &str,
        #[case] accepted: bool,
    ) {
        let asset: DecisionsAsset =
            serde_json::from_value(json!({"format": "png", "data_base64": data})).unwrap();

        assert_eq!(super::asset(reference, &asset).is_ok(), accepted);
    }
}
