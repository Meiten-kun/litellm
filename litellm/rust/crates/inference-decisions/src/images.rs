//! The provider's image rules: media types, count and size, with remote images fetched into data
//! URLs for a provider that takes only inline ones

use std::collections::HashMap;
use std::time::Duration;

use base64::{Engine, engine::general_purpose::STANDARD};
use indexmap::IndexSet;
use litellm_http::media::{DownloadPolicy, MediaFetcher};
use litellm_llms::base_llm::decisions::{
    error::DecisionsRefusal,
    transformation::{
        image_media_type, input_images, remote_image_urls, with_images_where, with_inlined_images,
    },
};
use litellm_llms_types::formats::decisions::DecisionsImage;
use url::Url;

use crate::{
    Error,
    prepare::{PreparedCall, leaves_no_input, refuse},
};

const MAX_DOWNLOAD_BYTES: u64 = 50 * 1024 * 1024;
const DOWNLOAD_TIMEOUT: Duration = Duration::from_secs(15);
const MAX_DOWNLOAD_REDIRECTS: usize = 5;
const BASE64_MARKER: &str = ";base64,";

pub(crate) async fn checked(
    call: PreparedCall,
    fetcher: &MediaFetcher,
) -> Result<PreparedCall, Error> {
    let call = checked_count(checked_types(call)?)?;
    let call = checked_types(inlined(call, fetcher).await?)?;
    checked_sizes(call)
}

fn checked_types(mut call: PreparedCall) -> Result<PreparedCall, Error> {
    let Some(allowed) = call.config.image_media_types() else {
        return Ok(call);
    };
    let unsupported: IndexSet<String> = input_images(&call.request.input)
        .iter()
        .filter_map(image_media_type)
        .filter(|media_type| !allowed.contains(&media_type.as_str()))
        .collect();
    if unsupported.is_empty() {
        return Ok(call);
    }
    let supported = with_images_where(&call.request.input, |image| {
        image_media_type(image).is_none_or(|media_type| allowed.contains(&media_type.as_str()))
    });
    if call.drop_params && !leaves_no_input(&supported) {
        call.request.input = supported;
        return Ok(call);
    }
    let mut allowed = allowed.to_vec();
    allowed.sort_unstable();
    Err(refuse(DecisionsRefusal::ImageTypes {
        provider: call.provider_name().to_owned(),
        allowed,
        got: unsupported.into_iter().collect(),
    }))
}

fn checked_count(call: PreparedCall) -> Result<PreparedCall, Error> {
    let count = input_images(&call.request.input).len();
    match call.config.max_images() {
        Some(max) if count > max => Err(refuse(DecisionsRefusal::TooManyImages {
            provider: call.provider_name().to_owned(),
            max,
            got: count,
        })),
        _ => Ok(call),
    }
}

fn checked_sizes(call: PreparedCall) -> Result<PreparedCall, Error> {
    let sizes: Vec<usize> = input_images(&call.request.input)
        .iter()
        .map(decoded_bytes)
        .collect();
    let largest = sizes.iter().copied().max().unwrap_or_default();
    let total: usize = sizes.iter().sum();
    let provider = call.provider_name().to_owned();
    if let Some(max) = call.config.max_image_bytes()
        && largest > max
    {
        return Err(refuse(DecisionsRefusal::ImageTooLarge {
            provider,
            max,
            got: largest,
        }));
    }
    if let Some(max) = call.config.max_total_image_bytes()
        && total > max
    {
        return Err(refuse(DecisionsRefusal::ImagesTooLarge {
            provider,
            max,
            got: total,
        }));
    }
    Ok(call)
}

fn decoded_bytes(image: &DecisionsImage) -> usize {
    let data = match image {
        DecisionsImage::Base64(media) => media.base64.as_str(),
        DecisionsImage::Url(url) => match url.to_ascii_lowercase().find(BASE64_MARKER) {
            Some(at) => &url[at + BASE64_MARKER.len()..],
            None => return 0,
        },
    };
    data.trim_end_matches('=').len() * 3 / 4
}

async fn inlined(mut call: PreparedCall, fetcher: &MediaFetcher) -> Result<PreparedCall, Error> {
    if !call.config.inlines_remote_images() {
        return Ok(call);
    }
    let urls = remote_image_urls(&call.request.input);
    if urls.is_empty() {
        return Ok(call);
    }
    let fetches = urls.iter().map(|url| data_url(fetcher, url));
    let data_urls: HashMap<String, String> = urls
        .iter()
        .cloned()
        .zip(futures_util::future::try_join_all(fetches).await?)
        .collect();
    call.request.input = with_inlined_images(&call.request.input, &data_urls);
    Ok(call)
}

async fn data_url(fetcher: &MediaFetcher, url: &str) -> Result<String, Error> {
    let unfetchable = || {
        refuse(DecisionsRefusal::ImageFetch {
            url: url.to_owned(),
        })
    };
    let parsed = Url::parse(url).map_err(|_| unfetchable())?;
    let downloaded = fetcher
        .fetch(
            parsed,
            DownloadPolicy {
                timeout: DOWNLOAD_TIMEOUT,
                max_bytes: MAX_DOWNLOAD_BYTES,
                max_redirects: MAX_DOWNLOAD_REDIRECTS,
            },
        )
        .await
        .map_err(|_| unfetchable())?;
    let content_type = image_content_type(url, &downloaded.content_type, &downloaded.bytes)
        .ok_or_else(unfetchable)?;
    Ok(format!(
        "data:{content_type};base64,{}",
        STANDARD.encode(&downloaded.bytes)
    ))
}

/// The server's image type, else the URL's extension, else the bytes' signature
fn image_content_type(url: &str, header: &str, bytes: &[u8]) -> Option<String> {
    if header.starts_with("image/") {
        return Some(header.to_owned());
    }
    let path = Url::parse(url)
        .ok()
        .map(|url| url.path().to_owned())
        .unwrap_or_default();
    mime_guess::from_path(path)
        .first()
        .filter(|mime| mime.type_() == mime_guess::mime::IMAGE)
        .map(|mime| mime.essence_str().to_owned())
        .or_else(|| sniffed_image_type(bytes).map(str::to_owned))
}

fn sniffed_image_type(bytes: &[u8]) -> Option<&'static str> {
    match bytes {
        [0x89, b'P', b'N', b'G', ..] => Some("image/png"),
        [0xFF, 0xD8, 0xFF, ..] => Some("image/jpeg"),
        [b'G', b'I', b'F', b'8', ..] => Some("image/gif"),
        [
            b'R',
            b'I',
            b'F',
            b'F',
            _,
            _,
            _,
            _,
            b'W',
            b'E',
            b'B',
            b'P',
            ..,
        ] => Some("image/webp"),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use litellm_llms_types::formats::decisions::DecisionsBase64Media;
    use rstest::rstest;

    #[rstest]
    #[case::header("https://a/x", "image/png", b"", Some("image/png"))]
    #[case::extension(
        "https://a/x.webp?v=1",
        "application/octet-stream",
        b"",
        Some("image/webp")
    )]
    #[case::signature(
        "https://a/x",
        "application/octet-stream",
        b"\xFF\xD8\xFF\xE0",
        Some("image/jpeg")
    )]
    #[case::not_an_image("https://a/x.txt", "text/plain", b"hello", None)]
    fn a_fetched_image_type_comes_from_header_then_url_then_bytes(
        #[case] url: &str,
        #[case] header: &str,
        #[case] bytes: &[u8],
        #[case] expected: Option<&str>,
    ) {
        assert_eq!(image_content_type(url, header, bytes).as_deref(), expected);
    }

    #[rstest]
    #[case::data_url(DecisionsImage::Url("data:image/png;BASE64,AAAAAA==".to_owned()), 4)]
    #[case::remote(DecisionsImage::Url("https://a/b.png".to_owned()), 0)]
    #[case::media(DecisionsImage::Base64(DecisionsBase64Media { content_type: "image/png".to_owned(), base64: "AAAAAAAA".to_owned() }), 6)]
    fn image_bytes_are_counted_from_the_base64(
        #[case] image: DecisionsImage,
        #[case] bytes: usize,
    ) {
        assert_eq!(decoded_bytes(&image), bytes);
    }
}
