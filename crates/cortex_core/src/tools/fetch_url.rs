use super::{Tool, ToolContext};
use serde_json::Value;
use std::io::Read;
use std::net::{IpAddr, SocketAddr, ToSocketAddrs};
use std::time::Duration;

const MAX_OUTPUT_CHARS: usize = 4500;
const MAX_RESPONSE_BYTES: usize = 2 * 1024 * 1024;
const TRUNCATION_MARKER: &str = "\n[trunchiat]";

pub struct FetchUrlTool;

impl Tool for FetchUrlTool {
    fn name(&self) -> &'static str {
        "fetch_url"
    }

    fn description(&self) -> &'static str {
        "Citește o pagină web publică și returnează conținutul ca text curat."
    }

    fn parameters_schema(&self) -> &'static str {
        r#"{"url": "string"}"#
    }

    fn execute(&self, _ctx: &ToolContext, args: &Value) -> Result<String, String> {
        let url = args
            .get("url")
            .and_then(Value::as_str)
            .ok_or_else(|| "EROARE: Parametrul obligatoriu 'url' lipsește.".to_string())?;
        let normalized_url = normalize_github_url(url);
        let url = validate_url(&normalized_url).map_err(|error| format!("EROARE: {error}"))?;

        std::thread::spawn(move || fetch_page(url))
            .join()
            .map_err(|_| "EROARE: Firul de descărcare a paginii web a eșuat.".to_string())?
    }
}

fn normalize_github_url(url: &str) -> String {
    let Some(path) = url.strip_prefix("https://github.com/") else {
        return url.to_string();
    };

    let mut segments = path.splitn(4, '/');
    let (Some(user), Some(repo), Some("blob"), Some(rest)) = (
        segments.next(),
        segments.next(),
        segments.next(),
        segments.next(),
    ) else {
        return url.to_string();
    };
    if user.is_empty() || repo.is_empty() || rest.is_empty() {
        return url.to_string();
    }

    format!("https://raw.githubusercontent.com/{user}/{repo}/{rest}")
}

fn validate_url(raw: &str) -> Result<reqwest::Url, String> {
    let raw = raw.trim();
    if !(raw.starts_with("http://") || raw.starts_with("https://")) {
        return Err("URL-ul trebuie să înceapă cu http:// sau https://.".to_string());
    }

    let url = reqwest::Url::parse(raw).map_err(|error| format!("URL invalid: {error}"))?;
    let host = url
        .host_str()
        .ok_or_else(|| "URL-ul nu conține un host.".to_string())?
        .trim_end_matches('.')
        .to_ascii_lowercase();
    let host = host
        .strip_prefix('[')
        .and_then(|host| host.strip_suffix(']'))
        .unwrap_or(&host);

    if host == "localhost"
        || host.ends_with(".localhost")
        || host.ends_with(".local")
        || host == "home.arpa"
        || host.ends_with(".home.arpa")
    {
        return Err("Hosturile locale nu sunt permise.".to_string());
    }

    if let Ok(ip) = host.parse::<IpAddr>() {
        if is_local_ip(ip) {
            return Err("Adresele IP locale sau rezervate nu sunt permise.".to_string());
        }
    }

    if !url.username().is_empty() || url.password().is_some() {
        return Err("URL-urile cu credențiale nu sunt permise.".to_string());
    }

    Ok(url)
}

fn is_local_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(ip) => {
            let octets = ip.octets();
            ip.is_private()
                || ip.is_loopback()
                || ip.is_link_local()
                || ip.is_unspecified()
                || ip.is_broadcast()
                || ip.is_multicast()
                || octets[0] == 0
                || (octets[0] == 100 && (64..=127).contains(&octets[1]))
                || (octets[0] == 192 && octets[1] == 0 && octets[2] == 0)
                || (octets[0] == 192 && octets[1] == 0 && octets[2] == 2)
                || (octets[0] == 198 && (18..=19).contains(&octets[1]))
                || (octets[0] == 198 && octets[1] == 51 && octets[2] == 100)
                || (octets[0] == 203 && octets[1] == 0 && octets[2] == 113)
                || octets[0] >= 240
        }
        IpAddr::V6(ip) => {
            let segments = ip.segments();
            ip.is_loopback()
                || ip.is_unspecified()
                || ip.is_multicast()
                || ip.is_unique_local()
                || ip.is_unicast_link_local()
                || (segments[0] & 0xffc0) == 0xfec0
                || ip
                    .to_ipv4_mapped()
                    .is_some_and(|mapped| is_local_ip(IpAddr::V4(mapped)))
        }
    }
}

fn resolve_public_host(url: &reqwest::Url) -> Result<Option<(String, Vec<SocketAddr>)>, String> {
    let host = url
        .host_str()
        .ok_or_else(|| "URL-ul nu conține un host.".to_string())?;
    let host = host
        .strip_prefix('[')
        .and_then(|host| host.strip_suffix(']'))
        .unwrap_or(host);
    if host.parse::<IpAddr>().is_ok() {
        return Ok(None);
    }

    let port = url
        .port_or_known_default()
        .ok_or_else(|| "URL-ul nu conține un port HTTP valid.".to_string())?;
    let addresses: Vec<SocketAddr> = (host, port)
        .to_socket_addrs()
        .map_err(|error| format!("Nu pot rezolva hostul URL-ului: {error}"))?
        .collect();
    if addresses.is_empty() {
        return Err("Hostul URL-ului nu are adrese IP.".to_string());
    }
    if addresses.iter().any(|address| is_local_ip(address.ip())) {
        return Err("Hostul URL-ului rezolvă la o adresă IP locală sau rezervată.".to_string());
    }

    Ok(Some((host.to_string(), addresses)))
}

fn fetch_page(url: reqwest::Url) -> Result<String, String> {
    let resolved_host = resolve_public_host(&url).map_err(|error| format!("EROARE: {error}"))?;
    let mut client_builder = reqwest::blocking::Client::builder()
        .timeout(Duration::from_secs(12))
        .user_agent("Cortex/0.1 (web page text reader)")
        .redirect(reqwest::redirect::Policy::none());
    if let Some((host, addresses)) = resolved_host {
        client_builder = client_builder.resolve_to_addrs(&host, &addresses);
    }
    let client = client_builder
        .build()
        .map_err(|error| format!("EROARE: Nu pot inițializa clientul HTTP: {error}"))?;

    let response = client
        .get(url)
        .send()
        .map_err(|error| format!("EROARE: Cererea HTTP a eșuat: {error}"))?;
    let status = response.status();
    if !status.is_success() {
        return Err(format!("EROARE: Pagina a răspuns cu status HTTP {status}."));
    }

    let is_html = response
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .map(|value| {
            let content_type = value.to_ascii_lowercase();
            content_type.contains("text/html") || content_type.contains("application/xhtml+xml")
        })
        .unwrap_or(false);

    let mut body = Vec::new();
    response
        .take((MAX_RESPONSE_BYTES + 1) as u64)
        .read_to_end(&mut body)
        .map_err(|error| format!("EROARE: Nu pot citi răspunsul HTTP: {error}"))?;
    if body.len() > MAX_RESPONSE_BYTES {
        return Err(format!(
            "EROARE: Răspunsul depășește limita de {} bytes.",
            MAX_RESPONSE_BYTES
        ));
    }

    let text = if is_html {
        html2text::from_read(body.as_slice(), 100)
            .map_err(|error| format!("EROARE: Nu pot converti HTML-ul în text: {error}"))?
    } else {
        String::from_utf8_lossy(&body).into_owned()
    };

    Ok(truncate_text(&text))
}

fn truncate_text(text: &str) -> String {
    let char_count = text.chars().count();
    if char_count <= MAX_OUTPUT_CHARS {
        return text.to_string();
    }

    let content_limit = MAX_OUTPUT_CHARS - TRUNCATION_MARKER.chars().count();
    let mut truncated: String = text.chars().take(content_limit).collect();
    truncated.push_str(TRUNCATION_MARKER);
    truncated
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_github_blob_urls_only() {
        assert_eq!(
            normalize_github_url(
                "https://github.com/minghir/cortex/blob/main/crates/cortex_core/src/lib.rs"
            ),
            "https://raw.githubusercontent.com/minghir/cortex/main/crates/cortex_core/src/lib.rs"
        );
        let ordinary = "https://docs.rs/egui/latest/egui/";
        assert_eq!(normalize_github_url(ordinary), ordinary);
    }

    #[test]
    fn rejects_local_and_non_http_urls() {
        for url in [
            "file:///etc/passwd",
            "http://localhost/",
            "https://127.0.0.1/",
            "http://192.168.1.1/",
            "http://[::1]/",
        ] {
            assert!(validate_url(url).is_err(), "accepted {url}");
        }
        assert!(validate_url("https://docs.rs/").is_ok());
    }

    #[test]
    fn truncates_output_within_character_limit() {
        let output = truncate_text(&"a".repeat(MAX_OUTPUT_CHARS + 100));
        assert!(output.chars().count() <= MAX_OUTPUT_CHARS);
        assert!(output.ends_with("[trunchiat]"));
    }
}
