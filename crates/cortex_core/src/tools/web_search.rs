use super::{Tool, ToolContext};
use serde_json::Value;
use std::time::Duration;

#[derive(Debug, Clone)]
pub struct SearchResult {
    pub title: String,
    pub url: String,
    pub snippet: String,
}

/// Interfață comună pentru orice motor de căutare (DuckDuckGo, SearXNG, Tavily, Brave etc.).
pub trait SearchProvider: Send + Sync {
    fn search(&self, query: &str, limit: usize) -> Result<Vec<SearchResult>, String>;
}

/// Implementare implicită folosind DuckDuckGo HTML (fără API key).
pub struct DuckDuckGoProvider;

impl SearchProvider for DuckDuckGoProvider {
    fn search(&self, query: &str, limit: usize) -> Result<Vec<SearchResult>, String> {
        let query = query.to_string();

        // Izolăm reqwest::blocking într-un thread OS separat ca să nu intre în conflict cu Tokio
        std::thread::spawn(move || {
            let client = reqwest::blocking::Client::builder()
                .timeout(Duration::from_secs(12))
                .user_agent(
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 \
                     (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
                )
                .build()
                .map_err(|e| format!("Nu pot inițializa clientul HTTP: {}", e))?;

            let resp = client
                .post("https://html.duckduckgo.com/html/")
                .form(&[("q", query.as_str())])
                .send()
                .map_err(|e| format!("Eroare HTTP către DuckDuckGo: {}", e))?;

            if !resp.status().is_success() {
                return Err(format!("DuckDuckGo a răspuns cu status HTTP {}", resp.status()));
            }

            let html = resp
                .text()
                .map_err(|e| format!("Nu pot citi răspunsul DuckDuckGo: {}", e))?;

            Ok(parse_ddg_html(&html, limit))
        })
        .join()
        .map_err(|_| "Thread-ul de căutare web a eșuat.".to_string())?
    }
}


/// Parser minimal pentru rezultatele din `html.duckduckgo.com/html/`.
fn parse_ddg_html(html: &str, limit: usize) -> Vec<SearchResult> {
    let mut results = Vec::new();
    let mut rest = html;

    while results.len() < limit {
        // Fiecare titlu + link e în `<a ... class="result__a" href="...">Titlu</a>`
        let Some(anchor_pos) = rest.find("class=\"result__a\"") else {
            break;
        };
        rest = &rest[anchor_pos..];

        let href = extract_attr(rest, "href=\"").unwrap_or_default();
        let url = decode_ddg_redirect(&decode_html_entities(&href));

        let Some(gt_pos) = rest.find('>') else {
            break;
        };
        rest = &rest[gt_pos + 1..];

        let Some(end_a) = rest.find("</a>") else {
            break;
        };
        let title = strip_tags(&rest[..end_a]);
        rest = &rest[end_a + 4..];

        // Snippet-ul urmează imediat în `class="result__snippet"`
        let snippet = if let Some(snip_pos) = rest.find("class=\"result__snippet\"") {
            // Ne asigurăm că aparține acestui rezultat, nu următorului
            let next_anchor = rest.find("class=\"result__a\"").unwrap_or(usize::MAX);
            if snip_pos < next_anchor {
                let s_rest = &rest[snip_pos..];
                if let (Some(s_gt), Some(s_end)) = (s_rest.find('>'), s_rest.find("</a>")) {
                    strip_tags(&s_rest[s_gt + 1..s_end])
                } else {
                    String::new()
                }
            } else {
                String::new()
            }
        } else {
            String::new()
        };

        if !title.is_empty() && !url.is_empty() {
            results.push(SearchResult {
                title: decode_html_entities(&title),
                url,
                snippet: decode_html_entities(&snippet),
            });
        }
    }

    results
}

fn extract_attr(s: &str, attr: &str) -> Option<String> {
    let start = s.find(attr)? + attr.len();
    let end = s[start..].find('"')?;
    Some(s[start..start + end].to_string())
}

/// DuckDuckGo împachetează link-urile ca `//duckduckgo.com/l/?uddg=<url_encoded>&...`.
fn decode_ddg_redirect(url: &str) -> String {
    if let Some(pos) = url.find("uddg=") {
        let encoded = &url[pos + 5..];
        let encoded = encoded.split('&').next().unwrap_or(encoded);
        percent_decode(encoded)
    } else if url.starts_with("//") {
        format!("https:{}", url)
    } else {
        url.to_string()
    }
}

fn percent_decode(input: &str) -> String {
    let mut bytes = Vec::with_capacity(input.len());
    let raw = input.as_bytes();
    let mut i = 0;
    while i < raw.len() {
        if raw[i] == b'%' && i + 2 < raw.len() {
            if let Ok(hex) = std::str::from_utf8(&raw[i + 1..i + 3]) {
                if let Ok(b) = u8::from_str_radix(hex, 16) {
                    bytes.push(b);
                    i += 3;
                    continue;
                }
            }
        } else if raw[i] == b'+' {
            bytes.push(b' ');
            i += 1;
            continue;
        }
        bytes.push(raw[i]);
        i += 1;
    }
    String::from_utf8_lossy(&bytes).into_owned()
}

fn strip_tags(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut in_tag = false;
    for ch in input.chars() {
        match ch {
            '<' => in_tag = true,
            '>' => in_tag = false,
            _ if !in_tag => out.push(ch),
            _ => {}
        }
    }
    out.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn decode_html_entities(input: &str) -> String {
    input
        .replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#x27;", "'")
        .replace("&#39;", "'")
        .replace("&nbsp;", " ")
}

pub struct WebSearchTool {
    provider: Box<dyn SearchProvider>,
}

impl WebSearchTool {
    pub fn duckduckgo() -> Self {
        Self {
            provider: Box::new(DuckDuckGoProvider),
        }
    }

    pub fn with_provider<P: SearchProvider + 'static>(provider: P) -> Self {
        Self {
            provider: Box::new(provider),
        }
    }
}

impl Tool for WebSearchTool {
    fn name(&self) -> &'static str {
        "web_search"
    }

    fn description(&self) -> &'static str {
        "Caută pe internet documentație, erori de compilare sau informații actualizate. \
         Folosește-l doar când răspunsul nu există în fișierele proiectului."
    }

    fn parameters_schema(&self) -> &'static str {
        r#"{"query": "string", "limit": "number (opțional, implicit 5)"}"#
    }

    fn execute(&self, _ctx: &ToolContext, args: &Value) -> Result<String, String> {
        let query = args
            .get("query")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| "Parametrul 'query' lipsește.".to_string())?;

        let limit = args
            .get("limit")
            .and_then(|v| v.as_u64())
            .unwrap_or(5)
            .clamp(1, 8) as usize;

        let results = self.provider.search(query, limit)?;
        if results.is_empty() {
            return Ok(format!("Nu am găsit rezultate pe web pentru '{}'.", query));
        }

        let mut out = format!("Rezultate web pentru '{}' ({}):\n", query, results.len());
        for (i, r) in results.iter().enumerate() {
            let snippet: String = r.snippet.chars().take(220).collect();
            let ellipsis = if r.snippet.chars().count() > 220 { "..." } else { "" };
            out.push_str(&format!(
                "{}. {}\n   URL: {}\n   {}\n",
                i + 1,
                r.title,
                r.url,
                format!("{}{}", snippet, ellipsis)
            ));
        }
        Ok(out)
    }
}
