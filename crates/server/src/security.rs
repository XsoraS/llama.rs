use axum::{
    extract::{Request, State},
    http::{header, HeaderValue, StatusCode},
    middleware::Next,
    response::{IntoResponse, Response},
};
use std::collections::HashMap;
use std::net::IpAddr;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Instant;

pub struct SecurityState {
    pub allowed_hosts: Vec<String>,
    pub api_key: Option<String>,
    pub allow_unsafe_tools: bool,
    limiter: Mutex<HashMap<String, TokenBucket>>,
}

struct TokenBucket {
    tokens: f64,
    last_refill: Instant,
}

impl SecurityState {
    pub fn new(bind_addr: &str, api_key: Option<String>, allow_unsafe_tools: bool) -> Self {
        let mut allowed_hosts = vec![
            "127.0.0.1".to_string(),
            "localhost".to_string(),
            "[::1]".to_string(),
            "::1".to_string(),
        ];
        if let Some((host, _)) = bind_addr.rsplit_once(':') {
            let clean = host.trim().to_lowercase();
            if !clean.is_empty() && clean != "0.0.0.0" && !allowed_hosts.contains(&clean) {
                allowed_hosts.push(clean);
            }
        }
        Self {
            allowed_hosts,
            api_key: api_key.filter(|k| !k.trim().is_empty()),
            allow_unsafe_tools,
            limiter: Mutex::new(HashMap::new()),
        }
    }

    pub fn is_host_allowed(&self, host_header: &str) -> bool {
        let raw = host_header.trim().to_lowercase();
        if raw.is_empty() {
            return false;
        }
        // Strip port (handling IPv6 [::1]:8080)
        let host_only = if raw.starts_with('[') {
            raw.split(']').next().map(|s| format!("{}]", s)).unwrap_or(raw)
        } else {
            raw.split(':').next().unwrap_or(&raw).to_string()
        };
        self.allowed_hosts.iter().any(|h| h == &host_only)
    }

    pub fn check_rate_limit(&self, key: &str) -> bool {
        let Ok(mut map) = self.limiter.lock() else {
            return true;
        };
        if map.len() > 2048 {
            map.clear();
        }
        let now = Instant::now();
        let bucket = map.entry(key.to_string()).or_insert(TokenBucket {
            tokens: 60.0,
            last_refill: now,
        });
        let elapsed = now.duration_since(bucket.last_refill).as_secs_f64();
        bucket.tokens = (bucket.tokens + elapsed * 2.5).min(60.0); // 150 req/min sustained, 60 burst
        bucket.last_refill = now;
        if bucket.tokens >= 1.0 {
            bucket.tokens -= 1.0;
            true
        } else {
            false
        }
    }

    pub fn verify_api_key(&self, provided: Option<&str>) -> bool {
        let Some(ref expected) = self.api_key else {
            return true;
        };
        let Some(given) = provided else {
            return false;
        };
        constant_time_eq(expected.as_bytes(), given.as_bytes())
    }
}

/// Constant-time byte slice equality to prevent timing side-channel attacks on API keys.
pub fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

/// Strict `/chat/:id` validator: 8..=64 URL-safe alphanumeric/hyphen/underscore chars.
pub fn is_valid_chat_id(id: &str) -> bool {
    let len = id.len();
    (8..=64).contains(&len)
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
}

/// Sandboxes a relative or absolute path strictly within the current working directory.
pub fn sandboxed_path(raw: &str) -> Result<PathBuf, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("Empty path".to_string());
    }
    let cwd = std::env::current_dir()
        .and_then(|p| p.canonicalize())
        .map_err(|e| format!("Failed to resolve workspace root: {}", e))?;
    let target = if PathBuf::from(trimmed).is_absolute() {
        PathBuf::from(trimmed)
    } else {
        cwd.join(trimmed)
    };
    let canon = target
        .canonicalize()
        .map_err(|e| format!("Path not accessible: {}", e))?;
    if !canon.starts_with(&cwd) {
        return Err("Access denied: path escapes workspace root".to_string());
    }
    Ok(canon)
}

/// SSRF Guard: allows only public `http://` / `https://` URLs; blocks loopback, private, and link-local hosts.
pub fn validate_public_url(raw: &str) -> Result<reqwest::Url, String> {
    let url = reqwest::Url::parse(raw.trim()).map_err(|_| "Invalid URL".to_string())?;
    if !matches!(url.scheme(), "http" | "https") {
        return Err("Blocked scheme: only http/https allowed".to_string());
    }
    let host = url
        .host_str()
        .ok_or_else(|| "Missing host".to_string())?
        .to_lowercase();
    if host == "localhost"
        || host.ends_with(".localhost")
        || host.ends_with(".local")
        || host.ends_with(".internal")
    {
        return Err("Blocked internal/loopback host".to_string());
    }
    if let Ok(ip) = host.trim_matches(|c| c == '[' || c == ']').parse::<IpAddr>() {
        if is_private_or_local_ip(ip) {
            return Err("Blocked private/loopback IP address".to_string());
        }
    }
    Ok(url)
}

fn is_private_or_local_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => {
            v4.is_loopback()
                || v4.is_private()
                || v4.is_link_local()
                || v4.is_broadcast()
                || v4.is_unspecified()
                || (v4.octets()[0] == 100 && (v4.octets()[1] & 0b1100_0000) == 64) // CGNAT 100.64.0.0/10
        }
        IpAddr::V6(v6) => {
            v6.is_loopback()
                || v6.is_unspecified()
                || (v6.segments()[0] & 0xfe00) == 0xfc00 // fc00::/7 ULA
                || (v6.segments()[0] & 0xffc0) == 0xfe80 // fe80::/10 link-local
        }
    }
}

/// Pure-Rust safe arithmetic evaluator (zero shell execution, zero RCE).
/// Supports `+`, `-`, `*`, `/`, `%`, `^`, parentheses, and unary `-`.
pub fn safe_eval_arithmetic(expr: &str) -> Result<f64, String> {
    if expr.len() > 256 {
        return Err("Expression too long (max 256 chars)".to_string());
    }
    let bytes: Vec<u8> = expr.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
    if bytes.is_empty() {
        return Err("Empty expression".to_string());
    }
    if !bytes
        .iter()
        .all(|b| b.is_ascii_digit() || matches!(b, b'+' | b'-' | b'*' | b'/' | b'%' | b'^' | b'.' | b'(' | b')'))
    {
        return Err("Blocked invalid characters in arithmetic expression".to_string());
    }
    let mut pos = 0usize;
    let val = parse_expr(&bytes, &mut pos, 0)?;
    if pos != bytes.len() {
        return Err("Unexpected trailing characters".to_string());
    }
    if !val.is_finite() {
        return Err("Result is not finite".to_string());
    }
    Ok(val)
}

fn parse_expr(b: &[u8], pos: &mut usize, depth: usize) -> Result<f64, String> {
    if depth > 32 {
        return Err("Nesting too deep".to_string());
    }
    let mut left = parse_term(b, pos, depth + 1)?;
    while *pos < b.len() {
        match b[*pos] {
            b'+' => {
                *pos += 1;
                left += parse_term(b, pos, depth + 1)?;
            }
            b'-' => {
                *pos += 1;
                left -= parse_term(b, pos, depth + 1)?;
            }
            _ => break,
        }
    }
    Ok(left)
}

fn parse_term(b: &[u8], pos: &mut usize, depth: usize) -> Result<f64, String> {
    let mut left = parse_power(b, pos, depth + 1)?;
    while *pos < b.len() {
        match b[*pos] {
            b'*' => {
                *pos += 1;
                left *= parse_power(b, pos, depth + 1)?;
            }
            b'/' => {
                *pos += 1;
                let r = parse_power(b, pos, depth + 1)?;
                if r == 0.0 {
                    return Err("Division by zero".to_string());
                }
                left /= r;
            }
            b'%' => {
                *pos += 1;
                let r = parse_power(b, pos, depth + 1)?;
                if r == 0.0 {
                    return Err("Modulo by zero".to_string());
                }
                left %= r;
            }
            _ => break,
        }
    }
    Ok(left)
}

fn parse_power(b: &[u8], pos: &mut usize, depth: usize) -> Result<f64, String> {
    let base = parse_unary(b, pos, depth + 1)?;
    if *pos < b.len() && b[*pos] == b'^' {
        *pos += 1;
        let exp = parse_power(b, pos, depth + 1)?;
        Ok(base.powf(exp))
    } else {
        Ok(base)
    }
}

fn parse_unary(b: &[u8], pos: &mut usize, depth: usize) -> Result<f64, String> {
    if *pos < b.len() && b[*pos] == b'-' {
        *pos += 1;
        return Ok(-parse_unary(b, pos, depth + 1)?);
    }
    if *pos < b.len() && b[*pos] == b'+' {
        *pos += 1;
        return parse_unary(b, pos, depth + 1);
    }
    if *pos < b.len() && b[*pos] == b'(' {
        *pos += 1;
        let v = parse_expr(b, pos, depth + 1)?;
        if *pos >= b.len() || b[*pos] != b')' {
            return Err("Missing closing parenthesis".to_string());
        }
        *pos += 1;
        return Ok(v);
    }
    let start = *pos;
    let mut saw_dot = false;
    while *pos < b.len() {
        if b[*pos].is_ascii_digit() {
            *pos += 1;
        } else if b[*pos] == b'.' && !saw_dot {
            saw_dot = true;
            *pos += 1;
        } else {
            break;
        }
    }
    if start == *pos {
        return Err("Expected number".to_string());
    }
    let s = std::str::from_utf8(&b[start..*pos]).map_err(|_| "Invalid UTF-8")?;
    s.parse::<f64>().map_err(|_| "Invalid number".to_string())
}

/// Axum middleware enforcing Host/Origin DNS-rebinding & CSRF protection,
/// rate limiting, optional API key auth, and strict HTTP security headers.
pub async fn security_middleware(
    State(sec): State<Arc<SecurityState>>,
    req: Request,
    next: Next,
) -> Response {
    // 1. Host header validation (DNS rebinding defense)
    if let Some(host_val) = req.headers().get(header::HOST).and_then(|v| v.to_str().ok()) {
        if !sec.is_host_allowed(host_val) {
            return (StatusCode::FORBIDDEN, "Forbidden: untrusted Host header").into_response();
        }
    }

    // 2. Origin header validation (CSRF defense for browser requests)
    if let Some(origin_val) = req.headers().get(header::ORIGIN).and_then(|v| v.to_str().ok()) {
        let origin_ok = reqwest::Url::parse(origin_val)
            .ok()
            .and_then(|u| u.host_str().map(|h| sec.is_host_allowed(h)))
            .unwrap_or(false);
        if !origin_ok {
            return (StatusCode::FORBIDDEN, "Forbidden: cross-origin request blocked").into_response();
        }
    }

    // 3. Rate limiting (applied only to external/proxied clients; localhost is never throttled)
    if let Some(forwarded) = req
        .headers()
        .get("x-forwarded-for")
        .and_then(|v| v.to_str().ok())
    {
        if !sec.check_rate_limit(forwarded) {
            return (StatusCode::TOO_MANY_REQUESTS, "Rate limit exceeded").into_response();
        }
    }

    // 4. Optional API Key auth for /v1/* and /api/*
    let path = req.uri().path();
    if sec.api_key.is_some() && (path.starts_with("/v1/") || path.starts_with("/api/")) {
        let auth_key = req
            .headers()
            .get(header::AUTHORIZATION)
            .and_then(|v| v.to_str().ok())
            .and_then(|s| s.strip_prefix("Bearer "))
            .or_else(|| req.headers().get("x-api-key").and_then(|v| v.to_str().ok()));
        if !sec.verify_api_key(auth_key) {
            return (StatusCode::UNAUTHORIZED, "Unauthorized: invalid or missing API key")
                .into_response();
        }
    }

    let mut resp = next.run(req).await;
    let headers = resp.headers_mut();
    headers.insert(
        header::X_CONTENT_TYPE_OPTIONS,
        HeaderValue::from_static("nosniff"),
    );
    headers.insert(header::X_FRAME_OPTIONS, HeaderValue::from_static("DENY"));
    headers.insert(
        header::REFERRER_POLICY,
        HeaderValue::from_static("no-referrer"),
    );
    headers.insert(
        header::HeaderName::from_static("permissions-policy"),
        HeaderValue::from_static("camera=(), microphone=(self), geolocation=()"),
    );
    headers.insert(
        header::CONTENT_SECURITY_POLICY,
        HeaderValue::from_static(
            "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; font-src 'self' https://fonts.gstatic.com; img-src 'self' data: blob:; connect-src 'self'; frame-ancestors 'none'; base-uri 'self'; form-action 'self'",
        ),
    );
    resp
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_safe_eval_arithmetic_blocks_rce() {
        assert_eq!(safe_eval_arithmetic("4215536 * 26").unwrap(), 109603936.0);
        assert_eq!(safe_eval_arithmetic("(2 + 3) * 4 - 6 / 2").unwrap(), 17.0);
        assert!(safe_eval_arithmetic("$(whoami)").is_err());
        assert!(safe_eval_arithmetic("1; calc.exe").is_err());
    }

    #[test]
    fn test_ssrf_guard_blocks_internal_urls() {
        assert!(validate_public_url("http://127.0.0.1:11436/health").is_err());
        assert!(validate_public_url("http://169.254.169.254/latest/meta-data/").is_err());
        assert!(validate_public_url("http://localhost:8080/api/tool").is_err());
        assert!(validate_public_url("file:///C:/Windows/win.ini").is_err());
        assert!(validate_public_url("https://en.wikipedia.org/wiki/Rust").is_ok());
    }

    #[test]
    fn test_chat_id_validation() {
        assert!(is_valid_chat_id("550e8400-e29b-41d4-a716-446655440000"));
        assert!(!is_valid_chat_id("../etc/passwd"));
        assert!(!is_valid_chat_id("<script>alert(1)</script>"));
        assert!(!is_valid_chat_id("short"));
    }

    #[test]
    fn test_host_and_constant_time_api_key() {
        let sec = SecurityState::new("127.0.0.1:8080", Some("secret-token-123".into()), false);
        assert!(sec.is_host_allowed("127.0.0.1:8080"));
        assert!(sec.is_host_allowed("localhost:8080"));
        assert!(!sec.is_host_allowed("evil.com"));
        assert!(sec.verify_api_key(Some("secret-token-123")));
        assert!(!sec.verify_api_key(Some("wrong-token")));
        assert!(!sec.verify_api_key(None));
    }
}
