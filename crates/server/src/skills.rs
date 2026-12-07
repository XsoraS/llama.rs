use axum::response::Json;
use serde::Serialize;
use serde_json::{json, Value};
use std::fs;
use std::path::PathBuf;

#[derive(Debug, Clone, Serialize)]
pub struct InstalledSkill {
    pub name: String,
    pub content: String,
    pub bytes: usize,
}

fn skills_dir() -> PathBuf {
    let base = std::env::var("LOCALAPPDATA").unwrap_or_else(|_| ".".to_string());
    let dir = PathBuf::from(base).join("rslama").join("skills");
    let _ = fs::create_dir_all(&dir);
    dir
}

/// Converts a GitHub blob URL into a raw.githubusercontent.com URL.
pub fn to_raw_github_url(input: &str) -> String {
    let u = input.trim();
    if let Some(rest) = u.strip_prefix("https://github.com/") {
        if rest.contains("/blob/") {
            return format!(
                "https://raw.githubusercontent.com/{}",
                rest.replacen("/blob/", "/", 1)
            );
        }
        // Repo root: default to main/SKILL.md
        let trimmed = rest.trim_end_matches('/');
        if trimmed.matches('/').count() == 1 {
            return format!("https://raw.githubusercontent.com/{}/main/SKILL.md", trimmed);
        }
    }
    u.to_string()
}

pub async fn list_skills() -> Json<Value> {
    let dir = skills_dir();
    let mut skills = Vec::new();
    if let Ok(entries) = fs::read_dir(&dir) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.extension().and_then(|e| e.to_str()) == Some("md") {
                if let Ok(content) = fs::read_to_string(&p) {
                    let name = p
                        .file_stem()
                        .and_then(|s| s.to_str())
                        .unwrap_or("skill")
                        .to_string();
                    let bytes = content.len();
                    skills.push(InstalledSkill { name, content, bytes });
                }
            }
        }
    }
    Json(json!({ "skills": skills }))
}

pub async fn install_skill(Json(body): Json<Value>) -> Json<Value> {
    let raw_input = body.get("url").and_then(|v| v.as_str()).unwrap_or("").trim();
    if raw_input.is_empty() {
        return Json(json!({ "ok": false, "error": "Missing GitHub URL" }));
    }
    let raw_url = to_raw_github_url(raw_input);
    let valid_url = match crate::security::validate_public_url(&raw_url) {
        Ok(u) => u,
        Err(e) => return Json(json!({ "ok": false, "error": e })),
    };

    let client = reqwest::Client::builder()
        .user_agent("rslama/1.1 (https://github.com/XsoraS/rslama)")
        .timeout(std::time::Duration::from_secs(10))
        .build()
        .unwrap_or_else(|_| reqwest::Client::new());

    let text = match client.get(valid_url).send().await {
        Ok(r) if r.status().is_success() => match r.text().await {
            Ok(t) => t,
            Err(e) => return Json(json!({ "ok": false, "error": format!("Read error: {}", e) })),
        },
        Ok(r) => return Json(json!({ "ok": false, "error": format!("HTTP {}", r.status().as_u16()) })),
        Err(e) => return Json(json!({ "ok": false, "error": format!("Fetch error: {}", e) })),
    };

    let default_name = raw_input
        .trim_end_matches('/')
        .rsplit('/')
        .find(|s| !s.is_empty() && *s != "SKILL.md" && *s != "README.md")
        .unwrap_or("custom-skill");
    let safe_name: String = body
        .get("name")
        .and_then(|v| v.as_str())
        .unwrap_or(default_name)
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_')
        .take(48)
        .collect();
    let final_name = if safe_name.is_empty() {
        "skill".to_string()
    } else {
        safe_name
    };

    let dest = skills_dir().join(format!("{}.md", final_name));
    let truncated: String = text.chars().take(12000).collect();
    if let Err(e) = fs::write(&dest, &truncated) {
        return Json(json!({ "ok": false, "error": format!("Write error: {}", e) }));
    }
    Json(json!({ "ok": true, "name": final_name, "bytes": truncated.len() }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_github_blob_to_raw() {
        assert_eq!(
            to_raw_github_url("https://github.com/XsoraS/rslama/blob/main/SKILL.md"),
            "https://raw.githubusercontent.com/XsoraS/rslama/main/SKILL.md"
        );
        assert_eq!(
            to_raw_github_url("https://github.com/XsoraS/rslama"),
            "https://raw.githubusercontent.com/XsoraS/rslama/main/SKILL.md"
        );
    }
}
