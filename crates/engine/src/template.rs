use anyhow::Result;
use gguf::GgufFile;
use minijinja::{context, Environment};
use serde::Serialize;

#[derive(Debug, Clone, Serialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

/// Automatically renders the GGUF's embedded `tokenizer.chat_template` (Jinja2)
/// using `minijinja`, with a ChatML fallback for models without an embedded template.
pub struct AutoChatTemplate {
    pub template_src: String,
}

impl AutoChatTemplate {
    pub fn from_gguf(gguf: &GgufFile) -> Self {
        let src = gguf
            .metadata
            .get("tokenizer.chat_template")
            .and_then(|v| v.as_str())
            .unwrap_or(
                "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}",
            )
            .to_string();
        Self { template_src: src }
    }

    pub fn render(&self, messages: &[ChatMessage], add_generation_prompt: bool) -> Result<String> {
        let mut env = Environment::new();
        env.add_template("chat", &self.template_src)?;
        let tmpl = env.get_template("chat")?;
        let rendered = tmpl.render(context!(
            messages => messages,
            add_generation_prompt => add_generation_prompt,
            bos_token => "",
            eos_token => "<|im_end|>"
        ))?;
        Ok(rendered)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_minijinja_chatml_render() {
        let tmpl = AutoChatTemplate {
            template_src: "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}".to_string(),
        };
        let msgs = vec![
            ChatMessage { role: "system".into(), content: "You are helpful.".into() },
            ChatMessage { role: "user".into(), content: "Merhaba".into() },
        ];
        let out = tmpl.render(&msgs, true).unwrap();
        assert!(out.contains("<|im_start|>system\nYou are helpful.<|im_end|>"));
        assert!(out.ends_with("<|im_start|>assistant\n"));
    }
}
