pub mod kv_cache;
pub mod model_qwen35;
pub mod radix_cache;
pub mod sampler;
pub mod template;
pub mod tokenizer;

#[cfg(test)]
mod tests {
    use super::model_qwen35::Qwen35Engine;
    use std::path::Path;

    #[test]
    fn test_engine_load_and_tokenizer() {
        let path = r"C:\Users\Quantum\Downloads\Next-3-Pro-Q4_K_M.gguf";
        if !Path::new(path).exists() {
            return;
        }
        let engine = Qwen35Engine::load(path, 32768).expect("Failed to load engine");
        println!("Loaded Qwen3.5 config: {:?}", engine.config);
        println!(
            "Single-slot Q8_0 KV cache (32k ctx, {} full-attn layers): {} MB",
            engine.config.num_full_attn_layers(),
            engine.kv_cache.memory_bytes() / (1024 * 1024)
        );
        let ids = engine.tokenizer.encode("Merhaba Claude Code!");
        let decoded = engine.tokenizer.decode(&ids);
        println!("Encoded {:?} -> Decoded {:?}", ids, decoded);
        assert!(!ids.is_empty());
    }
}
