use crate::error::{AgentError, AgentResult};
use crate::types::Message;
use tiktoken_rs::CoreBPE;

/// Trait for token counting strategies
pub trait Tokenizer: Send + Sync {
    /// Count the tokens in `text`.
    fn count(&self, text: &str) -> u32;
    /// Cut `text` so that it holds at most `max_tokens` tokens. Return `text` unchanged when it already fits.
    fn truncate(&self, text: &str, max_tokens: u32) -> String;
}

/// BPE tokenizer using tiktoken-rs for OpenAI models
pub struct TiktokenTokenizer {
    bpe: CoreBPE,
}

impl TiktokenTokenizer {
    /// Load the BPE vocabulary that tiktoken uses for `model`.
    ///
    /// # Errors
    ///
    /// Returns [`AgentError::ConfigError`] when tiktoken does not know the model.
    pub fn for_model(model: &str) -> AgentResult<Self> {
        let bpe = tiktoken_rs::get_bpe_from_model(model).map_err(|e| {
            AgentError::ConfigError(format!(
                "Failed to load tokenizer for model '{}': {}",
                model, e
            ))
        })?;
        Ok(Self { bpe })
    }

    fn from_vocabulary<E: std::fmt::Display>(
        name: &str,
        loaded: Result<CoreBPE, E>,
    ) -> AgentResult<Self> {
        let err = |e: E| AgentError::ConfigError(format!("Failed to load {name}: {e}"));
        Ok(Self {
            bpe: loaded.map_err(err)?,
        })
    }

    /// Create a tokenizer with the `cl100k_base` vocabulary.
    ///
    /// Returns [`AgentError::ConfigError`] when the embedded vocabulary fails
    /// to load.
    pub fn cl100k_base() -> AgentResult<Self> {
        Self::from_vocabulary("cl100k_base", tiktoken_rs::cl100k_base())
    }

    /// Create a tokenizer with the `o200k_base` vocabulary.
    ///
    /// Returns [`AgentError::ConfigError`] when the embedded vocabulary fails
    /// to load.
    pub fn o200k_base() -> AgentResult<Self> {
        Self::from_vocabulary("o200k_base", tiktoken_rs::o200k_base())
    }
}

impl Tokenizer for TiktokenTokenizer {
    fn count(&self, text: &str) -> u32 {
        self.bpe.encode_with_special_tokens(text).len() as u32
    }

    fn truncate(&self, text: &str, max_tokens: u32) -> String {
        let tokens = self.bpe.encode_with_special_tokens(text);
        if tokens.len() <= max_tokens as usize {
            return text.to_string();
        }
        // The kept tokens decode to a byte prefix of `text`. A cut inside a
        // character that spans several tokens is not valid UTF-8, so move the
        // end back to the last whole character.
        let kept = tokens[..max_tokens as usize].to_vec();
        let mut end: usize = self
            .bpe
            ._decode_native_and_split(kept)
            .map(|b| b.len())
            .sum();
        while !text.is_char_boundary(end) {
            end -= 1;
        }
        text[..end].to_string()
    }
}

/// Estimation-based tokenizer: one token for each 4 bytes of UTF-8 text.
/// Used for Claude/Gemini models that don't publish tokenizers
pub struct EstimateTokenizer {
    chars_per_token: u32,
}

impl EstimateTokenizer {
    /// Create an estimator that counts one token for each 4 bytes.
    pub fn new() -> Self {
        Self { chars_per_token: 4 }
    }

    /// Count tokens for a text of `len` bytes. Saturates at `u32::MAX`.
    fn count_len(&self, len: usize) -> u32 {
        u32::try_from(len / self.chars_per_token as usize)
            .unwrap_or(u32::MAX)
            .max(1)
    }
}

impl Default for EstimateTokenizer {
    fn default() -> Self {
        Self::new()
    }
}

impl Tokenizer for EstimateTokenizer {
    fn count(&self, text: &str) -> u32 {
        self.count_len(text.len())
    }

    fn truncate(&self, text: &str, max_tokens: u32) -> String {
        if max_tokens == 0 {
            return String::new();
        }
        if self.count(text) <= max_tokens {
            return text.to_string();
        }
        // The longest prefix that `count` still counts as `max_tokens` tokens.
        let max_chars = (max_tokens as usize + 1)
            .saturating_mul(self.chars_per_token as usize)
            .saturating_sub(1);
        // Truncate at char boundary
        let mut end = max_chars.min(text.len());
        while end > 0 && !text.is_char_boundary(end) {
            end -= 1;
        }
        text[..end].to_string()
    }
}

/// Get the appropriate tokenizer for a model
pub fn tokenizer_for_model(model: &str) -> Box<dyn Tokenizer> {
    // OpenAI models: use tiktoken
    if model.starts_with("gpt-") || model.starts_with("o1") || model.starts_with("o3") {
        // tiktoken does not know the names after gpt-5: count those as gpt-5.
        let name = if crate::llm::gpt_generation(model) >= 5 {
            "gpt-5"
        } else {
            model
        };
        if let Ok(t) = TiktokenTokenizer::for_model(name) {
            return Box::new(t);
        }
    }
    // Claude, Gemini, and fallback: use estimation
    Box::new(EstimateTokenizer::new())
}

/// Count tokens for a single text string
pub fn count_tokens(text: &str, model: &str) -> u32 {
    tokenizer_for_model(model).count(text)
}

/// Count tokens for a list of messages (includes per-message overhead)
pub fn count_message_tokens(messages: &[Message], model: &str) -> u32 {
    let tokenizer = tokenizer_for_model(model);
    let per_message_overhead: u32 = 4; // role, separators

    messages
        .iter()
        .map(|msg| {
            let base = tokenizer.count(&msg.content);
            let tool_calls = msg
                .tool_calls
                .as_ref()
                .map(|calls| {
                    calls
                        .iter()
                        .map(|c| {
                            tokenizer.count(&c.name) + tokenizer.count(&c.arguments.to_string())
                        })
                        .sum::<u32>()
                })
                .unwrap_or(0);
            base + tool_calls + per_message_overhead
        })
        .sum()
}

/// Truncate text to fit within max_tokens
pub fn truncate(text: &str, max_tokens: u32, model: &str) -> String {
    tokenizer_for_model(model).truncate(text, max_tokens)
}

/// Model pricing per 1M tokens (input, output) in USD
fn model_pricing(model: &str) -> Option<(f64, f64)> {
    match model {
        "claude-fable-5-2" => Some((8.0, 40.0)),
        "claude-fable-5-1" | "claude-fable-5" => Some((10.0, 50.0)),
        "claude-opus-5-5" => Some((4.0, 20.0)),
        "claude-opus-5" | "claude-opus-4-8" | "claude-opus-4-7" | "claude-opus-4-6" => {
            Some((5.0, 25.0))
        }
        "claude-sonnet-5-5" | "claude-sonnet-5" => Some((2.0, 10.0)),
        "claude-sonnet-4-6" => Some((3.0, 15.0)),
        "claude-haiku-5-5" => Some((0.10, 0.50)),
        "claude-haiku-4-5" => Some((1.0, 5.0)),
        "gpt-6.3-astra" => Some((8.0, 40.0)),
        "gpt-6.2-sol" => Some((2.0, 10.0)),
        "gpt-6.1-terra" => Some((1.0, 5.0)),
        "gpt-6-luna" => Some((0.10, 0.50)),
        "gpt-5.6-terra" => Some((2.0, 12.0)),
        "gemini-3.8-flash" | "gemini-3.6-flash" => Some((1.50, 7.50)),
        "gemini-3.5-flash-lite" => Some((0.30, 2.50)),
        "gemini-3.1-flash-lite" => Some((0.25, 1.50)),
        "gemini-3.1-pro-preview" => Some((2.0, 12.0)),
        // Models that the providers no longer serve, for old records.
        "claude-sonnet-4-20250514" => Some((3.0, 15.0)),
        "claude-opus-4-20250514" => Some((15.0, 75.0)),
        "claude-3-5-sonnet-20241022" | "claude-3-5-sonnet-20240620" => Some((3.0, 15.0)),
        "claude-3-opus-20240229" => Some((15.0, 75.0)),
        "claude-3-haiku-20240307" => Some((0.25, 1.25)),
        "gpt-4o" => Some((2.50, 10.0)),
        "gpt-4o-mini" => Some((0.15, 0.60)),
        "gpt-4-turbo" => Some((10.0, 30.0)),
        "gemini-2.0-flash" => Some((0.10, 0.40)),
        "gemini-1.5-pro" => Some((1.25, 5.0)),
        _ => None,
    }
}

/// Estimate the cost in USD of a request with these token counts.
///
/// The prices are the standard list prices of December 2026 for a short prompt.
/// Some models cost more for a long prompt, and a provider can change a price:
/// use the bill of the provider for exact amounts. An unknown model counts as
/// 1 USD per million input tokens and 3 USD per million output tokens.
pub fn estimate_cost(input_tokens: u32, output_tokens: u32, model: &str) -> f64 {
    let (input_price, output_price) = model_pricing(model).unwrap_or((1.0, 3.0));
    (input_tokens as f64 * input_price + output_tokens as f64 * output_price) / 1_000_000.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn estimate_count_saturates_for_huge_length() {
        let t = EstimateTokenizer::new();
        assert_eq!(t.count_len((1usize << 32) + 4), (1 << 30) + 1);
        assert_eq!(t.count_len(usize::MAX), u32::MAX);
    }

    #[test]
    fn a_vocabulary_that_fails_to_load_is_a_config_error() {
        let err = TiktokenTokenizer::from_vocabulary("x_base", Err::<CoreBPE, _>("broken"))
            .err()
            .map(|e| e.to_string());
        assert_eq!(
            err,
            Some(AgentError::ConfigError("Failed to load x_base: broken".into()).to_string())
        );
        assert!(TiktokenTokenizer::cl100k_base().is_ok());
        assert!(TiktokenTokenizer::o200k_base().is_ok());
    }

    #[test]
    fn test_count_tokens_openai() {
        let count = count_tokens("Hello, world!", "gpt-4o");
        assert!(count > 0);
        assert!(count < 10); // "Hello, world!" is ~4 tokens
    }

    #[test]
    fn test_count_tokens_claude_fallback() {
        let count = count_tokens("Hello, world!", "claude-sonnet-4-20250514");
        assert_eq!(count, ("Hello, world!".len() as u32 / 4).max(1));
    }

    #[test]
    fn test_truncate_at_boundary() {
        let text = "Hello, this is a longer text that should be truncated at a token boundary.";
        let truncated = truncate(text, 5, "gpt-4o");
        let after_count = count_tokens(&truncated, "gpt-4o");
        assert!(after_count <= 5);
    }

    #[test]
    fn test_truncate_no_op() {
        let text = "Hi";
        let truncated = truncate(text, 100, "gpt-4o");
        assert_eq!(truncated, text);
    }

    /// `truncate` keeps a text that `count` says already fits, and the result
    /// of a cut never counts more than the limit (#1004).
    #[test]
    fn test_estimate_truncate_agrees_with_count() {
        let t = EstimateTokenizer::new();
        assert_eq!(t.truncate("abcdefg", 1), "abcdefg");
        for s in [
            "a",
            "abcd",
            "abcdefg",
            "abcdefghij",
            "héllo wörld, ünï",
            "日本語のテキスト",
        ] {
            assert_eq!(t.truncate(s, t.count(s)), s);
            for n in 1..8 {
                assert!(t.count(&t.truncate(s, n)) <= n, "{s} {n}");
            }
        }
        assert_eq!(t.truncate("abcdefghij", 1), "abcdefg");
        assert_eq!(t.truncate("abcdefghij", 0), "");
    }

    #[test]
    fn test_estimate_cost() {
        let cost = estimate_cost(1000, 500, "gpt-4o");
        // gpt-4o: $2.50/1M input + $10.0/1M output
        let expected = (1000.0 * 2.50 + 500.0 * 10.0) / 1_000_000.0;
        assert!((cost - expected).abs() < 1e-10);
    }

    #[test]
    fn test_estimate_tokenizer() {
        let t = EstimateTokenizer::new();
        assert_eq!(t.count("abcdefgh"), 2); // 8 chars / 4 = 2
        assert_eq!(t.count("ab"), 1); // max(0, 1) = 1
    }

    #[test]
    fn test_count_message_tokens() {
        let messages = vec![Message::user("Hello"), Message::assistant("Hi there!")];
        let count = count_message_tokens(&messages, "gpt-4o");
        assert!(count > 0);
    }
}
