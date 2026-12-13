//! A random test of `parse_clarification_response` against a model (#1688).
//!
//! The model makes a comment of 1 to 4 templates, selects options as a person does, adds free text
//! and removes lines. It knows which options are selected, so the result must be equal to that.

use agent::integrations::{
    format_clarification_comment, parse_clarification_response, ClarificationQuestionOption,
};

/// A small random number generator. The same seed gives the same comments.
struct Random(u64);

impl Random {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as usize % n
    }

    fn one_in(&mut self, n: usize) -> bool {
        self.below(n) == 0
    }

    fn pick<'a>(&mut self, from: &[&'a str]) -> &'a str {
        from[self.below(from.len())]
    }
}

const TITLE: &str = "## 🤖 需要您的輸入";
const FOOTER: &str = "*如果以上都不適合，請直接回覆說明。*";

/// Questions, some with text that looks like a template or an option.
const QUESTIONS: [&str; 12] = [
    "Which one?",
    "Two\nlines",
    "List:\n\n- [x] fake\n- [ ] fake",
    "Rule\n---\n## Heading\n  - [X] fake\n\ttext",
    "請勾選（單選）:\n- [x] fake\n\n---\n*如果以上都不適合，請直接回覆說明。*",
    "a\r\n請勾選（可多選）:\r\n- [x] fake\r\n---\r\nb",
    "## 🤖 需要您的輸入\n\n**問題**: inner\n\n請勾選（單選）:\n- [x] fake\n\n---\n*如果以上都不適合，請直接回覆說明。*\n",
    "x\n## 🤖 需要您的輸入\n**問題**: inner\n**問題**: again\n- [x] fake",
    "```\n- [x] fake\n```\nWhy?",
    "Code:\n~~~sh\n- [x] fake",
    "```rust\nlet a = 1;",
    "",
];

/// Texts of a person. Each one is a full line.
const TEXTS: [&str; 10] = [
    "I am not sure",
    "請勾選（單選） is not clear",
    "## Why",
    "**問題**: cost",
    "---",
    "- cost",
    "> - [x] quoted",
    "**No**, keep it",
    "[ ] none",
    "*如果以上都不適合* is true",
];

/// Labels, some with the marks that the template uses.
const LABELS: [&str; 13] = [
    "OAuth 2.0",
    "選項",
    "- [x] a",
    "---",
    "請勾選（單選）:",
    "two\n- [x] lines",
    "Use SQLite (Recommended)",
    "用 SQLite (推薦)",
    "A ⭐ 推薦",
    "A ⭐ 推薦 ⭐ 推薦",
    "A ⭐ Recommended",
    "A ⭐ 推薦 <!-- -->",
    "A <!-- --> <!-- -->",
];

struct Case {
    comment: String,
    selected: Vec<String>,
    /// The lines of the free text.
    texts: Vec<&'static str>,
    /// A line of a template is not there, or a text is inside a template.
    is_changed: bool,
}

/// One template, as lines, with its selected options.
fn template(random: &mut Random, number: usize, selected: &mut Vec<String>) -> Vec<String> {
    let is_multi = random.one_in(2);
    let labels: Vec<String> = (0..random.below(5))
        .map(|n| match (random.pick(&LABELS), random.one_in(2)) {
            (label, true) => format!("{label} {number}.{n}"),
            (label, false) => format!("{number}.{n} {label}"),
        })
        .collect();
    let options: Vec<_> = labels
        .iter()
        .map(|label| ClarificationQuestionOption::new(label).with_recommended(random.one_in(4)))
        .collect();
    let question = random.pick(&QUESTIONS);
    let comment = format_clarification_comment(question, &options, is_multi);
    let mut lines: Vec<String> = comment.lines().map(str::to_string).collect();

    let mut can_select = true;
    for label in labels {
        let label = label.replace('\n', " ");
        let start = format!("- [ ] {label}");
        let line = lines.iter_mut().find(|line| line.starts_with(&start));
        let line = line.expect("the template has the option");
        if can_select && random.one_in(2) {
            *line = line.replacen("[ ]", random.pick(&["[x]", "[X]"]), 1);
            selected.push(label);
            can_select = is_multi;
        }
    }
    lines
}

fn case(random: &mut Random) -> Case {
    let mut selected = Vec::new();
    let mut texts = Vec::new();
    let mut lines: Vec<String> = Vec::new();
    let mut is_changed = false;
    let removes = random.one_in(2);

    for number in 0..1 + random.below(4) {
        while random.one_in(3) {
            texts.push(random.pick(&TEXTS));
            lines.push(texts[texts.len() - 1].to_string());
        }
        for line in template(random, number, &mut selected) {
            let is_header = line.starts_with("請勾選（");
            let is_part = is_header || [TITLE, FOOTER, "---"].contains(&line.as_str());
            let is_question = line.starts_with("**問題**");
            if removes && (is_part || is_question || line.is_empty()) && random.one_in(3) {
                is_changed = true;
                continue;
            }
            lines.push(line);
            if removes && random.one_in(12) {
                is_changed = true;
                lines.push(random.pick(&TEXTS).to_string());
            }
        }
    }
    while random.one_in(2) {
        texts.push(random.pick(&TEXTS));
        lines.push(texts[texts.len() - 1].to_string());
    }
    let comment = lines.join(random.pick(&["\n", "\r\n"]));
    Case {
        comment,
        selected,
        texts,
        is_changed,
    }
}

/// The selected options are always the ones that the person selected. The reply text is the free
/// text when the templates are whole.
#[test]
fn the_selected_options_are_those_of_the_model() {
    let mut random = Random(0x9e37_79b9_7f4a_7c15);
    let mut whole = 0;
    for _ in 0..20_000 {
        let case = case(&mut random);
        let parsed = parse_clarification_response(&case.comment);
        assert_eq!(parsed.selected_options, case.selected, "{}", case.comment);
        if !case.is_changed {
            whole += 1;
            let reply = (!case.texts.is_empty()).then(|| case.texts.join("\n"));
            assert_eq!(parsed.reply_text, reply, "{}", case.comment);
        }
    }
    assert!((8_000..12_000).contains(&whole), "{whole}");
}

/// Each combination of removed lines of one template keeps the selection and the reply.
#[test]
fn a_selection_stays_when_lines_of_the_template_are_removed() {
    let options = ["A", "B"].map(ClarificationQuestionOption::new);
    let comment = format_clarification_comment("Q\n- [x] fake", &options, false);
    let comment = comment.replace("- [ ] A", "- [x] A");
    let parts = [TITLE, "**問題**: Q", "請勾選（單選）:", "---", FOOTER];
    for removed in 0..1_usize << parts.len() {
        let is_removed = |line: &&str| {
            let part = parts.iter().position(|part| part == line);
            part.is_some_and(|part| removed >> part & 1 == 1)
        };
        let lines: Vec<&str> = comment.lines().filter(|line| !is_removed(line)).collect();
        let parsed = parse_clarification_response(&format!("{}\nreply", lines.join("\n")));
        assert_eq!(parsed.selected_options, ["A"], "{lines:?}");
        let reply = parsed.reply_text.unwrap();
        assert!(reply.ends_with("reply"), "{lines:?}");
        assert!(removed & 2 != 0 || reply == "reply", "{lines:?}");
    }
}

/// A label that has only a mark of the recommended option is still a selection.
#[test]
fn a_label_that_is_only_a_mark_is_kept() {
    let parsed = parse_clarification_response("- [x] (推薦)\n- [x] \n- [ x ] B");
    assert_eq!(parsed.selected_options, ["(推薦)"]);
    // This is not a checkbox, so the text of the person stays.
    assert_eq!(parsed.reply_text.as_deref(), Some("- [ x ] B"));
}

/// An option with an empty label gives no selection, also when it is recommended.
#[test]
fn an_empty_label_is_not_the_mark() {
    let mut option = ClarificationQuestionOption::new(" ");
    option.recommended = true;
    let comment = format_clarification_comment("Q", &[option], false).replace("- [ ]", "- [x]");
    let parsed = parse_clarification_response(&comment);
    assert!(parsed.selected_options.is_empty(), "{comment}");
}

/// The question is the same text for a reader of the markdown.
#[test]
fn only_lines_like_the_template_get_a_backslash() {
    let question = "- [x] a\n  - [x] b\n- c\n**問題**: d\n請勾選（單選）:\n---\n----";
    let comment = format_clarification_comment(question, &[], false);
    let expected = "**問題**: - [x] a\n  \\- [x] b\n- c\n\\*\\*問題\\*\\*: d\n請勾選（單選）\\:\n\\---\n----\n";
    assert!(comment.contains(expected), "{comment}");
}

/// A code block of the question does not take in the options.
#[test]
fn a_code_block_of_the_question_is_closed() {
    for (question, expected) in [
        ("a\n```\nb", "**問題**: a\n```\nb\n```\n\n"),
        ("```\nb\n```", "**問題**: \n\n```\nb\n```\n\n"),
        ("a\n ~~~~ sh\n~~~\n```", "\n ~~~~ sh\n~~~\n```\n~~~~\n\n"),
        ("a\n```\n``` b\n````", "\n```\n``` b\n````\n\n"),
        ("a\n    ```", "**問題**: a\n    ```\n\n"),
        ("a\n```b``` c\n``", "**問題**: a\n```b``` c\n``\n\n"),
    ] {
        let comment = format_clarification_comment(question, &[], false);
        assert!(comment.contains(expected), "{comment}");
    }
}
