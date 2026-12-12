pub fn cjk(s: &str) -> usize {
    s.chars().filter(|&c| ('\u{4e00}'..='\u{9fff}').contains(&c)).count()
}

pub fn latin(s: &str) -> usize {
    s.chars().filter(|c| c.is_ascii_alphabetic()).count()
}

pub fn count_in(s: &str, chars: &str) -> usize {
    s.chars().filter(|c| chars.contains(*c)).count()
}
