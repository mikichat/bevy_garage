// 닉네임 검사와 방 코드 입력 정리를 맡는 순수 함수 모음
/// Longest nickname, in characters.
pub const NICKNAME_MAX_CHARS: usize = 24;
/// A room code has 12 letters or digits, shown as `XXXX-XXXX-XXXX`.
pub const ROOM_CODE_LETTERS: usize = 12;

/// The trimmed nickname, or the Korean reason it cannot be used.
pub fn clean_nickname(text: &str) -> Result<String, &'static str> {
    let name = text.trim();
    if name.is_empty() {
        return Err("닉네임을 입력해 주세요.");
    }
    if name.chars().count() > NICKNAME_MAX_CHARS {
        return Err("닉네임은 24글자 이하로 적어 주세요.");
    }
    Ok(name.to_string())
}

/// Keeps ASCII letters and digits, uppercases them, and groups them as `XXXX-XXXX-XXXX`.
/// Anything else (spaces, hyphens, Hangul) is dropped; letters past 12 are ignored.
pub fn room_code_text(input: &str) -> String {
    let letters: Vec<char> = input
        .chars()
        .filter(char::is_ascii_alphanumeric)
        .map(|c| c.to_ascii_uppercase())
        .take(ROOM_CODE_LETTERS)
        .collect();
    let mut text = String::with_capacity(ROOM_CODE_LETTERS + 2);
    for (index, letter) in letters.iter().enumerate() {
        if index > 0 && index % 4 == 0 {
            text.push('-');
        }
        text.push(*letter);
    }
    text
}

/// True when the text holds all 12 letters, so it can be sent to a join.
pub fn room_code_complete(text: &str) -> bool {
    text.chars().filter(char::is_ascii_alphanumeric).count() == ROOM_CODE_LETTERS
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_or_blank_nickname_is_rejected() {
        assert!(clean_nickname("").is_err());
        assert!(clean_nickname("   ").is_err());
    }

    #[test]
    fn nickname_is_trimmed_and_korean_is_allowed() {
        assert_eq!(clean_nickname("  차고지기 ").as_deref(), Ok("차고지기"));
    }

    #[test]
    fn nickname_length_limit_counts_characters() {
        assert!(clean_nickname(&"가".repeat(NICKNAME_MAX_CHARS)).is_ok());
        assert!(clean_nickname(&"가".repeat(NICKNAME_MAX_CHARS + 1)).is_err());
    }

    #[test]
    fn room_code_groups_letters_in_fours() {
        assert_eq!(room_code_text(""), "");
        assert_eq!(room_code_text("ab"), "AB");
        assert_eq!(room_code_text("abcd"), "ABCD");
        assert_eq!(room_code_text("abcde"), "ABCD-E");
        assert_eq!(room_code_text("abcdefghijkl"), "ABCD-EFGH-IJKL");
    }

    #[test]
    fn room_code_drops_separators_and_extra_letters() {
        assert_eq!(room_code_text("ab-cd ef"), "ABCD-EF");
        assert_eq!(room_code_text("abcdefghijklmn"), "ABCD-EFGH-IJKL");
        assert_eq!(room_code_text("가나다abc"), "ABC");
    }

    #[test]
    fn pasted_or_formatted_code_stays_the_same() {
        let once = room_code_text("abcd-efgh-ijkl");
        assert_eq!(once, "ABCD-EFGH-IJKL");
        assert_eq!(room_code_text(&once), once);
    }

    #[test]
    fn complete_needs_all_twelve_letters() {
        assert!(!room_code_complete("ABCD-EFGH-IJK"));
        assert!(room_code_complete("ABCD-EFGH-IJKL"));
    }
}
