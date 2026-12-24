// 방 코드를 만들고, 사람이 친 글자를 읽어 정규형 XXXX-XXXX-XXXX로 바꾸는 모듈
use std::{fmt, str::FromStr};

/// Crockford base32 alphabet. I, L, O and U are left out.
const ALPHABET: &[u8; 32] = b"0123456789ABCDEFGHJKMNPQRSTVWXYZ";
const DIGITS: usize = 12;
/// Twelve symbols of five bits each.
const VALUE_BITS: u32 = 60;

/// Shared secret of one room. Shown as `XXXX-XXXX-XXXX`. Whoever knows it can join.
#[derive(Clone, PartialEq, Eq)]
pub struct RoomCode(String);

impl RoomCode {
    /// A new random code from the OS random source.
    pub fn generate() -> Self {
        let mut bytes = [0u8; 8];
        getrandom::fill(&mut bytes).expect("the OS random source is available");
        Self::from_value(u64::from_le_bytes(bytes) & ((1 << VALUE_BITS) - 1))
    }

    fn from_value(value: u64) -> Self {
        let symbols: Vec<u8> = (0..DIGITS)
            .map(|index| {
                let shift = VALUE_BITS - 5 * (index as u32 + 1);
                ALPHABET[((value >> shift) & 31) as usize]
            })
            .collect();
        Self::from_symbols(&symbols)
    }

    /// `symbols` must be twelve ASCII characters from `ALPHABET`.
    fn from_symbols(symbols: &[u8]) -> Self {
        let mut text = String::with_capacity(DIGITS + 2);
        for (index, symbol) in symbols.iter().enumerate() {
            if index > 0 && index % 4 == 0 {
                text.push('-');
            }
            text.push(char::from(*symbol));
        }
        Self(text)
    }

    /// The canonical text. Key derivation uses it as the password.
    pub(crate) fn as_bytes(&self) -> &[u8] {
        self.0.as_bytes()
    }
}

impl fmt::Display for RoomCode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Hides the secret, so it does not end up in a log by accident.
impl fmt::Debug for RoomCode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("RoomCode(..)")
    }
}

/// The text is not a room code.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InvalidRoomCode;

/// Accepts lowercase letters, missing dashes and spaces. O reads as 0, I and L as 1.
impl FromStr for RoomCode {
    type Err = InvalidRoomCode;

    fn from_str(text: &str) -> Result<Self, Self::Err> {
        let mut symbols = Vec::with_capacity(DIGITS);
        for c in text.chars() {
            if c == '-' || c.is_whitespace() {
                continue;
            }
            let c = match c.to_ascii_uppercase() {
                'O' => '0',
                'I' | 'L' => '1',
                other => other,
            };
            let valid = c.is_ascii() && ALPHABET.contains(&(c as u8));
            if !valid || symbols.len() == DIGITS {
                return Err(InvalidRoomCode);
            }
            symbols.push(c as u8);
        }
        if symbols.len() != DIGITS {
            return Err(InvalidRoomCode);
        }
        Ok(Self::from_symbols(&symbols))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generated_codes_have_the_shown_shape() {
        let mut seen = std::collections::HashSet::new();
        for _ in 0..1000 {
            let code = RoomCode::generate().to_string();
            assert_eq!(code.len(), 14);
            for (index, c) in code.chars().enumerate() {
                if index == 4 || index == 9 {
                    assert_eq!(c, '-');
                } else {
                    assert!(ALPHABET.contains(&(c as u8)), "bad symbol in {code}");
                }
            }
            seen.insert(code);
        }
        assert_eq!(seen.len(), 1000, "60 random bits should not repeat here");
    }

    #[test]
    fn value_maps_to_fixed_digits() {
        assert_eq!(RoomCode::from_value(0).to_string(), "0000-0000-0000");
        assert_eq!(
            RoomCode::from_value((1 << VALUE_BITS) - 1).to_string(),
            "ZZZZ-ZZZZ-ZZZZ"
        );
        assert_eq!(RoomCode::from_value(31).to_string(), "0000-0000-000Z");
    }

    #[test]
    fn canonical_text_parses_back() {
        let code = RoomCode::generate();
        assert_eq!(code.to_string().parse::<RoomCode>(), Ok(code));
    }

    #[test]
    fn reading_is_forgiving() {
        let code: RoomCode = "ABCD-EFGH-JKMN".parse().unwrap();
        assert_eq!(code.to_string(), "ABCD-EFGH-JKMN");
        assert_eq!("abcdefghjkmn".parse::<RoomCode>(), Ok(code.clone()));
        assert_eq!(" abcd efgh-jkmn ".parse::<RoomCode>(), Ok(code));
        assert_eq!(
            "OOOO-IIII-LLLL".parse::<RoomCode>().unwrap().to_string(),
            "0000-1111-1111"
        );
    }

    #[test]
    fn bad_text_is_rejected() {
        for text in [
            "",
            "0000-0000-000",
            "0000-0000-00000",
            "0000-0000-000U",
            "0000-0000-000!",
            "0000-0000-000é",
            "0000 0000 000",
        ] {
            assert_eq!(text.parse::<RoomCode>(), Err(InvalidRoomCode), "{text:?}");
        }
    }

    #[test]
    fn debug_hides_the_secret() {
        let code = RoomCode::from_value(0);
        assert_eq!(format!("{code:?}"), "RoomCode(..)");
    }
}
