// 방 코드를 Argon2id로 늘려 방장 비밀키의 씨앗과 입장 토큰을 얻는 모듈
use argon2::{Algorithm, Argon2, Params, Version};
use bevy_garage_net::PROTOCOL_ID;
use iroh::{EndpointId, SecretKey};
use subtle::ConstantTimeEq;

use crate::RoomCode;

/// Fixed app-wide salt. Changing it changes the endpoint id of every room code.
const SALT: &[u8] = b"bevy_garage p2p room key v1";
/// 64 MiB of memory, three passes, one lane.
const MEMORY_KIB: u32 = 64 * 1024;
const TIME_COST: u32 = 3;
const PARALLELISM: u32 = 1;
pub(crate) const TOKEN_LEN: usize = 32;

/// Application protocol id. It carries the game's protocol version, so peers
/// with different versions fail the TLS handshake.
pub(crate) fn alpn() -> Vec<u8> {
    let mut alpn = b"bevy-garage/p2p/".to_vec();
    alpn.extend_from_slice(&PROTOCOL_ID.to_be_bytes());
    alpn
}

/// The 64 bytes derived from one room code.
pub(crate) struct Keys {
    /// Seed of the host's iroh secret key.
    seed: [u8; 32],
    /// Join token. The joiner sends it, the host checks it.
    pub(crate) token: [u8; TOKEN_LEN],
}

impl Keys {
    /// Slow on purpose: about a second, so guessing codes costs real time.
    pub(crate) fn derive(code: &RoomCode) -> Self {
        let params = Params::new(MEMORY_KIB, TIME_COST, PARALLELISM, Some(64))
            .expect("the Argon2 parameters are constants");
        let argon2 = Argon2::new(Algorithm::Argon2id, Version::V0x13, params);
        let mut out = [0u8; 64];
        argon2
            .hash_password_into(code.as_bytes(), SALT, &mut out)
            .expect("the Argon2 input is valid");
        let mut seed = [0u8; 32];
        let mut token = [0u8; TOKEN_LEN];
        seed.copy_from_slice(&out[..32]);
        token.copy_from_slice(&out[32..]);
        Self { seed, token }
    }

    pub(crate) fn host_secret(&self) -> SecretKey {
        SecretKey::from_bytes(&self.seed)
    }

    /// The host's endpoint id. A joiner dials it directly.
    pub(crate) fn host_id(&self) -> EndpointId {
        self.host_secret().public()
    }
}

/// Compares in constant time, so the check does not leak how many bytes matched.
pub(crate) fn token_matches(expected: &[u8; TOKEN_LEN], given: &[u8]) -> bool {
    given.len() == TOKEN_LEN && bool::from(expected.as_slice().ct_eq(given))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::str::FromStr;

    #[test]
    fn same_code_gives_same_keys() {
        let code = RoomCode::from_str("ABCD-EFGH-JKMN").unwrap();
        let first = Keys::derive(&code);
        let second = Keys::derive(&code);
        assert_eq!(first.seed, second.seed);
        assert_eq!(first.token, second.token);
        assert_eq!(first.host_id(), second.host_id());
    }

    /// Prints the time instead of asserting it, since the bound depends on the machine.
    #[test]
    fn derivation_time_is_printed() {
        let code = RoomCode::from_str("ABCD-EFGH-JKMN").unwrap();
        let started = std::time::Instant::now();
        let _keys = Keys::derive(&code);
        println!("argon2id derive: {:?}", started.elapsed());
    }

    #[test]
    fn other_code_gives_other_keys() {
        let first = Keys::derive(&RoomCode::from_str("ABCD-EFGH-JKMN").unwrap());
        let second = Keys::derive(&RoomCode::from_str("ABCD-EFGH-JKMP").unwrap());
        assert_ne!(first.seed, second.seed);
        assert_ne!(first.token, second.token);
        assert_ne!(first.host_id(), second.host_id());
    }

    #[test]
    fn token_check_needs_the_exact_bytes() {
        let token = [7u8; TOKEN_LEN];
        assert!(token_matches(&token, &[7u8; TOKEN_LEN]));
        assert!(!token_matches(&token, &[8u8; TOKEN_LEN]));
        assert!(!token_matches(&token, &[7u8; TOKEN_LEN - 1]));
        assert!(!token_matches(&token, &[]));
        assert!(!token_matches(&token, &[7u8; TOKEN_LEN + 1]));
    }

    #[test]
    fn alpn_carries_the_protocol_id() {
        let alpn = alpn();
        assert!(alpn.starts_with(b"bevy-garage/p2p/"));
        assert!(alpn.ends_with(&PROTOCOL_ID.to_be_bytes()));
    }
}
