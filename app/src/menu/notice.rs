// 실패 이유를 알아듣기 쉬운 한국어 문장으로 바꾼다 (영어 설명은 로그에만 남긴다)
use bevy_garage_p2p::P2pError;

pub const CODE_INCOMPLETE: &str = "방 코드 12글자를 모두 적어 주세요.";
pub const ROOM_OPEN_FAILED: &str = "방을 여는 데 실패했습니다. 다시 시도해 주세요.";
pub const ROOM_CLOSED: &str = "방이 닫혔습니다. 방장이 나갔거나 서버가 멈췄습니다.";
pub const CONNECTION_LOST: &str = "연결이 끊어졌습니다. 다시 접속해 주세요.";

/// The Korean sentence for a tunnel failure.
pub fn p2p(error: &P2pError) -> &'static str {
    match error {
        P2pError::Offline => "인터넷에 연결하지 못했습니다. 인터넷 연결을 확인해 주세요.",
        P2pError::RoomNotFound => "방을 찾지 못했습니다. 코드를 다시 확인해 주세요.",
        P2pError::Rejected => "방 코드가 맞지 않아 들어갈 수 없습니다. 코드를 다시 확인해 주세요.",
        P2pError::VersionMismatch => {
            "게임 버전이 서로 다릅니다. 두 PC 모두 최신 설치 파일로 설치해 주세요."
        }
        P2pError::Lost => CONNECTION_LOST,
        P2pError::Other(_) => "연결하지 못했습니다. 잠시 뒤에 다시 시도해 주세요.",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_failure_has_a_korean_sentence() {
        let errors = [
            P2pError::Offline,
            P2pError::RoomNotFound,
            P2pError::Rejected,
            P2pError::VersionMismatch,
            P2pError::Lost,
            P2pError::Other("english detail".to_string()),
        ];
        for error in &errors {
            let text = p2p(error);
            assert!(text.chars().any(|c| ('가'..='힣').contains(&c)), "{text}");
            assert!(!text.contains("english"));
        }
    }
}
