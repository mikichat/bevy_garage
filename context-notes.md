# 도시 맵 작업 컨텍스트 노트

## 결정

- 트랙(약 5 km 폐회로)은 그대로 두고 벽(중심선에서 ±7.5 m) 바깥에 도시를 배치한다. 도로망으로 바꾸면 주행·진행률(progress) 로직을 다 고쳐야 해서 범위가 너무 커진다.
- GTA6 외형은 복제하지 않는다. 에셋 없이 기본 도형(Cuboid, Capsule 등)과 StandardMaterial로 만든 독자 도시다.
- 띠 구분(중심선 기준 거리): 벽 7.5 m, 인도 9~13 m, 빌딩 16 m 이상. 상수는 `city/mod.rs`에 있다.
- 트랙이 자기 자신에 가까이 접히는 구간이 있어서, 배치 전 `CityLayout::is_clear`로 트랙 전체와의 거리와 지면 경계를 검사한다.
- `CityLayout`은 `Track::new()`가 순수 함수라서 `Plugin::build`에서 바로 계산해 리소스로 넣는다. Startup 순서 의존을 없애기 위함.
- 워커 3개가 파일 하나씩만 수정해 병합 충돌을 없앤다. 시스템 이름은 `mod.rs`에 고정했고 워커는 시그니처(파라미터)만 바꾼다.
- 통합 리뷰 워커(Haiku)는 세 구현 결과가 있어야 하므로 병합 후 시작한다.
- 워커는 의존성 재빌드를 피하려고 `CARGO_TARGET_DIR=C:/Users/cmy/bevy_garage/target`을 공유한다. 동시 빌드는 cargo 잠금으로 직렬화된다.

## 워커 (run_5dfca121e738)

- city-buildings: ctx_7aaa8b015eb0
- city-traffic-lights: ctx_374c6599d6fc
- city-pedestrians: ctx_8d9b6d11e037
- 신호등 배치 검사: 스펙의 `is_clear(p, 1., SIDEWALK_INNER)`는 9.5 m 지점 기둥을 전부 거부하는 스펙 오류였다. 워커가 `is_clear(p, 1., SIDEWALK_INNER - 1.)`(9 m 기준)로 바꿨고 타당하다.
- 리뷰 반영 범위: 우측 신호등 반사 행렬(det -1) 버그와 보행자 매 프레임 `is_clear`(fps 116→86 추정 원인)만 수정한다. `WALL_OFFSET` 리터럴 중복, 빌딩 죽은 분기, `distance_to_track` 제곱거리 최적화(시작 1회)는 범위 밖 정리라 보류한다.
- 성능: 도시 추가 후 debug fps 약 116 → 86, 보행자 매 프레임 검사 제거 후 약 93. 남은 비용은 엔티티 수(빌딩·지붕 1278, 보행자 약 1500)와 신호등 PointLight 25개로 추정한다.
