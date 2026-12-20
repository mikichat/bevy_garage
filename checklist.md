# 도시 맵 작업 체크리스트

목표: 레이스 트랙 주변에 빌딩·신호등·보행자를 배치해 도시처럼 보이게 한다.

- [x] 공유 레이아웃 뼈대 `track/src/city/mod.rs` (`CityLayout`, `RoadsideSlot`, `CityPlugin`) → 레이아웃 테스트 통과
- [x] `TrackPlugin`에 `CityPlugin` 연결
- [ ] 빌딩: `track/src/city/building.rs` (워커 city-buildings, minimax-code)
- [ ] 신호등: `track/src/city/traffic_light.rs` (워커 city-traffic-lights, minimax-code)
- [ ] 보행자: `track/src/city/pedestrian.rs` (워커 city-pedestrians, minimax-code)
- [ ] 세 브랜치 병합 후 `cargo build`, `cargo test -p bevy_garage_track`
- [ ] 통합 리뷰 (Haiku 5.5, 읽기 전용)
- [ ] 실행 확인: `camera_jitter` 예제로 패닉·fps 확인, deskcrew 스크린샷
- [ ] 푸시
