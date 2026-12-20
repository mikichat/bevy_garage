# 오픈월드 1차 작업 컨텍스트 노트

## 결정

- 기존 레이스 트랙을 도로망으로 바꾸지 않고 새 크레이트 `world`에 별도 오픈월드 모드를 만든다. 진행률·랩 로직(`CarTrack`, `progress_system`)을 건드리지 않아 레이스 모드 회귀 위험이 없다.
- GTA 시리즈의 맵·캐릭터·에셋은 복제하지 않는다. 절차적 격자 도시와 기본 도형만 쓴다.
- 도로망은 24×24 교차로 격자, 교차로 간격 120 m(약 2.8 km 도시). 편도 1차로 우측통행, 차선 중심 2.5 m, 도로 반폭 6 m, 인도 4 m.
- 청크 240 m(2블록), 플레이어 청크 기준 체비쇼프 거리 2(5×5)만 로드한다. 지면 충돌체는 하나로 항상 유지해 청크 경계에서 차가 떨어지지 않게 한다.
- 신호는 `RoadGraph::signal(node, axis, t)` 하나로 결정적으로 계산한다. 도로 워커(신호등 표시)와 교통 워커(정지)가 같은 함수를 쓰므로 서로 상태를 주고받을 필요가 없다.
- NPC 차는 물리 차량(바퀴 조인트 4개, 서브스텝 20)이 아니라 키네마틱 강체로 만든다. 물리 차량 수십 대는 프레임 비용이 너무 크다.
- 탑승·하차는 `Player` 마커를 캐릭터와 차 사이에서 옮기는 방식이다. 카메라(`With<Player>` 단일 추적)와 `input_system`(`Car` + `Player`)을 고치지 않아도 된다.
- 워커 3개가 파일을 나눠 맡는다(roads+streaming / traffic / player). 시스템 이름과 등록 순서는 `world/src/lib.rs`에 고정했고 워커는 시그니처(파라미터)만 바꾼다.
- 워커는 `CARGO_TARGET_DIR=C:/Users/cmy/bevy_garage/target`을 공유한다.

- Orca에 `ccds`/`ccm4` 별칭이 설정되어 있지 않아(`agent_unconfigured`) MCode 워커는 `minimax-code` 에이전트로 시작했다.

- 탑승·하차 워커가 기존 버그를 발견했다. `Car.brake = 1`이면 `car/src/esp.rs`가 역토크를 걸어 세워 둔 차가 뒤로 간다. 워커는 범위 밖이라 `player.rs`의 `ParkedCar`(LockedAxes·속도 0)로 우회했다. 원인 수정 여부는 리뷰 후 결정한다.
- 도로 워커가 조명 보강용 그림자 없는 보조 DirectionalLight 2개를 `world_ground_start_system`에 넣었다(남북 도로 벽면이 너무 어두움). 오픈월드 모드에만 적용된다.

- 리뷰 반영 판단: `esp.rs`의 "정지 상태 brake = 후진"은 레이스 모드의 후진 동작일 수 있어 고치지 않는다. 대신 하차 시 brake를 0으로 둔다.
- 청크 경계가 블록 중심과 도로 중점을 지나 외곽에 구멍이 생기던 문제는 `GRID`를 25(홀수)로 바꿔 교차로를 BLOCK 배수에 놓는 방식으로 해결했다. 청크(240 m)가 정확히 2블록을 담는다.
- 보류한 리뷰 항목: 인도 충돌체 없음(의도. 차가 연석에 튀지 않게), 하차 지점 충돌 검사, 청크 로드당 전체 순회(약 2천 회), StdRng 버전 간 결정성, `src/spawn.rs`의 기존 `dbg!`, `ChunkUnloaded` 미사용(이후 단계에서 쓸 수 있음).

- GRID 25에서 도로 13줄의 중심선이 청크 경계와 겹쳐, 그 도로는 폭 방향으로 이웃 청크에 걸친다. 소유 청크가 통째로 그리므로 로드 영역 맨 바깥(약 480 m)에서만 절반이 빠져 보일 수 있다. 거리가 멀어 보류한다.
- 다음 단계 후보: 차량 탈취(NPC 차를 물리 차로 교체), 보행자 AI(인도 내비), 경찰·수배, 미니맵, 낮·밤 주기.

## 워커 (run_bea95d8fb8ea)

- world-roads: ctx_f69adeee4365
- world-traffic: ctx_494588704e32
- world-player: ctx_570adf951d1e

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

# 오픈월드 2차: 차량 탈취 컨텍스트 노트

## 결정

- 사용자가 다음 단계로 "차량 탈취"만 골랐다. 운전자 도주 같은 부가 연출은 넣지 않는다.
- 탈취는 메시지 한 개로 분리한다. `enter_exit_car_system`(player.rs)이 대상만 고르고 `HijackRequest`를 쓰며, `hijack_system`(hijack.rs)이 NPC를 지우고 `spawn_car`로 물리 차를 같은 자세·속도로 만든다. 파일이 겹치지 않아 워커 병렬 작업이 가능하다.
- F를 눌렀을 때 물리 차와 NPC 차 중 더 가까운 쪽을 고른다. 범위는 둘 다 `ENTER_RANGE`(4 m, lib.rs로 이동).
- 안내 문구(prompt.rs)는 탈취를 플레이어가 알아챌 수 있게 하는 최소 UI다. world 크레이트에 `bevy_text`·`bevy_ui` 기능을 추가했다(단독 `cargo test -p bevy_garage_world` 빌드용).
- 플레이 검증은 사용자 선택에 따라 deskcrew 백그라운드 입력만 쓴다. `--real`은 쓰지 않는다.

## 워커 (run_5dfca121e738)

- hijack-select: ctx_f5bbbb534114
- hijack-swap: ctx_9799ad946f75
- hijack-prompt: ctx_fec8898e2c74
- 리뷰 보류 항목(차단 이슈 없음): 탈취 직후 1프레임 동안 속도 0이라 하차가 허용됨(F가 연속 두 프레임에 눌려야 해서 실사용 영향 작음), `CarRes` 씬이 None이면 플레이어가 사라짐(Startup에서 항상 설정돼 도달 불가), NPC 높이 0.7 → 물리 차 0.47 스냅 문서 불일치, 바퀴 각속도 미설정, `MAX_EXIT_SPEED` 중복. 필요하면 다음 작업에서 정리한다.
- deskcrew 백그라운드 `key --hold`로는 이동이 확인되지 않았다. 지속 입력이 필요한 플레이 확인(청크 경계 주행, NPC 신호 정지)은 `--real` 허용이나 사용자 직접 플레이가 필요하다.
- deskcrew `--real` 확인 결과: `do "key up --hold N --real"`로 가속은 되지만, 캡처 한 장마다 약 3초 지연이 있어 화면을 보며 조향하는 폐루프 운전이 불가능했다(조향 없이 가속하다 교차로·건물에 충돌). 그래서 자동 주행 측정 예제 `examples/open_world_check.rs`(워커 world-check, ctx_e3332494fb52)로 청크 경계 통과·차 높이·기울기·NPC 신호 정지/신호 위반을 수치로 검증한다. 단일 검증 작업이라 3개 분해 규칙의 예외로 워커 1개만 쓴다.

# 오픈월드 3차: 보행자 AI 컨텍스트 노트

## 결정

- 기존 정지선(교차로 중심에서 6 m)에는 횡단보도를 둘 자리가 없다. 실제 도로처럼 "정지선 → 횡단보도 → 교차로" 순서가 되도록 차선 끝을 `STOP_LINE_OFFSET`(10 m)으로 물렸다. 횡단보도는 중심에서 6.5~9.5 m, 인도 모서리 중심(8 m)과 맞춘다.
- 보행자는 건너는 도로와 평행한 방향 신호가 초록이고 `PED_CROSS_TIME`(6.7 s) 뒤에도 빨강이 아닐 때만 횡단을 시작한다(`RoadGraph::crossing_allowed`). 신호 주기에 전방향 적색이 없어서 초록 초반에만 출발하게 했다. 테스트로 횡단 중에는 건너는 도로 신호가 초록이 아님을 확인했다.
- 회전하는 NPC 차와 횡단 보행자가 겹칠 수 있다. NPC 차가 보행자를 장애물로 보고 멈추는 것으로 해결한다(traffic.rs).
- 보행자는 물리 충돌체 없이 만든다. 플레이어 차와 부딪히는 처리(넘어짐 등)는 이번 범위 밖이다.

## 워커 (run_5dfca121e738)

- ped-ai: ctx_912e8ea5727e
- ped-crosswalk: ctx_e557de23a398
- ped-traffic: ctx_12e6c1dfc1bb
- 보행자 리뷰(Haiku 14건) 반영: 보행자 앞 급정거(감지 10 m, 즉시 속도 0) → 감속 곡선 적용(ped-traffic), 저fps에서 보행자 dt clamp와 신호 시계 불일치·횡단 전 NPC 차 확인·그림자/Transform 비용(ped-ai), 횡단보도 막대 4800 엔티티 → 메시 병합(ped-crosswalk), 보행자→교통 시스템 순서 명시(lib.rs, 지휘자).
- 보류: 차량별 Vec 할당(규모상 작음), 베지어 호 길이 근사 10%, 플레이어 시야 내 보행자 팝업, 정지 테스트가 시스템 로직 복제, 횡단 시작 창 20 s 중 2 s(평균 대기 약 9 s, 신호 주기에 전방향 적색이 없어 의도).

# 오픈월드 4차 결정

- 뛰기는 이미 Shift(4 → 8 m/s)로 있음. 사용자 선택: 속도 유지, 걷기·뛰기 애니메이션과 `[Shift] Run` 안내만 추가.
- 탈취 차종: 사용자 선택 "겉모양 유지". 버스를 뺏으면 버스 외형·크기·무게의 물리 차량이 된다. 플레이어 원래 스포츠카는 그대로.
- `VehicleKind`는 `NpcCar` 필드가 아니라 별도 컴포넌트(기존 `NpcCar {..}` 리터럴·테스트를 깨지 않기 위해). 없으면 Sedan으로 취급.
- 외형 좌표 규약: `spawn_vehicle_visual`이 부모 아래 `(0, -ground_offset, 0)`에 시각 루트를 만들고, 차체는 지면 y=0부터 `dims()` 높이, +Z 전방. NPC는 바퀴까지 그리고, 물리 차량은 물리 바퀴가 따로 렌더되므로 `with_wheels=false`.
- 워커 (run_5dfca121e738): vk-models ctx_118cf2b0ad36, vk-traffic ctx_e71ff29e7e1c, vk-hijack ctx_1c78875fd871, vk-player ctx_058e7febac4d. Haiku 통합 리뷰는 병합 후.
- 4차 리뷰(Haiku) 반영 대상: 장애물 차를 점으로 취급(high), 스프링 강성 질량 스케일이 rapier AccelerationBased 모터와 중복, NPC 시각 바퀴와 탈취 물리 바퀴 배치 불일치, 탈취 시 색 변경(지휘자가 VehicleColor로 수정).
- 4차 리뷰 보류(low): 탈취 차 충돌체가 시각 높이의 약 48%만 덮음(지붕 비충돌), 정지선 넘은 뒤 출구 막히면 교차로 안 정지, 회전 중 버스 후미 오버행 스윙 미반영, 버스·트럭도 조향 45°, 교통 프레임당 Vec 할당·O(N²), 보행자-차 점유 검사의 링크 중점 재계산.

# 오픈월드 5차 결정

- 점프는 Space. 도보 중에는 Space가 다른 기능에 쓰이지 않음(레이스 Shift+Space 재스폰은 차가 Player일 때만).
- 추적 시점은 오픈월드 기본값으로만 적용. 레이스 모드 기본(Near)은 유지하고 키 6으로 선택 가능.
- MCode 워커 두 개가 시작 직후 Usage limit(42212)로 멈춤 → 사용자 선택으로 Haiku 워커로 대체(30:70 배분 예외). foot-jump-h ctx_e963e9fd0bdb, chase-cam-h ctx_b34d3dff8166 (시작 순서상 추정).
