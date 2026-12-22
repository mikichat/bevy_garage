// 테스트 실행에서 화면 프레임을 정한 fps로 제한하고 쉬는 시간을 기록하는 플러그인
use bevy::prelude::*;
use std::time::{Duration, Instant};

/// Frame rate used by the check and measurement examples.
pub const TEST_FPS: f64 = 60.0;

/// Caps the frame rate by sleeping at the end of each frame.
pub struct FpsLimitPlugin(pub f64);

#[derive(Resource)]
pub struct FpsLimit {
    period: Duration,
    next: Instant,
    /// Time slept at the end of the previous frame. Subtract it from the frame
    /// time to get the time the frame actually needed.
    pub slept: Duration,
}

impl Plugin for FpsLimitPlugin {
    fn build(&self, app: &mut App) {
        app.insert_resource(FpsLimit {
            period: Duration::from_secs_f64(1.0 / self.0),
            next: Instant::now(),
            slept: Duration::ZERO,
        })
        .add_systems(Last, limit_fps_system);
    }
}

/// Systems in `Last` that read `FpsLimit::slept` for their frame run before this.
pub fn limit_fps_system(mut limit: ResMut<FpsLimit>) {
    let now = Instant::now();
    limit.slept = limit.next.saturating_duration_since(now);
    std::thread::sleep(limit.slept);
    // Keep an even cadence, but do not rush frames to catch up after a stall.
    limit.next = (limit.next + limit.period).max(now);
}
