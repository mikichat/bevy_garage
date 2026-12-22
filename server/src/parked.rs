// 서버 주차 차량 목록: 검증된 자세 보관, 용량 제한·오래된 순 제거, 1100바이트 이하 분할 인코딩
use bevy_garage_net::{
    encode, ParkedCarId, ParkedCarState, PlayerId, ServerMessage, MAX_PARKED_CARS,
    MAX_PARKED_CARS_PER_PLAYER, PARKED_MESSAGE_MAX_BYTES,
};

/// A parked car is protected from eviction while any joined player is within
/// this horizontal distance of it.
pub const PARKED_KEEP_PLAYER_RADIUS_M: f32 = 15.0;

/// Validated pose of a car being parked; the store assigns the id.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ParkedPose {
    /// Index into `VehicleKind::ALL` or `RACE_CAR_KIND`.
    pub kind: u8,
    pub color: u8,
    pub xz_cm: [i32; 2],
    pub yaw: u16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ParkedCar {
    pub state: ParkedCarState,
    pub owner: PlayerId,
}

/// Result of registering a parked car: its assigned state and every id that
/// had to be evicted to make room.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParkedInsert {
    pub car: ParkedCarState,
    pub evicted: Vec<ParkedCarId>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParkError {
    PerPlayerLimit,
    GlobalLimit,
}

/// Parked cars in insertion order (oldest first) with a never-reused id counter.
#[derive(Default)]
pub struct ParkedStore {
    cars: Vec<ParkedCar>,
    next_id: ParkedCarId,
}

fn car_near_any_player(car: &ParkedCarState, players: &[[f32; 3]]) -> bool {
    let x = car.xz_cm[0] as f32 / 100.0;
    let z = car.xz_cm[1] as f32 / 100.0;
    let radius_sq = PARKED_KEEP_PLAYER_RADIUS_M * PARKED_KEEP_PLAYER_RADIUS_M;
    players.iter().any(|position| {
        if !position[0].is_finite() || !position[2].is_finite() {
            return false;
        }
        let dx = position[0] - x;
        let dz = position[2] - z;
        dx * dx + dz * dz <= radius_sq
    })
}

impl ParkedStore {
    pub fn new() -> Self {
        Self {
            cars: Vec::new(),
            next_id: 1,
        }
    }

    pub fn len(&self) -> usize {
        self.cars.len()
    }

    pub fn is_empty(&self) -> bool {
        self.cars.is_empty()
    }

    pub fn iter(&self) -> impl Iterator<Item = &ParkedCar> {
        self.cars.iter()
    }

    pub fn states(&self) -> Vec<ParkedCarState> {
        self.cars.iter().map(|car| car.state).collect()
    }

    pub fn get(&self, id: ParkedCarId) -> Option<&ParkedCar> {
        self.cars.iter().find(|car| car.state.id == id)
    }

    pub fn remove(&mut self, id: ParkedCarId) -> Option<ParkedCar> {
        let index = self.cars.iter().position(|car| car.state.id == id)?;
        Some(self.cars.remove(index))
    }

    /// Registers `pose` for `owner`, enforcing the per-player limit (4) and
    /// the global limit (64). When a limit is reached, the oldest evictable car
    /// is removed first; a car with any player within
    /// `PARKED_KEEP_PLAYER_RADIUS_M` is never evicted. If every candidate is
    /// protected the insert fails without changing the store.
    pub fn insert(
        &mut self,
        owner: PlayerId,
        pose: ParkedPose,
        players: &[[f32; 3]],
    ) -> Result<ParkedInsert, ParkError> {
        let mut taken = vec![false; self.cars.len()];
        let mut evict_ids = Vec::new();
        let mut owner_remaining = self.cars.iter().filter(|car| car.owner == owner).count();
        let mut remaining = self.cars.len();

        while owner_remaining >= MAX_PARKED_CARS_PER_PLAYER {
            let Some(index) = self.cars.iter().enumerate().position(|(index, car)| {
                !taken[index] && car.owner == owner && !car_near_any_player(&car.state, players)
            }) else {
                return Err(ParkError::PerPlayerLimit);
            };
            taken[index] = true;
            owner_remaining -= 1;
            remaining -= 1;
            evict_ids.push(self.cars[index].state.id);
        }

        while remaining >= MAX_PARKED_CARS {
            let Some(index) = self.cars.iter().enumerate().position(|(index, car)| {
                !taken[index] && !car_near_any_player(&car.state, players)
            }) else {
                return Err(ParkError::GlobalLimit);
            };
            taken[index] = true;
            remaining -= 1;
            evict_ids.push(self.cars[index].state.id);
        }

        for index in (0..self.cars.len()).rev() {
            if taken[index] {
                self.cars.remove(index);
            }
        }

        let mut id = self.next_id;
        while id == 0 || self.cars.iter().any(|car| car.state.id == id) {
            id = id.wrapping_add(1);
        }
        self.next_id = id.wrapping_add(1);
        if self.next_id == 0 {
            self.next_id = 1;
        }
        let state = ParkedCarState {
            id,
            kind: pose.kind,
            color: pose.color,
            xz_cm: pose.xz_cm,
            yaw: pose.yaw,
        };
        self.cars.push(ParkedCar { state, owner });
        Ok(ParkedInsert {
            car: state,
            evicted: evict_ids,
        })
    }
}

fn varint_len(value: usize) -> usize {
    let mut value = value as u64;
    let mut bytes = 1;
    while value >= 0x80 {
        value >>= 7;
        bytes += 1;
    }
    bytes
}

/// Encodes all parked cars as independent `ServerMessage::ParkedCars` messages,
/// each at most `PARKED_MESSAGE_MAX_BYTES` (1100 bytes). Empty input yields no
/// messages. Every car is mentioned exactly once across the returned messages.
pub fn encode_parked_messages(cars: &[ParkedCarState]) -> Vec<Vec<u8>> {
    if cars.is_empty() {
        return Vec::new();
    }
    let empty = encode(&ServerMessage::ParkedCars { cars: Vec::new() });
    // postcard writes a Vec length varint; an empty Vec contributes one byte.
    let base_len = empty.len() - 1;
    let mut messages = Vec::new();
    let mut current: Vec<ParkedCarState> = Vec::new();
    let mut current_bytes = 0usize;
    for car in cars {
        let item = encode(car).len();
        let next_len =
            base_len + varint_len(current.len() + 1) + current_bytes + item;
        if next_len > PARKED_MESSAGE_MAX_BYTES && !current.is_empty() {
            messages.push(encode(&ServerMessage::ParkedCars {
                cars: std::mem::take(&mut current),
            }));
            current_bytes = 0;
        }
        let next_len =
            base_len + varint_len(current.len() + 1) + current_bytes + item;
        if next_len > PARKED_MESSAGE_MAX_BYTES {
            continue;
        }
        current.push(*car);
        current_bytes += item;
    }
    if !current.is_empty() {
        messages.push(encode(&ServerMessage::ParkedCars { cars: current }));
    }
    messages
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_garage_net::{decode, RACE_CAR_KIND};

    fn pose(x_m: f32, z_m: f32, kind: u8) -> ParkedPose {
        ParkedPose {
            kind,
            color: 2,
            xz_cm: [(x_m * 100.0) as i32, (z_m * 100.0) as i32],
            yaw: 16384,
        }
    }

    #[test]
    fn per_player_limit_evicts_oldest_own_car() {
        let mut store = ParkedStore::new();
        let far = [[1000.0_f32, 0.0, 1000.0]];
        let mut ids = Vec::new();
        for i in 0..4 {
            let result = store.insert(7, pose(i as f32 * 40.0, 0.0, 0), &far).unwrap();
            assert!(result.evicted.is_empty());
            ids.push(result.car.id);
        }
        assert_eq!(store.len(), 4);

        let fifth = store.insert(7, pose(200.0, 0.0, 0), &far).unwrap();
        assert_eq!(fifth.evicted, vec![ids[0]]);
        assert_eq!(store.len(), 4);
        assert!(store.get(ids[0]).is_none());
        for id in &ids[1..] {
            assert!(store.get(*id).is_some());
        }
        assert!(store.get(fifth.car.id).is_some());

        // Another player's cars do not count toward this player's limit.
        let other = store.insert(8, pose(240.0, 0.0, 0), &far).unwrap();
        assert!(other.evicted.is_empty());
        assert_eq!(store.len(), 5);
    }

    #[test]
    fn global_limit_evicts_oldest_and_never_evicts_near_player() {
        let mut store = ParkedStore::new();
        let far = [[1000.0_f32, 0.0, 1000.0]];
        let mut first = Vec::new();
        for owner in 0..16u64 {
            for slot in 0..4 {
                let x = owner as f32 * 40.0 + slot as f32 * 5.0;
                let result = store.insert(owner, pose(x, 0.0, 0), &far).unwrap();
                first.push(result.car.id);
            }
        }
        assert_eq!(store.len(), MAX_PARKED_CARS);

        // The oldest car has a player near it (12 m away, beyond the 15 m radius
        // of the second oldest car at 17 m), so the second oldest is evicted.
        let protected = store.get(first[0]).unwrap().state;
        let protected_pos = [
            protected.xz_cm[0] as f32 / 100.0 - 12.0,
            0.0,
            protected.xz_cm[1] as f32 / 100.0,
        ];
        let result = store
            .insert(99, pose(900.0, 0.0, 1), &[protected_pos])
            .unwrap();
        assert_eq!(result.evicted, vec![first[1]]);
        assert_eq!(store.len(), MAX_PARKED_CARS);
        assert!(store.get(first[0]).is_some());
        assert!(store.get(first[1]).is_none());

        // If every parked car has a player near it, insert fails atomically.
        let all_near: Vec<[f32; 3]> = store
            .states()
            .iter()
            .map(|car| [car.xz_cm[0] as f32 / 100.0, 0.0, car.xz_cm[1] as f32 / 100.0])
            .collect();
        let before: Vec<ParkedCarId> = store.states().iter().map(|car| car.id).collect();
        assert_eq!(
            store.insert(100, pose(950.0, 0.0, 1), &all_near).err(),
            Some(ParkError::GlobalLimit)
        );
        let after: Vec<ParkedCarId> = store.states().iter().map(|car| car.id).collect();
        assert_eq!(before, after);
    }

    #[test]
    fn per_player_limit_skips_protected_own_car() {
        let mut store = ParkedStore::new();
        let far = [[1000.0_f32, 0.0, 1000.0]];
        let a = store.insert(1, pose(0.0, 0.0, 0), &far).unwrap().car.id;
        let b = store.insert(1, pose(40.0, 0.0, 0), &far).unwrap().car.id;
        let c = store.insert(1, pose(80.0, 0.0, 0), &far).unwrap().car.id;
        let d = store.insert(1, pose(120.0, 0.0, 0), &far).unwrap().car.id;
        let near_a = [[1.0_f32, 0.0, 1.0]];
        let result = store.insert(1, pose(160.0, 0.0, 0), &near_a).unwrap();
        assert_eq!(result.evicted, vec![b]);
        assert!(store.get(a).is_some());
        assert!(store.get(b).is_none());
        assert!(store.get(c).is_some());
        assert!(store.get(d).is_some());
    }

    #[test]
    fn parked_messages_stay_under_limit_and_cover_every_car() {
        assert!(encode_parked_messages(&[]).is_empty());
        let cars: Vec<ParkedCarState> = (0..100u32)
            .map(|i| ParkedCarState {
                id: 0xFFFF_FF00 + i,
                kind: if i % 7 == 0 { RACE_CAR_KIND } else { (i % 6) as u8 },
                color: (i % 8) as u8,
                xz_cm: [i as i32 * 12345 - 500_000, -(i as i32) * 4321],
                yaw: (i as u16).wrapping_mul(3000),
            })
            .collect();
        let messages = encode_parked_messages(&cars);
        assert!(messages.len() > 1, "large list should split");
        let mut decoded = Vec::new();
        for bytes in &messages {
            assert!(
                bytes.len() <= PARKED_MESSAGE_MAX_BYTES,
                "message {} bytes exceeds limit",
                bytes.len()
            );
            let message: ServerMessage = decode(bytes).expect("encoded parked message");
            match message {
                ServerMessage::ParkedCars { cars } => {
                    assert!(!cars.is_empty());
                    decoded.extend(cars);
                }
                other => panic!("unexpected message {other:?}"),
            }
        }
        assert_eq!(decoded, cars);
    }
}
