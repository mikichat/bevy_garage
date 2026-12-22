// 멀티플레이 서버와 클라이언트가 공유하는 메시지 형식과 채널 설정 (Bevy 비의존)
use renet::{ChannelConfig, ConnectionConfig, DefaultChannel};
use serde::{de::DeserializeOwned, Deserialize, Serialize};

/// Netcode protocol id. Bump it whenever a message layout changes: peers with
/// different ids cannot connect.
pub const PROTOCOL_ID: u64 = 0x6265_7679_6761_7203;
pub const DEFAULT_PORT: u16 = 5000;
/// Snapshots per second sent by the server, and states per second sent by a client.
pub const TICK_HZ: u32 = 30;
pub const MAX_NAME_CHARS: usize = 24;
/// Number of vehicle kinds, in `VehicleKind::ALL` order.
pub const VEHICLE_KINDS: u8 = 6;
/// Parked car kind index for the player's default race car (not in `VehicleKind::ALL`).
pub const RACE_CAR_KIND: u8 = VEHICLE_KINDS;
/// Number of valid parked car kind indices: every `VehicleKind` plus the race car.
pub const PARKED_CAR_KINDS: u8 = VEHICLE_KINDS + 1;
/// Number of selectable body paint colors (`BODY_COLORS`).
pub const VEHICLE_COLORS: u8 = 8;
/// Maximum number of parked cars one player may keep registered at once.
pub const MAX_PARKED_CARS_PER_PLAYER: usize = 4;
/// Maximum number of parked cars across the whole server.
pub const MAX_PARKED_CARS: usize = 64;
/// Upper bound of one encoded `ServerMessage::ParkedCars`, so it fits a single packet.
pub const PARKED_MESSAGE_MAX_BYTES: usize = NPC_MESSAGE_MAX_BYTES;

/// NPC states per second sent by the server.
pub const NPC_HZ: u32 = 15;
/// Upper bound of one encoded `ServerMessage::Npcs`, so it fits a single packet.
/// The server splits larger updates into several independent messages.
pub const NPC_MESSAGE_MAX_BYTES: usize = 1100;
/// A client drops an NPC that no `Npcs` message has mentioned for this long. The
/// server simply stops sending NPCs that are out of a client's range.
pub const NPC_TIMEOUT_SECS: f64 = 1.0;

pub type PlayerId = u64;
/// Never reused while the server runs. Cars and pedestrians share one id space.
pub type NpcId = u32;

/// Server-assigned parked car id, unique for the server's lifetime.
pub type ParkedCarId = u32;

/// What a player currently looks like.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
pub enum Body {
    Foot,
    /// The player's original race car.
    RaceCar,
    /// A hijacked vehicle: index into `VehicleKind::ALL` and paint color index.
    Vehicle {
        kind: u8,
        color: u8,
    },
}

/// Pose of one player. `rotation` is a unit quaternion (x, y, z, w).
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq)]
pub struct PlayerState {
    pub position: [f32; 3],
    pub rotation: [f32; 4],
    pub velocity: [f32; 3],
    pub body: Body,
}

/// Pose of one NPC car, quantized to centimetres and 1/65536 turns.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
pub struct NpcCarState {
    pub id: NpcId,
    /// Index into `VehicleKind::ALL`.
    pub kind: u8,
    pub color: u8,
    /// World x and z of the car center.
    pub xz_cm: [i32; 2],
    pub yaw: u16,
    pub speed_cm: u16,
}

/// Pose of one NPC pedestrian.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
pub struct NpcPedState {
    pub id: NpcId,
    /// Which person model to show.
    pub look: u8,
    /// World position of the feet.
    pub pos_cm: [i32; 3],
    pub yaw: u16,
    /// Leg swing, -127..=127 for the full stride either way.
    pub swing: i8,
    /// Knock-down roll, -127..=127 for lying on either side, 0 upright.
    pub roll: i8,
}

/// Pose and look of one parked car left behind by a player, quantized like
/// `NpcCarState`: world x/z in centimetres and yaw in 1/65536 turns.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
pub struct ParkedCarState {
    pub id: ParkedCarId,
    /// Index into `VehicleKind::ALL`, or `RACE_CAR_KIND`.
    pub kind: u8,
    pub color: u8,
    pub xz_cm: [i32; 2],
    /// Yaw around +Y; 0 faces +Z.
    pub yaw: u16,
}

/// Client to server.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub enum ClientMessage {
    /// `RELIABLE`, first message after connecting.
    Hello { name: String },
    /// `UNRELIABLE`, `TICK_HZ` times per second. `seq` increases with every message.
    State { seq: u32, state: PlayerState },
    /// `RELIABLE`. The player took over this NPC car; the server removes it.
    HijackNpc { id: NpcId },
    /// `RELIABLE`. The player left this car parked at `position`/`rotation`;
    /// the server validates it and registers it under a new id.
    ParkCar {
        request_id: u32,
        kind: u8,
        color: u8,
        position: [f32; 3],
        rotation: [f32; 4],
    },
    /// `RELIABLE`. The player tries to enter parked car `id`. Only the first
    /// valid request for a still-parked car is accepted.
    EnterParkedCar { id: ParkedCarId },
}

/// Server to client.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub enum ServerMessage {
    /// `RELIABLE`, answer to `Hello`. `slot` is the lowest free spawn slot.
    Welcome {
        id: PlayerId,
        slot: u8,
        world_time: f64,
    },
    /// `RELIABLE`. Also sent to a new player for everyone already in the game.
    Joined { id: PlayerId, name: String },
    /// `RELIABLE`.
    Left { id: PlayerId },
    /// `UNRELIABLE`, `TICK_HZ` times per second. Holds every player with a known
    /// state, the receiver included. `world_time` is seconds since server start.
    Snapshot {
        tick: u32,
        world_time: f64,
        players: Vec<(PlayerId, PlayerState)>,
    },
    /// `UNRELIABLE`, `NPC_HZ` times per second. Part of the NPCs near the receiver;
    /// every message stands alone. `world_time` is the time of the poses.
    Npcs {
        world_time: f64,
        cars: Vec<NpcCarState>,
        peds: Vec<NpcPedState>,
    },
    /// `RELIABLE`. The NPC is gone for good (hijacked): drop it now and ignore
    /// late `Npcs` messages that still mention it.
    NpcRemoved { id: NpcId },
    /// `RELIABLE`. All parked cars already present, sent to a joining client as
    /// one or more independent messages, each at most `PARKED_MESSAGE_MAX_BYTES`.
    ParkedCars { cars: Vec<ParkedCarState> },
    /// `RELIABLE`. Answer to the sender's `ParkCar`: the assigned parked car.
    ParkedCarRegistered {
        request_id: u32,
        car: ParkedCarState,
    },
    /// `RELIABLE`. Answer to the sender's `ParkCar` when rejected.
    ParkCarRejected { request_id: u32 },
    /// `RELIABLE`. Another player parked this car; spawn it as an obstacle.
    ParkedCarAdded { car: ParkedCarState },
    /// `RELIABLE`. A parked car was entered or evicted; remove it.
    ParkedCarRemoved { id: ParkedCarId },
    /// `RELIABLE`. Answer to the sender's `EnterParkedCar`. A rejected client
    /// must return to walking.
    ParkedCarEnterResult { id: ParkedCarId, accepted: bool },
}

pub const UNRELIABLE: DefaultChannel = DefaultChannel::Unreliable;
pub const RELIABLE: DefaultChannel = DefaultChannel::ReliableOrdered;

/// Channel setup; both peers must use the same one.
pub fn connection_config() -> ConnectionConfig {
    let mut channels: Vec<ChannelConfig> = DefaultChannel::config();
    for channel in &mut channels {
        channel.max_memory_usage_bytes = 256 * 1024;
    }
    ConnectionConfig {
        server_channels_config: channels.clone(),
        client_channels_config: channels,
        ..Default::default()
    }
}

pub fn encode<T: Serialize>(message: &T) -> Vec<u8> {
    postcard::to_stdvec(message).expect("protocol messages always serialize")
}

/// `None` for malformed bytes. Never panics on untrusted input.
pub fn decode<T: DeserializeOwned>(bytes: &[u8]) -> Option<T> {
    postcard::from_bytes(bytes).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn state() -> PlayerState {
        PlayerState {
            position: [1., 2., 3.],
            rotation: [0., 0., 0., 1.],
            velocity: [4., 0., 5.],
            body: Body::Vehicle { kind: 4, color: 2 },
        }
    }

    #[test]
    fn messages_round_trip() {
        let client = ClientMessage::State {
            seq: 7,
            state: state(),
        };
        assert_eq!(decode(&encode(&client)), Some(client));
        let server = ServerMessage::Snapshot {
            tick: 1,
            world_time: 2.5,
            players: vec![(9, state())],
        };
        assert_eq!(decode(&encode(&server)), Some(server));
    }

    #[test]
    fn parked_car_messages_round_trip() {
        let car = ParkedCarState {
            id: 42,
            kind: RACE_CAR_KIND,
            color: 0,
            xz_cm: [1234, -567],
            yaw: 16384,
        };
        let client_messages = [
            ClientMessage::ParkCar {
                request_id: 9,
                kind: 3,
                color: 5,
                position: [1.0, 2.0, 3.0],
                rotation: [
                    0.0,
                    std::f32::consts::FRAC_1_SQRT_2,
                    0.0,
                    std::f32::consts::FRAC_1_SQRT_2,
                ],
            },
            ClientMessage::EnterParkedCar { id: 42 },
        ];
        for message in &client_messages {
            assert_eq!(decode::<ClientMessage>(&encode(message)).as_ref(), Some(message));
        }
        let server_messages = [
            ServerMessage::ParkedCars { cars: vec![car] },
            ServerMessage::ParkedCarRegistered {
                request_id: 9,
                car,
            },
            ServerMessage::ParkCarRejected { request_id: 9 },
            ServerMessage::ParkedCarAdded { car },
            ServerMessage::ParkedCarRemoved { id: 42 },
            ServerMessage::ParkedCarEnterResult {
                id: 42,
                accepted: true,
            },
        ];
        for message in &server_messages {
            assert_eq!(decode::<ServerMessage>(&encode(message)).as_ref(), Some(message));
        }
        assert_eq!(decode::<ServerMessage>(&[]), None);
    }

    #[test]
    fn malformed_bytes_are_rejected() {
        assert_eq!(decode::<ClientMessage>(&[]), None);
        assert_eq!(decode::<ClientMessage>(&[0xff; 16]), None);
        let bytes = encode(&ClientMessage::State {
            seq: 1,
            state: state(),
        });
        assert_eq!(decode::<ClientMessage>(&bytes[..bytes.len() - 1]), None);
    }
}
