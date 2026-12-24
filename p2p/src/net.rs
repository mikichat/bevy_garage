// 두 끝점의 설정과 QUIC datagram ↔ 127.0.0.1 UDP 소켓 사이의 패킷 펌프를 담은 모듈
use std::net::SocketAddr;
#[cfg(test)]
use std::sync::{Arc, OnceLock};

#[cfg(test)]
use iroh::RelayMode;
use iroh::{
    endpoint::{presets, Builder, Connection},
    Endpoint, EndpointAddr, EndpointId, SecretKey,
};
use tokio::net::UdpSocket;

use crate::frame::{self, Reassembler, MAX_PACKET};

/// How the two endpoints find each other.
#[derive(Clone)]
pub(crate) enum Net {
    /// n0 relays and address lookup. This is what the game uses.
    Public,
    /// Like `Public`, but the joiner has no direct sockets, so only the relay carries packets.
    #[cfg(test)]
    PublicRelayOnly,
    /// Loopback only, with no relay and no address lookup. The host writes its address here.
    #[cfg(test)]
    Local(Arc<OnceLock<EndpointAddr>>),
    /// Loopback with no relay at all: the endpoint can never become online. Tests only.
    #[cfg(test)]
    Offline,
}

impl Net {
    pub(crate) fn host_builder(&self, secret: SecretKey, alpn: Vec<u8>) -> Builder {
        match self {
            Net::Public => Endpoint::builder(presets::N0)
                .secret_key(secret)
                .alpns(vec![alpn]),
            #[cfg(test)]
            Net::PublicRelayOnly => Endpoint::builder(presets::N0)
                .secret_key(secret)
                .alpns(vec![alpn]),
            #[cfg(test)]
            Net::Local(_) | Net::Offline => local_builder().secret_key(secret).alpns(vec![alpn]),
        }
    }

    pub(crate) fn join_builder(&self) -> Builder {
        match self {
            Net::Public => Endpoint::builder(presets::N0),
            #[cfg(test)]
            Net::PublicRelayOnly => Endpoint::builder(presets::N0).clear_ip_transports(),
            #[cfg(test)]
            Net::Local(_) | Net::Offline => local_builder(),
        }
    }

    /// Whether the endpoint must reach a relay before it can be found.
    pub(crate) fn waits_online(&self) -> bool {
        match self {
            Net::Public => true,
            #[cfg(test)]
            Net::PublicRelayOnly => true,
            #[cfg(test)]
            Net::Local(_) => false,
            #[cfg(test)]
            Net::Offline => true,
        }
    }

    /// Where a joiner dials to reach the host with this endpoint id.
    pub(crate) fn target(&self, host: EndpointId) -> Option<EndpointAddr> {
        match self {
            Net::Public => Some(EndpointAddr::from(host)),
            #[cfg(test)]
            Net::PublicRelayOnly => Some(EndpointAddr::from(host)),
            #[cfg(test)]
            Net::Local(published) => published.get().cloned(),
            #[cfg(test)]
            Net::Offline => None,
        }
    }

    /// Lets a local joiner learn the host's address. Only tests need this.
    pub(crate) fn publish(&self, endpoint: &Endpoint) {
        match self {
            Net::Public => {
                let _ = endpoint;
            }
            #[cfg(test)]
            Net::PublicRelayOnly => {}
            #[cfg(test)]
            Net::Local(published) => {
                let _ = published.set(endpoint.addr());
            }
            #[cfg(test)]
            Net::Offline => {}
        }
    }
}

/// Loopback endpoint without relay or address lookup, for tests.
#[cfg(test)]
pub(crate) fn local_builder() -> Builder {
    Endpoint::builder(presets::Minimal)
        .relay_mode(RelayMode::Disabled)
        .clear_address_lookup()
        .clear_ip_transports()
        .bind_addr("127.0.0.1:0")
        .expect("loopback is a valid bind address")
}

/// Carries packets both ways until the connection closes.
///
/// Packets from the QUIC side go to `peer`. Packets from `socket` are split
/// to fit a datagram. With `learn`, the first sender of `socket` becomes the
/// peer, and packets from anyone else are dropped.
pub(crate) async fn pump(
    conn: &Connection,
    socket: &UdpSocket,
    mut peer: Option<SocketAddr>,
    learn: bool,
) {
    let mut reassembler = Reassembler::default();
    let mut next_id = 0u32;
    let mut buf = vec![0u8; MAX_PACKET + 1];
    loop {
        tokio::select! {
            _ = conn.closed() => return,
            datagram = conn.read_datagram() => {
                let Ok(datagram) = datagram else { return };
                if let (Some(packet), Some(to)) = (reassembler.feed(&datagram), peer) {
                    let _ = socket.send_to(&packet, to).await;
                }
            }
            received = socket.recv_from(&mut buf) => {
                // Errors such as a reset from an earlier send are not fatal.
                let Ok((len, from)) = received else { continue };
                if len > MAX_PACKET {
                    continue;
                }
                match peer {
                    Some(known) if known != from => continue,
                    None if !learn => continue,
                    None => peer = Some(from),
                    Some(_) => {}
                }
                let limit = conn.max_datagram_size().unwrap_or(0);
                let id = next_id;
                next_id = next_id.wrapping_add(1);
                if let Some(parts) = frame::split(&buf[..len], limit, id) {
                    for part in parts {
                        let _ = conn.send_datagram(part.into());
                    }
                }
            }
        }
    }
}
