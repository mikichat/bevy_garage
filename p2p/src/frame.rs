// 게임 패킷을 QUIC datagram 한도에 맞게 둘로 나누고 받는 쪽에서 다시 합치는 모듈
use std::collections::VecDeque;

/// Largest game packet the tunnel carries. Renet packets are about 1200 bytes.
pub(crate) const MAX_PACKET: usize = 1500;
/// Pieces that still wait for their partner. The oldest one is dropped first.
const MAX_PENDING: usize = 64;
const TAG_WHOLE: u8 = 0;
const TAG_PART: u8 = 1;
/// Tag, message id (u32 big endian) and part index (0 or 1).
const PART_HEADER: usize = 6;

/// Turns one game packet into datagrams of at most `limit` bytes each.
/// A packet that fits is sent whole. A larger one is cut into two parts.
/// Returns `None` when even two parts would not fit.
pub(crate) fn split(packet: &[u8], limit: usize, id: u32) -> Option<Vec<Vec<u8>>> {
    if packet.len() > MAX_PACKET {
        return None;
    }
    if packet.len() < limit {
        let mut whole = Vec::with_capacity(1 + packet.len());
        whole.push(TAG_WHOLE);
        whole.extend_from_slice(packet);
        return Some(vec![whole]);
    }
    let half = packet.len().div_ceil(2);
    if PART_HEADER + half > limit {
        return None;
    }
    let (first, second) = packet.split_at(half);
    Some(vec![part(id, 0, first), part(id, 1, second)])
}

fn part(id: u32, index: u8, body: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(PART_HEADER + body.len());
    out.push(TAG_PART);
    out.extend_from_slice(&id.to_be_bytes());
    out.push(index);
    out.extend_from_slice(body);
    out
}

struct Pending {
    id: u32,
    parts: [Option<Vec<u8>>; 2],
}

/// Joins the parts of split packets. Malformed datagrams are dropped, never panic.
#[derive(Default)]
pub(crate) struct Reassembler {
    pending: VecDeque<Pending>,
}

impl Reassembler {
    /// The whole packet, once the datagram that completes it arrives.
    pub(crate) fn feed(&mut self, datagram: &[u8]) -> Option<Vec<u8>> {
        match *datagram.first()? {
            TAG_WHOLE => {
                let body = &datagram[1..];
                (body.len() <= MAX_PACKET).then(|| body.to_vec())
            }
            TAG_PART => self.feed_part(datagram),
            _ => None,
        }
    }

    fn feed_part(&mut self, datagram: &[u8]) -> Option<Vec<u8>> {
        let header = datagram.get(..PART_HEADER)?;
        let id = u32::from_be_bytes([header[1], header[2], header[3], header[4]]);
        let index = usize::from(header[5]);
        if index > 1 {
            return None;
        }
        let position = match self.pending.iter().position(|pending| pending.id == id) {
            Some(position) => position,
            None => {
                if self.pending.len() == MAX_PENDING {
                    self.pending.pop_front();
                }
                self.pending.push_back(Pending {
                    id,
                    parts: [None, None],
                });
                self.pending.len() - 1
            }
        };
        let complete = {
            let entry = &mut self.pending[position];
            if entry.parts[index].is_some() {
                return None;
            }
            entry.parts[index] = Some(datagram[PART_HEADER..].to_vec());
            entry.parts.iter().all(Option::is_some)
        };
        if !complete {
            return None;
        }
        let Pending { parts, .. } = self.pending.remove(position)?;
        let [Some(mut packet), Some(second)] = parts else {
            return None;
        };
        if packet.len() + second.len() > MAX_PACKET {
            return None;
        }
        packet.extend_from_slice(&second);
        Some(packet)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const LIMIT: usize = 1100;

    fn packet(len: usize) -> Vec<u8> {
        (0..len).map(|i| (i * 31 % 251) as u8).collect()
    }

    /// Sends the datagrams in the given order and returns what came out.
    fn deliver(datagrams: &[Vec<u8>], order: &[usize]) -> Vec<Vec<u8>> {
        let mut reassembler = Reassembler::default();
        order
            .iter()
            .filter_map(|&i| reassembler.feed(&datagrams[i]))
            .collect()
    }

    fn round_trip(len: usize) -> Option<Vec<u8>> {
        let original = packet(len);
        let datagrams = split(&original, LIMIT, 7)?;
        assert!(datagrams.iter().all(|d| d.len() <= LIMIT));
        let order: Vec<usize> = (0..datagrams.len()).collect();
        let mut out = deliver(&datagrams, &order);
        assert_eq!(out.len(), 1);
        let rebuilt = out.remove(0);
        assert_eq!(rebuilt, original);
        Some(rebuilt)
    }

    #[test]
    fn empty_packet_travels_whole() {
        assert_eq!(round_trip(0), Some(Vec::new()));
    }

    #[test]
    fn packets_around_the_limit_round_trip() {
        // A whole packet needs one tag byte, so LIMIT - 1 is the last one sent whole.
        assert_eq!(split(&packet(LIMIT - 1), LIMIT, 1).unwrap().len(), 1);
        assert_eq!(split(&packet(LIMIT), LIMIT, 1).unwrap().len(), 2);
        for len in [1, LIMIT - 2, LIMIT - 1, LIMIT, LIMIT + 1, 1400] {
            assert!(round_trip(len).is_some(), "len {len}");
        }
    }

    #[test]
    fn split_stops_exactly_at_the_limit() {
        // Two parts of 750 bytes plus the 6-byte header make exactly 756.
        let limit = 756;
        assert_eq!(2 * (limit - PART_HEADER), MAX_PACKET);
        let datagrams = split(&packet(MAX_PACKET), limit, 3).unwrap();
        assert!(datagrams.iter().all(|d| d.len() == limit));
        assert_eq!(deliver(&datagrams, &[0, 1]), vec![packet(MAX_PACKET)]);
        assert!(split(&packet(MAX_PACKET), limit - 1, 3).is_none());
        assert!(split(&packet(MAX_PACKET + 1), limit, 3).is_none());
    }

    #[test]
    fn packet_over_the_cap_is_refused() {
        assert!(split(&packet(MAX_PACKET + 1), 10_000, 1).is_none());
    }

    #[test]
    fn tiny_limit_refuses_split_packets() {
        assert!(split(&packet(10), 0, 1).is_none());
        assert!(split(&packet(10), PART_HEADER, 1).is_none());
    }

    #[test]
    fn parts_may_arrive_in_any_order() {
        let original = packet(1400);
        let datagrams = split(&original, LIMIT, 9).unwrap();
        let out = deliver(&datagrams, &[1, 0]);
        assert_eq!(out, vec![original]);
    }

    #[test]
    fn a_lost_part_gives_nothing() {
        let datagrams = split(&packet(1400), LIMIT, 9).unwrap();
        assert!(deliver(&datagrams, &[0]).is_empty());
        assert!(deliver(&datagrams, &[1]).is_empty());
    }

    #[test]
    fn duplicate_part_is_ignored() {
        let original = packet(1400);
        let datagrams = split(&original, LIMIT, 9).unwrap();
        let out = deliver(&datagrams, &[0, 0, 1, 1]);
        assert_eq!(out, vec![original]);
    }

    #[test]
    fn orphans_are_capped() {
        let datagrams = split(&packet(1400), LIMIT, 0).unwrap();
        let mut reassembler = Reassembler::default();
        // Start many messages, each missing its second part.
        for id in 0..(MAX_PENDING as u32 + 10) {
            let mut first = datagrams[0].clone();
            first[1..5].copy_from_slice(&id.to_be_bytes());
            assert!(reassembler.feed(&first).is_none());
        }
        assert_eq!(reassembler.pending.len(), MAX_PENDING);
        // The oldest orphan (id 0) was dropped, so its partner alone completes nothing.
        let mut second = datagrams[1].clone();
        second[1..5].copy_from_slice(&0u32.to_be_bytes());
        assert!(reassembler.feed(&second).is_none());
    }

    #[test]
    fn garbage_is_dropped_without_panic() {
        let mut reassembler = Reassembler::default();
        let garbage: [&[u8]; 6] = [
            &[],
            &[9],
            &[1],
            &[1, 0, 0, 0, 0],
            &[1, 0, 0, 0, 0, 2, 1, 2],
            &[0xff; 40],
        ];
        for bytes in garbage {
            assert!(reassembler.feed(bytes).is_none(), "{bytes:?}");
        }
        assert!(reassembler.pending.is_empty());
    }

    #[test]
    fn random_bytes_never_panic() {
        let mut reassembler = Reassembler::default();
        let mut state = 0x2545_f491_4f6c_dd1du64;
        for _ in 0..20_000 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let len = (state % 64) as usize;
            let bytes: Vec<u8> = (0..len)
                .map(|i| (state.rotate_left(i as u32) >> 3) as u8)
                .collect();
            let _ = reassembler.feed(&bytes);
        }
    }
}
