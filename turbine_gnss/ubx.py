"""UBX framing and the decoders this project needs (u-blox F9 HPG protocol)."""
import struct

import numpy as np

SYNC = b"\xb5\x62"

# (class, id)
NAV_PVT = (0x01, 0x07)
NAV_STATUS = (0x01, 0x03)
NAV_DOP = (0x01, 0x04)
NAV_CLOCK = (0x01, 0x22)
NAV_SAT = (0x01, 0x35)
NAV_COV = (0x01, 0x36)
NAV_SIG = (0x01, 0x43)
RXM_RAWX = (0x02, 0x15)
RXM_SFRBX = (0x02, 0x13)
ACK_ACK = (0x05, 0x01)
ACK_NAK = (0x05, 0x00)
CFG_VALSET = (0x06, 0x8A)
CFG_VALGET = (0x06, 0x8B)
MON_VER = (0x0A, 0x04)
MON_SPAN = (0x0A, 0x31)
MON_COMMS = (0x0A, 0x36)
MON_RF = (0x0A, 0x38)
MON_SYS = (0x0A, 0x39)
SEC_UNIQID = (0x27, 0x03)

NAMES = {
    NAV_PVT: "NAV-PVT", NAV_STATUS: "NAV-STATUS", NAV_DOP: "NAV-DOP", NAV_CLOCK: "NAV-CLOCK", NAV_SAT: "NAV-SAT",
    NAV_COV: "NAV-COV", NAV_SIG: "NAV-SIG", RXM_RAWX: "RXM-RAWX", RXM_SFRBX: "RXM-SFRBX", ACK_ACK: "ACK-ACK",
    ACK_NAK: "ACK-NAK", CFG_VALSET: "CFG-VALSET", CFG_VALGET: "CFG-VALGET", MON_VER: "MON-VER", MON_SPAN: "MON-SPAN",
    MON_COMMS: "MON-COMMS", MON_RF: "MON-RF", MON_SYS: "MON-SYS", SEC_UNIQID: "SEC-UNIQID",
}

RAWX_MEAS = np.dtype([
    ("pr", "<f8"), ("cp", "<f8"), ("do", "<f4"), ("gnss", "u1"), ("sv", "u1"), ("sig", "u1"), ("freq", "u1"),
    ("lock", "<u2"), ("cno", "u1"), ("prstd", "u1"), ("cpstd", "u1"), ("dostd", "u1"), ("trk", "u1"), ("res", "u1"),
])
SAT_REC = np.dtype([
    ("gnss", "u1"), ("sv", "u1"), ("cno", "u1"), ("el", "i1"), ("az", "<i2"), ("prres", "<i2"), ("flags", "<u4"),
])
SIG_REC = np.dtype([
    ("gnss", "u1"), ("sv", "u1"), ("sig", "u1"), ("freq", "u1"), ("prres", "<i2"), ("cno", "u1"), ("qual", "u1"),
    ("corr", "u1"), ("iono", "u1"), ("flags", "<u2"), ("res", "u1", (4,)),
])
PVT_FMT = "<IHBBBBBBIiBBBBiiiiIIiiiiiIIHH4siHH"
assert RAWX_MEAS.itemsize == 32 and SAT_REC.itemsize == 12 and SIG_REC.itemsize == 16
assert struct.calcsize(PVT_FMT) == 92

GNSS_PREFIX = {0: "G", 1: "S", 2: "E", 3: "C", 5: "J", 6: "R"}


def checksum(body):
    """8-bit Fletcher checksum over class, id, length and payload."""
    n = len(body)
    arr = np.frombuffer(body, dtype=np.uint8).astype(np.int64)
    return bytes((int(arr.sum()) & 0xFF, int(arr @ np.arange(n, 0, -1)) & 0xFF))


def frame(key, payload=b""):
    body = bytes(key) + struct.pack("<H", len(payload)) + payload
    return SYNC + body + checksum(body)


def sat_name(gnss, sv):
    return f"{GNSS_PREFIX.get(int(gnss), '?')}{int(sv):02d}"


class UbxStream:
    """Incremental UBX frame extractor. Non-UBX bytes (NMEA, noise) are counted and skipped."""

    def __init__(self):
        self.buf = bytearray()
        self.bad_checksums = 0
        self.skipped = 0
        self.nmea_seen = False

    def feed(self, data):
        self.buf += data
        out = []
        buf = self.buf
        i = 0
        n = len(buf)
        while True:
            j = buf.find(SYNC, i)
            if j < 0:
                keep = 1 if n and buf[-1] == 0xB5 else 0
                if n - keep - i > 0 and b"$G" in buf[i:n - keep]:
                    self.nmea_seen = True
                self.skipped += n - keep - i
                i = n - keep
                break
            if j > i:
                if b"$G" in buf[i:j]:
                    self.nmea_seen = True
                self.skipped += j - i
            if n - j < 6:
                i = j
                break
            length = buf[j + 4] | (buf[j + 5] << 8)
            end = j + 6 + length + 2
            if end > n:
                i = j
                break
            body = bytes(buf[j + 2:end - 2])
            if checksum(body) == bytes(buf[end - 2:end]):
                out.append(((body[0], body[1]), body[4:]))
                i = end
            else:
                self.bad_checksums += 1
                i = j + 2
        del buf[:i]
        return out


def iter_frames(data):
    """Yield (key, payload) for every valid frame in a bytes object; fast path for whole files."""
    n = len(data)
    i = 0
    find = data.find
    while True:
        j = find(SYNC, i)
        if j < 0 or n - j < 8:
            return
        length = data[j + 4] | (data[j + 5] << 8)
        end = j + 8 + length
        if end > n:
            i = j + 2
            continue
        body = data[j + 2:end - 2]
        if checksum(body) == data[end - 2:end]:
            yield (body[0], body[1]), body[4:]
            i = end
        else:
            i = j + 2


def decode_pvt(p):
    f = struct.unpack(PVT_FMT, p[:92])
    return dict(
        itow=f[0], year=f[1], month=f[2], day=f[3], hour=f[4], min=f[5], sec=f[6], valid=f[7], nano=f[9],
        fix=f[10], flags=f[11], numsv=f[13], lon=f[14] * 1e-7, lat=f[15] * 1e-7, height=f[16] * 1e-3,
        hmsl=f[17] * 1e-3, hacc=f[18] * 1e-3, vacc=f[19] * 1e-3, veln=f[20] * 1e-3, vele=f[21] * 1e-3,
        veld=f[22] * 1e-3, gspeed=f[23] * 1e-3, pdop=f[27] * 0.01,
    )


def decode_rawx(p):
    tow, week, leap, n, stat, ver = struct.unpack_from("<dHbBBB", p, 0)
    meas = np.frombuffer(p, dtype=RAWX_MEAS, count=n, offset=16)
    return dict(tow=tow, week=week, leap=leap, n=n, stat=stat), meas


def decode_sat(p):
    itow, ver, n = struct.unpack_from("<IBB", p, 0)
    return itow, np.frombuffer(p, dtype=SAT_REC, count=n, offset=8)


def decode_sig(p):
    itow, ver, n = struct.unpack_from("<IBB", p, 0)
    return itow, np.frombuffer(p, dtype=SIG_REC, count=n, offset=8)


def decode_dop(p):
    itow, g, pd, t, v, h, n, e = struct.unpack_from("<I7H", p, 0)
    return dict(itow=itow, gdop=g * 0.01, pdop=pd * 0.01, tdop=t * 0.01, vdop=v * 0.01, hdop=h * 0.01)


def decode_clock(p):
    itow, bias, drift, tacc, facc = struct.unpack_from("<IiiII", p, 0)
    return dict(itow=itow, bias=bias, drift=drift, tacc=tacc, facc=facc * 1e-3)  # ns, ns/s, ns, ns/s


def decode_status(p):
    itow, fix, flags, fix_stat, flags2, ttff, msss = struct.unpack_from("<IBBBBII", p, 0)
    return dict(itow=itow, fix=fix, flags=flags, spoof=(flags2 >> 3) & 3, ttff=ttff, msss=msss)


def decode_cov(p):
    f = struct.unpack_from("<IBBB9s6f6f", p, 0)
    return dict(itow=f[0], pos_valid=bool(f[2]), vel_valid=bool(f[3]),
                nn=f[5], ne=f[6], nd=f[7], ee=f[8], ed=f[9], dd=f[10],
                vnn=f[11], vne=f[12], vnd=f[13], vee=f[14], ved=f[15], vdd=f[16])


def decode_sys(p):
    f = struct.unpack_from("<8BIHHHb5s", p, 0)
    return dict(boot=f[1], cpu=f[2], cpu_max=f[3], mem=f[4], mem_max=f[5],
                io=f[6], io_max=f[7], runtime=f[8], notices=f[9], warns=f[10], errors=f[11], temp=f[12])


def decode_rf(p):
    n = p[1]
    blocks = []
    for k in range(n):
        o = 4 + 24 * k
        block_id, flags, ant_status, ant_power = struct.unpack_from("<BBBB", p, o)
        noise, agc, jam = struct.unpack_from("<HHB", p, o + 12)
        blocks.append(dict(block=block_id, jam_state=flags & 3, ant_status=ant_status, noise=noise, agc=agc, jam=jam))
    return blocks


def decode_span(p):
    n = p[1]
    blocks = []
    for k in range(n):
        o = 4 + 272 * k
        spec = np.frombuffer(p, dtype="u1", count=256, offset=o).astype(float) * 0.25
        span, res, center, pga = struct.unpack_from("<IIIB", p, o + 256)
        blocks.append(dict(spectrum=spec, span=span, res=res, center=center, pga=pga))
    return blocks


def decode_comms(p):
    n = p[1]
    overruns = 0
    for k in range(n):
        off = 8 + 40 * k + 18
        if off + 2 <= len(p):
            overruns += struct.unpack_from("<H", p, off)[0]
    # txErrors bits: 0 mem, 1 alloc (output buffer overflow); overrunErrs is port RX overrun timeslots
    return dict(tx_errors=p[2] & 0x03, overruns=overruns)


def decode_ver(p):
    def s(b):
        return b.split(b"\x00")[0].decode("ascii", "replace")
    out = dict(sw=s(p[0:30]), hw=s(p[30:40]), ext=[s(p[o:o + 30]) for o in range(40, len(p) - 29, 30)])
    out["fw"] = next((e.split("=", 1)[1] for e in out["ext"] if e.startswith("FWVER=")), out["sw"])
    out["module"] = next((e.split("=", 1)[1] for e in out["ext"] if e.startswith("MOD=")), "")
    return out


def decode_uniqid(p):
    return p[4:].hex().upper()
