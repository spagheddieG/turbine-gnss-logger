"""The test plan's receiver configuration (plan section 5) as CFG-VALSET key/value pairs."""
import struct

from . import ubx

LAYER_RAM, LAYER_BBR, LAYER_FLASH = 1, 2, 4
UART_BAUD = 460800

KEYS = {
    "CFG_RATE_MEAS": 0x30210001,
    "CFG_RATE_NAV": 0x30210002,
    "CFG_NAVSPG_DYNMODEL": 0x20110021,
    "CFG_USBOUTPROT_UBX": 0x10780001,
    "CFG_USBOUTPROT_NMEA": 0x10780002,
    "CFG_USBOUTPROT_RTCM3X": 0x10780004,
    "CFG_UART1OUTPROT_UBX": 0x10740001,
    "CFG_UART1OUTPROT_NMEA": 0x10740002,
    "CFG_UART1OUTPROT_RTCM3X": 0x10740004,
    "CFG_UART1_BAUDRATE": 0x40520001,
    "CFG_SIGNAL_GPS_ENA": 0x1031001F,
    "CFG_SIGNAL_GPS_L1CA_ENA": 0x10310001,
    "CFG_SIGNAL_GPS_L2C_ENA": 0x10310003,
    "CFG_SIGNAL_SBAS_ENA": 0x10310020,
    "CFG_SIGNAL_GAL_ENA": 0x10310021,
    "CFG_SIGNAL_GAL_E1_ENA": 0x10310007,
    "CFG_SIGNAL_GAL_E5B_ENA": 0x1031000A,
    "CFG_SIGNAL_BDS_ENA": 0x10310022,
    "CFG_SIGNAL_BDS_B1_ENA": 0x1031000D,
    "CFG_SIGNAL_BDS_B2_ENA": 0x1031000E,
    "CFG_SIGNAL_GLO_ENA": 0x10310025,
    "CFG_SIGNAL_GLO_L1_ENA": 0x10310018,
    "CFG_SIGNAL_GLO_L2_ENA": 0x1031001A,
    "CFG_MSGOUT_UBX_NAV_PVT_USB": 0x20910009,
    "CFG_MSGOUT_UBX_NAV_PVT_UART1": 0x20910007,
    "CFG_MSGOUT_UBX_NAV_SAT_USB": 0x20910018,
    "CFG_MSGOUT_UBX_NAV_SAT_UART1": 0x20910016,
    "CFG_MSGOUT_UBX_NAV_SIG_USB": 0x20910348,
    "CFG_MSGOUT_UBX_NAV_SIG_UART1": 0x20910346,
    "CFG_MSGOUT_UBX_NAV_DOP_USB": 0x2091003B,
    "CFG_MSGOUT_UBX_NAV_DOP_UART1": 0x20910039,
    "CFG_MSGOUT_UBX_NAV_CLOCK_USB": 0x20910068,
    "CFG_MSGOUT_UBX_NAV_CLOCK_UART1": 0x20910066,
    "CFG_MSGOUT_UBX_RXM_RAWX_USB": 0x209102A7,
    "CFG_MSGOUT_UBX_RXM_RAWX_UART1": 0x209102A5,
    "CFG_MSGOUT_UBX_RXM_SFRBX_USB": 0x20910234,
    "CFG_MSGOUT_UBX_RXM_SFRBX_UART1": 0x20910232,
    "CFG_MSGOUT_UBX_MON_RF_USB": 0x2091035C,
    "CFG_MSGOUT_UBX_MON_RF_UART1": 0x2091035A,
    "CFG_MSGOUT_UBX_MON_SPAN_USB": 0x2091038E,
    "CFG_MSGOUT_UBX_MON_SPAN_UART1": 0x2091038C,
    "CFG_MSGOUT_UBX_MON_COMMS_USB": 0x20910352,
    "CFG_MSGOUT_UBX_MON_COMMS_UART1": 0x20910350,
}
NAME_OF = {v: k for k, v in KEYS.items()}
_SIZE = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8}
_FMT = {1: "<B", 2: "<H", 4: "<I", 8: "<Q"}


def key_size(key):
    return _SIZE[(key >> 28) & 0x7]


def plan_items(rate_hz=5, span=True):
    """Signal, rate and message settings from the test plan. Message rates are per navigation epoch."""
    per_second = rate_hz
    items = [
        ("CFG_RATE_MEAS", int(round(1000 / rate_hz))),
        ("CFG_RATE_NAV", 1),
        ("CFG_NAVSPG_DYNMODEL", 0),  # portable
        ("CFG_SIGNAL_GPS_ENA", 1), ("CFG_SIGNAL_GPS_L1CA_ENA", 1), ("CFG_SIGNAL_GPS_L2C_ENA", 1),
        ("CFG_SIGNAL_GAL_ENA", 1), ("CFG_SIGNAL_GAL_E1_ENA", 1), ("CFG_SIGNAL_GAL_E5B_ENA", 1),
        ("CFG_SIGNAL_BDS_ENA", 1), ("CFG_SIGNAL_BDS_B1_ENA", 1), ("CFG_SIGNAL_BDS_B2_ENA", 1),
        ("CFG_SIGNAL_GLO_ENA", 1), ("CFG_SIGNAL_GLO_L1_ENA", 1), ("CFG_SIGNAL_GLO_L2_ENA", 1),
        ("CFG_SIGNAL_SBAS_ENA", 0),
    ]
    for port in ("USB", "UART1"):
        items += [
            (f"CFG_{port}OUTPROT_UBX", 1), (f"CFG_{port}OUTPROT_NMEA", 0), (f"CFG_{port}OUTPROT_RTCM3X", 0),
            (f"CFG_MSGOUT_UBX_RXM_RAWX_{port}", 1),
            (f"CFG_MSGOUT_UBX_NAV_PVT_{port}", 1),
            (f"CFG_MSGOUT_UBX_RXM_SFRBX_{port}", 1),
            (f"CFG_MSGOUT_UBX_NAV_SIG_{port}", per_second),
            (f"CFG_MSGOUT_UBX_NAV_SAT_{port}", per_second),
            (f"CFG_MSGOUT_UBX_NAV_DOP_{port}", per_second),
            (f"CFG_MSGOUT_UBX_NAV_CLOCK_{port}", per_second),
            (f"CFG_MSGOUT_UBX_MON_RF_{port}", per_second),
            (f"CFG_MSGOUT_UBX_MON_COMMS_{port}", per_second),
        ]
        if span:
            items.append((f"CFG_MSGOUT_UBX_MON_SPAN_{port}", min(255, 10 * per_second)))
    return items


def span_items(rate_hz=5):
    return [(f"CFG_MSGOUT_UBX_MON_SPAN_{port}", min(255, 10 * rate_hz)) for port in ("USB", "UART1")]


def valset(items, layers=LAYER_RAM):
    payload = struct.pack("<BBH", 0, layers, 0)
    for name, value in items:
        key = KEYS[name]
        payload += struct.pack("<I", key) + struct.pack(_FMT[key_size(key)], int(value))
    return ubx.frame(ubx.CFG_VALSET, payload)


def valget(names, layer=0):
    payload = struct.pack("<BBH", 0, layer, 0) + b"".join(struct.pack("<I", KEYS[n]) for n in names)
    return ubx.frame(ubx.CFG_VALGET, payload)


def parse_valget(payload):
    out = {}
    i = 4
    while i + 4 < len(payload):
        key = struct.unpack_from("<I", payload, i)[0]
        size = key_size(key)
        out[NAME_OF.get(key, hex(key))] = struct.unpack_from(_FMT[size], payload, i + 4)[0]
        i += 4 + size
    return out


def parse_valset(payload):
    """Used by the simulator: key/value pairs from a VALSET payload."""
    return parse_valget(payload)


def describe(rate_hz=5):
    return (f"GPS + Galileo + GLONASS + BeiDou on L1/L2, SBAS off, {rate_hz} Hz, portable dynamic model, "
            f"UBX only; RAWX/PVT/SFRBX every epoch, SIG/SAT/DOP/CLOCK/MON-RF/MON-COMMS at 1 Hz, MON-SPAN every 10 s")
