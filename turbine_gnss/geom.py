"""Geometry and signal tables shared by the simulator and the analysis."""
import numpy as np

C = 299792458.0
A_WGS, E2_WGS = 6378137.0, 6.69437999014e-3

# (gnssId, sigId) -> band. The F9P's "L2" band is L2C for GPS/QZSS, L2OF for GLONASS, E5b for Galileo, B2I for BeiDou.
BAND = {
    (0, 0): "L1", (0, 3): "L2", (0, 4): "L2",
    (1, 0): "L1",
    (2, 0): "L1", (2, 1): "L1", (2, 5): "L2", (2, 6): "L2",
    (3, 0): "L1", (3, 1): "L1", (3, 2): "L2", (3, 3): "L2",
    (5, 0): "L1", (5, 1): "L1", (5, 4): "L2", (5, 5): "L2",
    (6, 0): "L1", (6, 2): "L2",
}
_FREQ = {
    (0, "L1"): 1575.42e6, (0, "L2"): 1227.60e6, (1, "L1"): 1575.42e6,
    (2, "L1"): 1575.42e6, (2, "L2"): 1207.14e6,
    (3, "L1"): 1561.098e6, (3, "L2"): 1207.14e6,
    (5, "L1"): 1575.42e6, (5, "L2"): 1227.60e6,
}


def carrier_freq(gnss, band, freq_id=7):
    """Carrier frequency in Hz. GLONASS is FDMA: freq_id is the UBX freqId (slot + 7)."""
    if gnss == 6:
        k = int(freq_id) - 7
        return (1602.0e6 + k * 0.5625e6) if band == "L1" else (1246.0e6 + k * 0.4375e6)
    return _FREQ[(gnss, band)]


def unit(az_deg, el_deg):
    az, el = np.radians(az_deg), np.radians(el_deg)
    return np.stack([np.cos(el) * np.sin(az), np.cos(el) * np.cos(az), np.sin(el)], -1)


def radii(lat_deg):
    s = np.sin(np.radians(lat_deg))
    w = np.sqrt(1 - E2_WGS * s * s)
    return A_WGS * (1 - E2_WGS) / w ** 3, A_WGS / w  # meridian, prime vertical


def llh_to_enu(lat, lon, h, ref):
    m, n = radii(ref[0])
    e = np.radians(np.asarray(lon) - ref[1]) * (n + ref[2]) * np.cos(np.radians(ref[0]))
    nn = np.radians(np.asarray(lat) - ref[0]) * (m + ref[2])
    return e, nn, np.asarray(h) - ref[2]


def enu_to_llh(e, n, u, ref):
    m, nv = radii(ref[0])
    return (ref[0] + np.degrees(n / (m + ref[2])),
            ref[1] + np.degrees(e / ((nv + ref[2]) * np.cos(np.radians(ref[0])))), ref[2] + u)


class Turbine:
    """The turbine as seen from the footprint antenna: a circular rotor disc and a tower, in azimuth/elevation."""

    def __init__(self, distance_m, bearing_deg, hub_height_m, rotor_diameter_m, antenna_height_m=1.5,
                 tower_diameter_m=4.0):
        self.distance, self.bearing = float(distance_m), float(bearing_deg) % 360
        rise = hub_height_m - antenna_height_m
        self.hub_el = float(np.degrees(np.arctan2(rise, distance_m)))
        self.rotor_ang = float(np.degrees(np.arctan2(rotor_diameter_m / 2, np.hypot(distance_m, rise))))
        self.tower_half = float(np.degrees(np.arctan2(tower_diameter_m / 2, distance_m)))
        self.hub_vec = unit(self.bearing, self.hub_el)

    @classmethod
    def from_site(cls, site):
        t, f = site.get("turbine", {}), site.get("footprint", {})
        need = (f.get("distance_to_tower_m"), f.get("bearing_to_tower_deg"), t.get("hub_height_m"), t.get("rotor_diameter_m"))
        if any(v is None for v in need):
            return None
        return cls(need[0], need[1], need[2], need[3], f.get("antenna_height_m", 1.5), t.get("tower_diameter_m", 4.0))

    def masks(self, az, el):
        """Boolean arrays: line of sight passes through the rotor disc / behind the tower."""
        az, el = np.asarray(az, float), np.asarray(el, float)
        sep = np.degrees(np.arccos(np.clip(unit(az, np.clip(el, 0, 90)) @ self.hub_vec, -1, 1)))
        daz = (az - self.bearing + 180) % 360 - 180
        up = el > 0
        return up & (sep < self.rotor_ang), up & (np.abs(daz) < self.tower_half) & (el < self.hub_el)

    def outline(self, n=200):
        """Rotor disc outline as (az_deg, el_deg) arrays."""
        perp = np.cross(self.hub_vec, [0, 0, 1.0])
        perp /= np.linalg.norm(perp)
        up = np.cross(perp, self.hub_vec)
        b = np.linspace(0, 2 * np.pi, n)
        a = np.radians(self.rotor_ang)
        d = np.cos(a) * self.hub_vec + np.sin(a) * (np.outer(np.cos(b), perp) + np.outer(np.sin(b), up))
        return np.degrees(np.arctan2(d[:, 0], d[:, 1])) % 360, np.degrees(np.arcsin(np.clip(d[:, 2], -1, 1)))


# City centers, to about 1 km. Built in so that no site coordinates go to an online map service.
# ponytail: Ohio only; add a line here when testing elsewhere.
CITIES = {
    "Findlay, Ohio": (41.044, -83.650), "Lima, Ohio": (40.743, -84.105), "Bellefontaine, Ohio": (40.361, -83.760),
    "Wapakoneta, Ohio": (40.568, -84.194), "Dayton, Ohio": (39.759, -84.192), "Riverside, Ohio": (39.780, -84.124),
    "Beavercreek, Ohio": (39.709, -84.063), "Fairborn, Ohio": (39.821, -84.019), "Columbus, Ohio": (39.961, -82.999),
    "Toledo, Ohio": (41.653, -83.538), "Cincinnati, Ohio": (39.103, -84.512), "Cleveland, Ohio": (41.499, -81.694),
}


def nearest_city(lat, lon, limit_km=60):
    """The closest listed city, as 'Findlay, Ohio (about 4 km west of the center)', or a plain 'none' beyond limit_km."""
    def offset(city):
        e, n, _ = llh_to_enu(lat, lon, 0.0, (*CITIES[city], 0.0))
        return float(e), float(n)
    city = min(CITIES, key=lambda c: np.hypot(*offset(c)))
    e, n = offset(city)
    km = np.hypot(e, n) / 1000
    if km > limit_km:
        return f"none in the built-in city list within {limit_km} km"
    way = ("north", "northeast", "east", "southeast", "south", "southwest", "west", "northwest")[round(np.degrees(np.arctan2(e, n)) / 45) % 8]
    return f"{city} (about {km:.0f} km {way} of the center)" if km >= 1 else f"{city} (within 1 km of the center)"
