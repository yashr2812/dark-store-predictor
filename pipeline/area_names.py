"""Works out what people call each small area, from the addresses of the places inside it."""

import re
from collections import Counter

import numpy as np
from scipy.spatial import cKDTree

NOT_AN_AREA = re.compile(
    r"\b(road|rd|main|cross|floor|street|st|marg|sarani|lane|ln|gali|drive|shop|near|opp|opposite|behind|above|next|"
    r"beside|complex|building|bldg|tower|towers|plot|no|house|flat|highway|nh|temple|mandir|masjid|church|hospital|"
    r"school|college|university|bank|station|stn|bus|circle|chowk|gate|india|dist|district|post|pin|hotel|mall|plaza|"
    r"apartment|apartments|society|chs|ltd|limited|pvt|office|ward|taluk|bypass|flyover|ring|metro|junction|signal|"
    r"stop|ground|first|second|third|ave|avenue|heights|residency|centre|center|bridge|industrial|estate|midc|phata|"
    r"naka|pillar|petrol|pump|city|none|null|pl|west bengal|gujarat|maharashtra|karnataka|tamil nadu|tamilnadu|"
    r"telangana|haryana|uttar pradesh|bihar|punjab|rajasthan|odisha|orissa|assam|uttarakhand|madhya pradesh|"
    r"andhra pradesh|homes|township|new delhi|ncr)\b", re.I)


def possible_names(address):
    """The parts of an address that could be an area name, such as 'Rajajinagar' or 'Sector 18'."""
    found = set()
    for part in (address or "").split(","):
        part = re.sub(r"[-–]?\s*\d{6}|\(.*?\)", "", part)
        part = re.sub(r"\s+", " ", part).strip(" .-")
        if not 4 <= len(part) <= 28 or not part.isascii() or len(part.split()) > 4:
            continue
        if NOT_AN_AREA.search(part) or re.search(r"[#/&:]", part):
            continue
        if re.search(r"\d", part) and not re.search(r"sector|phase|stage|block", part, re.I):
            continue
        if re.fullmatch(r"(sector|phase|stage|block)", part, re.I) or re.fullmatch(r"[\W\d]+", part):
            continue
        found.add(tidy(part))
    return found


def tidy(name):
    words = [w.upper() if w.lower() in SHORT_FORMS else w[0].upper() + w[1:].lower() for w in name.split()]
    return " ".join(words)


SHORT_FORMS = {"jp", "btm", "hsr", "hbr", "hrbr", "rt", "mg", "dlf", "bhel", "iit", "kk", "rr", "cv", "ecil", "ucil",
               "bkc", "itpl", "gk", "ii", "iii", "iv", "ncl", "as", "kr", "jj", "cr", "kphb", "omr", "ecr"}


class AreaNames:
    """Knows the possible names of every place in one city."""

    def __init__(self, place_points, addresses, not_names):
        skip = {n.lower() for n in not_names}
        self.nearby = cKDTree(place_points)
        self.candidates = [{n for n in possible_names(a) if n.lower() not in skip} for a in addresses]
        self.in_city = Counter(n for names in self.candidates for n in names)

    def name(self, points):
        """Two names for each point: the best one, and the runner-up to help people find it."""
        best, second = [], []
        for around in self.nearby.query_ball_point(points, 0.8):
            here = Counter(n for i in around for n in self.candidates[i])
            # A good name is common here and rare elsewhere in the city.
            ranked = sorted(((count * np.sqrt(count / self.in_city[n]), n) for n, count in here.items() if count >= 4),
                            reverse=True)
            best.append(ranked[0][1] if ranked else None)
            second.append(ranked[1][1] if len(ranked) > 1 else None)
        return best, second
