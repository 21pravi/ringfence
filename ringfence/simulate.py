"""RingFence-CDR-IN simulator.

Generates a 28-day slice of an Indian mobile operator's network: subscribers,
call detail records (CDRs), daily usage (xDR summary), cell sites, KYC
point-of-sale agents, scam rings and the victims they reach.

Design goals
------------
* Content-free: only metadata an operator legitimately holds (who called whom,
  when, for how long, from which cell/handset). No call audio or SMS text.
* Hard negatives on purpose: gig delivery riders, registered telemarketers,
  small shops and brand-new SIMs all trip naive volume / new-SIM rules.
* Ring structure: scam SIMs share handsets, KYC retailers, number blocks and
  lead lists, which is how real farms behave and what graph features exploit.
* Distribution shift: "low-and-slow" evasive rings exist only in the test split.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import pandas as pd

from . import config as C

DAY = C.DAY
KIND = {
    "social": 0, "new_number": 1, "service": 2, "acquaintance": 3, "gig_customer": 4,
    "gig_callback": 5, "walkin": 6, "telemarketing": 7, "scam_cold": 8,
    "scam_session": 9, "ring_internal": 10, "scam_callback": 11, "bypass": 12,
    "robocall": 13,
}


# --------------------------------------------------------------------------- utils
def _lognormal(rng, median, sigma, size):
    return rng.lognormal(np.log(median), sigma, size)


def _hours(rng, profile, size):
    p = np.asarray(C.HOUR_PROFILES[profile], float)
    return rng.choice(24, size=size, p=p / p.sum())


def _pick_csr(rng, ptr, arr, rows, skew=2.0):
    """Pick one element per row of a CSR list, skewed toward the head (favourite contacts)."""
    lens = ptr[rows + 1] - ptr[rows]
    r = np.floor(rng.random(len(rows)) ** skew * lens).astype(np.int64)
    out = np.full(len(rows), -1, np.int64)
    ok = lens > 0
    out[ok] = arr[ptr[rows[ok]] + r[ok]]
    return out


class CallBuffer:
    cols = ("caller", "callee", "t", "dur", "answered", "kind", "session")

    def __init__(self):
        self.parts = {c: [] for c in self.cols}

    def add(self, caller, callee, t, dur, answered, kind, session=None):
        n = len(caller)
        if n == 0:
            return
        dur = np.where(answered, np.maximum(dur, 1), 0)
        self.parts["caller"].append(np.asarray(caller, np.int64))
        self.parts["callee"].append(np.asarray(callee, np.int64))
        self.parts["t"].append(np.asarray(t, np.int64))
        self.parts["dur"].append(np.asarray(dur, np.int64))
        self.parts["answered"].append(np.asarray(answered, bool))
        self.parts["kind"].append(np.full(n, kind, np.int8))
        self.parts["session"].append(
            np.full(n, -1, np.int32) if session is None else np.asarray(session, np.int32))

    def frame(self):
        return pd.DataFrame({c: np.concatenate(v) for c, v in self.parts.items()})


# --------------------------------------------------------------------------- world
class World:
    """Holds every static entity: cells, numbering plan, subscribers, agents, rings."""

    def __init__(self, seed=C.SEED, scale=C.SCALE, n_days=C.N_DAYS):
        self.rng = np.random.default_rng(seed)
        self.scale, self.n_days = scale, n_days
        # retail footprint scales with the network (a 5x smaller operator has ~5x fewer KYC retailers)
        self.n_agents = max(100, int(round(C.N_AGENTS * scale)))
        self.n_comp = max(4, int(round(C.N_COMPROMISED_AGENTS * scale)))
        self.weekday = (1 + np.arange(n_days)) % 7          # 2026-09-01 is a Tuesday
        self._cells()
        self._numbering()
        self._legit_subscribers()
        self._rings()
        self._finalise_subscribers()

    # ---- radio network ------------------------------------------------------
    def _cells(self):
        rng = self.rng
        rows = []
        # 5 metro regions (60 cells) + 3 rural regions (15 cells). Region codes are
        # neutral; rural regions also host ordinary residents.
        centres = [(0, 0), (900, 300), (300, 1100), (1500, 900), (1200, 1600),
                   (600, 600), (1700, 300), (200, 1600)]
        n_cells = [60, 60, 60, 60, 60, 15, 15, 15]
        radius = [15, 15, 15, 15, 15, 6, 6, 6]
        cid = 0
        for r, ((cx, cy), n, rad) in enumerate(zip(centres, n_cells, radius)):
            ang = rng.uniform(0, 2 * np.pi, n)
            rr = rad * np.sqrt(rng.uniform(0, 1, n))
            for a, d in zip(ang, rr):
                rows.append((cid, cx + d * np.cos(a), cy + d * np.sin(a), f"R{r + 1:02d}"))
                cid += 1
        self.cells = pd.DataFrame(rows, columns=["cell_id", "x_km", "y_km", "region"])
        self.metro_regions = [f"R{i:02d}" for i in range(1, 6)]
        self.rural_regions = [f"R{i:02d}" for i in range(6, 9)]
        self.region_cells = {g: d.cell_id.values for g, d in self.cells.groupby("region")}

    def _cells_near(self, region, k):
        cells = self.region_cells[region]
        xy = self.cells.loc[cells, ["x_km", "y_km"]].values
        anchor = xy[self.rng.integers(len(cells))]
        order = np.argsort(((xy - anchor) ** 2).sum(1))
        return cells[order[:k]]

    # ---- numbering plan -----------------------------------------------------
    def _numbering(self):
        rng = self.rng
        # 5-digit series prefix + 5-digit suffix. Operator holds 150 series.
        all_prefix = rng.choice(np.arange(10000, 60000), 450, replace=False)  # never a real Indian mobile (6-9xxxx)
        self.onnet_prefix, self.offnet_prefix = all_prefix[:150], all_prefix[150:]
        self.used = set()
        self.offnet = self._fresh_numbers(int(C.N_OFFNET * self.scale), self.offnet_prefix)
        self.service = self._fresh_numbers(C.N_SERVICE, self.offnet_prefix)

    def _fresh_numbers(self, n, prefixes):
        out = []
        while len(out) < n:
            cand = (self.rng.choice(prefixes, n) * 100_000 + self.rng.integers(0, 100_000, n))
            for c in cand:
                if c not in self.used:
                    self.used.add(int(c))
                    out.append(int(c))
                    if len(out) == n:
                        break
        return np.array(out, np.int64)

    def _block_numbers(self, n, scatter_frac=0.0):
        """Bulk purchase: n numbers inside a short stretch of one on-net series."""
        rng = self.rng
        while True:
            start = int(rng.choice(self.onnet_prefix)) * 100_000 + int(rng.integers(0, 99_000))
            offs = np.sort(rng.choice(np.arange(0, max(4 * n, 40)), n, replace=False))
            cand = start + offs
            if not any(int(c) in self.used for c in cand):
                break
        cand = cand.astype(np.int64)
        n_sc = int(round(scatter_frac * n))
        if n_sc:
            cand[:n_sc] = self._fresh_numbers(n_sc, self.onnet_prefix)
        for c in cand:
            self.used.add(int(c))
        return cand

    # ---- legitimate subscribers ---------------------------------------------
    def _legit_subscribers(self):
        rng = self.rng
        recs = []
        for arch, p in C.LEGIT.items():
            n = max(1, int(round(p["n"] * self.scale)))
            kind, a, b = p["sim_age"]
            if kind == "cohort":
                # bulk enterprise orders: one block of numbers, one activation week, one desk
                made = 0
                while made < n:
                    size = int(min(rng.integers(*p["cohort_size"]), n - made)) or 1
                    region = rng.choice(self.metro_regions)
                    act0 = -int(rng.integers(5, 60)) if rng.random() < b else -int(30 + rng.exponential(a))
                    nums = self._block_numbers(size)
                    desk = int(rng.integers(self.n_agents))
                    for j in range(size):
                        recs.append(dict(archetype=arch, segment=p["segment"], region=region,
                                         activation_day=act0 - int(rng.integers(0, 3)), ring_id=-1,
                                         scam_type="none", evasive=False, msisdn=int(nums[j]), desk=desk))
                    made += size
                continue
            hub = rng.random(n) < p["p_hub_resident"]
            region = np.where(hub, rng.choice(self.rural_regions, n),
                              rng.choice(self.metro_regions, n, p=[.3, .2, .2, .15, .15]))
            if kind == "exp":
                age = b + rng.exponential(a, n)
            elif kind == "mix_new":          # mostly established, some new riders
                age = np.where(rng.random(n) < 0.25, rng.uniform(20, b, n), b + rng.exponential(a, n))
            else:                            # brand new: activated between -45 and +15 days
                age = rng.uniform(b, a, n)
            team = np.full(n, -1)
            if "team_size" in p:
                k, t_id = 0, 0
                while k < n:
                    sz = int(rng.integers(*p["team_size"]))
                    team[k:k + sz] = t_id
                    region[k:k + sz] = rng.choice(self.metro_regions)
                    k += sz; t_id += 1
            for i in range(n):
                recs.append(dict(archetype=arch, segment=p["segment"], region=region[i],
                                 activation_day=-int(round(age[i])), ring_id=-1,
                                 scam_type="none", evasive=False, msisdn=-1, desk=-1, team=int(team[i])))
        self.legit = pd.DataFrame(recs)
        need = self.legit.msisdn.values < 0
        nums = self.legit.msisdn.values.copy()
        nums[need] = self._fresh_numbers(int(need.sum()), self.onnet_prefix)
        self.legit["msisdn"] = nums

    # ---- scam rings ----------------------------------------------------------
    def _rings(self):
        rng = self.rng
        self.compromised = rng.choice(self.n_agents, self.n_comp, replace=False)
        rings, recs = [], []
        rid = 0
        for stype, rt in C.SCAM.items():
            n_rings = max(1, int(round(rt.n_rings * self.scale)))
            n_ev = int(round(rt.evasive_frac * n_rings))
            for k in range(n_rings):
                evasive = k < n_ev
                size = int(rng.integers(rt.size[0], rt.size[1] + 1))
                if evasive:
                    region = rng.choice(self.metro_regions)
                    cells = self._cells_near(region, int(rng.integers(*C.EVASIVE["n_cells"]) + 1))
                    nums = self._block_numbers(size, scatter_frac=0.6)
                    act0 = -int(rng.integers(*C.EVASIVE["sleeper_age"]))
                else:
                    region = rng.choice(self.rural_regions) if rng.random() < 0.7 else rng.choice(self.metro_regions)
                    cells = self._cells_near(region, int(rng.integers(1, 3)))
                    nums = self._block_numbers(size)
                    act0 = int(rng.integers(-60, 6))
                agents = rng.choice(self.compromised, int(rng.integers(1, 3)), replace=False)
                p_comp = C.EVASIVE["compromised_agent_p"] if evasive else 0.85
                ring = dict(ring_id=rid, scam_type=stype, evasive=evasive, size=size, region=region,
                            cells=cells, agents=agents, p_comp=p_comp, members=[])
                for j in range(size):
                    recs.append(dict(archetype=f"scam_{stype}", segment="personal", region=region,
                                     activation_day=act0 + int(rng.integers(0, 5)), ring_id=rid,
                                     scam_type=stype, evasive=evasive, msisdn=nums[j]))
                rings.append(ring)
                rid += 1
        self.rings = rings
        self.scam = pd.DataFrame(recs)

    # ---- per-SIM static attributes ------------------------------------------
    def _finalise_subscribers(self):
        rng = self.rng
        subs = pd.concat([self.legit, self.scam], ignore_index=True)
        subs["desk"] = subs["desk"].fillna(-1).astype(int)
        subs["team"] = subs["team"].fillna(-1).astype(int)
        n = len(subs)
        subs["sim_idx"] = np.arange(n)
        subs["label_scam"] = (subs.ring_id >= 0).astype(int)
        legit_mask = subs.label_scam.values == 0

        # KYC point-of-sale agent: legit SIMs go to (Zipf-popular) agents; ring SIMs
        # mostly go through compromised agents (forged / reused KYC).
        pop = 1.0 / np.arange(1, self.n_agents + 1) ** 0.8
        agent = rng.choice(self.n_agents, n, p=pop / pop.sum())
        ring_by_id = {r["ring_id"]: r for r in self.rings}
        for i in np.where(~legit_mask)[0]:
            r = ring_by_id[subs.ring_id.iat[i]]
            if rng.random() < r["p_comp"]:
                agent[i] = rng.choice(r["agents"])
            r["members"].append(i)
        desk = subs.desk.values
        agent[desk >= 0] = desk[desk >= 0]
        subs["pos_agent_id"] = agent
        subs["plan"] = np.where(subs.segment.values == "enterprise", "postpaid",
                                np.where(rng.random(n) < 0.1, "postpaid", "prepaid"))
        subs.loc[~legit_mask, "plan"] = "prepaid"
        subs["registered_telemarketer"] = (subs.archetype == "registered_telemarketer").astype(int)

        # cells
        K = 20
        cellset = np.full((n, K), -1, np.int64)
        ncell = np.zeros(n, np.int64)
        for i in range(n):
            if legit_mask[i]:
                lo, hi = C.LEGIT[subs.archetype.iat[i]]["n_cells"]
                cs = self._cells_near(subs.region.iat[i], int(rng.integers(lo, hi + 1)))
            else:
                cs = ring_by_id[subs.ring_id.iat[i]]["cells"]
            cellset[i, :len(cs)] = cs
            ncell[i] = len(cs)
        self.cellset, self.ncell = cellset, ncell

        # activity window (legit: occasional phone-off days; scam: burn-and-churn lifecycle)
        D = self.n_days
        active = rng.random((n, D)) > 0.03
        act = subs.activation_day.values
        active &= np.arange(D)[None, :] >= act[:, None]
        for r in self.rings:
            for i in r["members"]:
                s = int(rng.integers(0, 11))
                life = int(rng.integers(8, D + 1))
                m = np.zeros(D, bool)
                m[max(s, act[i]):min(D, s + life)] = True
                active[i] = m
        self.active = active

        # handsets: one IMEI per legit SIM (5% swap phones mid-window, 6% dual-SIM shares),
        # rings rotate SIMs through a small farm of handsets / SIM banks / SIM boxes.
        imei = np.repeat(rng.integers(350_000_000_000_000, 360_000_000_000_000, n)[:, None], D, 1)
        swap = np.where(legit_mask & (rng.random(n) < 0.05))[0]
        for i in swap:
            imei[i, rng.integers(1, D):] = rng.integers(350_000_000_000_000, 360_000_000_000_000)
        dual = np.where(legit_mask & (rng.random(n) < 0.06))[0]
        partners = rng.choice(np.where(legit_mask)[0], len(dual))
        imei[dual] = imei[partners]
        shop = np.where(legit_mask & np.isin(subs.archetype.values, ["small_business", "personal"]))[0]
        for _ in range(int(0.006 * legit_mask.sum())):
            grp = rng.choice(shop, int(rng.integers(3, 6)), replace=False)
            imei[grp] = imei[grp[0]]
        for r in self.rings:
            mem = np.array(r["members"])
            rt = C.SCAM[r["scam_type"]]
            if r["evasive"]:
                continue                                  # one clean handset per SIM
            pool = rng.integers(350_000_000_000_000, 360_000_000_000_000,
                                max(1, int(np.ceil(len(mem) / rt.imei_share))))
            for j, i in enumerate(mem):
                if r["scam_type"] in ("digital_arrest", "investment_task"):
                    imei[i] = pool[(j + np.arange(D)) % len(pool)]     # daily rotation
                else:
                    imei[i] = pool[j % len(pool)]                       # fixed SIM-bank slot
        self.imei = imei
        self.subs = subs
        self.msisdn = subs.msisdn.values.astype(np.int64)
        self.num_index = pd.Index(self.msisdn)

        # social graph among legit on-net users (same region, symmetric)
        legit_idx = np.where(legit_mask)[0]
        src, dst = [], []
        for reg, grp in subs.loc[legit_mask].groupby("region"):
            members = grp.sim_idx.values
            for arch, g2 in grp.groupby("archetype"):
                lo, hi = C.LEGIT[arch]["k_on"]
                k = rng.integers(lo, hi + 1, len(g2))
                s = np.repeat(g2.sim_idx.values, k)
                local = rng.random(len(s)) < 0.9
                d = np.where(local, rng.choice(members, len(s)), rng.choice(legit_idx, len(s)))
                src.append(s); dst.append(d)
        s = np.concatenate(src); d = np.concatenate(dst)
        e = np.unique(np.concatenate([np.stack([s, d], 1), np.stack([d, s], 1)]), axis=0)
        e = e[e[:, 0] != e[:, 1]]
        self.on_ptr = np.searchsorted(e[:, 0], np.arange(n + 1))
        self.on_arr = self.msisdn[e[:, 1]]
        # off-net contacts
        k_off = np.zeros(n, np.int64)
        for arch, p in C.LEGIT.items():
            m = (subs.archetype.values == arch)
            k_off[m] = rng.integers(p["k_off"][0], p["k_off"][1] + 1, m.sum())
        self.off_ptr = np.concatenate([[0], np.cumsum(k_off)])
        self.off_arr = rng.choice(self.offnet, int(k_off.sum()))

    def team_leads(self, tid, p):
        if not hasattr(self, "_team_leads"):
            self._team_leads = {}
        if tid not in self._team_leads:
            size = int(self.rng.integers(*p["lead_pool"]))
            legit = self.msisdn[self.subs.label_scam.values == 0]
            n_on = int(0.3 * size)
            self._team_leads[tid] = np.concatenate([self.rng.choice(legit, n_on),
                                                    self.rng.choice(self.offnet, size - n_on)])
        return self._team_leads[tid]

    # convenience
    def legit_of(self, arch):
        return self.subs.sim_idx.values[self.subs.archetype.values == arch]


# --------------------------------------------------------------------------- legit traffic
def _legit_traffic(w: World, buf: CallBuffer):
    rng, D = w.rng, w.n_days
    weekend = w.weekday >= 5
    legit_pool = w.msisdn[w.subs.label_scam.values == 0]
    region_of = w.subs.region.values

    for arch, p in C.LEGIT.items():
        sims = w.legit_of(arch)
        if len(sims) == 0:
            continue
        n = len(sims)
        rate = _lognormal(rng, p["out_rate"][0], p["out_rate"][1], n)
        dayf = np.where(weekend, 1.1 if p["hours"] in ("evening", "day") else 0.5, 1.0)
        if p.get("weekdays_only"):
            dayf = np.where(weekend, 0.0, 1.0)
        act = w.active[sims]
        cnt = rng.poisson(rate[:, None] * dayf[None, :]) * act
        sim_r = np.repeat(np.repeat(sims, D), cnt.ravel())
        day_r = np.repeat(np.tile(np.arange(D), n), cnt.ravel())
        m = len(sim_r)
        t = day_r * DAY + _hours(rng, p["hours"], m) * 3600 + rng.integers(0, 3600, m)
        caller = w.msisdn[sim_r]

        # --- callee choice
        u = rng.random(m)
        is_contact = u < p["p_contact"]
        n_on = w.on_ptr[sim_r + 1] - w.on_ptr[sim_r]
        n_off = w.off_ptr[sim_r + 1] - w.off_ptr[sim_r]
        use_on = rng.random(m) < n_on / np.maximum(n_on + n_off, 1)
        callee = np.where(use_on, _pick_csr(rng, w.on_ptr, w.on_arr, sim_r),
                          _pick_csr(rng, w.off_ptr, w.off_arr, sim_r))
        stranger = ~is_contact | (callee < 0)
        if arch == "registered_telemarketer":
            sweep = stranger & (rng.random(m) < p["sweep_frac"])
            callee[stranger] = rng.choice(w.offnet, stranger.sum())
            idx = np.where(sweep)[0]
            if len(idx):
                # sorted call list: consecutive numbers inside one series per SIM-day
                idx = idx[np.lexsort((t[idx], sim_r[idx] * D + day_r[idx]))]
                codes, uniq = pd.factorize(sim_r[idx] * D + day_r[idx])
                pref = rng.choice(np.concatenate([w.onnet_prefix, w.offnet_prefix]), len(uniq))
                start = rng.integers(0, 100_000, len(uniq))
                pos = pd.Series(codes).groupby(codes).cumcount().values
                callee[idx] = pref[codes] * 100_000 + (start[codes] + pos) % 100_000
            on_pick = stranger & ~sweep & (rng.random(m) < 0.3)
            callee[on_pick] = rng.choice(legit_pool, on_pick.sum())
            kind = np.where(stranger, KIND["telemarketing"], KIND["social"])
        elif arch == "field_sales_agent":
            team_of = w.subs.team.values
            callee[stranger] = -1
            for tid in np.unique(team_of[sims]):
                pool = w.team_leads(tid, p)
                sel = stranger & (team_of[sim_r] == tid)
                callee[sel] = rng.choice(pool, sel.sum())
            kind = np.where(stranger, KIND["new_number"], KIND["social"])
        elif arch == "gig_delivery":
            # customers: local on-net residents or other-operator numbers, fresh every drop
            same_region = np.where(stranger & (rng.random(m) < 0.3))[0]
            callee[stranger] = rng.choice(w.offnet, stranger.sum())
            for reg in np.unique(region_of[sim_r[same_region]]):
                sel = same_region[region_of[sim_r[same_region]] == reg]
                pool = w.msisdn[(region_of == reg) & (w.subs.label_scam.values == 0)]
                callee[sel] = rng.choice(pool, len(sel))
            kind = np.where(stranger, KIND["gig_customer"], KIND["social"])
        else:
            on_pick = stranger & (rng.random(m) < 0.3)
            callee[stranger] = rng.choice(w.offnet, stranger.sum())
            callee[on_pick] = rng.choice(legit_pool, on_pick.sum())
            kind = np.where(stranger, KIND["new_number"], KIND["social"])

        ans = rng.random(m) < p["p_answer"]
        dur = _lognormal(rng, p["dur"][0], p["dur"][1], m)
        for k in np.unique(kind):
            sel = kind == k
            buf.add(caller[sel], callee[sel], t[sel], dur[sel], ans[sel], int(k))

        # leads / customers call back
        if arch in ("gig_delivery", "field_sales_agent"):
            cb = (kind == KIND["gig_customer"]) & (rng.random(m) < p["callback_p"])
            buf.add(callee[cb], caller[cb], t[cb] + rng.integers(60, 7200, cb.sum()),
                    _lognormal(rng, 35, 0.6, cb.sum()), rng.random(cb.sum()) < 0.9, KIND["gig_callback"])

        # sales teams talk to each other during the day
        if p.get("team_rate"):
            team_of = w.subs.team.values
            ci = rng.poisson(p["team_rate"], (n, D)) * act * (dayf[None, :] > 0)
            s5 = np.repeat(np.repeat(sims, D), ci.ravel())
            d5 = np.repeat(np.tile(np.arange(D), n), ci.ravel())
            k = len(s5)
            mates = np.array([rng.choice(sims[team_of[sims] == team_of[x]]) for x in s5], dtype=np.int64)
            ok = mates != s5
            buf.add(w.msisdn[s5[ok]], w.msisdn[mates[ok]],
                    (d5 * DAY + _hours(rng, "work", k) * 3600 + rng.integers(0, 3600, k))[ok],
                    _lognormal(rng, 90, 0.8, k)[ok], (rng.random(k) < 0.9)[ok], KIND["social"])

        # incoming from other-operator contacts
        cnt_in = rng.poisson((rate * p["in_off_ratio"])[:, None] * dayf[None, :]) * act
        s_in = np.repeat(np.repeat(sims, D), cnt_in.ravel())
        d_in = np.repeat(np.tile(np.arange(D), n), cnt_in.ravel())
        k = len(s_in)
        frm = _pick_csr(rng, w.off_ptr, w.off_arr, s_in)
        ok = frm >= 0
        buf.add(frm[ok], w.msisdn[s_in[ok]],
                (d_in * DAY + _hours(rng, p["hours"], k) * 3600 + rng.integers(0, 3600, k))[ok],
                _lognormal(rng, p["dur"][0], p["dur"][1], k)[ok], (rng.random(k) < 0.88)[ok], KIND["social"])

        # walk-in customers for shops
        if p.get("walkin_rate"):
            c2 = rng.poisson(p["walkin_rate"] * dayf[None, :] * np.ones((n, 1))) * act
            s2 = np.repeat(np.repeat(sims, D), c2.ravel())
            d2 = np.repeat(np.tile(np.arange(D), n), c2.ravel())
            k = len(s2)
            frm = np.where(rng.random(k) < 0.3, rng.choice(legit_pool, k), rng.choice(w.offnet, k))
            buf.add(frm, w.msisdn[s2], d2 * DAY + _hours(rng, "work", k) * 3600 + rng.integers(0, 3600, k),
                    _lognormal(rng, 50, 0.7, k), rng.random(k) < 0.85, KIND["walkin"])

        # bank / customer-care / delivery-hub numbers (long IVR + hold calls are normal)
        if p["svc_rate"] > 0:
            for direction in (0, 1):
                c3 = rng.poisson(p["svc_rate"], (n, D)) * act
                s3 = np.repeat(np.repeat(sims, D), c3.ravel())
                d3 = np.repeat(np.tile(np.arange(D), n), c3.ravel())
                k = len(s3)
                svc = rng.choice(w.service, k, p=_zipf(len(w.service)))
                tt = d3 * DAY + _hours(rng, "day", k) * 3600 + rng.integers(0, 3600, k)
                if direction == 0:
                    buf.add(w.msisdn[s3], svc, tt, _lognormal(rng, 300, 0.9, k), rng.random(k) < 0.95, KIND["service"])
                else:
                    buf.add(svc, w.msisdn[s3], tt, _lognormal(rng, 70, 0.8, k), rng.random(k) < 0.8, KIND["service"])

        # new acquaintances: long calls with a fresh number, often continuing on the
        # next days (job interviews, matches, a new colleague). Hard negative for victim alerts.
        if p["acquaint_rate"] > 0:
            c4 = rng.poisson(p["acquaint_rate"], (n, D)) * act
            s4 = np.repeat(np.repeat(sims, D), c4.ravel())
            d4 = np.repeat(np.tile(np.arange(D), n), c4.ravel())
            for s, d in zip(s4, d4):
                other = int(rng.choice(w.offnet)) if rng.random() < 0.8 else int(rng.choice(legit_pool))
                span = 1 + (rng.random() < 0.5) * int(rng.integers(1, 4))
                for dd in range(d, min(D, d + span)):
                    for _ in range(int(rng.integers(1, 3))):
                        out = rng.random() < 0.5
                        a, b = (w.msisdn[s], other) if out else (other, w.msisdn[s])
                        buf.add([a], [b], [dd * DAY + int(_hours(rng, "evening", 1)[0]) * 3600 + int(rng.integers(0, 3600))],
                                [float(_lognormal(rng, 1200, 0.7, 1)[0])], [True], KIND["acquaintance"])


def _zipf(n, a=1.1):
    p = 1.0 / np.arange(1, n + 1) ** a
    return p / p.sum()


# --------------------------------------------------------------------------- scam traffic
def _scam_traffic(w: World, buf: CallBuffer):
    rng, D = w.rng, w.n_days
    subs = w.subs
    legit = subs.label_scam.values == 0
    elderly = (subs.archetype.values == "elderly")
    sessions = []
    sid = 0
    for r in w.rings:
        rt = C.SCAM[r["scam_type"]]
        mem = np.array(r["members"])
        stype, ev = r["scam_type"], r["evasive"]

        # lead list bought by the ring (shared across members)
        if rt.lead_pool[1] > 0:
            size = int(min(rng.integers(*rt.lead_pool), 0.5 * (legit.sum() + len(w.offnet))))
            n_on = int(min(0.3 * size, 0.5 * legit.sum()))
            wgt = np.where(elderly, 3.0, 1.0)[legit] if stype == "digital_arrest" else np.ones(legit.sum())
            on_leads = rng.choice(w.msisdn[legit], n_on, replace=False, p=wgt / wgt.sum())
            leads = np.concatenate([on_leads, rng.choice(w.offnet, size - n_on, replace=False)])
            rng.shuffle(leads)
            if ev:  # each SIM mostly works its own slice of the list
                slices = np.array_split(leads, len(mem))
                core = leads[: int(len(leads) * (1 - C.EVASIVE["own_lead_frac"]))]

        out_rng = C.EVASIVE["out_rate"].get(stype, rt.out_rate) if ev else rt.out_rate
        for j, i in enumerate(mem):
            days = np.where(w.active[i])[0]
            if len(days) == 0:
                continue
            me = w.msisdn[i]
            rate = rng.uniform(*out_rng)
            cnt = rng.poisson(rate, len(days))
            day_r = np.repeat(days, cnt)
            m = len(day_r)
            if m == 0:
                continue
            # --- timing
            if rt.hours == "robo":
                t = np.empty(m, np.int64)
                pos = 0
                for d, c in zip(days, cnt):
                    if c == 0:
                        continue
                    gap = 43_200 / c
                    g = np.maximum(1, gap * (1 + 0.08 * rng.standard_normal(c)))
                    t[pos:pos + c] = d * DAY + 9 * 3600 + np.cumsum(g).astype(np.int64)
                    pos += c
            else:
                t = day_r * DAY + _hours(rng, rt.hours, m) * 3600 + rng.integers(0, 3600, m)
            # --- callees
            if stype in ("digital_arrest", "investment_task"):
                if ev:
                    own = slices[j]
                    pick_own = rng.random(m) < C.EVASIVE["own_lead_frac"]
                    callee = np.where(pick_own, rng.choice(own, m), rng.choice(core, m))
                else:
                    callee = rng.choice(leads, m)
                kind = KIND["scam_cold"]
            elif stype == "kyc_robocall":
                callee = np.empty(m, np.int64)
                pos = 0
                for c in cnt:
                    if c == 0:
                        continue
                    nb = int(rng.integers(2, 6))
                    for blk in np.array_split(np.arange(c), nb):
                        pref = rng.choice(w.onnet_prefix) if rng.random() < 0.35 else rng.choice(w.offnet_prefix)
                        start = int(rng.integers(0, 100_000))
                        callee[pos + blk] = pref * 100_000 + (start + np.arange(len(blk))) % 100_000
                    pos += c
                kind = KIND["robocall"]
            else:  # simbox: relayed international calls to ordinary households
                callee = np.where(rng.random(m) < 0.3, rng.choice(w.msisdn[legit], m), rng.choice(w.offnet, m))
                rep = rng.random(m) < 0.2
                callee[rep] = rng.choice(callee, rep.sum())
                kind = KIND["bypass"]
            ans = rng.random(m) < rt.p_answer
            dur = _lognormal(rng, rt.dur[0], rt.dur[1], m)
            if stype == "investment_task":       # a few interested people stay on longer
                hot = ans & (rng.random(m) < 0.04)
                dur[hot] = _lognormal(rng, 420, 0.5, hot.sum())
            buf.add(np.full(m, me), callee, t, dur, ans, kind)

            # missed-call callbacks from leads
            cb = ~ans & (rng.random(m) < 0.05)
            buf.add(callee[cb], np.full(cb.sum(), me), t[cb] + rng.integers(120, 10_800, cb.sum()),
                    _lognormal(rng, 25, 0.6, cb.sum()), rng.random(cb.sum()) < 0.6, KIND["scam_callback"])

            # ring-internal coordination (evasive rings inflate it to fake reciprocity)
            ir = C.EVASIVE["internal_rate"] if ev else rt.internal_rate
            if ir > 0 and len(mem) > 1:
                ci = rng.poisson(ir, len(days))
                dd = np.repeat(days, ci)
                k = len(dd)
                mates = rng.choice(mem[mem != i], k)
                buf.add(np.full(k, me), w.msisdn[mates], dd * DAY + _hours(rng, "day", k) * 3600 + rng.integers(0, 3600, k),
                        _lognormal(rng, 100, 0.8, k), rng.random(k) < 0.9, KIND["ring_internal"])

        # --- victims who get hooked
        if stype in ("digital_arrest", "investment_task"):
            on_cands = leads[w.num_index.get_indexer(leads) >= 0]
            nv_on = int(rng.integers(rt.onnet_victims[0], rt.onnet_victims[1] + 1))
            nv_off = int(rng.integers(rt.offnet_victims[0], rt.offnet_victims[1] + 1)) if rt.offnet_victims[1] else 0
            victims = list(zip(rng.choice(on_cands, nv_on, replace=False), [True] * nv_on)) + \
                list(zip(rng.choice(w.offnet, nv_off, replace=False), [False] * nv_off))
            ring_days = np.where(w.active[mem].any(0))[0]
            ring_days = ring_days[ring_days >= 7]
            if len(ring_days) == 0:
                continue
            for vnum, onnet in victims:
                d0 = int(rng.choice(ring_days[ring_days <= max(ring_days.min(), D - 2)]))
                if stype == "digital_arrest":
                    # "digital arrest": hours-long calls over consecutive days, handed
                    # between "officers" (different ring SIMs)
                    length = int(rng.choice([1, 2, 3, 4], p=[.35, .3, .2, .15]))
                    vdays = list(range(d0, min(D, d0 + length)))
                    for d in vdays:
                        k = int(rng.integers(2, 6))
                        on_duty = mem[w.active[mem, d]]
                        officers = rng.choice(on_duty if len(on_duty) else mem, k)
                        tt = d * DAY + np.sort(rng.integers(9 * 3600, 22 * 3600, k))
                        dd = rng.uniform(25, 150, k) * 60
                        inbound = rng.random(k) < 0.25
                        a = np.where(inbound, vnum, w.msisdn[officers])
                        b = np.where(inbound, w.msisdn[officers], vnum)
                        buf.add(a, b, tt, dd, np.ones(k, bool), KIND["scam_session"], np.full(k, sid))
                else:
                    # investment/task: follow-up calls every 1-3 days, victim also calls back
                    vdays, d = [], d0
                    while d < D and len(vdays) < 8:
                        vdays.append(d)
                        d += int(rng.integers(1, 4))
                    for d in vdays:
                        k = int(rng.integers(1, 3))
                        on_duty = mem[w.active[mem, d]]
                        officers = rng.choice(on_duty if len(on_duty) else mem, k)
                        tt = d * DAY + rng.integers(10 * 3600, 21 * 3600, k)
                        inbound = rng.random(k) < 0.4
                        a = np.where(inbound, vnum, w.msisdn[officers])
                        b = np.where(inbound, w.msisdn[officers], vnum)
                        buf.add(a, b, tt, rng.uniform(5, 20, k) * 60, np.ones(k, bool), KIND["scam_session"], np.full(k, sid))
                sessions.append(dict(session_id=sid, ring_id=r["ring_id"], scam_type=stype,
                                     victim_msisdn=int(vnum), victim_onnet=bool(onnet),
                                     start_day=int(vdays[0]), end_day=int(vdays[-1]),
                                     days=json.dumps(vdays)))
                sid += 1
    return pd.DataFrame(sessions)


def _isolation(cdr, sessions, rng):
    """Digital-arrest victims are told not to speak to anyone: their normal calls drop."""
    da = sessions[(sessions.scam_type == "digital_arrest") & sessions.victim_onnet]
    if da.empty:
        return cdr
    day = (cdr.t.values // DAY)
    drop = np.zeros(len(cdr), bool)
    unans = np.zeros(len(cdr), bool)
    social = np.isin(cdr.kind.values, [KIND["social"], KIND["new_number"], KIND["service"]])
    for _, s in da.iterrows():
        vd = np.array(json.loads(s.days))
        on_day = np.isin(day, vd) & social
        out = on_day & (cdr.caller.values == s.victim_msisdn)
        inc = on_day & (cdr.callee.values == s.victim_msisdn)
        drop |= out & (rng.random(len(cdr)) < 0.75)
        unans |= inc & (rng.random(len(cdr)) < 0.8)
    cdr = cdr.loc[~drop].copy()
    u = unans[~drop]
    cdr.loc[u, "answered"] = False
    cdr.loc[u, "dur"] = 0
    return cdr


# --------------------------------------------------------------------------- daily usage
def _daily_usage(w: World):
    rng, D = w.rng, w.n_days
    subs = w.subs
    n = len(subs)
    data = np.zeros((n, D)); sms_out = np.zeros((n, D)); sms_in = np.zeros((n, D))
    for arch, p in C.LEGIT.items():
        m = subs.archetype.values == arch
        k = m.sum()
        base = _lognormal(rng, p["data_mb"][0], p["data_mb"][1], k)
        data[m] = base[:, None] * rng.lognormal(0, 0.35, (k, D))
        sms_out[m] = rng.poisson(_lognormal(rng, max(p["sms_out"], 0.05), 0.9, k)[:, None] * np.ones((1, D)))
        sms_in[m] = rng.poisson(_lognormal(rng, p["sms_in"], 0.9, k)[:, None] * np.ones((1, D)))
    for r in w.rings:
        rt = C.SCAM[r["scam_type"]]
        mem = np.array(r["members"])
        k = len(mem)
        dm = C.EVASIVE["data_mb"] if r["evasive"] else rt.data_mb
        so = C.EVASIVE["sms_out"] if r["evasive"] and r["scam_type"] == "investment_task" else rt.sms_out
        data[mem] = _lognormal(rng, max(dm[0], 0.5), dm[1], k)[:, None] * rng.lognormal(0, 0.35, (k, D))
        sms_out[mem] = rng.integers(so[0], so[1] + 1, (k, D))
        # operator promos + OTPs for the messaging accounts the ring registers
        sms_in[mem] = rng.poisson(_lognormal(rng, 3.0, 0.7, k)[:, None] * np.ones((1, D)))
    act = w.active
    sim = np.repeat(np.arange(n), D); day = np.tile(np.arange(D), n)
    keep = act.ravel()
    du = pd.DataFrame({
        "sim_idx": sim[keep], "day": day[keep],
        "data_mb": np.round((data * act).ravel()[keep], 1),
        "sms_out": (sms_out * act).ravel()[keep].astype(np.int32),
        "sms_in": (sms_in * act).ravel()[keep].astype(np.int32),
    })
    # recharges: legit prepaid users mix monthly packs with small data top-ups (10% live on
    # small daily packs); ring SIMs top up small and often, evasive rings mimic a monthly pack.
    rech = []
    packs = np.array([199, 239, 299, 349, 449, 719])
    small = np.array([19, 29, 49, 99, 149])
    ring_ev = {r["ring_id"]: r["evasive"] for r in w.rings}
    for i in range(n):
        if subs.plan.iat[i] != "prepaid":
            continue
        days = np.where(act[i])[0]
        if len(days) == 0:
            continue
        if subs.label_scam.iat[i]:
            if ring_ev[subs.ring_id.iat[i]]:
                rech.append((i, int(rng.choice(days)), int(rng.choice(packs[:3]))))
                for d in rng.choice(days, rng.poisson(1.0)):
                    rech.append((i, int(d), int(rng.choice(small))))
            else:
                for d in days[::int(rng.integers(3, 8))]:
                    rech.append((i, int(d), int(rng.choice([49, 99, 149, 199]))))
        else:
            if rng.random() < 0.1:   # daily/weekly small-pack users
                for d in days[::int(rng.integers(2, 8))]:
                    rech.append((i, int(d), int(rng.choice(small))))
            else:
                d = int(rng.integers(0, 28))
                if d < len(act[i]) and act[i, d]:
                    rech.append((i, d, int(rng.choice(packs))))
                for d in rng.choice(days, rng.poisson(0.7)):
                    rech.append((i, int(d), int(rng.choice(small))))
    rc = pd.DataFrame(rech, columns=["sim_idx", "day", "recharge_inr"]).groupby(["sim_idx", "day"]).sum().reset_index()
    du = du.merge(rc, on=["sim_idx", "day"], how="left").fillna({"recharge_inr": 0})
    du["recharge_inr"] = du.recharge_inr.astype(np.int32)
    return du


# --------------------------------------------------------------------------- splits
def _splits(w: World, rng):
    subs = w.subs
    split = np.empty(len(subs), object)
    legit = subs.label_scam.values == 0
    for arch in subs.archetype[legit].unique():
        idx = np.where(subs.archetype.values == arch)[0]
        rng.shuffle(idx)
        n_test = int(round(C.SPLIT_TEST_FRAC * len(idx)))
        split[idx[:n_test]] = "test"
        rest = idx[n_test:]
        n_cal = int(round(C.CALIB_FRAC * len(rest)))
        split[rest[:n_cal]] = "calib"
        split[rest[n_cal:]] = "train"
    ring_split = {}
    for stype in C.SCAM:
        rs = [r for r in w.rings if r["scam_type"] == stype and not r["evasive"]]
        order = rng.permutation(len(rs))
        n_test = max(1, int(round(C.SPLIT_TEST_FRAC * len(rs))))
        for k, o in enumerate(order):
            ring_split[rs[o]["ring_id"]] = "test" if k < n_test else "train"
    for r in w.rings:
        if r["evasive"]:
            ring_split[r["ring_id"]] = "test"
    for r in w.rings:
        split[r["members"]] = ring_split[r["ring_id"]]
    return split


# --------------------------------------------------------------------------- main
def generate(out_dir="data", seed=C.SEED, scale=C.SCALE, n_days=C.N_DAYS, verbose=True):
    t0 = time.time()
    os.makedirs(out_dir, exist_ok=True)
    w = World(seed=seed, scale=scale, n_days=n_days)
    if verbose:
        print(f"world: {len(w.subs):,} SIMs, {len(w.rings)} rings  [{time.time() - t0:.0f}s]")
    buf = CallBuffer()
    _legit_traffic(w, buf)
    if verbose:
        print(f"legit traffic done [{time.time() - t0:.0f}s]")
    sessions = _scam_traffic(w, buf)
    cdr = buf.frame()
    cdr = cdr[cdr.caller != cdr.callee]
    cdr = cdr[(cdr.t >= 0) & (cdr.t < n_days * DAY)]
    cdr = _isolation(cdr, sessions, w.rng)
    cdr = cdr.sort_values("t", kind="stable").reset_index(drop=True)

    # network-side attributes for on-net parties (cell, IMEI)
    day = (cdr.t.values // DAY).astype(np.int64)
    for side in ("caller", "callee"):
        idx = w.num_index.get_indexer(cdr[side].values)
        on = idx >= 0
        cell = np.full(len(cdr), -1, np.int64)
        imei = np.full(len(cdr), -1, np.int64)
        ii = idx[on]
        r = np.floor(w.rng.random(on.sum()) ** 1.7 * w.ncell[ii]).astype(np.int64)
        cell[on] = w.cellset[ii, r]
        imei[on] = w.imei[ii, day[on]]
        cdr[f"{side}_cell"] = cell
        cdr[f"{side}_imei"] = imei
    cdr.insert(0, "call_id", np.arange(len(cdr), dtype=np.int64))
    start = pd.Timestamp(C.START_DATE)
    cdr["start_time"] = start + pd.to_timedelta(cdr.t, unit="s")

    du = _daily_usage(w)
    subs = w.subs.copy()
    subs["split"] = _splits(w, w.rng)
    subs["activation_date"] = (start + pd.to_timedelta(subs.activation_day, unit="D")).dt.date.astype(str)

    # victim labels for on-net subscribers
    vs = sessions[sessions.victim_onnet] if len(sessions) else sessions
    subs["is_victim"] = subs.msisdn.isin(vs.victim_msisdn).astype(int) if len(vs) else 0
    subs["victim_of"] = subs.msisdn.map(vs.groupby("victim_msisdn").scam_type.first()).fillna("none") if len(vs) else "none"

    # ---------------- write
    public_cdr = cdr[["call_id", "start_time", "caller", "callee", "dur", "answered",
                      "caller_cell", "callee_cell", "caller_imei", "callee_imei"]].rename(
        columns={"caller": "caller_msisdn", "callee": "callee_msisdn", "dur": "duration_s"})
    public_cdr.to_parquet(f"{out_dir}/cdr.parquet", index=False)
    cdr[["call_id", "kind", "session"]].assign(
        kind=lambda d: d.kind.map({v: k for k, v in KIND.items()})).rename(
        columns={"kind": "call_kind", "session": "session_id"}).to_parquet(f"{out_dir}/cdr_truth.parquet", index=False)

    profile_cols = ["sim_idx", "msisdn", "activation_date", "plan", "segment", "region",
                    "pos_agent_id", "registered_telemarketer"]
    subs[profile_cols].to_parquet(f"{out_dir}/subscribers.parquet", index=False)
    subs[["sim_idx", "msisdn", "split", "label_scam", "scam_type", "archetype", "ring_id",
          "evasive", "is_victim", "victim_of"]].to_parquet(f"{out_dir}/labels.parquet", index=False)
    du.to_parquet(f"{out_dir}/daily_usage.parquet", index=False)
    w.cells.to_parquet(f"{out_dir}/cells.parquet", index=False)
    sessions.to_parquet(f"{out_dir}/victim_sessions.parquet", index=False)

    meta = dict(seed=seed, scale=scale, n_days=n_days, start_date=C.START_DATE,
                n_sims=int(len(subs)), n_scam_sims=int(subs.label_scam.sum()), n_rings=len(w.rings),
                n_evasive_rings=int(sum(r["evasive"] for r in w.rings)), n_calls=int(len(cdr)),
                n_victim_sessions=int(len(sessions)), n_onnet_victims=int(subs.is_victim.sum()),
                generated_in_s=round(time.time() - t0, 1))
    with open(f"{out_dir}/meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    if verbose:
        print(json.dumps(meta, indent=2))
    return meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Generate the RingFence-CDR-IN dataset")
    ap.add_argument("--out", default="data")
    ap.add_argument("--seed", type=int, default=C.SEED)
    ap.add_argument("--scale", type=float, default=C.SCALE)
    ap.add_argument("--days", type=int, default=C.N_DAYS)
    a = ap.parse_args()
    generate(a.out, a.seed, a.scale, a.days)
