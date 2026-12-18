"""PlayAll Sports Mix Decision Engine.

Formalizes PlayAll's site-level sports selection hierarchy as a structured input
to the IRR engine, based on site constraints and local demand signals:

  1. Badminton (First Choice)
     - Stable revenue, high player frequency, highest ₹ per sq.m.
     - Constraints: construction permit (FAR) required + minimum 4 courts (~5,400 sq.ft).
  2. Turfs — Box Cricket & Futsal (Second Choice)
     - Primary option when construction is not allowed (or on remaining outdoor area).
     - Constraint: rectangular ground (~4,000+ sq.ft per turf).
     - Mix: Box Cricket (broad appeal) + Futsal (student / affluent catchments; shared turf).
  3. Pickleball (Third Choice — Multi-Sport Add-On Only)
     - Never standalone; added only as part of a multi-sport center.
     - Best fit: painted onto existing basketball courts (low CapEx) or compact leftover bays.

Key principles:
  * Demand over Competition: high local competitor presence signals validated demand
    that PlayAll can capture with superior infrastructure.
  * Multi-Sport Balance: balances sport variety against maximizing space for top-yield sports.

Usage:
    from sports_mix import SiteConstraints, LocalMarketSignals, recommend_sports_mix
    rec = recommend_sports_mix(
        SiteConstraints(usable_area_sqft=14000, construction_permitted=True, is_rectangular=True),
        LocalMarketSignals(city="Delhi", affluence_rwi=1.4, young_share=0.31, rival_venues_5km=18),
    )
"""

from __future__ import annotations

from dataclasses import dataclass, field


# Physical footprint & unit-economics defaults (sq.ft including circulation/buffers)
BADMINTON_SQFT_PER_COURT = 1350       # ~44x20 ft court + walkways/lighting buffer
BADMINTON_MIN_COURTS = 4              # minimum viable badminton hall
BADMINTON_MAX_COURTS = 12

TURF_SQFT_PER_UNIT = 4500             # standard 5v5 / Box Cricket turf (~90x50 ft)
TURF_MIN_SQFT = 3500

PICKLEBALL_SQFT_PER_COURT = 1800      # ~44x20 ft + run-off buffer
PICKLEBALL_ON_BASKETBALL = 2          # 2 pickleball courts cleanly fit on 1 full basketball court

# Baseline hourly list rates (INR/hr) by Tier-1 NCR vs Tier-2 (from PlayAll + Playo scrape medians)
DEFAULT_RATES_INR_HR = {
    "Badminton": {"tier1": 400, "tier2": 325},
    "Box Cricket": {"tier1": 1300, "tier2": 900},
    "Futsal": {"tier1": 1300, "tier2": 950},
    "Pickleball": {"tier1": 600, "tier2": 400},
}
TIER1_CITIES = {"delhi", "gurugram", "gurgaon", "noida", "greater noida", "faridabad", "ghaziabad", "chennai", "bengaluru", "mumbai"}


@dataclass
class SiteConstraints:
    usable_area_sqft: float
    construction_permitted: bool = False       # FAR / covered hall permit available
    is_rectangular: bool = True                # rectangular plot suitable for turfs
    has_existing_basketball_court: bool = False
    host_type: str = "standalone"              # standalone / school / college / mall
    target_multi_sport: bool = True            # keep room for secondary sports if area allows


@dataclass
class LocalMarketSignals:
    city: str = "Delhi"
    affluence_rwi: float = 1.0                 # Meta Relative Wealth Index (~0.5 to 2.0)
    young_share: float = 0.30                  # ages 14-30 share
    schools_10min: int = 10                    # OSM schools/colleges in 10-min drive
    offices_10min: int = 10                    # OSM offices in 10-min drive
    rival_venues_5km: int = 10                 # high count = validated demand ("demand over competition")
    rival_booked_share: float = 0.15           # revealed demand from Playo/Hudle
    rival_badminton_courts: int = 0
    rival_turfs: int = 0
    rival_pickleball_courts: int = 0


@dataclass
class SportAllocation:
    sport: str
    courts: int
    sqft_allocated: int
    shared_surface: bool
    est_rate_inr_hr: int
    capex_tier: str                            # Low / Medium / High
    role: str                                  # Primary Anchor / Secondary / Add-On
    rationale: str


@dataclass
class SportsMixRecommendation:
    allocations: list[SportAllocation]
    total_surfaces: int
    sqft_used: int
    sqft_remaining: int
    demand_signal_tier: str                    # Strong / Moderate / Emerging
    turf_positioning: str                      # Box Cricket + Futsal split guidance
    constraints_log: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    irr_inputs: dict = field(default_factory=dict)


def _city_tier(city: str) -> str:
    return "tier1" if city.strip().lower() in TIER1_CITIES else "tier2"


def _demand_tier(sig: LocalMarketSignals) -> str:
    """Demand over competition: high local rival density + booked share signals validated demand."""
    score = 0
    if sig.rival_venues_5km >= 15:
        score += 2
    elif sig.rival_venues_5km >= 6:
        score += 1
    if sig.rival_booked_share >= 0.20:
        score += 2
    elif sig.rival_booked_share >= 0.10:
        score += 1
    if sig.offices_10min >= 15 or sig.schools_10min >= 15:
        score += 1
    if score >= 4:
        return "Strong"
    if score >= 2:
        return "Moderate"
    return "Emerging"


def recommend_sports_mix(
    site: SiteConstraints,
    market: LocalMarketSignals | None = None,
) -> SportsMixRecommendation:
    """Recommend optimal PlayAll sports mix given physical constraints and catchment signals."""
    market = market or LocalMarketSignals()
    tier = _city_tier(market.city)
    demand_tier = _demand_tier(market)
    remaining = max(0.0, float(site.usable_area_sqft))
    allocs: list[SportAllocation] = []
    log: list[str] = []
    warnings: list[str] = []

    # ── 1. BADMINTON (First Choice) ───────────────────────────────────────────
    min_badm_sqft = BADMINTON_MIN_COURTS * BADMINTON_SQFT_PER_COURT
    if not site.construction_permitted:
        log.append("Badminton skipped: construction permit / FAR not available.")
    elif remaining < min_badm_sqft:
        log.append(
            f"Badminton skipped: usable area ({remaining:,.0f} sq.ft) is below the "
            f"{BADMINTON_MIN_COURTS}-court minimum ({min_badm_sqft:,} sq.ft)."
        )
    else:
        max_fit = min(BADMINTON_MAX_COURTS, int(remaining // BADMINTON_SQFT_PER_COURT))
        # Multi-sport balance: if plot is large enough for a turf alongside >=4 badminton courts, reserve space
        if site.target_multi_sport and site.is_rectangular and remaining >= (min_badm_sqft + TURF_MIN_SQFT):
            # Keep at least 1 turf (4,500 sq.ft) for multi-sport balance; put the rest into Badminton up to 8 courts
            badm_courts = min(8, max(BADMINTON_MIN_COURTS, int((remaining - TURF_SQFT_PER_UNIT) // BADMINTON_SQFT_PER_COURT)))
        else:
            badm_courts = max_fit
        used = badm_courts * BADMINTON_SQFT_PER_COURT
        remaining -= used
        demand_note = (
            "Strong local competition confirms high badminton demand; PlayAll wins share with superior hall infra."
            if market.rival_venues_5km >= 10 or market.rival_badminton_courts >= 8
            else "First-choice anchor: stable all-year revenue, high player frequency, and top ₹/sq.m yield."
        )
        allocs.append(SportAllocation(
            sport="Badminton",
            courts=badm_courts,
            sqft_allocated=int(used),
            shared_surface=False,
            est_rate_inr_hr=DEFAULT_RATES_INR_HR["Badminton"][tier],
            capex_tier="High",
            role="Primary Anchor",
            rationale=demand_note,
        ))
        log.append(f"Badminton selected: {badm_courts} courts ({used:,} sq.ft) — FAR permitted and >= 4-court minimum met.")

    # ── 2. TURFS: BOX CRICKET & FUTSAL (Second Choice) ────────────────────────
    # Determine Box Cricket vs Futsal positioning
    student_affluent = (market.affluence_rwi >= 1.25) or (market.schools_10min >= 12) or (market.young_share >= 0.31)
    if student_affluent:
        turf_pos = "Shared Box Cricket + Futsal turfs (50/50 split: strong student & affluent catchment favours Futsal alongside Box Cricket)."
    else:
        turf_pos = "Box Cricket primary with Futsal dual-lining (70/30 split: broad mass-market cricket appeal)."

    if not site.is_rectangular:
        log.append("Turfs skipped: plot is non-rectangular (unsuitable for standard turf layout).")
    elif remaining < TURF_MIN_SQFT:
        log.append(f"Turfs skipped: remaining area ({remaining:,.0f} sq.ft) < {TURF_MIN_SQFT:,} sq.ft minimum.")
    else:
        n_turfs = max(1, int(remaining // TURF_SQFT_PER_UNIT))
        # Cap at 4 turfs unless huge campus; leave a bay for pickleball if multi-sport & large
        if site.target_multi_sport and not site.has_existing_basketball_court and n_turfs >= 2 and (remaining - n_turfs * TURF_SQFT_PER_UNIT) < PICKLEBALL_SQFT_PER_COURT and len(allocs) == 0:
            # Keep all turfs if leftover < 1 PB court, else leave room if >=3 turfs
            if n_turfs >= 3:
                n_turfs -= 1
        used = min(int(remaining), n_turfs * TURF_SQFT_PER_UNIT)
        remaining -= used
        role = "Primary Anchor" if not allocs else "Secondary"
        allocs.append(SportAllocation(
            sport="Box Cricket / Futsal (Shared Turf)",
            courts=n_turfs,
            sqft_allocated=int(used),
            shared_surface=True,
            est_rate_inr_hr=DEFAULT_RATES_INR_HR["Box Cricket"][tier],
            capex_tier="Medium",
            role=role,
            rationale=turf_pos,
        ))
        log.append(f"Turfs selected: {n_turfs} shared turf(s) ({used:,} sq.ft) — rectangular ground available.")

    # ── 3. PICKLEBALL (Third Choice — Multi-Sport Add-On Only) ────────────────
    if not allocs:
        log.append("Pickleball skipped: never recommended as a standalone single-sport venue.")
        warnings.append("Site failed both Badminton (FAR/size) and Turf (shape/size) constraints — review plot viability.")
    else:
        if site.has_existing_basketball_court:
            pb_courts = PICKLEBALL_ON_BASKETBALL
            allocs.append(SportAllocation(
                sport="Pickleball (on Basketball Court)",
                courts=pb_courts,
                sqft_allocated=0,
                shared_surface=True,
                est_rate_inr_hr=DEFAULT_RATES_INR_HR["Pickleball"][tier],
                capex_tier="Low",
                role="Add-On",
                rationale="Low-CapEx multi-sport add-on painted directly onto existing basketball court.",
            ))
            log.append(f"Pickleball added: {pb_courts} courts overlaid on existing basketball court (zero incremental footprint).")
        elif remaining >= PICKLEBALL_SQFT_PER_COURT:
            pb_courts = min(3, int(remaining // PICKLEBALL_SQFT_PER_COURT))
            used = pb_courts * PICKLEBALL_SQFT_PER_COURT
            remaining -= used
            allocs.append(SportAllocation(
                sport="Pickleball",
                courts=pb_courts,
                sqft_allocated=int(used),
                shared_surface=False,
                est_rate_inr_hr=DEFAULT_RATES_INR_HR["Pickleball"][tier],
                capex_tier="Low",
                role="Add-On",
                rationale="Multi-sport add-on utilizing residual plot area; keep conservative utilisation assumptions.",
            ))
            log.append(f"Pickleball added: {pb_courts} court(s) in leftover bay ({used:,} sq.ft).")
        else:
            log.append("Pickleball skipped: no existing basketball court and insufficient residual area.")

        if any("Pickleball" in a.sport for a in allocs):
            warnings.append(
                "Pickleball caution: Playo rival data (1% evening booked) and Noida 73 history (9.4% util) show weak "
                "organic pay-and-play demand; treat Pickleball as a low-CapEx variety add-on, not an IRR anchor."
            )

    if site.host_type in ("school", "college"):
        warnings.append(
            f"Host type is '{site.host_type}': model commercial revenue strictly on prime hours "
            "(Mon–Sat 6 PM–12 AM + Sunday all day) to avoid counting daytime institutional blocks."
        )

    total_surfaces = sum(a.courts for a in allocs)
    # Prime-window monthly hours per surface: 6 days * 6 hrs (36h) + 1 Sun * 16 hrs = 52 hrs/wk ≈ 223 hrs/mo
    prime_hrs_per_surface_mo = 223.0
    est_prime_ratecard_mo = sum(a.courts * a.est_rate_inr_hr * prime_hrs_per_surface_mo for a in allocs)

    return SportsMixRecommendation(
        allocations=allocs,
        total_surfaces=total_surfaces,
        sqft_used=int(site.usable_area_sqft - remaining),
        sqft_remaining=int(remaining),
        demand_signal_tier=demand_tier,
        turf_positioning=turf_pos,
        constraints_log=log,
        warnings=warnings,
        irr_inputs={
            "recommended_active_surfaces": total_surfaces,
            "sports_mix": {a.sport: a.courts for a in allocs},
            "est_prime_ratecard_inr_month": round(est_prime_ratecard_mo),
            "prime_hours_per_surface_month": prime_hrs_per_surface_mo,
            "demand_signal_tier": demand_tier,
            "host_type": site.host_type,
        },
    )


if __name__ == "__main__":
    for label, s, m in [
        ("Standalone 14k sqft, FAR yes, rectangular",
         SiteConstraints(14000, construction_permitted=True, is_rectangular=True),
         LocalMarketSignals("Delhi", affluence_rwi=1.45, rival_venues_5km=18, rival_booked_share=0.22)),
        ("School campus 12k sqft, no FAR, rectangular + basketball",
         SiteConstraints(12000, construction_permitted=False, is_rectangular=True, has_existing_basketball_court=True, host_type="school"),
         LocalMarketSignals("Gurugram", affluence_rwi=1.6, rival_venues_5km=12, rival_booked_share=0.18)),
    ]:
        r = recommend_sports_mix(s, m)
        print(f"\n=== {label} ===")
        print(f"Demand signal: {r.demand_signal_tier} | Surfaces: {r.total_surfaces} | Used: {r.sqft_used:,}/{s.usable_area_sqft:,} sqft")
        for a in r.allocations:
            print(f"  - {a.sport}: {a.courts} ({a.role}, {a.capex_tier} CapEx, ₹{a.est_rate_inr_hr}/hr) — {a.rationale}")
        for w in r.warnings:
            print(f"  [!] {w}")
