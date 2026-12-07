# The Maths Behind the Model

Every formula the dashboard and the data pipelines use, in the order the numbers flow. Symbols
are defined where they first appear. Defaults are the values the dashboard ships with; most can
be changed in the sidebar.

**Contents**

1. [The three modes at a glance](#1-the-three-modes-at-a-glance)
2. [Shared building blocks](#2-shared-building-blocks)
3. [Mode ①: ranking the existing venues](#3-mode--ranking-the-existing-venues)
4. [Mode ②: scoring new neighbourhoods](#4-mode--scoring-new-neighbourhoods)
5. [Mode ③: statistics for any point](#5-mode--statistics-for-any-point)
6. [The data pipelines](#6-the-data-pipelines)
7. [Checking the model against reality](#7-checking-the-model-against-reality)
8. [Known weaknesses](#8-known-weaknesses)

---

## 1. The three modes at a glance

| Mode | Question | Unit scored | Output |
|---|---|---|---|
| ① Existing venues | Which of PlayAll's 32 venues sit in the strongest locations? | A venue and its drive-time area | Location score (demand per court) and volume index (expected size of business) |
| ② New locations | Which neighbourhoods deserve a new venue? | A neighbourhood centre and its catchment | Demand score 0–100 after subtracting overlap with existing venues |
| ③ Location lookup | What does any point on the map look like? | Any point | Measured statistics, plus a mode-② score for that point |
| ② Discovery zones | Where in the whole region is best, not just among our list? | Every 2 km grid point | Up to 5 opportunity zones per city |

Modes ① and ② use different formulas because they answer different questions. Mode ① compares
venues that already exist, so it can lean on what surrounds them, including rival bookings.
Mode ② has to estimate demand where nothing exists yet, so it builds demand up from population.

---

## 2. Shared building blocks

### 2.1 Standardising a signal

Signals come in different units (schools, residents, ₹), so before they are added together each
one is put on a common scale.

**z-score** (mode ①). For a signal $x$ across the venues being compared:

$$z_i = \frac{x_i - \bar{x}}{\sigma_x}$$

so $z = 0$ is an average venue and $z = 1$ is one standard deviation above average.

**Robust min-max** (mode ②). For a signal across the neighbourhoods being compared:

$$\tilde n(x_i) = \operatorname{clip}\!\left(\frac{x_i - q_{05}}{q_{95} - q_{05}},\ 0,\ 1\right)$$

where $q_{05}, q_{95}$ are the 5th and 95th percentiles. Clipping at the percentiles stops a single
extreme neighbourhood from squashing everyone else towards 0.

**Logs.** Counts such as schools, residents and courts are logged first ($\ln x$ or
$\ln(1+x)$), because going from 0 to 10 schools matters more than going from 100 to 110.

### 2.2 Turf-equivalent courts

A badminton court and a football turf are not the same amount of supply. Each sport $s$ gets a
weight equal to what one court earns per peak hour compared with a turf:

$$w_s = \frac{\text{median peak rate}_s}{\text{median turf peak rate}}$$

Measured from the Playo scrape: badminton 0.31, table tennis 0.29, pickleball 0.54, basketball
0.69, and box cricket and futsal 1.0. A venue's capacity is

$$\text{turf-eq} = \max(\text{box cricket}, \text{futsal}) + \sum_{s \notin \text{turf}} \text{courts}_s \cdot w_s$$

Box cricket and futsal usually share one turf, so they are counted once, as the larger of the two.

### 2.3 Revealed demand: the shrunk booking rate

For rival venues near a location, $L$ = weekday-evening (6–10 pm) Playo slots listed and $B$ =
slots booked, summed over the 4 sampled dates. The raw rate $B/L$ is noisy when $L$ is small (16
slots can easily show 75%), so it is pulled towards a prior rate $p_0$:

$$b = \frac{B + K p_0}{L + K}, \qquad K = 48 \text{ slots}$$

- **What it does:** with few observed slots, $b \approx p_0$; with many, $b \approx B/L$.
- **The prior $p_0$:** in mode ① it is the all-city rate. In mode ② it is the city's own rate.
- This is the standard empirical-Bayes (beta-binomial) estimate.

### 2.4 Rival supply where the scrape is incomplete (mode ②)

Rivals were scraped only within 5 km of the 32 venues. For a neighbourhood with a disc of radius
$r = 4$ km, of which a fraction $c$ lies inside the scraped area:

$$\text{courts} = \underbrace{\sum_{\text{rivals within } r} \text{turf-eq}}_{\text{measured}} + (1 - c)\,\pi r^2\,\rho_{\text{city}}$$

$\rho_{\text{city}}$ is the city's median rival turf-eq per km². The coverage $c$ is measured by
sampling 504 equal-area points in the disc. Neighbourhoods are labelled **measured** when
$c \ge 0.9$, **partly measured** when $0.3 \le c < 0.9$, and **city average** below that.

---

## 3. Mode ①: ranking the existing venues

Code: [site_model.py](site_model.py).

### 3.1 Signals

For venue $i$, with drive-time area $A_i$ (default 10 min) and radius $r$ (default 5 km):

| Signal | Raw measure | Standardised as |
|---|---|---|
| $f_{\text{students}}$ | Schools + colleges in $A_i$ (OSM) | $z(\ln(1 + n))$ |
| $f_{\text{offices}}$ | Offices + coworking in $A_i$ | $z(\ln(1 + n))$ |
| $f_{\text{housing}}$ | Apartment blocks $a$ and large-complex hectares $h$ in $A_i$ | $z\big(\tfrac12 z(\ln(1+a)) + \tfrac12 z(\ln(1+h))\big)$ |
| $f_{\text{revealed}}$ | Shrunk rival booking rate $b$ within $r$ (§2.3) | $z(b)$, or $z(\ln(b / b_{\text{city}}))$ when "relative to its city" is on |
| $f_{\text{rival}}$ | Rival turf-eq within $r$ | $z(\ln(1 + x))$ |
| $f_{\text{sister}}$ | Other PlayAll turf-eq within $r$ | $z(\ln(1 + x))$ |
| $f_{\text{affluence}}$ | Team's locality sale ₹/sq ft ÷ city benchmark ₹/sq ft | $z(\ln(\text{ratio}))$, missing → 0 |
| $f_{\text{population}}$ | WorldPop residents in $A_i$ (pipeline 2) | $z(\ln(1 + P))$ |

**Implausible OSM counts.** If a venue's 15-min area holds fewer than 5 schools, or covers less
than 4 km², its OSM counts are treated as missing. The school, office and housing z-scores are
computed on the remaining venues only, and the flagged venues get $z = 0$ (average) instead of a
large negative value.

### 3.2 Location score

The sidebar weights $v_f \ge 0$ come with a sign $\sigma_f$ (−1 for rival courts and other
PlayAll courts, +1 otherwise) and are normalised so their absolute values sum to 1:

$$w_f = \frac{\sigma_f\, v_f}{\sum_g v_g}, \qquad L_i = \sum_f w_f\, z_{f,i}$$

$L_i = 0$ is an average location. $L_i$ measures demand per court, independent of how big the
venue is.

**Frozen weights** (27 November 2026), as $(v_f)$: schools 20, offices 10, housing 20, rival
bookings 30, rival courts 10 (penalty), other PlayAll 10 (penalty). Affluence and population were
added later at 0, so the defaults still reproduce the frozen ranking exactly.

### 3.3 Volume index

Let $p_i$ be venue $i$'s percentile rank of $L$ (from $1/n$ to 1). The location multiplier maps
the weakest location to 0.5× and the strongest to 1.5×:

$$m_i = 0.5 + \frac{p_i - p_{\min}}{p_{\max} - p_{\min}}, \qquad V_i = \text{turf-eq}_i \cdot m_i$$

$V$ is compared with total revenue, and $L$ with occupancy or revenue per court.

### 3.4 Sensitivity analysis

- **Rank stability.** Every weight is redrawn 500 times as $w_f \cdot U_f$, with
  $U_f \sim \text{Uniform}(0, 2)$, and the ranking is recomputed each time. Each venue's band is
  the 10th–90th percentile of its ranks. "In the top $k$ in 80% of draws" marks a robust
  top venue; $k = \min(10, \lfloor n/3 \rfloor)$.
- **Weight sweep.** One weight goes from 0 to 50 in steps of 5 with the others fixed, and each
  chosen venue's rank is plotted.
- **Drop one signal.** One signal's weight is set to 0, and the table shows the change in rank.

---

## 4. Mode ②: scoring new neighbourhoods

Code: [app.py](app.py), section 2.

### 4.1 Population profile

Each neighbourhood has residents in three rings, $P_{0\text{–}2}$, $P_{2\text{–}4}$ and
$P_{4\text{–}6}$ km: measured from WorldPop by default, or the hand estimates. They give a
step-wise density in people per km²:

$$\rho(r) = \begin{cases} P_{0\text{–}2} / (4\pi) & r < 2 \\ P_{2\text{–}4} / (12\pi) & 2 \le r < 4 \\ P_{4\text{–}6} / (20\pi) & r \ge 4 \text{ (extrapolated past 6 km)} \end{cases}$$

### 4.2 Travel time and reach

Straight-line distance $r$ becomes travel time with a circuity factor $c = 1.3$ (road distance ÷
straight-line distance) and a speed $v$:

$$t(r) = \frac{r\,c}{v} \cdot 60 \ \text{minutes}, \qquad R = \frac{T\,v}{60\,c} \ \text{km reachable in } T \text{ minutes}$$

| Mode | $T$ | $v$ |
|---|---|---|
| Walk | 15 min | 4.8 km/h |
| Parent drop-off | 15 min | 12 km/h (calibrated so the circle matches the median 15-min Valhalla area of 15.5 km²) |

### 4.3 Time-decayed catchment

People further away are less likely to come. Each mode's catchment is

$$C = \int_0^{R} \rho(r)\, 2\pi r\, e^{-\lambda t(r)}\, dr, \qquad \lambda = \frac{\ln 4}{T}$$

so the weight falls from 1 at the door to 0.25 at the time limit, and is 0 beyond it. It is
computed numerically on 20 m rings out to 12 km. The **reach population** (shown in the tables) is
the same integral without the decay.

### 4.4 Metro + walk

For a neighbourhood whose nearest station is $a \le 12$ minutes' walk away, with $d$ line
directions, the door-to-door time to the $k$-th station along a line is

$$t_k = a + 3 + 2.3k + 5 \ \text{minutes}$$

(3 min platform wait, 2.3 min per station, 5 min walk at the far end). Stations with
$t_k \le 25$ min count, and each brings the people within 0.8 km of it, at the city's median inner
density:

$$C_{\text{metro}} = C_{\text{walk}} + \rho_{\text{city}}\,\pi (0.8)^2 \cdot d \cdot \sum_{k:\,t_k \le 25} e^{-\lambda t_k}$$

Neighbourhoods with no station within 12 minutes are not scored under this definition.

### 4.5 Rings and the blend

- **Rings (the original model):**
  $C_{\text{rings}} = 1.00\,P_{0\text{–}2} + 0.60\,P_{2\text{–}4} + 0.25\,P_{4\text{–}6}$
- **Blended (the default):**
  $C = 0.4\,C_{\text{walk}} + 0.4\,C_{\text{drop-off}} + 0.2\,C_{\text{metro}}$, with
  $C_{\text{metro}} = 0$ where there is no metro.

### 4.6 Young people and the supply gap

$$Y = C \cdot \frac{\text{young share \%}}{100} \quad \text{(ages 12–20)}, \qquad G = 100 \cdot \tilde n\!\left(\ln\!\left(1 + \frac{Y}{\text{courts} + 1}\right)\right)$$

"Courts" is rival turf-eq within 4 km (§2.4), or the hand estimate when measured data is off.
$G$ is high where many young people share few courts. The $+1$ avoids dividing by zero.

### 4.7 Composite and base score

With sidebar weights (default 50, 20, 30, 15, normalised to 0.435, 0.174, 0.261, 0.130):

$$S_c = 0.435\,\tilde n(Y) + 0.174\,\tilde n(\text{affluence}) + 0.261\,\frac{G}{100} + 0.130\,\tilde n(b)$$

$b$ is the shrunk rival booking rate within 4 km (§2.3); where it is missing, $\tilde n(b) = 0.5$.
The base score is relative to the best neighbourhood:

$$S_0 = 100 \cdot \frac{S_c}{\max S_c}$$

### 4.8 Cannibalisation by existing PlayAll venues

**Drive time from a neighbourhood to venue $v$:** $t_v = d_v \cdot 1.3 / 12 \cdot 60$ min, where
$d_v$ is the straight-line km.

**Venue strength:**

$$s_v = \operatorname{clip}\!\left(\sqrt{\text{turf-eq}_v / 4},\ 0.3,\ 1\right)$$

so a full four-sport venue has strength 1.

**Influence curves.** Six families, all calibrated to the same half-effect time $T_{50}$
(default 10 min), so that $f(T_{50}) = 0.5$, and all set to 0 beyond 60 min:

| Family | $f(t)$ |
|---|---|
| Linear (default) | $\max(0,\ 1 - t / (2T_{50}))$ |
| Exponential | $2^{-t/T_{50}}$ |
| Gaussian | $2^{-(t/T_{50})^2}$ |
| Logistic | $\dfrac{1 + e^{-kT_{50}}}{1 + e^{k(t - T_{50})}}$, with $k = 0.4$/min |
| Power (gravity) | $(1 + t/t_0)^{-\beta}$, with $t_0 = T_{50} / (2^{1/\beta} - 1)$ and $\beta = 2$ |
| Step | $1$ if $t \le T_{50}$, else 0 |

**Overlap index $O$, method 1 (penalty, the default).** Venue influences combine like
independent probabilities:

$$O = 1 - \prod_v \big(1 - s_v f(t_v)\big)$$

**Method 2 (Huff fair share).** Lay a polar grid of points $x$ around the neighbourhood (0.2 km
rings × 24 directions). A new venue at the centre would win the share

$$\text{share}(x) = \frac{f(t_{hx})}{f(t_{hx}) + \sum_v s_v f(t_{vx})}$$

of each point's residents. Then

$$O = 1 - \frac{\sum_x P_x f(t_{hx})\,\text{share}(x)}{\sum_x P_x f(t_{hx})}$$

is the fraction of the decay-weighted catchment that existing venues would keep.

**Final score.** With $\alpha = 0.5$ (maximum reduction 50%):

$$S = S_0 \cdot (1 - \alpha\, O)$$

The labels are **High Priority** for $S \ge 75$, **Watchlist** for $50 \le S < 75$ and **Low
Priority** below 50.

Because $S_0$ is relative to the best neighbourhood, the label counts move when the top
neighbourhood moves. Compare the order, not just the labels.

---

## 5. Mode ③: statistics for any point

Code: [pipelines/lookup.py](pipelines/lookup.py), and section 8 of [app.py](app.py).

1. **Drive-time areas.** Valhalla car isochrones at 5, 10 and 15 min, and walking at 15 min, for
   the point (§6.1).
2. **People.** WorldPop zonal sums inside each area: residents, ages 14–30 and 12–20, and
   households (§6.2).
3. **Affluence.** The interpolated property price if a priced locality lies within 2 km (§6.4).
   Otherwise the satellite composite as a within-city percentile, which is weak.
4. **Competitors.** Unique venues per sport, Playo venues and booking rate inside the 10 and
   15-min areas, plus the share of the area the Playo scrape covers (§6.3).
5. **Existing venues.** Drive minutes to every PlayAll venue within 30 km (Valhalla matrix).
6. **Predicted score.** The point is added to its city's neighbourhoods and scored with mode ②'s
   default model:
   - its ring populations come from WorldPop;
   - affluence, hand competitor courts and peak rate take the city median;
   - metro access is "none".

   The point's rank among its city's neighbourhoods is reported.

---

### 5b. Grid-and-zones discovery

**Grid.** Points $g$ on a regular 2 km lattice. Each point's ring populations are a masked sum over
one 100 m population window $W$ (cell sizes $k_x, k_y$ in km), using the annulus masks
$M_{a,b} = \{(u,v) : a \le \sqrt{(u k_x)^2 + (v k_y)^2} < b\}$:

$$P^{(g)}_{a\text{–}b} = \sum_{(u,v) \in M_{a,b}} W(r_g + v,\ c_g + u)$$

for $(a, b) \in \{(0, 2), (2, 4), (4, 6)\}$ km. Points with $P_{0\text{–}2} < 40{,}000$ are dropped.

**Scoring.** The survivors are scored with §4 (default weights, blended catchment, overlap). They
take city-median affluence and no metro, so $\tilde n(\text{affluence})$ is constant within a city.
$S_0$ is normalised to the best grid point of the region.

**Zones (greedy non-maximum suppression, per city).** Let $G_c$ be the city's points sorted by
score $S$. Repeat until 5 zones are picked or no points remain:
1. Take the best remaining point $g^*$ as a zone.
2. Remove every point within 3 km of $g^*$.
3. Record the zone's member count and mean member score.

Each zone is then labelled "new" if no hand-picked neighbourhood lies within 3 km.

## 6. The data pipelines

Code: [pipelines/](pipelines/). Plan and results: [PIPELINES.md](PIPELINES.md).

### 6.1 Drive time (pipeline 1)

- **Isochrones.** Valhalla on OpenStreetMap roads, free-flow speeds. The start point may only
  snap to roads of class *residential* or higher. Without that, pins inside gated campuses snapped
  to private roads and lost minutes to gate penalties.
- **Area.** Each polygon's area is computed in its local UTM projection.
- **Equivalent straight-line speed** (what mode ②'s circle model needs):

  $$v_{\text{eq}} = \frac{\sqrt{A/\pi}}{T/60}$$

  The median 15-min area across all 132 locations is 17.1 km², so
  $v_{\text{eq}} \approx 9.3$ km/h.
- **Matrix.** Drive minutes and road km to every PlayAll venue within 30 km, one request per
  location (the public server allows at most 100 pairs per request). Road km ÷ straight-line km
  has a median of 1.44.

### 6.2 Population (pipeline 2)

WorldPop 2026 at 100 m: cell $i$ has residents $p_i$. For a polygon $A$:

$$P(A) = \sum_{i:\ \text{centre}(i) \in A} p_i$$

**Age groups.** The 1 km age-sex rasters give, for each 1 km cell $J$ and 5-year band $\beta$,
counts $f_{J\beta}$ (female) and $m_{J\beta}$ (male). A group $g$ takes fractions $\phi_{g\beta}$
of the bands:

$$\text{share}_g(J) = \frac{\sum_\beta \phi_{g\beta}\,(f_{J\beta} + m_{J\beta})}{\text{total}_J}, \qquad Y_g(A) = \sum_{i \in A} p_i \cdot \text{share}_g(J(i))$$

| Group | Fractions |
|---|---|
| 14–30 | $\tfrac15$ of 10–14, all of 15–19, 20–24 and 25–29, $\tfrac15$ of 30–34 |
| 12–20 | $\tfrac35$ of 10–14, all of 15–19, $\tfrac15$ of 20–24 |
| 25–59 | all bands from 25–29 to 55–59 |

WorldPop's age shares are set per district, so $\text{share}_g$ is the same within a district.

**Derived measures:**
- Households $= P / \bar h$, where $\bar h$ is the average household size (placeholder 4.4).
- Densities are $P / \text{area}$.
- Distance-weighted population:

  $$P_w = P_5 + 0.6\,(P_{10} - P_5) + 0.25\,(P_{15} - P_{10})$$

  where $P_T$ is the population within $T$ minutes' drive.

**Ring populations for mode ②.** The same zonal sum over geodesic annuli (0–2, 2–4 and 4–6 km,
built in UTM). The 12–20 share is taken over the full 6 km disc.

### 6.3 Competitors (pipeline 3)

- **Sources.** Playo venues (team scrape) and OSM facilities (leisure = pitch, sports_centre,
  sports_hall or stadium, with a sport tag).
- **De-duplication.** An OSM facility is the same venue as a Playo one if it offers the same sport
  within 150 m.
- **Per catchment $A$:**
  - unique venues per sport;
  - Playo turf-eq;
  - pooled booking rate $\sum B / \sum L$;
  - **Playo coverage**: the share of 400 random points in $A$ that lie within 5 km of a scraped
    site.
- **Finding.** OSM counts do not track Playo commercial supply (rank correlation 0.05), so they
  are shown only as an upper bound.

### 6.4 Affluence (pipeline 4)

**Property price (the measure that works).** Each price point $j$ (the team's Housing.com
locality sale prices, plus any rows in `locality_prices.csv`) has a log price standardised within
its measure and city:

$$\zeta_j = \frac{\ln p_j - \overline{\ln p}_{\text{city}}}{\sigma_{\ln p,\ \text{city}}}$$

Within-city standardisation needs at least 3 points; otherwise the measure-wide mean and spread
are used.

A location gets an inverse-distance-weighted average of the same city's points within 2 km:

$$w_j = \frac{1}{\max(d_j,\ 0.2\text{ km})^2}, \qquad \hat\zeta = \frac{\sum_j w_j \zeta_j}{\sum_j w_j}, \qquad \hat p = \exp\!\left(\frac{\sum_j w_j \ln p_j}{\sum_j w_j}\right)$$

Beyond 2 km nothing is borrowed, because prices change within a kilometre.

**Satellite proxies (weak within a city).**
- **Wealth index:** Meta's Relative Wealth Index, population-weighted. Each 100 m cell takes its
  nearest RWI tile:

  $$\text{RWI}(A) = \frac{\sum_i p_i \cdot \text{rwi}(\text{nearest tile}_i)}{\sum_i p_i}$$

- **Floor space per resident:** each 1 km GHSL cell's residential volume is spread evenly over
  its 100 WorldPop cells:

  $$\text{m}^3\text{/cap}(A) = \frac{\sum_{i \in A} (V^{\text{tot}}_{J(i)} - V^{\text{nres}}_{J(i)}) / 100}{P(A)}$$

- **Composite:** $0.5\,z(\text{RWI}) + 0.5\,z(\ln \text{m}^3\text{/cap})$, reported as a national
  percentile.
- **Within-city percentile:** uses price $\hat\zeta$ in cities where every location has a price,
  and the composite elsewhere.

### 6.5 Site context and scorecard (pipelines 5a and 5b)

**Land cover.** Sentinel-2 surface reflectance, read at 20 m (from Microsoft Planetary Computer). With bands blue $B$, green $G$, red $R$,
near-infrared $N$ and short-wave infrared $S$:

$$\text{NDVI} = \frac{N - R}{N + R}, \quad \text{NDBI} = \frac{S - N}{S + N}, \quad \text{MNDWI} = \frac{G - S}{G + S}, \quad \text{BSI} = \frac{(S + R) - (N + B)}{(S + R) + (N + B)}$$

Each pixel is assigned to the first class whose rule it meets:

| Class | Rule |
|---|---|
| Water | MNDWI > 0.1 |
| Vegetation | NDVI > 0.35 |
| Open ground | BSI > 0.05 and NDVI < 0.25 |
| Built | NDBI > −0.1 |

Class shares are reported within 150 m and 500 m. Unbuilt area is
(vegetation + open ground pixels) × 400 m². One turf (600 m²) is about 1.5 pixels, so this flags
candidate spots; it does not measure plots.

**OSM context:**
- the nearest road (point-to-line distance in UTM) within 300 m, and its class;
- the nearest trunk, primary or secondary road within 1.5 km;
- mapped parking within 300 m;
- the smallest mapped polygon containing the pin (campus, park, landuse).

**Scorecard (5b).** Gemini gets the satellite thumbnail and the facts above, never venue names.
It returns 1–5 scores for open land, road access, surroundings, parking and overall, each with a
sentence of evidence, plus red flags, confidence and a visit priority. It uses temperature 0.2 and
a fixed JSON schema. The model is Gemini Flash-Lite (`gemini-flash-lite-latest`); the free tier
allows only 20 requests a day on full Flash.

---

## 7. Checking the model against reality

**Rank correlation (Spearman).** Rank both lists, then take the Pearson correlation of the ranks:

$$\rho = \operatorname{corr}\big(\operatorname{rank}(x),\ \operatorname{rank}(y)\big)$$

It runs from −1 to 1. With about 30 venues, $|\rho| > 0.35$ is unlikely to be chance.

**What is compared with what (mode ①):**

| Prediction | Compared with | Baseline it must beat |
|---|---|---|
| Location score $L$ | Occupancy, revenue per court, or Vishal's "busy for its size" tier | — |
| Volume index $V$ | Revenue, or the "overall" tier | Turf-eq alone |

Venues open less than 6 months are excluded.

**Re-fitting the weights (ridge regression, leave-one-out).** With standardised signals $X$
($n \times 8$) and target $y$ (log occupancy or revenue, or the 1–5 tier):

$$\hat w = (X^\top X + \lambda I)^{-1} X^\top (y - \bar y)$$

- For each venue $i$, fit on the others and predict $\hat y_i$. Report
  $\rho(\hat y, y)$ for $\lambda \in \{1, 3, 10, 30, 100\}$ and keep the best.
- **Acceptance rule:** the fitted weights replace the frozen ones only if their out-of-sample
  $\rho$ beats the frozen ranking's by more than 0.05.
- Ridge shrinks weights towards 0, which keeps 8 weights from over-fitting about 30 venues.

**Interim checks already run:**

| Check | Rank correlation |
|---|---|
| Rival booking rate vs Google review count | +0.37 (201 rivals) |
| Location score vs PlayAll's own Playo rating count | +0.33 (22 venues) |
| Team property prices vs rival turf prices | +0.55 |
| Satellite wealth index vs rival turf prices | −0.20 (failed) |
| OSM facility counts vs Playo supply | +0.05 (failed) |

---

## 8. Known weaknesses

- **Young share does not vary within a district** (WorldPop and Census limits). Within a city,
  young population ranks like total population.
- **Affluence for new neighbourhoods is still hand-estimated in mode ②.** Measured prices exist
  only near the 32 venues.
- **Drive times are free-flow.** Evening traffic is slower; the 12 km/h circle speed is a
  compromise.
- **Booking rates are Playo-only and from 4 dates.** Cities that book less through Playo look
  colder.
- **Mode ②'s score is relative** to the best neighbourhood in the loaded set, so adding or
  removing neighbourhoods changes everyone's number, though rarely the order.
- **The weights are judgement**, until Vishal's ratings or PlayAll's figures allow fitting them
  (§7).
