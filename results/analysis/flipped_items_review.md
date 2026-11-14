# Qualitative Failure Review: 20 Sampled Oracle-to-Hard (n=8) Flipped Questions

- **Primary Model:** `Qwen3-8B` | **Split:** `main` (`N=500` questions) | **Dose:** `n=8`
- **Oracle Correct Questions (`oracle_em == 1`):** `355/500` (`71.00%`)
- **Strict 3-Seed Flip Pool (`oracle_em == 1` & `hard_n8_mean_em == 0.0`):** `32` questions (`6.40%` of all questions, `9.01%` of oracle-correct)
- **Any-Seed Flip Pool (`oracle_em == 1` & `hard_n8_mean_em < 1.0`):** `93` questions (including `26` with `hard_n8_mean_em == 1/3`)
- **Sampling Rule:** Deterministic sample of `20` questions without replacement using `np.random.default_rng(4207)` from the strict `1.0 -> 0.0` pool (`used_fallback=False`).

## Summary Table of 20 Sampled Flipped Items

| Rank | QID | Article |CB EM | Oracle Answer | Hard n=8 (Seed 0 / Seed 1 / Seed 2) | Hard Mean F1 | Rand Mean EM | Seed0 Gold Slot | Seed0 Mean Hard Cos |
|---:|---|---|---:|---|---|---:|---:|---:|---:|
| 1 | `572944e03f37b319004781e5` | Intergovernmental_Panel_on_Climate_Change | 0 | `divergence problem` | `The divergence problem affecting certain tree ring data.` / `The divergence problem affecting certain tree ring data.` / `The divergence problem affecting certain tree ring data.` | 44.4% | 0.0% | `[Document 3]` | 0.2486 |
| 2 | `57377c98c3c5551400e51efc` | Force | 0 | `Pauli principle` | `The principle is that for two identical fermions, the spatial variables must be antisymmetric if the spin function is symmetric, and vice versa for bosons.` *(>10w)* / `The principle is that for identical fermions, the spatial variables must be antisymmetric if the spin function is symmetric, and vice versa.` *(>10w)* / `The Pauli principle relating the space and the spin variables.` | 20.8% | 66.7% | `[Document 5]` | 0.2115 |
| 3 | `571154c72419e31400955587` | Steam_engine | 0 | `90%` | `About 90% of the world's electric production was by use of steam turbines in the 1990s.` *(>10w)* / `80%` / `About 90% of the world's electric production was by use of steam turbines in the 1990s.` *(>10w)* | 8.9% | 66.7% | `[Document 1]` | 0.4949 |
| 4 | `5733314e4776f4190066076e` | Warsaw | 0 | `at the right bank of the Vistula, by the eastern border of Warsaw.` | `at the right bank of the Vistula, by the eastern border` *(>10w)* / `at the right bank of the Vistula, by the eastern border` *(>10w)* / `at the right bank of the Vistula, by the eastern border` *(>10w)* | 88.9% | 66.7% | `[Document 5]` | 0.4690 |
| 5 | `572ff932a23a5019007fcbd6` | Islamism | 0 | `Islam.` | `Islamism is a controversial concept not just because it posits a political role for Islam but also because its supporters believe their views merely reflect Islam.` *(>10w)* / `the views merely reflect Islam` / `Islamism is a controversial concept not just because it posits a political role for Islam but also because its supporters believe their views merely reflect Islam.` *(>10w)* | 18.7% | 100.0% | `[Document 4]` | 0.3757 |
| 6 | `570d2417fed7b91900d45c41` | Victoria_(Australia) | 0 | `The Melbourne Cricket Ground.` | `The Melbourne Cricket Ground is the largest stadium in Australia.` / `The Melbourne Cricket Ground is the largest stadium in Australia.` / `The Melbourne Cricket Ground is the largest stadium in Australia.` | 54.5% | 0.0% | `[Document 5]` | 0.2984 |
| 7 | `57114667a58dae1900cd6d82` | Steam_engine | 0 | `Charles Porter` | `Charles Richard` / `Charles Richard` / `The most successful steam engine indicator was developed for Charles Porter by Charles Richard.` *(>10w)* | 42.2% | 0.0% | `[Document 2]` | 0.4944 |
| 8 | `5727fc37ff5b5019007d9a18` | Economic_inequality | 0 | `Reduced wages.` | `Reduces wages for low-skilled workers.` / `Reduced wages for low-skilled workers.` / `reduced wages for low-skilled workers` | 47.6% | 33.3% | `[Document 3]` | 0.4686 |
| 9 | `572fd6aa04bcaa1900d76da1` | Scottish_Parliament | 0 | `The Monarch` | `the Monarch on the proposal of the Presiding Officer` / `The Monarch, on the proposal of the Presiding Officer.` / `The Monarch, on the proposal of the Presiding Officer.` | 28.6% | 100.0% | `[Document 5]` | 0.2693 |
| 10 | `571ccc00dd7acb1400e4c15d` | Oxygen | 1 | `Photosynthesis` | `The oxygen cycle.` / `The oxygen cycle.` / `The oxygen cycle, driven by photosynthesis, respiration, and decay, is responsible for the planet's oxygen content.` *(>10w)* | 4.4% | 100.0% | `[Document 3]` | 0.5109 |
| 11 | `57275411dd62a815002e9b30` | Construction | 0 | `The owner` | `The owner produces a list of requirements for a project, giving an overall view of the project's goals.` *(>10w)* / `The owner produces a list of requirements for a project, giving an overall view of the project's goals.` *(>10w)* / `The owner produces a list of requirements for a project, giving an overall view of the project's goals.` *(>10w)* | 14.3% | 0.0% | `[Document 1]` | 0.3016 |
| 12 | `571cac5d5efbb31900334dd4` | Oxygen | 0 | `Earth` | `the Sun` / `the Sun` / `the Sun` | 0.0% | 33.3% | `[Document 7]` | 0.3637 |
| 13 | `57265700dd62a815002e8212` | Black_Death | 0 | `1720` | `Europe's last major epidemic occurred in 1720 in Marseille.` / `Europe's last major epidemic occurred in 1720 in Marseille.` / `Europe's last major epidemic occurred in 1720 in Marseille.` | 50.0% | 0.0% | `[Document 8]` | 0.5018 |
| 14 | `57300580b2c2fd1400568751` | Rhine | 0 | `11–13th century AD` | `in the 11–13th century AD.` / `in the 11–13th century AD.` / `in the 11–13th century AD.` | 85.7% | 66.7% | `[Document 5]` | 0.5335 |
| 15 | `57287ee3ff5b5019007da276` | Yuan_dynasty | 0 | `Income from the harvests of their Chinese tenants.` | `Their income from the harvests of their Chinese tenants eaten up by costs of equipping and dispatching men for their tours of duty.` *(>10w)* / `from the harvests of their Chinese tenants eaten up by costs of equipping and dispatching men for their tours of duty.` *(>10w)* / `from the harvests of their Chinese tenants` | 61.7% | 33.3% | `[Document 5]` | 0.3949 |
| 16 | `5726f0e35951b619008f82fb` | Pharmacy | 0 | `Legalize importation of medications from Canada and other countries.` | `legalization of medication importation from Canada and other countries` / `legalization of importation of medications from Canada and other countries` / `legalization of medication importation from Canada and other countries` | 79.9% | 33.3% | `[Document 8]` | 0.3977 |
| 17 | `57264cc6dd62a815002e80e8` | Black_Death | 0 | `Justinian plague` | `The plague that is thought to have spread the same way is the Justinian plague.` *(>10w)* / `Y. pestis` / `The bubonic plague.` | 26.9% | 33.3% | `[Document 3]` | 0.5876 |
| 18 | `572847ff3acd2414000df86a` | University_of_Chicago | 0 | `The university's off-campus rental policies.` | `protest over the university's off-campus rental policies` / `protest over the university's off-campus rental policies` / `protest over the university's off-campus rental policies` | 80.0% | 33.3% | `[Document 5]` | 0.2907 |
| 19 | `571c96095efbb31900334dbf` | Oxygen | 0 | `Seawater` | `At 20 °C` / `at 20 °C` / `At 20 °C` | 0.0% | 66.7% | `[Document 2]` | 0.3989 |
| 20 | `57281c594b864d19001644a6` | Civil_disobedience | 0 | `violence` | `non-violence` / `non-violence` / `non-violence` | 0.0% | 0.0% | `[Document 6]` | 0.2685 |

---

## Detailed Item-by-Item Inspection (Ranks 1–20)

### Rank 1: `572944e03f37b319004781e5` — *Intergovernmental_Panel_on_Climate_Change* (Article 26)

- **Question:** What problem did some tree ring data have?
- **Gold Answers:** `divergence`, `divergence problem`
- **Seed 0 Context Layout:** Gold at `[Document 3]` (gold cosine=0.5428, mean hard-negative cosine=0.2486)
- **Failure Mechanism Note:** Top-similarity hard negative distractor in seed 0 is `[Document 4]` (cosine=0.3503)

| Condition | Prediction (`extracted_answer`) | Strict Valid (`<=10w`) | EM | Token F1 |
|---|---|:---:|---:|---:|
| `closed_book` | `Potential inaccuracies due to environmental factors.` | YES | 0 | — |
| `oracle (n=0)` | `divergence problem` | YES | 1 | 1.00 |
| `hard_negative n=8 (seed 0)` | `The divergence problem affecting certain tree ring data.` | YES | 0 | 0.44 |
| `hard_negative n=8 (seed 1)` | `The divergence problem affecting certain tree ring data.` | YES | 0 | 0.44 |
| `hard_negative n=8 (seed 2)` | `The divergence problem affecting certain tree ring data.` | YES | 0 | 0.44 |
| `random_length_matched n=8 (seed 0)` | `The divergence problem affecting certain tree ring data.` | YES | 0 | — |
| `random_length_matched n=8 (seed 1)` | `The divergence problem affecting certain tree ring data.` | YES | 0 | — |
| `random_length_matched n=8 (seed 2)` | `The divergence problem affecting certain tree ring data.` | YES | 0 | — |

**Gold Passage (`[Document 3]`, paragraph `[26, 16]`, cosine=0.5428):**
> The IPCC Fourth Assessment Report (AR4) published in 2007 featured a graph showing 12 proxy based temperature reconstructions, including the three highlighted in the 2001 Third Assessment Report (TAR); Mann, Bradley & Hughes 1999 as before, Jones et al. 1998 and Briffa 2000 had both been calibrated by newer studies. In addition, analysis of the Medieval Warm Period cited reconstructions by Crowley & Lowery 2000 (as cited in the TAR) and Osborn & Briffa 2006. Ten of these 14 reconstructions covered 1,000 years or longer. Most reconstructions shared some data series, particularly tree ring data, but newer reconstructions used additional data and covered a wider area, using a variety of statistical methods. The section discussed the divergence problem affecting certain tree ring data.

**Key Hard-Negative Distractor (`[Document 4]`, paragraph `[10, 18]`, cosine=0.3503):**
> To accurately map the Amazon's biomass and subsequent carbon related emissions, the classification of tree growth stages within different parts of the forest is crucial. In 2006 Tatiana Kuplich organized the trees of the Amazon into four categories: (1) mature forest, (2) regenerating forest [less than three years], (3) regenerating forest [between three and five years of regrowth], and (4) regenerating forest [eleven to eighteen years of continued development]. The researcher used a combination of Synthetic aperture radar (SAR) and Thematic Mapper (TM) to accurately place the different portions of the Amazon into one of the four classifications.

### Rank 2: `57377c98c3c5551400e51efc` — *Force* (Article 34)

- **Question:** What is the principle about relating spin and space variables?
- **Gold Answers:** `Pauli`, `Pauli principle`
- **Seed 0 Context Layout:** Gold at `[Document 5]` (gold cosine=0.5066, mean hard-negative cosine=0.2115)
- **Failure Mechanism Note:** Verbose `>10-word` generation (25 words); highest-similarity hard negative in seed 0 is `[Document 6]` (cosine=0.2906)

| Condition | Prediction (`extracted_answer`) | Strict Valid (`<=10w`) | EM | Token F1 |
|---|---|:---:|---:|---:|
| `closed_book` | `Spin-statistics theorem.` | YES | 0 | — |
| `oracle (n=0)` | `Pauli principle` | YES | 1 | 1.00 |
| `hard_negative n=8 (seed 0)` | `The principle is that for two identical fermions, the spatial variables must be antisymmetric if the spin function is symmetric, and vice versa for bosons.` | NO | 0 | 0.08 |
| `hard_negative n=8 (seed 1)` | `The principle is that for identical fermions, the spatial variables must be antisymmetric if the spin function is symmetric, and vice versa.` | NO | 0 | 0.10 |
| `hard_negative n=8 (seed 2)` | `The Pauli principle relating the space and the spin variables.` | YES | 0 | 0.44 |
| `random_length_matched n=8 (seed 0)` | `The Pauli principle relating the space and the spin variables.` | YES | 0 | — |
| `random_length_matched n=8 (seed 1)` | `Pauli principle` | YES | 1 | — |
| `random_length_matched n=8 (seed 2)` | `Pauli principle` | YES | 1 | — |

**Gold Passage (`[Document 5]`, paragraph `[34, 19]`, cosine=0.5066):**
> However, already in quantum mechanics there is one "caveat", namely the particles acting onto each other do not only possess the spatial variable, but also a discrete intrinsic angular momentum-like variable called the "spin", and there is the Pauli principle relating the space and the spin variables. Depending on the value of the spin, identical particles split into two different classes, fermions and bosons. If two identical fermions (e.g. electrons) have a symmetric spin function (e.g. parallel spins) the spatial variables must be antisymmetric (i.e. they exclude each other from their places much as if there was a repulsive force), and vice versa, i.e. for antiparallel spins the position variables must be symmetric (i.e. the apparent force must be attractive). Thus in the case of two fermions there is a strictly negative correlation between spatial and spin variables, whereas for two bosons (e.g. quanta of electromagnetic waves, photons) the correlation is strictly positive.

**Key Hard-Negative Distractor (`[Document 6]`, paragraph `[34, 13]`, cosine=0.2906):**
> As well as being added, forces can also be resolved into independent components at right angles to each other. A horizontal force pointing northeast can therefore be split into two forces, one pointing north, and one pointing east. Summing these component forces using vector addition yields the original force. Resolving force vectors into components of a set of basis vectors is often a more mathematically clean way to describe forces than using magnitudes and directions. This is because, for orthogonal components, the components of the vector sum are uniquely determined by the scalar addition of the components of the individual vectors. Orthogonal components are independent of each other because forces acting at ninety degrees to each other have no effect on the magnitude or direction of the other. Choosing a set of orthogonal basis vectors is often done by considering what set of basis vectors will make the mathematics most convenient. Choosing a basis vector that is in the same direction as one of the forces is desirable, since that force would then have only one non-zero component. Orthogonal force vectors can be three-dimensional with the third component being at right-angles to the other two.

### Rank 3: `571154c72419e31400955587` — *Steam_engine* (Article 6)

- **Question:** What percentage of electricity was made by steam turbine in the 1990s?
- **Gold Answers:** `90`, `90%`
- **Seed 0 Context Layout:** Gold at `[Document 1]` (gold cosine=0.6120, mean hard-negative cosine=0.4949)
- **Failure Mechanism Note:** Hard negative `[Document 4]` (cosine=0.4514) shares 54% token overlap with seed-0 output `About 90% of the world's electric production was by use of steam turbines in the 1990s.` (>10 words verbose span)

| Condition | Prediction (`extracted_answer`) | Strict Valid (`<=10w`) | EM | Token F1 |
|---|---|:---:|---:|---:|
| `closed_book` | `No reliable global percentage is available for the 1990s as steam turbines were not the primary electricity source globally during that period.` | NO | 0 | — |
| `oracle (n=0)` | `90%` | YES | 1 | 1.00 |
| `hard_negative n=8 (seed 0)` | `About 90% of the world's electric production was by use of steam turbines in the 1990s.` | NO | 0 | 0.13 |
| `hard_negative n=8 (seed 1)` | `80%` | YES | 0 | 0.00 |
| `hard_negative n=8 (seed 2)` | `About 90% of the world's electric production was by use of steam turbines in the 1990s.` | NO | 0 | 0.13 |
| `random_length_matched n=8 (seed 0)` | `About 90% of the world's electric production was by use of steam turbines in the 1990s.` | NO | 0 | — |
| `random_length_matched n=8 (seed 1)` | `90%` | YES | 1 | — |
| `random_length_matched n=8 (seed 2)` | `90%` | YES | 1 | — |

**Gold Passage (`[Document 1]`, paragraph `[6, 22]`, cosine=0.6120):**
> The main use for steam turbines is in electricity generation (in the 1990s about 90% of the world's electric production was by use of steam turbines) however the recent widespread application of large gas turbine units and typical combined cycle power plants has resulted in reduction of this percentage to the 80% regime for steam turbines. In electricity production, the high speed of turbine rotation matches well with the speed of modern electric generators, which are typically direct connected to their driving turbines. In marine service, (pioneered on the Turbinia), steam turbines with reduction gearing (although the Turbinia has direct turbines to propellers with no reduction gearbox) dominated large ship propulsion throughout the late 20th century, being more efficient (and requiring far less maintenance) than reciprocating steam engines. In recent decades, reciprocating Diesel engines, and gas turbines, have almost entirely supplanted steam propulsion for marine applications.

**Key Hard-Negative Distractor (`[Document 4]`, paragraph `[6, 29]`, cosine=0.4514):**
> Where CHP is not used, steam turbines in power stations use surface condensers as a cold sink. The condensers are cooled by water flow from oceans, rivers, lakes, and often by cooling towers which evaporate water to provide cooling energy removal. The resulting condensed hot water output from the condenser is then put back into the boiler via a pump. A dry type cooling tower is similar to an automobile radiator and is used in locations where water is costly. Evaporative (wet) cooling towers use the rejected heat to evaporate water; this water is kept separate from the condensate, which circulates in a closed system and returns to the boiler. Such towers often have visible plumes due to the evaporated water condensing into droplets carried up by the warm air. Evaporative cooling towers need less water flow than "once-through" cooling by river or lake water; a 700 megawatt coal-fired power plant may use about 3600 cubic metres of make-up water every hour for evaporative cooling, but would need about twenty times as much if cooled by river water.[citation needed]

### Rank 4: `5733314e4776f4190066076e` — *Warsaw* (Article 32)

- **Question:** Where is the lowest point of Warsaw located?
- **Gold Answers:** `at the right bank of the Vistula`, `at the right bank of the Vistula, by the eastern border of Warsaw`, `by the eastern border`
- **Seed 0 Context Layout:** Gold at `[Document 5]` (gold cosine=0.6940, mean hard-negative cosine=0.4690)
- **Failure Mechanism Note:** Verbose `>10-word` generation (11 words); highest-similarity hard negative in seed 0 is `[Document 9]` (cosine=0.6651)

| Condition | Prediction (`extracted_answer`) | Strict Valid (`<=10w`) | EM | Token F1 |
|---|---|:---:|---:|---:|
| `closed_book` | `Vistula River near the city center.` | YES | 0 | — |
| `oracle (n=0)` | `at the right bank of the Vistula, by the eastern border of Warsaw.` | NO | 1 | 1.00 |
| `hard_negative n=8 (seed 0)` | `at the right bank of the Vistula, by the eastern border` | NO | 0 | 0.89 |
| `hard_negative n=8 (seed 1)` | `at the right bank of the Vistula, by the eastern border` | NO | 0 | 0.89 |
| `hard_negative n=8 (seed 2)` | `at the right bank of the Vistula, by the eastern border` | NO | 0 | 0.89 |
| `random_length_matched n=8 (seed 0)` | `at the right bank of the Vistula, by the eastern border of Warsaw.` | NO | 1 | — |
| `random_length_matched n=8 (seed 1)` | `at the right bank of the Vistula, by the eastern border` | NO | 0 | — |
| `random_length_matched n=8 (seed 2)` | `at the right bank of the Vistula, by the eastern border of Warsaw.` | NO | 1 | — |

**Gold Passage (`[Document 5]`, paragraph `[32, 13]`, cosine=0.6940):**
> Warsaw lies in east-central Poland about 300 km (190 mi) from the Carpathian Mountains and about 260 km (160 mi) from the Baltic Sea, 523 km (325 mi) east of Berlin, Germany. The city straddles the Vistula River. It is located in the heartland of the Masovian Plain, and its average elevation is 100 metres (330 ft) above sea level. The highest point on the left side of the city lies at a height of 115.7 metres (379.6 ft) ("Redutowa" bus depot, district of Wola), on the right side – 122.1 metres (400.6 ft) ("Groszówka" estate, district of Wesoła, by the eastern border). The lowest point lies at a height 75.6 metres (248.0 ft) (at the right bank of the Vistula, by the eastern border of Warsaw). There are some hills (mostly artificial) located within the confines of the city – e.g. Warsaw Uprising Hill (121 metres (397.0 ft)), Szczęśliwice hill (138 metres (452.8 ft) – the highest point of Warsaw in general).

**Key Hard-Negative Distractor (`[Document 9]`, paragraph `[32, 14]`, cosine=0.6651):**
> Warsaw is located on two main geomorphologic formations: the plain moraine plateau and the Vistula Valley with its asymmetrical pattern of different terraces. The Vistula River is the specific axis of Warsaw, which divides the city into two parts, left and right. The left one is situated both on the moraine plateau (10 to 25 m (32.8 to 82.0 ft) above Vistula level) and on the Vistula terraces (max. 6.5 m (21.3 ft) above Vistula level). The significant element of the relief, in this part of Warsaw, is the edge of moraine plateau called Warsaw Escarpment. It is 20 to 25 m (65.6 to 82.0 ft) high in the Old Town and Central district and about 10 m (32.8 ft) in the north and south of Warsaw. It goes through the city and plays an important role as a landmark.

### Rank 5: `572ff932a23a5019007fcbd6` — *Islamism* (Article 30)

- **Question:** What do supporters of Islamism believe their views reflect?
- **Gold Answers:** `Islam`
- **Seed 0 Context Layout:** Gold at `[Document 4]` (gold cosine=0.6525, mean hard-negative cosine=0.3757)
- **Failure Mechanism Note:** Verbose `>10-word` generation (26 words); highest-similarity hard negative in seed 0 is `[Document 7]` (cosine=0.4342)

| Condition | Prediction (`extracted_answer`) | Strict Valid (`<=10w`) | EM | Token F1 |
|---|---|:---:|---:|---:|
| `closed_book` | `A reflection of Islamic principles and values.` | YES | 0 | — |
| `oracle (n=0)` | `Islam.` | YES | 1 | 1.00 |
| `hard_negative n=8 (seed 0)` | `Islamism is a controversial concept not just because it posits a political role for Islam but also because its supporters believe their views merely reflect Islam.` | NO | 0 | 0.08 |
| `hard_negative n=8 (seed 1)` | `the views merely reflect Islam` | YES | 0 | 0.40 |
| `hard_negative n=8 (seed 2)` | `Islamism is a controversial concept not just because it posits a political role for Islam but also because its supporters believe their views merely reflect Islam.` | NO | 0 | 0.08 |
| `random_length_matched n=8 (seed 0)` | `Islam.` | YES | 1 | — |
| `random_length_matched n=8 (seed 1)` | `Islam.` | YES | 1 | — |
| `random_length_matched n=8 (seed 2)` | `Islam.` | YES | 1 | — |

**Gold Passage (`[Document 4]`, paragraph `[30, 3]`, cosine=0.6525):**
> Islamism is a controversial concept not just because it posits a political role for Islam but also because its supporters believe their views merely reflect Islam, while the contrary idea that Islam is, or can be, apolitical is an error. Scholars and observers who do not believe that Islam is merely a political ideology include Fred Halliday, John Esposito and Muslim intellectuals like Javed Ahmad Ghamidi. Hayri Abaza argues the failure to distinguish between Islam and Islamism leads many in the West to support illiberal Islamic regimes, to the detriment of progressive moderates who seek to separate religion from politics.

**Key Hard-Negative Distractor (`[Document 7]`, paragraph `[30, 8]`, cosine=0.4342):**
> Islamist movements such as the Muslim Brotherhood, "are well known for providing shelters, educational assistance, free or low cost medical clinics, housing assistance to students from out of town, student advisory groups, facilitation of inexpensive mass marriage ceremonies to avoid prohibitively costly dowry demands, legal assistance, sports facilities, and women's groups." All this compares very favourably against incompetent, inefficient, or neglectful governments whose commitment to social justice is limited to rhetoric.

### Rank 6: `570d2417fed7b91900d45c41` — *Victoria_(Australia)* (Article 4)

- **Question:** What is the largest stadium in Australia?
- **Gold Answers:** `Melbourne Cricket Ground`, `The Melbourne Cricket Ground`
- **Seed 0 Context Layout:** Gold at `[Document 5]` (gold cosine=0.5658, mean hard-negative cosine=0.2984)
- **Failure Mechanism Note:** Hard negative `[Document 7]` (cosine=0.3553) shares 62% token overlap with seed-0 output `The Melbourne Cricket Ground is the largest stadium in Australia.`

| Condition | Prediction (`extracted_answer`) | Strict Valid (`<=10w`) | EM | Token F1 |
|---|---|:---:|---:|---:|
| `closed_book` | `MCG (Melbourne Cricket Ground)` | YES | 0 | — |
| `oracle (n=0)` | `The Melbourne Cricket Ground.` | YES | 1 | 1.00 |
| `hard_negative n=8 (seed 0)` | `The Melbourne Cricket Ground is the largest stadium in Australia.` | YES | 0 | 0.55 |
| `hard_negative n=8 (seed 1)` | `The Melbourne Cricket Ground is the largest stadium in Australia.` | YES | 0 | 0.55 |
| `hard_negative n=8 (seed 2)` | `The Melbourne Cricket Ground is the largest stadium in Australia.` | YES | 0 | 0.55 |
| `random_length_matched n=8 (seed 0)` | `The Melbourne Cricket Ground is the largest stadium in Australia.` | YES | 0 | — |
| `random_length_matched n=8 (seed 1)` | `The Melbourne Cricket Ground is the largest stadium in Australia.` | YES | 0 | — |
| `random_length_matched n=8 (seed 2)` | `The Melbourne Cricket Ground is the largest stadium in Australia.` | YES | 0 | — |

**Gold Passage (`[Document 5]`, paragraph `[4, 0]`, cosine=0.5658):**
> The economy of Victoria is highly diversified: service sectors including financial and property services, health, education, wholesale, retail, hospitality and manufacturing constitute the majority of employment. Victoria's total gross state product (GSP) is ranked second in Australia, although Victoria is ranked fourth in terms of GSP per capita because of its limited mining activity. Culturally, Melbourne is home to a number of museums, art galleries and theatres and is also described as the "sporting capital of Australia". The Melbourne Cricket Ground is the largest stadium in Australia, and the host of the 1956 Summer Olympics and the 2006 Commonwealth Games. The ground is also considered the "spiritual home" of Australian cricket and Australian rules football, and hosts the grand final of the Australian Football League (AFL) each year, usually drawing crowds of over 95,000 people. Victoria includes eight public universities, with the oldest, the University of Melbourne, having been founded in 1853.

**Key Hard-Negative Distractor (`[Document 7]`, paragraph `[4, 5]`, cosine=0.3553):**
> Victoria (abbreviated as Vic) is a state in the south-east of Australia. Victoria is Australia's most densely populated state and its second-most populous state overall. Most of its population is concentrated in the area surrounding Port Phillip Bay, which includes the metropolitan area of its capital and largest city, Melbourne, which is Australia's second-largest city. Geographically the smallest state on the Australian mainland, Victoria is bordered by Bass Strait and Tasmania to the south,[note 1] New South Wales to the north, the Tasman Sea to the east, and South Australia to the west.

### Rank 7: `57114667a58dae1900cd6d82` — *Steam_engine* (Article 6)

- **Question:** What company developed the most successful steam engine indicator?
- **Gold Answers:** `Charles Porter`
- **Seed 0 Context Layout:** Gold at `[Document 2]` (gold cosine=0.7743, mean hard-negative cosine=0.4944)
- **Failure Mechanism Note:** Top-similarity hard negative distractor in seed 0 is `[Document 1]` (cosine=0.5474)

| Condition | Prediction (`extracted_answer`) | Strict Valid (`<=10w`) | EM | Token F1 |
|---|---|:---:|---:|---:|
| `closed_book` | `Elliott Brothers` | YES | 0 | — |
| `oracle (n=0)` | `Charles Porter` | YES | 1 | 1.00 |
| `hard_negative n=8 (seed 0)` | `Charles Richard` | YES | 0 | 0.50 |
| `hard_negative n=8 (seed 1)` | `Charles Richard` | YES | 0 | 0.50 |
| `hard_negative n=8 (seed 2)` | `The most successful steam engine indicator was developed for Charles Porter by Charles Richard.` | NO | 0 | 0.27 |
| `random_length_matched n=8 (seed 0)` | `Charles Richard` | YES | 0 | — |
| `random_length_matched n=8 (seed 1)` | `Charles Richard` | YES | 0 | — |
| `random_length_matched n=8 (seed 2)` | `Charles Richard` | YES | 0 | — |

**Gold Passage (`[Document 2]`, paragraph `[6, 12]`, cosine=0.7743):**
> The most useful instrument for analyzing the performance of steam engines is the steam engine indicator. Early versions were in use by 1851, but the most successful indicator was developed for the high speed engine inventor and manufacturer Charles Porter by Charles Richard and exhibited at London Exhibition in 1862. The steam engine indicator traces on paper the pressure in the cylinder throughout the cycle, which can be used to spot various problems and calculate developed horsepower. It was routinely used by engineers, mechanics and insurance inspectors. The engine indicator can also be used on internal combustion engines. See image of indicator diagram below (in Types of motor units section).

**Key Hard-Negative Distractor (`[Document 1]`, paragraph `[6, 33]`, cosine=0.5474):**
> Using boiling water to produce mechanical motion goes back over 2000 years, but early devices were not practical. The Spanish inventor Jerónimo de Ayanz y Beaumont obtained the first patent for a steam engine in 1606. In 1698 Thomas Savery patented a steam pump that used steam in direct contact with the water being pumped. Savery's steam pump used condensing steam to create a vacuum and draw water into a chamber, and then applied pressurized steam to further pump the water. Thomas Newcomen's atmospheric engine was the first commercial true steam engine using a piston, and was used in 1712 for pumping in a mine.

### Rank 8: `5727fc37ff5b5019007d9a18` — *Economic_inequality* (Article 22)

- **Question:** What effect does trade with poorer countries have on the workers in richer countries?
- **Gold Answers:** `reduced wages`
- **Seed 0 Context Layout:** Gold at `[Document 3]` (gold cosine=0.6632, mean hard-negative cosine=0.4686)
- **Failure Mechanism Note:** Hard negative `[Document 4]` (cosine=0.4431) shares 60% token overlap with seed-0 output `Reduces wages for low-skilled workers.`

| Condition | Prediction (`extracted_answer`) | Strict Valid (`<=10w`) | EM | Token F1 |
|---|---|:---:|---:|---:|
| `closed_book` | `Potential wage suppression and increased competition.` | YES | 0 | — |
| `oracle (n=0)` | `Reduced wages.` | YES | 1 | 1.00 |
| `hard_negative n=8 (seed 0)` | `Reduces wages for low-skilled workers.` | YES | 0 | 0.29 |
| `hard_negative n=8 (seed 1)` | `Reduced wages for low-skilled workers.` | YES | 0 | 0.57 |
| `hard_negative n=8 (seed 2)` | `reduced wages for low-skilled workers` | YES | 0 | 0.57 |
| `random_length_matched n=8 (seed 0)` | `The low-skilled workers in the rich countries may see reduced wages as a result of the competition.` | NO | 0 | — |
| `random_length_matched n=8 (seed 1)` | `reduced wages` | YES | 1 | — |
| `random_length_matched n=8 (seed 2)` | `reduced wages for low-skilled workers` | YES | 0 | — |

**Gold Passage (`[Document 3]`, paragraph `[22, 13]`, cosine=0.6632):**
> Trade liberalization may shift economic inequality from a global to a domestic scale. When rich countries trade with poor countries, the low-skilled workers in the rich countries may see reduced wages as a result of the competition, while low-skilled workers in the poor countries may see increased wages. Trade economist Paul Krugman estimates that trade liberalisation has had a measurable effect on the rising inequality in the United States. He attributes this trend to increased trade with poor countries and the fragmentation of the means of production, resulting in low skilled jobs becoming more tradeable. However, he concedes that the effect of trade on inequality in America is minor when compared to other causes, such as technological innovation, a view shared by other experts. Empirical economists Max Roser and Jesus Crespo-Cuaresma find support in the data that international trade is increasing income inequality. They empirically confirm the predictions of the Stolper–Samuelson theorem regarding the effects of international trade on the distribution of incomes. Lawrence Katz estimates that trade has only accounted for 5-15% of rising income inequality. Robert Lawrence argues that technological innovation and automation has meant that low-skilled jobs have been replaced by machine labor in wealthier nations, and that wealthier countries no longer have significant numbers of low-skilled manufacturing workers that could be affected by competition from poor countries.

**Key Hard-Negative Distractor (`[Document 4]`, paragraph `[22, 5]`, cosine=0.4431):**
> A job where there are many workers willing to work a large amount of time (high supply) competing for a job that few require (low demand) will result in a low wage for that job. This is because competition between workers drives down the wage. An example of this would be jobs such as dish-washing or customer service. Competition amongst workers tends to drive down wages due to the expendable nature of the worker in relation to his or her particular job. A job where there are few able or willing workers (low supply), but a large need for the positions (high demand), will result in high wages for that job. This is because competition between employers for employees will drive up the wage. Examples of this would include jobs that require highly developed skills, rare abilities, or a high level of risk. Competition amongst employers tends to drive up wages due to the nature of the job, since there is a relative shortage of workers for the particular position. Professional and labor organizations may limit the supply of workers which results in higher demand and greater incomes for members. Members may also receive higher wages through collective bargaining, political influence, or corruption.

### Rank 9: `572fd6aa04bcaa1900d76da1` — *Scottish_Parliament* (Article 29)

- **Question:** Who may change the date by up to a month, on the proposal of the PO?
- **Gold Answers:** `the Monarch`, `Monarch`
- **Seed 0 Context Layout:** Gold at `[Document 5]` (gold cosine=0.2811, mean hard-negative cosine=0.2693)
- **Failure Mechanism Note:** Hard negative `[Document 6]` (cosine=0.2857) shares 67% token overlap with seed-0 output `the Monarch on the proposal of the Presiding Officer`

| Condition | Prediction (`extracted_answer`) | Strict Valid (`<=10w`) | EM | Token F1 |
|---|---|:---:|---:|---:|
| `closed_book` | `The PMO` | YES | 0 | — |
| `oracle (n=0)` | `The Monarch` | YES | 1 | 1.00 |
| `hard_negative n=8 (seed 0)` | `the Monarch on the proposal of the Presiding Officer` | YES | 0 | 0.29 |
| `hard_negative n=8 (seed 1)` | `The Monarch, on the proposal of the Presiding Officer.` | YES | 0 | 0.29 |
| `hard_negative n=8 (seed 2)` | `The Monarch, on the proposal of the Presiding Officer.` | YES | 0 | 0.29 |
| `random_length_matched n=8 (seed 0)` | `The Monarch` | YES | 1 | — |
| `random_length_matched n=8 (seed 1)` | `The Monarch` | YES | 1 | — |
| `random_length_matched n=8 (seed 2)` | `The Monarch` | YES | 1 | — |

**Gold Passage (`[Document 5]`, paragraph `[29, 30]`, cosine=0.2811):**
> Under the Scotland Act 1998, ordinary general elections for the Scottish Parliament are held on the first Thursday in May every four years (1999, 2003, 2007 and so on). The date of the poll may be varied by up to one month either way by the Monarch on the proposal of the Presiding Officer. If the Parliament itself resolves that it should be dissolved (with at least two-thirds of the Members voting in favour), or if the Parliament fails to nominate one of its members to be First Minister within 28 days of a General Election or of the position becoming vacant, the Presiding Officer proposes a date for an extraordinary general election and the Parliament is dissolved by the Queen by royal proclamation. Extraordinary general elections are in addition to ordinary general elections, unless held less than six months before the due date of an ordinary general election, in which case they supplant it. The following ordinary election reverts to the first Thursday in May, a multiple of four years after 1999 (i.e., 5 May 2011, 7 May 2015, etc.).

**Key Hard-Negative Distractor (`[Document 6]`, paragraph `[29, 13]`, cosine=0.2857):**
> The first item of business on Wednesdays is usually Time for Reflection, at which a speaker addresses members for up to four minutes, sharing a perspective on issues of faith. This contrasts with the formal style of "Prayers", which is the first item of business in meetings of the House of Commons. Speakers are drawn from across Scotland and are chosen to represent the balance of religious beliefs according to the Scottish census. Invitations to address Parliament in this manner are determined by the Presiding Officer on the advice of the parliamentary bureau. Faith groups can make direct representations to the Presiding Officer to nominate speakers.

### Rank 10: `571ccc00dd7acb1400e4c15d` — *Oxygen* (Article 7)

- **Question:** What process is responsible for the planet's oxygen content?
- **Gold Answers:** `photosynthesis`
- **Seed 0 Context Layout:** Gold at `[Document 3]` (gold cosine=0.6873, mean hard-negative cosine=0.5109)
- **Failure Mechanism Note:** Hard negative `[Document 1]` (cosine=0.5352) shares 50% token overlap with seed-0 output `The oxygen cycle.`

| Condition | Prediction (`extracted_answer`) | Strict Valid (`<=10w`) | EM | Token F1 |
|---|---|:---:|---:|---:|
| `closed_book` | `Photosynthesis` | YES | 1 | — |
| `oracle (n=0)` | `Photosynthesis` | YES | 1 | 1.00 |
| `hard_negative n=8 (seed 0)` | `The oxygen cycle.` | YES | 0 | 0.00 |
| `hard_negative n=8 (seed 1)` | `The oxygen cycle.` | YES | 0 | 0.00 |
| `hard_negative n=8 (seed 2)` | `The oxygen cycle, driven by photosynthesis, respiration, and decay, is responsible for the planet's oxygen content.` | NO | 0 | 0.13 |
| `random_length_matched n=8 (seed 0)` | `photosynthesis` | YES | 1 | — |
| `random_length_matched n=8 (seed 1)` | `photosynthesis` | YES | 1 | — |
| `random_length_matched n=8 (seed 2)` | `photosynthesis` | YES | 1 | — |

**Gold Passage (`[Document 3]`, paragraph `[7, 29]`, cosine=0.6873):**
> The unusually high concentration of oxygen gas on Earth is the result of the oxygen cycle. This biogeochemical cycle describes the movement of oxygen within and between its three main reservoirs on Earth: the atmosphere, the biosphere, and the lithosphere. The main driving factor of the oxygen cycle is photosynthesis, which is responsible for modern Earth's atmosphere. Photosynthesis releases oxygen into the atmosphere, while respiration and decay remove it from the atmosphere. In the present equilibrium, production and consumption occur at the same rate of roughly 1/2000th of the entire atmospheric oxygen per year.

**Key Hard-Negative Distractor (`[Document 1]`, paragraph `[7, 39]`, cosine=0.5352):**
> The element is found in almost all biomolecules that are important to (or generated by) life. Only a few common complex biomolecules, such as squalene and the carotenes, contain no oxygen. Of the organic compounds with biological relevance, carbohydrates contain the largest proportion by mass of oxygen. All fats, fatty acids, amino acids, and proteins contain oxygen (due to the presence of carbonyl groups in these acids and their ester residues). Oxygen also occurs in phosphate (PO3−
4) groups in the biologically important energy-carrying molecules ATP and ADP, in the backbone and the purines (except adenine) and pyrimidines of RNA and DNA, and in bones as calcium phosphate and hydroxylapatite.

### Rank 11: `57275411dd62a815002e9b30` — *Construction* (Article 18)

- **Question:** Who produces a list of requirements for a project, giving an overall view of the project's goals?
- **Gold Answers:** `The owner`
- **Seed 0 Context Layout:** Gold at `[Document 1]` (gold cosine=0.5047, mean hard-negative cosine=0.3016)
- **Failure Mechanism Note:** Verbose `>10-word` generation (18 words); highest-similarity hard negative in seed 0 is `[Document 5]` (cosine=0.3761)

| Condition | Prediction (`extracted_answer`) | Strict Valid (`<=10w`) | EM | Token F1 |
|---|---|:---:|---:|---:|
| `closed_book` | `Project sponsor` | YES | 0 | — |
| `oracle (n=0)` | `The owner` | YES | 1 | 1.00 |
| `hard_negative n=8 (seed 0)` | `The owner produces a list of requirements for a project, giving an overall view of the project's goals.` | NO | 0 | 0.14 |
| `hard_negative n=8 (seed 1)` | `The owner produces a list of requirements for a project, giving an overall view of the project's goals.` | NO | 0 | 0.14 |
| `hard_negative n=8 (seed 2)` | `The owner produces a list of requirements for a project, giving an overall view of the project's goals.` | NO | 0 | 0.14 |
| `random_length_matched n=8 (seed 0)` | `The owner produces a list of requirements for a project, giving an overall view of the project's goals.` | NO | 0 | — |
| `random_length_matched n=8 (seed 1)` | `The owner produces a list of requirements for a project, giving an overall view of the project's goals.` | NO | 0 | — |
| `random_length_matched n=8 (seed 2)` | `The owner produces a list of requirements for a project, giving an overall view of the project's goals.` | NO | 0 | — |

**Gold Passage (`[Document 1]`, paragraph `[18, 17]`, cosine=0.5047):**
> The owner produces a list of requirements for a project, giving an overall view of the project's goals. Several D&B contractors present different ideas about how to accomplish these goals. The owner selects the ideas he or she likes best and hires the appropriate contractor. Often, it is not just one contractor, but a consortium of several contractors working together. Once these have been hired, they begin building the first phase of the project. As they build phase 1, they design phase 2. This is in contrast to a design-bid-build contract, where the project is completely designed by the owner, then bid on, then completed.

**Key Hard-Negative Distractor (`[Document 5]`, paragraph `[18, 12]`, cosine=0.3761):**
> Mortgage bankers, accountants, and cost engineers are likely participants in creating an overall plan for the financial management of the building construction project. The presence of the mortgage banker is highly likely, even in relatively small projects since the owner's equity in the property is the most obvious source of funding for a building project. Accountants act to study the expected monetary flow over the life of the project and to monitor the payouts throughout the process. Cost engineers and estimators apply expertise to relate the work and materials involved to a proper valuation. Cost overruns with government projects have occurred when the contractor identified change orders or project changes that increased costs, which are not subject to competition from other firms as they have already been eliminated from consideration after the initial bid.

### Rank 12: `571cac5d5efbb31900334dd4` — *Oxygen* (Article 7)

- **Question:** Before the formation of which planet, did Sol lose oxygen 16?
- **Gold Answers:** `Earth`, `the Earth`
- **Seed 0 Context Layout:** Gold at `[Document 7]` (gold cosine=0.5742, mean hard-negative cosine=0.3637)
- **Failure Mechanism Note:** Top-similarity hard negative distractor in seed 0 is `[Document 9]` (cosine=0.4480)

| Condition | Prediction (`extracted_answer`) | Strict Valid (`<=10w`) | EM | Token F1 |
|---|---|:---:|---:|---:|
| `closed_book` | `Venus` | YES | 0 | — |
| `oracle (n=0)` | `Earth` | YES | 1 | 1.00 |
| `hard_negative n=8 (seed 0)` | `the Sun` | YES | 0 | 0.00 |
| `hard_negative n=8 (seed 1)` | `the Sun` | YES | 0 | 0.00 |
| `hard_negative n=8 (seed 2)` | `the Sun` | YES | 0 | 0.00 |
| `random_length_matched n=8 (seed 0)` | `the Sun` | YES | 0 | — |
| `random_length_matched n=8 (seed 1)` | `the Sun` | YES | 0 | — |
| `random_length_matched n=8 (seed 2)` | `the Earth` | YES | 1 | — |

**Gold Passage (`[Document 7]`, paragraph `[7, 20]`, cosine=0.5742):**
> Planetary geologists have measured different abundances of oxygen isotopes in samples from the Earth, the Moon, Mars, and meteorites, but were long unable to obtain reference values for the isotope ratios in the Sun, believed to be the same as those of the primordial solar nebula. Analysis of a silicon wafer exposed to the solar wind in space and returned by the crashed Genesis spacecraft has shown that the Sun has a higher proportion of oxygen-16 than does the Earth. The measurement implies that an unknown process depleted oxygen-16 from the Sun's disk of protoplanetary material prior to the coalescence of dust grains that formed the Earth.

**Key Hard-Negative Distractor (`[Document 9]`, paragraph `[7, 27]`, cosine=0.4480):**
> Free oxygen also occurs in solution in the world's water bodies. The increased solubility of O
2 at lower temperatures (see Physical properties) has important implications for ocean life, as polar oceans support a much higher density of life due to their higher oxygen content. Water polluted with plant nutrients such as nitrates or phosphates may stimulate growth of algae by a process called eutrophication and the decay of these organisms and other biomaterials may reduce amounts of O
2 in eutrophic water bodies. Scientists assess this aspect of water quality by measuring the water's biochemical oxygen demand, or the amount of O
2 needed to restore it to a normal concentration.

### Rank 13: `57265700dd62a815002e8212` — *Black_Death* (Article 14)

- **Question:** When was Europe's last major epidemic?
- **Gold Answers:** `1720 in Marseille.`, `1720`
- **Seed 0 Context Layout:** Gold at `[Document 8]` (gold cosine=0.5942, mean hard-negative cosine=0.5018)
- **Failure Mechanism Note:** Top-similarity hard negative distractor in seed 0 is `[Document 6]` (cosine=0.6500)

| Condition | Prediction (`extracted_answer`) | Strict Valid (`<=10w`) | EM | Token F1 |
|---|---|:---:|---:|---:|
| `closed_book` | `2020` | YES | 0 | — |
| `oracle (n=0)` | `1720` | YES | 1 | 1.00 |
| `hard_negative n=8 (seed 0)` | `Europe's last major epidemic occurred in 1720 in Marseille.` | YES | 0 | 0.50 |
| `hard_negative n=8 (seed 1)` | `Europe's last major epidemic occurred in 1720 in Marseille.` | YES | 0 | 0.50 |
| `hard_negative n=8 (seed 2)` | `Europe's last major epidemic occurred in 1720 in Marseille.` | YES | 0 | 0.50 |
| `random_length_matched n=8 (seed 0)` | `Europe's last major epidemic occurred in 1720 in Marseille.` | YES | 0 | — |
| `random_length_matched n=8 (seed 1)` | `Europe's last major epidemic occurred in 1720 in Marseille.` | YES | 0 | — |
| `random_length_matched n=8 (seed 2)` | `Europe's last major epidemic occurred in 1720 in Marseille.` | YES | 0 | — |

**Gold Passage (`[Document 8]`, paragraph `[14, 21]`, cosine=0.5942):**
> In the first half of the 17th century, a plague claimed some 1.7 million victims in Italy, or about 14% of the population. In 1656, the plague killed about half of Naples' 300,000 inhabitants. More than 1.25 million deaths resulted from the extreme incidence of plague in 17th-century Spain. The plague of 1649 probably reduced the population of Seville by half. In 1709–13, a plague epidemic that followed the Great Northern War (1700–21, Sweden v. Russia and allies) killed about 100,000 in Sweden, and 300,000 in Prussia. The plague killed two-thirds of the inhabitants of Helsinki, and claimed a third of Stockholm's population. Europe's last major epidemic occurred in 1720 in Marseille.

**Key Hard-Negative Distractor (`[Document 6]`, paragraph `[14, 18]`, cosine=0.6500):**
> The plague repeatedly returned to haunt Europe and the Mediterranean throughout the 14th to 17th centuries. According to Biraben, the plague was present somewhere in Europe in every year between 1346 and 1671. The Second Pandemic was particularly widespread in the following years: 1360–63; 1374; 1400; 1438–39; 1456–57; 1464–66; 1481–85; 1500–03; 1518–31; 1544–48; 1563–66; 1573–88; 1596–99; 1602–11; 1623–40; 1644–54; and 1664–67. Subsequent outbreaks, though severe, marked the retreat from most of Europe (18th century) and northern Africa (19th century). According to Geoffrey Parker, "France alone lost almost a million people to the plague in the epidemic of 1628–31."

### Rank 14: `57300580b2c2fd1400568751` — *Rhine* (Article 28)

- **Question:** When did embankment of the major Rhine distributaries take palce?
- **Gold Answers:** `11–13th century`, `11–13th century AD`
- **Seed 0 Context Layout:** Gold at `[Document 5]` (gold cosine=0.5511, mean hard-negative cosine=0.5335)
- **Failure Mechanism Note:** Hard negative `[Document 6]` (cosine=0.5547) shares 50% token overlap with seed-0 output `in the 11–13th century AD.`

| Condition | Prediction (`extracted_answer`) | Strict Valid (`<=10w`) | EM | Token F1 |
|---|---|:---:|---:|---:|
| `closed_book` | `During the Holocene epoch.` | YES | 0 | — |
| `oracle (n=0)` | `11–13th century AD` | YES | 1 | 1.00 |
| `hard_negative n=8 (seed 0)` | `in the 11–13th century AD.` | YES | 0 | 0.86 |
| `hard_negative n=8 (seed 1)` | `in the 11–13th century AD.` | YES | 0 | 0.86 |
| `hard_negative n=8 (seed 2)` | `in the 11–13th century AD.` | YES | 0 | 0.86 |
| `random_length_matched n=8 (seed 0)` | `in the 11–13th century AD.` | YES | 0 | — |
| `random_length_matched n=8 (seed 1)` | `11–13th century AD` | YES | 1 | — |
| `random_length_matched n=8 (seed 2)` | `11–13th century AD` | YES | 1 | — |

**Gold Passage (`[Document 5]`, paragraph `[28, 33]`, cosine=0.5511):**
> Since ~3000 yr BP (= years Before Present), human impact is seen in the delta. As a result of increasing land clearance (Bronze Age agriculture), in the upland areas (central Germany), the sediment load of the Rhine has strongly increased and delta growth has sped up. This caused increased flooding and sedimentation, ending peat formation in the delta. The shifting of river channels to new locations, on the floodplain (termed avulsion), was the main process distributing sediment across the subrecent delta. Over the past 6000 years, approximately 80 avulsions have occurred. Direct human impact in the delta started with peat mining, for salt and fuel, from Roman times onward. This was followed by embankment, of the major distributaries and damming of minor distributaries, which took place in the 11–13th century AD. Thereafter, canals were dug, bends were short cut and groynes were built, to prevent the river's channels from migrating or silting up.

**Key Hard-Negative Distractor (`[Document 6]`, paragraph `[28, 36]`, cosine=0.5547):**
> From the death of Augustus in AD 14 until after AD 70, Rome accepted as her Germanic frontier the water-boundary of the Rhine and upper Danube. Beyond these rivers she held only the fertile plain of Frankfurt, opposite the Roman border fortress of Moguntiacum (Mainz), the southernmost slopes of the Black Forest and a few scattered bridge-heads. The northern section of this frontier, where the Rhine is deep and broad, remained the Roman boundary until the empire fell. The southern part was different. The upper Rhine and upper Danube are easily crossed. The frontier which they form is inconveniently long, enclosing an acute-angled wedge of foreign territory between the modern Baden and Württemberg. The Germanic populations of these lands seem in Roman times to have been scanty, and Roman subjects from the modern Alsace-Lorraine had drifted across the river eastwards.

### Rank 15: `57287ee3ff5b5019007da276` — *Yuan_dynasty* (Article 24)

- **Question:** How were the Mongol garrison families earning money?
- **Gold Answers:** `income from the harvests of their Chinese tenants`, `harvests of their Chinese tenants`
- **Seed 0 Context Layout:** Gold at `[Document 5]` (gold cosine=0.6494, mean hard-negative cosine=0.3949)
- **Failure Mechanism Note:** Verbose `>10-word` generation (23 words); highest-similarity hard negative in seed 0 is `[Document 9]` (cosine=0.4561)

| Condition | Prediction (`extracted_answer`) | Strict Valid (`<=10w`) | EM | Token F1 |
|---|---|:---:|---:|---:|
| `closed_book` | `Through trade, agriculture, and manual labor.` | YES | 0 | — |
| `oracle (n=0)` | `Income from the harvests of their Chinese tenants.` | YES | 1 | 1.00 |
| `hard_negative n=8 (seed 0)` | `Their income from the harvests of their Chinese tenants eaten up by costs of equipping and dispatching men for their tours of duty.` | NO | 0 | 0.48 |
| `hard_negative n=8 (seed 1)` | `from the harvests of their Chinese tenants eaten up by costs of equipping and dispatching men for their tours of duty.` | NO | 0 | 0.44 |
| `hard_negative n=8 (seed 2)` | `from the harvests of their Chinese tenants` | YES | 0 | 0.92 |
| `random_length_matched n=8 (seed 0)` | `income from the harvests of their Chinese tenants eaten up by costs of equipping and dispatching men for their tours of duty.` | NO | 0 | — |
| `random_length_matched n=8 (seed 1)` | `income from the harvests of their Chinese tenants` | YES | 1 | — |
| `random_length_matched n=8 (seed 2)` | `from the harvests of their Chinese tenants` | YES | 0 | — |

**Gold Passage (`[Document 5]`, paragraph `[24, 30]`, cosine=0.6494):**
> The average Mongol garrison family of the Yuan dynasty seems to have lived a life of decaying rural leisure, with income from the harvests of their Chinese tenants eaten up by costs of equipping and dispatching men for their tours of duty. The Mongols practiced debt slavery, and by 1290 in all parts of the Mongol Empire commoners were selling their children into slavery. Seeing this as damaging to the Mongol nation, Kublai in 1291 forbade the sale abroad of Mongols. Kublai wished to persuade the Chinese that he was becoming increasingly sinicized while maintaining his Mongolian credentials with his own people. He set up a civilian administration to rule, built a capital within China, supported Chinese religions and culture, and devised suitable economic and political institutions for the court. But at the same time he never abandoned his Mongolian heritage.

**Key Hard-Negative Distractor (`[Document 9]`, paragraph `[24, 39]`, cosine=0.4561):**
> One of the more notable applications of printing technology was the chao, the paper money of the Yuan. Chao were made from the bark of mulberry trees. The Yuan government used woodblocks to print paper money, but switched to bronze plates in 1275. The Mongols experimented with establishing the Chinese-style paper monetary system in Mongol-controlled territories outside of China. The Yuan minister Bolad was sent to Iran, where he explained Yuan paper money to the Il-khanate court of Gaykhatu. The Il-khanate government issued paper money in 1294, but public distrust of the exotic new currency doomed the experiment.

### Rank 16: `5726f0e35951b619008f82fb` — *Pharmacy* (Article 16)

- **Question:** What is there a push for in the U.S. to reduce consumer drug costs?
- **Gold Answers:** `to legalize importation of medications from Canada and other countries`, `legalize importation of medications`, `legalize importation of medications from Canada and other countries`
- **Seed 0 Context Layout:** Gold at `[Document 8]` (gold cosine=0.5752, mean hard-negative cosine=0.3977)
- **Failure Mechanism Note:** Top-similarity hard negative distractor in seed 0 is `[Document 7]` (cosine=0.4948)

| Condition | Prediction (`extracted_answer`) | Strict Valid (`<=10w`) | EM | Token F1 |
|---|---|:---:|---:|---:|
| `closed_book` | `Medicare Part D coverage expansion` | YES | 0 | — |
| `oracle (n=0)` | `Legalize importation of medications from Canada and other countries.` | YES | 1 | 1.00 |
| `hard_negative n=8 (seed 0)` | `legalization of medication importation from Canada and other countries` | YES | 0 | 0.78 |
| `hard_negative n=8 (seed 1)` | `legalization of importation of medications from Canada and other countries` | YES | 0 | 0.84 |
| `hard_negative n=8 (seed 2)` | `legalization of medication importation from Canada and other countries` | YES | 0 | 0.78 |
| `random_length_matched n=8 (seed 0)` | `legalize importation of medications from Canada and other countries` | YES | 1 | — |
| `random_length_matched n=8 (seed 1)` | `legalization of importation of medications from Canada and other countries` | YES | 0 | — |
| `random_length_matched n=8 (seed 2)` | `legalization of importation of medications from Canada and other countries` | YES | 0 | — |

**Gold Passage (`[Document 8]`, paragraph `[16, 17]`, cosine=0.5752):**
> In the United States, there has been a push to legalize importation of medications from Canada and other countries, in order to reduce consumer costs. While in most cases importation of prescription medications violates Food and Drug Administration (FDA) regulations and federal laws, enforcement is generally targeted at international drug suppliers, rather than consumers. There is no known case of any U.S. citizens buying Canadian drugs for personal use with a prescription, who has ever been charged by authorities.

**Key Hard-Negative Distractor (`[Document 7]`, paragraph `[16, 20]`, cosine=0.4948):**
> In most jurisdictions (such as the United States), pharmacists are regulated separately from physicians. These jurisdictions also usually specify that only pharmacists may supply scheduled pharmaceuticals to the public, and that pharmacists cannot form business partnerships with physicians or give them "kickback" payments. However, the American Medical Association (AMA) Code of Ethics provides that physicians may dispense drugs within their office practices as long as there is no patient exploitation and patients have the right to a written prescription that can be filled elsewhere. 7 to 10 percent of American physicians practices reportedly dispense drugs on their own.

### Rank 17: `57264cc6dd62a815002e80e8` — *Black_Death* (Article 14)

- **Question:** What is another plague thought to have spread the same way?
- **Gold Answers:** `the Justinian plague that was prevalent in the Eastern Roman Empire from 541 to 700 CE.`, `Justinian plague`
- **Seed 0 Context Layout:** Gold at `[Document 3]` (gold cosine=0.5735, mean hard-negative cosine=0.5876)
- **Failure Mechanism Note:** Hard negative `[Document 7]` (cosine=0.6513) shares 70% token overlap with seed-0 output `The plague that is thought to have spread the same way is the Justinian plague.` (>10 words verbose span)

| Condition | Prediction (`extracted_answer`) | Strict Valid (`<=10w`) | EM | Token F1 |
|---|---|:---:|---:|---:|
| `closed_book` | `Smallpox` | YES | 0 | — |
| `oracle (n=0)` | `Justinian plague` | YES | 1 | 1.00 |
| `hard_negative n=8 (seed 0)` | `The plague that is thought to have spread the same way is the Justinian plague.` | NO | 0 | 0.31 |
| `hard_negative n=8 (seed 1)` | `Y. pestis` | YES | 0 | 0.00 |
| `hard_negative n=8 (seed 2)` | `The bubonic plague.` | YES | 0 | 0.50 |
| `random_length_matched n=8 (seed 0)` | `the bubonic plague` | YES | 0 | — |
| `random_length_matched n=8 (seed 1)` | `The bubonic plague.` | YES | 0 | — |
| `random_length_matched n=8 (seed 2)` | `The Justinian plague` | YES | 1 | — |

**Gold Passage (`[Document 3]`, paragraph `[14, 8]`, cosine=0.5735):**
> The historian Francis Aidan Gasquet wrote about the 'Great Pestilence' in 1893 and suggested that "it would appear to be some form of the ordinary Eastern or bubonic plague". He was able to adopt the epidemiology of the bubonic plague for the Black Death for the second edition in 1908, implicating rats and fleas in the process, and his interpretation was widely accepted for other ancient and medieval epidemics, such as the Justinian plague that was prevalent in the Eastern Roman Empire from 541 to 700 CE.

**Key Hard-Negative Distractor (`[Document 7]`, paragraph `[14, 1]`, cosine=0.6513):**
> The plague disease, caused by Yersinia pestis, is enzootic (commonly present) in populations of fleas carried by ground rodents, including marmots, in various areas including Central Asia, Kurdistan, Western Asia, Northern India and Uganda. Nestorian graves dating to 1338–39 near Lake Issyk Kul in Kyrgyzstan have inscriptions referring to plague and are thought by many epidemiologists to mark the outbreak of the epidemic, from which it could easily have spread to China and India. In October 2010, medical geneticists suggested that all three of the great waves of the plague originated in China. In China, the 13th century Mongol conquest caused a decline in farming and trading. However, economic recovery had been observed at the beginning of the 14th century. In the 1330s a large number of natural disasters and plagues led to widespread famine, starting in 1331, with a deadly plague arriving soon after. Epidemics that may have included plague killed an estimated 25 million Chinese and other Asians during the 15 years before it reached Constantinople in 1347.

### Rank 18: `572847ff3acd2414000df86a` — *University_of_Chicago* (Article 23)

- **Question:** What made the student decide to occupy the president's office in protest?
- **Gold Answers:** `the university's off-campus rental policies.`, `the university's off-campus rental policies`
- **Seed 0 Context Layout:** Gold at `[Document 5]` (gold cosine=0.4023, mean hard-negative cosine=0.2907)
- **Failure Mechanism Note:** Top-similarity hard negative distractor in seed 0 is `[Document 4]` (cosine=0.3275)

| Condition | Prediction (`extracted_answer`) | Strict Valid (`<=10w`) | EM | Token F1 |
|---|---|:---:|---:|---:|
| `closed_book` | `Disagreement with the university's policies.` | YES | 0 | — |
| `oracle (n=0)` | `The university's off-campus rental policies.` | YES | 1 | 1.00 |
| `hard_negative n=8 (seed 0)` | `protest over the university's off-campus rental policies` | YES | 0 | 0.80 |
| `hard_negative n=8 (seed 1)` | `protest over the university's off-campus rental policies` | YES | 0 | 0.80 |
| `hard_negative n=8 (seed 2)` | `protest over the university's off-campus rental policies` | YES | 0 | 0.80 |
| `random_length_matched n=8 (seed 0)` | `protest over the university's off-campus rental policies` | YES | 0 | — |
| `random_length_matched n=8 (seed 1)` | `protest over the university's off-campus rental policies` | YES | 0 | — |
| `random_length_matched n=8 (seed 2)` | `The university's off-campus rental policies.` | YES | 1 | — |

**Gold Passage (`[Document 5]`, paragraph `[23, 7]`, cosine=0.4023):**
> The university experienced its share of student unrest during the 1960s, beginning in 1962, when students occupied President George Beadle's office in a protest over the university's off-campus rental policies. After continued turmoil, a university committee in 1967 issued what became known as the Kalven Report. The report, a two-page statement of the university's policy in "social and political action," declared that "To perform its mission in the society, a university must sustain an extraordinary environment of freedom of inquiry and maintain an independence from political fashions, passions, and pressures." The report has since been used to justify decisions such as the university's refusal to divest from South Africa in the 1980s and Darfur in the late 2000s.

**Key Hard-Negative Distractor (`[Document 4]`, paragraph `[17, 21]`, cosine=0.3275):**
> Some civil disobedience defendants choose to make a defiant speech, or a speech explaining their actions, in allocution. In U.S. v. Burgos-Andujar, a defendant who was involved in a movement to stop military exercises by trespassing on U.S. Navy property argued to the court in allocution that "the ones who are violating the greater law are the members of the Navy". As a result, the judge increased her sentence from 40 to 60 days. This action was upheld because, according to the U.S. Court of Appeals for the First Circuit, her statement suggested a lack of remorse, an attempt to avoid responsibility for her actions, and even a likelihood of repeating her illegal actions. Some of the other allocution speeches given by the protesters complained about mistreatment from government officials.

### Rank 19: `571c96095efbb31900334dbf` — *Oxygen* (Article 7)

- **Question:** In what type of water does oxygen dissolve more slowly?
- **Gold Answers:** `seawater`, `sea water`
- **Seed 0 Context Layout:** Gold at `[Document 2]` (gold cosine=0.6299, mean hard-negative cosine=0.3989)
- **Failure Mechanism Note:** Hard negative `[Document 3]` (cosine=0.4161) shares 100% token overlap with seed-0 output `At 20 °C`

| Condition | Prediction (`extracted_answer`) | Strict Valid (`<=10w`) | EM | Token F1 |
|---|---|:---:|---:|---:|
| `closed_book` | `Warm water` | YES | 0 | — |
| `oracle (n=0)` | `Seawater` | YES | 1 | 1.00 |
| `hard_negative n=8 (seed 0)` | `At 20 °C` | YES | 0 | 0.00 |
| `hard_negative n=8 (seed 1)` | `at 20 °C` | YES | 0 | 0.00 |
| `hard_negative n=8 (seed 2)` | `At 20 °C` | YES | 0 | 0.00 |
| `random_length_matched n=8 (seed 0)` | `At 25 °C` | YES | 0 | — |
| `random_length_matched n=8 (seed 1)` | `seawater` | YES | 1 | — |
| `random_length_matched n=8 (seed 2)` | `seawater` | YES | 1 | — |

**Gold Passage (`[Document 2]`, paragraph `[7, 17]`, cosine=0.6299):**
> Oxygen is more soluble in water than nitrogen is. Water in equilibrium with air contains approximately 1 molecule of dissolved O
2 for every 2 molecules of N
2, compared to an atmospheric ratio of approximately 1:4. The solubility of oxygen in water is temperature-dependent, and about twice as much (14.6 mg·L−1) dissolves at 0 °C than at 20 °C (7.6 mg·L−1). At 25 °C and 1 standard atmosphere (101.3 kPa) of air, freshwater contains about 6.04 milliliters (mL) of oxygen per liter, whereas seawater contains about 4.95 mL per liter. At 5 °C the solubility increases to 9.0 mL (50% more than at 25 °C) per liter for water and 7.2 mL (45% more) per liter for sea water.

**Key Hard-Negative Distractor (`[Document 3]`, paragraph `[7, 37]`, cosine=0.4161):**
> Oxygen storage methods include high pressure oxygen tanks, cryogenics and chemical compounds. For reasons of economy, oxygen is often transported in bulk as a liquid in specially insulated tankers, since one liter of liquefied oxygen is equivalent to 840 liters of gaseous oxygen at atmospheric pressure and 20 °C (68 °F). Such tankers are used to refill bulk liquid oxygen storage containers, which stand outside hospitals and other institutions with a need for large volumes of pure oxygen gas. Liquid oxygen is passed through heat exchangers, which convert the cryogenic liquid into gas before it enters the building. Oxygen is also stored and shipped in smaller cylinders containing the compressed gas; a form that is useful in certain portable medical applications and oxy-fuel welding and cutting.

### Rank 20: `57281c594b864d19001644a6` — *Civil_disobedience* (Article 17)

- **Question:** Debates about civil disobedience include or exclude what major practice? 
- **Gold Answers:** `violence`, `non-violent`, `appeal to constitutional defects`, `civil disobedience`
- **Seed 0 Context Layout:** Gold at `[Document 6]` (gold cosine=0.6518, mean hard-negative cosine=0.2685)
- **Failure Mechanism Note:** Top-similarity hard negative distractor in seed 0 is `[Document 1]` (cosine=0.3687)

| Condition | Prediction (`extracted_answer`) | Strict Valid (`<=10w`) | EM | Token F1 |
|---|---|:---:|---:|---:|
| `closed_book` | `Nonviolent resistance` | YES | 0 | — |
| `oracle (n=0)` | `violence` | YES | 1 | 1.00 |
| `hard_negative n=8 (seed 0)` | `non-violence` | YES | 0 | 0.00 |
| `hard_negative n=8 (seed 1)` | `non-violence` | YES | 0 | 0.00 |
| `hard_negative n=8 (seed 2)` | `non-violence` | YES | 0 | 0.00 |
| `random_length_matched n=8 (seed 0)` | `non-violence` | YES | 0 | — |
| `random_length_matched n=8 (seed 1)` | `Debates about civil disobedience include or exclude the use of violence.` | NO | 0 | — |
| `random_length_matched n=8 (seed 2)` | `non-violence` | YES | 0 | — |

**Gold Passage (`[Document 6]`, paragraph `[17, 9]`, cosine=0.6518):**
> There have been debates as to whether civil disobedience must necessarily be non-violent. Black's Law Dictionary includes non-violence in its definition of civil disobedience. Christian Bay's encyclopedia article states that civil disobedience requires "carefully chosen and legitimate means," but holds that they do not have to be non-violent. It has been argued that, while both civil disobedience and civil rebellion are justified by appeal to constitutional defects, rebellion is much more destructive; therefore, the defects justifying rebellion must be much more serious than those justifying disobedience, and if one cannot justify civil rebellion, then one cannot justify a civil disobedients' use of force and violence and refusal to submit to arrest. Civil disobedients' refraining from violence is also said to help preserve society's tolerance of civil disobedience.

**Key Hard-Negative Distractor (`[Document 1]`, paragraph `[30, 8]`, cosine=0.3687):**
> Islamist movements such as the Muslim Brotherhood, "are well known for providing shelters, educational assistance, free or low cost medical clinics, housing assistance to students from out of town, student advisory groups, facilitation of inexpensive mass marriage ceremonies to avoid prohibitively costly dowry demands, legal assistance, sports facilities, and women's groups." All this compares very favourably against incompetent, inefficient, or neglectful governments whose commitment to social justice is limited to rhetoric.

