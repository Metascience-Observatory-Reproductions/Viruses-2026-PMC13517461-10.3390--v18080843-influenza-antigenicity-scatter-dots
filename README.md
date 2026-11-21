# Reproducing data in "FluEvoFormer: A Structure-Guided Generative Foundation Model for Prospective Influenza Antigenic Evolution and Vaccine Strain Selection" with a random number generator

**Summary**

- The positions of 5,672 plotted dots in three figures of the article PDF (Figure 4, Figure 7, Figure 11; 11,344 x and y coordinates) equal the output of MATLAB's default Mersenne-Twister generator seeded with 42 (`rng(42)`, `randn`, `rand`), at a tolerance of 0.01 pt.
- Figure 4, the observed-versus-predicted scatter of held-out HI pairs: the observed values are `-2.1 + 0.9098 z` and `-2.1 + 0.9478 z` for 900 A/H1N1 and 950 A/H3N2 dots, held to [-4.8, 0.15]; the predicted values are a linear combination of the observed draw and the next block of draws. Figure 7 (taxa, pseudo-time, clade dates) and Figure 11 (embedding space) are consecutive blocks of the same kind.
- The paper presents Figure 4 as "the observed and FluEvoFormer-predicted HI-derived antigenicity" and does not say any of these points were simulated. Figure 11 includes a group the paper calls "generated future-like variants".
- Supporting observations: the same recipes seeded with 37 other seeds reproduce at most 3 dots of any block; the Pearson r computed from the Figure 4 dots (0.798, 0.749) matches the printed r (0.80, 0.75), but the printed MAE, RMSE and Spearman rho do not.

## Paper

Agarwal P, Yogarayan S, Sayeed MS. "FluEvoFormer: A Structure-Guided Generative Foundation Model for Prospective Influenza Antigenic Evolution and Vaccine Strain Selection". *Viruses* 2026, 18(8), 843. DOI: [10.3390/v18080843](https://doi.org/10.3390/v18080843). Europe PMC: [PMC13517461](https://europepmc.org/article/PMC/PMC13517461).

## Important

Findings discussed in this README file are presented for informational purposes only. Nothing shown or expressed is intended to be an accusation of misconduct against any party, nor should be used in place of an independent investigation by responsible authorities. We believe the material included here is accurate; however, this material has not been independently verified, audited, or tested. We cannot and do not guarantee that it is error-free. Everything here is based on publicly available information, which may be incomplete or in error. Additional information, such as raw data or clarification by the authors, could affect the information presented and any concerns expressed. So far as we know, none of the authors involved in the production of this material have any financial conflicts of interest with the research or researchers discussed.

## Dataset

The values are the centres of the small filled circles that the article PDF draws in three figures (vector graphics, open access, CC BY 4.0). `extract_figure_points.py` reads them in drawing order and converts them to axis units with the tick marks (`axes.csv`); `<name>.csv` lists all 5,672 dots.

- **Figure 4** (page 10), 900 + 950 dots. Caption: "Blue points and bars denote A/H1N1, whereas orange points and bars denote A/H3N2. The left and middle panels compare the observed and FluEvoFormer-predicted HI-derived antigenicity for the historical influenza A(H1N1) virus corpus and the influenza A(H3N2) virus corpus, respectively; the diagonal line represents the ideal agreement." Section 3.2: "Figure 4 shows that the predicted values followed the observed HI-derived antigenicity trend for both subtypes". Data Availability Statement: "HI antigenicity data were obtained from WHO Collaborating Centre reports, including the Worldwide Influenza Centre annual and interim reports from the Francis Crick Institute."
- **Figure 7** (page 13), 2 x 1,341 dots in the left and middle panels (Pseudo-time against Taxa, coloured by predicted HI value) and 280 dots in the right panel. Caption: "The left panel shows the predicted HI-derived antigenicity profile of the historical vaccine recommendation across the circulating-virus distribution." and "Only the predicted antigenicity and aggregate clade-level patterns are shown; no generated viral sequences are reported."
- **Figure 11** (page 17), 860 dots. Caption: "Embedding-space comparison of historical sequences, generated future-like variants, and observed future sequences." Section 3.9: "The generated pools were placed between historical and future observed distributions, which suggests that the diffusion module produced useful scenario-level variation without requiring the release of raw generated sequences."
- Section 2.6: "The models were implemented in Python (3.14.6) using PyTorch (2.13), scikit-learn (1.9.0), and XGBoost (3.3.0)". The paper does not mention MATLAB, a seed, or simulated points in these figures.

## Finding

Each figure is one program that starts with `rng(42)`. The generator is MATLAB's (`randn` is a ziggurat on the Mersenne Twister); the code below is MATLAB, complete as it stands (`octave --no-gui --quiet` also runs it, with Octave's own `randn`).

```matlab
% Figure 4 (page 10): observed (x) and predicted (y) HI-derived antigenicity, A/H1N1 then A/H3N2
rng(42);
n  = [900 950];  sd = [0.9098 0.9478];
c  = [-0.4677 0.7844 0.5622; -0.4736 0.7738 0.6230];     % intercept, slope on obs, weight of the second draw
for k = 1:2
  z1 = randn(n(k), 1);  z2 = randn(n(k), 1);
  obs  = -2.1 + sd(k) * z1;
  pred = c(k,1) + c(k,2) * obs + c(k,3) * z2;             % from the unclipped observed value
  fig4_x{k} = min(max(obs, -4.8), 0.15);                   % held to [-4.8, 0.15]
  fig4_y{k} = min(max(pred, -4.9), 0.25);                  % held to [-4.9, 0.25]
end

% Figure 7 (page 13), left and middle panels: Taxa (y) and Pseudo-time (x), four clusters each
rng(42);
taxa  = [430 + 180*randn(360,1); 850 + 210*randn(430,1); 1280 + 190*randn(390,1); 600 + 430*rand(180,1)];
ptime = [0.0148 + 0.001*randn(360,1); 0.0152 + 0.0011*randn(430,1); 0.0154 + 0.0012*randn(390,1); 0.012 + 0.0038*rand(180,1)];
keep  = taxa >= 0 & taxa <= 1650;                          % 1341 of 1360 draws are plotted
fig7_y = taxa(keep);  fig7_x = ptime(keep);
rand(5201, 1);                                             % 10,402 32-bit words: nothing matched in them
% Figure 7, right panel: Date (x) and density (y) of three groups, an x block then a y block each
spec = [90 2019.5 0.18 0.72 0.075; 120 2019.8 0.22 0.40 0.07; 70 2019.7 0.20 0.12 0.045];
for g = 1:3
  fig7r_x{g} = spec(g,2) + spec(g,3) * randn(spec(g,1), 1);
  fig7r_y{g} = spec(g,4) + spec(g,5) * randn(spec(g,1), 1);
end

% Figure 11 (page 17): embedding space; 4962 draws come first, then 4 centres x 3 groups
rng(42);
randn(4962, 1);
centre = [-2.0 0.5; -0.7 1.6; 0.8 0.2; 1.8 1.4];
grp = [105 0.00 0.00 0.36; 65 0.32 0.06 0.39; 45 0.47 0.10 0.33];   % n, x shift, y shift, sd
for g = 1:3, fig11_x{g} = []; fig11_y{g} = []; end
for k = 1:4
  for g = 1:3
    fig11_x{g} = [fig11_x{g}; centre(k,1) + grp(g,2) + grp(g,4) * randn(grp(g,1), 1)];
    fig11_y{g} = [fig11_y{g}; centre(k,2) + grp(g,3) + grp(g,4) * randn(grp(g,1), 1)];
  end
end
```

- **Figure 4.** `obs` is held to [-4.8, 0.15] and `pred` to [-4.9, 0.25] (4 + 7 and 2 + 10 observed values sit at the bounds). `pred` is computed from the unclipped `obs` and the second block of draws. The coefficients of `pred` (-0.4677, 0.7844, 0.5622; -0.4736, 0.7738, 0.6230) are not round: they are least-squares fits to the dots (all 1,850 predicted values then agree to 0.0004 axis units), while the means -2.1, the bounds and the stream positions are round.
- **Figure 7.** Taxa are `430 + 180 z`, `850 + 210 z`, `1280 + 190 z` (360, 430, 390 draws) and `600 + 430 u` (180 `rand`); Pseudo-time follows the same pattern with `0.0148 + 0.001 z`, `0.0152 + 0.0011 z`, `0.0154 + 0.0012 z`, `0.012 + 0.0038 u`. 19 of the 1,360 pairs lie outside Taxa [0, 1650] and are not plotted. The left and middle panels hold the same 1,341 dots. The right panel has no printed y scale: its y values are `a + b z` on a 0-0.95 axis (the 0.95 is inferred from the round constants it gives) and its x values are dates.
- **Figure 11.** After 4,962 unused `randn` draws: four centres (-2.0, 0.5), (-0.7, 1.6), (0.8, 0.2), (1.8, 1.4), each with 105 historical-observed dots (sd 0.36), 65 generated-future-like dots (centre shifted by +0.32, +0.06; sd 0.39) and 45 observed-future dots (shift +0.47, +0.10; sd 0.33); x block, then y block, for each group in turn.
- **Stream positions.** Figure 4: draws 0-3699 (obs 0-899, noise 900-1799, obs 1800-2749, noise 2750-3699). Figure 7: draws/words in `compare.csv`'s `*_array_index` columns; the right panel starts at word 15958. Figure 11: draws 4962-6681.

`python replay.py` regenerates every dot with NumPy only, compares it with `compare.csv`'s published values and ends with:

```
11344 of 11344 plotted dot coordinates (Figures 4, 7 and 11) within 0.01 pt of rng(42) randn/rand draws
```

`octave --no-gui --quiet replay.m` prints the same line. The tolerance is 0.01 pt (the largest deviation found is 0.0073 pt).

The automatically generated kit in "Generator details" below reports "0 of N" for most blocks because it compares PDF coordinates at the tolerance of a printed digit (a few units of 1e-6 pt); a dot position has no printed digits, and its resolution is about 0.001 pt. At 0.01 pt every block it lists is reproduced, together with the blocks it did not list (Figure 4 y axis, Figure 7 x axis and right panel, Figure 11 beyond the first blocks).

## Published vs generated values

First and last dot of each group, from `compare.csv` (axis units; Figure 7 left/middle: Pseudo-time and Taxa; Figure 7 right: date and fraction of panel height).

<table>
<tr><th>Figure, panel, group</th><th>dot</th><th colspan="2">x axis</th><th colspan="2">y axis</th></tr>
<tr><th></th><th></th><th>published</th><th>generated</th><th>published</th><th>generated</th></tr>
<tr><td>Figure 4, left panel, A/H1N1</td><td>1</td><td>-2.5897</td><td>-2.5897</td><td>-2.4231</td><td>-2.4230</td></tr>
<tr><td>Figure 4, left panel, A/H1N1</td><td>900</td><td>-2.4451</td><td>-2.4451</td><td>-2.6177</td><td>-2.6175</td></tr>
<tr><td>Figure 4, middle panel, A/H3N2</td><td>1</td><td>-2.4217</td><td>-2.4216</td><td>-3.6405</td><td>-3.6405</td></tr>
<tr><td>Figure 4, middle panel, A/H3N2</td><td>950</td><td>-4.1899</td><td>-4.1898</td><td>-3.4659</td><td>-3.4659</td></tr>
<tr><td>Figure 7, left panel</td><td>1</td><td>0.015809</td><td>0.015809</td><td>333.1</td><td>333.1</td></tr>
<tr><td>Figure 7, left panel</td><td>1341</td><td>0.012630</td><td>0.012630</td><td>656.3</td><td>656.3</td></tr>
<tr><td>Figure 7, middle panel</td><td>1</td><td>0.015809</td><td>0.015809</td><td>333.1</td><td>333.1</td></tr>
<tr><td>Figure 7, middle panel</td><td>1341</td><td>0.012630</td><td>0.012630</td><td>656.3</td><td>656.3</td></tr>
<tr><td>Figure 7, right panel, orange</td><td>1</td><td>2019.664</td><td>2019.664</td><td>0.7316</td><td>0.7316</td></tr>
<tr><td>Figure 7, right panel, orange</td><td>90</td><td>2019.480</td><td>2019.480</td><td>0.7435</td><td>0.7435</td></tr>
<tr><td>Figure 7, right panel, yellow</td><td>1</td><td>2019.775</td><td>2019.775</td><td>0.4233</td><td>0.4233</td></tr>
<tr><td>Figure 7, right panel, yellow</td><td>120</td><td>2019.333</td><td>2019.333</td><td>0.4214</td><td>0.4214</td></tr>
<tr><td>Figure 7, right panel, red</td><td>1</td><td>2019.674</td><td>2019.674</td><td>0.1481</td><td>0.1481</td></tr>
<tr><td>Figure 7, right panel, red</td><td>70</td><td>2019.747</td><td>2019.747</td><td>0.0733</td><td>0.0733</td></tr>
<tr><td>Figure 11, embedding space, historical-observed</td><td>1</td><td>-2.2440</td><td>-2.2440</td><td>0.3749</td><td>0.3749</td></tr>
<tr><td>Figure 11, embedding space, historical-observed</td><td>420</td><td>1.4740</td><td>1.4740</td><td>1.4012</td><td>1.4012</td></tr>
<tr><td>Figure 11, embedding space, generated-future-like</td><td>1</td><td>-1.9591</td><td>-1.9591</td><td>0.5863</td><td>0.5864</td></tr>
<tr><td>Figure 11, embedding space, generated-future-like</td><td>260</td><td>1.8867</td><td>1.8866</td><td>2.9808</td><td>2.9808</td></tr>
<tr><td>Figure 11, embedding space, observed-future</td><td>1</td><td>-1.7644</td><td>-1.7644</td><td>1.0861</td><td>1.0861</td></tr>
<tr><td>Figure 11, embedding space, observed-future</td><td>180</td><td>2.0359</td><td>2.0358</td><td>1.0725</td><td>1.0724</td></tr>
</table>

## Figure overlays

Red ring: published dot that the generator reproduces; black `+`: the generated value; grey ring: dot not reproduced (none were extracted that fail). 

![Figure 4: 1850 of 1850 dots reproduced](overlays/figure_4_overlay.png)

Figure 4 of Agarwal et al. 2026 (CC BY 4.0), with markers added.

![Figure 7: 2962 of 2962 dots reproduced](overlays/figure_7_overlay.png)

Figure 7 of Agarwal et al. 2026 (CC BY 4.0), with markers added.

![Figure 7 close-up of the left panel](overlays/figure_7_zoom_left_panel.png)

Figure 7 of Agarwal et al. 2026 (CC BY 4.0), with markers added.

![Figure 11: 860 of 860 dots reproduced](overlays/figure_11_overlay.png)

Figure 11 of Agarwal et al. 2026 (CC BY 4.0), with markers added.

## Supporting observations

`python checks.py` prints:

1. **Dots.** 1,850 (Figure 4), 2,962 (Figure 7) and 860 (Figure 11), in drawing order.
2. **Other seeds.** The same recipes seeded with 0-29, 41, 43, 123, 1234, 2024, 2025 and 2026 reproduce at most 3 of 900 (Figure 4 A/H1N1 x), 3 of 1,341 (Figure 7 left Taxa) and 1 of 420 (Figure 11 historical x); seed 42 reproduces all.
3. **Printed statistics.** Computed from the dots: A/H1N1 MAE 0.480, RMSE 0.597, r 0.798, rho 0.785 against the printed 0.389, 0.548, 0.80, 0.77; A/H3N2 0.536, 0.667, 0.749, 0.741 against 0.456, 0.631, 0.75, 0.72. Only r agrees.
4. **Figure 7 panels.** Left and middle panels have identical Taxa and Pseudo-time (largest difference 1e-6); only the colours differ.
5. **Figure 11 centres.** The group means per centre follow the recipe centres within sampling error.

## Not explained

- The colours of the Figure 7 dots ("Predicted HI value"): decoded roughly from the colour bar, but no stream window was identified. Words 5,556-15,957 (10,402) of the Figure 7 stream, and draws 0-4,961 before Figure 11, feed no matched dot.
- The non-round coefficients of the Figure 4 predicted values and the observed sd (0.9098, 0.9478), and why printed MAE, RMSE and rho differ from the dots' statistics.
- Not extracted: the bars of Figure 4, the heat map and bars of Figure 11, and the clade lines and ellipses of Figure 7.
- Whether these figures were drawn with placeholder or illustrative points, and why a MATLAB-equivalent stream appears in a paper that describes Python/PyTorch, is not stated in the paper.

## Open checks

- Compare the points with the held-out HI pairs themselves; the paper's Zenodo deposit lists only model weights, hyperparameters, a training-metric log and an evaluation summary.

## Status

- Found with `rngdetect` version 0.1.0 (PMC Open Access PDF screen, 2026-11-21).
- Reviewer verdict: *pending*.
- The authors and the journal have not been contacted.
- The repository documents a reproducible numerical match and does not establish how or why the values entered the paper.

## About this reproduction

This repository documents one paper. A short script reproduces values that the paper presents as data or results exactly from a standard random-number generator with a well-known seed. The scripts are self-contained (NumPy, and MATLAB/GNU Octave or R where the authors probably used that language), so you do not need to trust any detection tool: run them and compare the output with the published values.

The match was replayed independently and reviewed against the paper's text. The scripts and this write-up were prepared with AI assistance (Claude Sonnet 5.5); `replay.py` fails unless every cell it reports as reproduced equals the published value, and any published cell that does not reproduce is listed under "Not explained".

**Reading it.** A reproduced column shows that the published numbers equal a generator's output. It does not show how they got there. There can be innocent explanations, such as a placeholder table left in by mistake, a disclosed simulation we missed, or undisclosed anonymisation. The sections above state what the paper says about the values and what is still unexplained.

<!-- rngdetect-kit:start -->
## Generator details

Every block the `rngdetect` screen matched in this paper, with the call that regenerates it.
`rngdetect_replay_kit/` replays each block in a fresh session and checks it cell by cell against the
published values (`published_values.csv` gives each value's sheet and cell). The kit is
written automatically from the screen's fits and covers only those blocks; the sections above
cover the rest of the reproduction.

| block | where | Python (NumPy) | MATLAB / R | stream positions | values reproduced |
|---|---|---|---|---|---|
| F1B1 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13517461.1/PMC13517461.1.pdf [page 10], x 'p10-fam0' | `matlab:normal`, seed 42, value = `363.21457909734863 + 19.322453539572205 * draw` | — | 1800–2749 | 1 of 937 |
| F1B2 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13517461.1/PMC13517461.1.pdf [page 10], x 'p10-fam0' | `matlab:normal`, seed 42, value = `238.13050495487948 + 18.547335508084764 * draw` | — | 0–899 | 0 of 888 |
| F1B3 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13517461.1/PMC13517461.1.pdf [page 10], x 'p10-fam0' | `matlab:normal`, seed 42, value = `363.2146875801174 + 19.3224875515057 * draw` | — | 2361–2749 | 0 of 385 |
| F1B4 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13517461.1/PMC13517461.1.pdf [page 10], x 'p10-fam0' | `matlab:normal`, seed 42, value = `363.2145713468396 + 19.322444172068952 * draw` | — | 1800–2162 | 0 of 356 |
| F1B5 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13517461.1/PMC13517461.1.pdf [page 10], x 'p10-fam0' | `matlab:normal`, seed 42, value = `238.13051664884375 + 18.54729483519705 * draw` | — | 666–899 | 0 of 233 |
| F1B6 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13517461.1/PMC13517461.1.pdf [page 10], x 'p10-fam0' | `matlab:normal`, seed 42, value = `363.2145818768677 + 19.322540004588575 * draw` | — | 2164–2359 | 1 of 193 |
| F1B7 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13517461.1/PMC13517461.1.pdf [page 10], x 'p10-fam0' | `matlab:normal`, seed 42, value = `238.13049978846234 + 18.54736953807335 * draw` | — | 33–221 | 1 of 188 |
| F1B8 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13517461.1/PMC13517461.1.pdf [page 10], x 'p10-fam0' | `matlab:normal`, seed 42, value = `238.13049510055168 + 18.54736123875806 * draw` | — | 302–469 | 0 of 165 |
| F1B9 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13517461.1/PMC13517461.1.pdf [page 10], x 'p10-fam0' | `matlab:normal`, seed 42, value = `238.13046378154075 + 18.54726086865602 * draw` | — | 514–664 | 0 of 150 |
| F1B10 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13517461.1/PMC13517461.1.pdf [page 10], x 'p10-fam0' | `matlab:normal`, seed 42, value = `238.13036910022333 + 18.547161337937272 * draw` | — | 245–300 | 0 of 54 |
| F1B11 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13517461.1/PMC13517461.1.pdf [page 10], x 'p10-fam0' | `matlab:normal`, seed 42, value = `238.1304232512494 + 18.547249578516766 * draw` | — | 471–512 | 0 of 40 |
| F1B12 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13517461.1/PMC13517461.1.pdf [page 10], x 'p10-fam0' | `matlab:normal`, seed 42, value = `238.1304121629228 + 18.547120525026592 * draw` | — | 0–31 | 0 of 31 |
| F1B13 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13517461.1/PMC13517461.1.pdf [page 10], x 'p10-fam0' | `matlab:normal`, seed 42, value = `238.13069489538194 + 18.547251677553305 * draw` | — | 223–243 | 0 of 21 |
| F2B1 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13517461.1/PMC13517461.1.pdf [page 13], y 'p13-fam0' | `matlab:normal`, seed 42, value = `135.39471408183172 + -15.456943634850116 * draw` | — | 360–664 | 0 of 305 |
| F2B2 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13517461.1/PMC13517461.1.pdf [page 13], y 'p13-fam0' | `matlab:normal`, seed 42, value = `166.30861282934646 + -13.24886692609878 * draw` | — | 58–185 | 0 of 126 |
| F2B3 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13517461.1/PMC13517461.1.pdf [page 13], y 'p13-fam0' | `matlab:normal`, seed 42, value = `135.39498188704695 + -15.457170052822004 * draw` | — | 666–789 | 0 of 122 |
| F2B4 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13517461.1/PMC13517461.1.pdf [page 13], y 'p13-fam0' | `matlab:normal`, seed 42, value = `166.3084870703863 + -13.24872357699007 * draw` | — | 241–359 | 0 of 117 |
| F2B5 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13517461.1/PMC13517461.1.pdf [page 13], y 'p13-fam0' | `matlab:normal`, seed 42, value = `103.74484376794021 + -13.98485710948882 * draw` | — | 813–890 | 0 of 77 |
| F2B6 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13517461.1/PMC13517461.1.pdf [page 13], y 'p13-fam0' | `matlab:normal`, seed 42, value = `103.74474812494802 + -13.984838610162903 * draw` | — | 904–979 | 0 of 75 |
| F2B7 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13517461.1/PMC13517461.1.pdf [page 13], y 'p13-fam0' | `matlab:normal`, seed 42, value = `166.30849161263342 + -13.248880210053112 * draw` | — | 0–56 | 0 of 55 |
| F2B8 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13517461.1/PMC13517461.1.pdf [page 13], y 'p13-fam0' | `matlab:normal`, seed 42, value = `166.30856719174017 + -13.248755334335973 * draw` | — | 187–239 | 0 of 52 |
| F2B9 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13517461.1/PMC13517461.1.pdf [page 13], y 'p13-fam0' | `matlab:normal`, seed 42, value = `103.74491033136161 + -13.984955925266592 * draw` | — | 998–1029 | 0 of 32 |
| F2B10 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13517461.1/PMC13517461.1.pdf [page 13], y 'p13-fam1' | `matlab:normal`, seed 42, value = `146.8225562434918 + -8.949114374588243 * draw` | — | 8156–8166 | 0 of 9 |
| F3B1 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13517461.1/PMC13517461.1.pdf [page 13], y 'p13-fam0' | `np.random.seed(42)`, then `153.79583000074823 + -31.64988535317266 * np.random.random_sample(1388)` | `rng(42)`, then `153.79583000074823 + -31.64988535317266 * rand(1388, 1)` | 1208–1387 | 0 of 179 |
| F4B1 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13517461.1/PMC13517461.1.pdf [page 17], x 'p17-fam0' | `matlab:normal`, seed 42, value = `205.80193835945303 + 8.572570019960201 * draw` | — | 4962–5066 | 0 of 104 |
| F4B2 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13517461.1/PMC13517461.1.pdf [page 17], x 'p17-fam0' | `matlab:normal`, seed 42, value = `236.75874537769593 + 8.572618325358034 * draw` | — | 5392–5496 | 0 of 103 |
| F4B3 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13517461.1/PMC13517461.1.pdf [page 17], x 'p17-fam0' | `matlab:normal`, seed 42, value = `272.47799345337404 + 8.572627531417204 * draw` | — | 5822–5926 | 0 of 104 |
| F4B4 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13517461.1/PMC13517461.1.pdf [page 17], x 'p17-fam0' | `matlab:normal`, seed 42, value = `296.29063193925975 + 8.572538454444192 * draw` | — | 6252–6356 | 0 of 103 |
| F4B5 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13517461.1/PMC13517461.1.pdf [page 17], y 'p17-fam0' | `matlab:normal`, seed 42, value = `467.3851196706872 + -8.572702778191376 * draw` | — | 5067–5171 | 0 of 104 |
| F4B6 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13517461.1/PMC13517461.1.pdf [page 17], y 'p17-fam0' | `matlab:normal`, seed 42, value = `441.19108962387577 + -8.57262549791611 * draw` | — | 5497–5601 | 0 of 103 |
| F4B7 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13517461.1/PMC13517461.1.pdf [page 17], y 'p17-fam0' | `matlab:normal`, seed 42, value = `474.52895339642544 + -8.572499676993095 * draw` | — | 5927–6031 | 0 of 104 |
| F4B8 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13517461.1/PMC13517461.1.pdf [page 17], y 'p17-fam0' | `matlab:normal`, seed 42, value = `445.9535798995247 + -8.572656109586243 * draw` | — | 6357–6461 | 0 of 104 |
| F4B9 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13517461.1/PMC13517461.1.pdf [page 17], x 'p17-fam1' | `matlab:normal`, seed 42, value = `213.42214809679112 + 9.2870329309919 * draw` | — | 5172–5236 | 0 of 64 |
| F4B10 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13517461.1/PMC13517461.1.pdf [page 17], x 'p17-fam1' | `matlab:normal`, seed 42, value = `244.37878671725855 + 9.286910165951605 * draw` | — | 5602–5666 | 0 of 64 |
| F4B11 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13517461.1/PMC13517461.1.pdf [page 17], x 'p17-fam1' | `matlab:normal`, seed 42, value = `280.09806286596705 + 9.287039359035125 * draw` | — | 6032–6096 | 0 of 64 |
| F4B12 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13517461.1/PMC13517461.1.pdf [page 17], x 'p17-fam1' | `matlab:normal`, seed 42, value = `303.910823101282 + 9.28683804325277 * draw` | — | 6462–6526 | 0 of 65 |
| F4B13 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13517461.1/PMC13517461.1.pdf [page 17], y 'p17-fam1' | `matlab:normal`, seed 42, value = `465.95636378678034 + -9.286998440846999 * draw` | — | 5237–5301 | 0 of 63 |
| F4B14 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13517461.1/PMC13517461.1.pdf [page 17], y 'p17-fam1' | `matlab:normal`, seed 42, value = `439.7623208789323 + -9.286996807680957 * draw` | — | 5667–5731 | 0 of 64 |
| F4B15 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13517461.1/PMC13517461.1.pdf [page 17], y 'p17-fam1' | `matlab:normal`, seed 42, value = `473.1001937919917 + -9.287085405653173 * draw` | — | 6097–6161 | 0 of 63 |
| F4B16 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13517461.1/PMC13517461.1.pdf [page 17], y 'p17-fam1' | `matlab:normal`, seed 42, value = `444.5248234493778 + -9.28700845980419 * draw` | — | 6527–6591 | 0 of 64 |
| F4B17 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13517461.1/PMC13517461.1.pdf [page 17], x 'p17-fam2' | `matlab:normal`, seed 42, value = `216.9940867641484 + 7.858226112774368 * draw` | — | 5302–5346 | 0 of 43 |
| F4B18 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13517461.1/PMC13517461.1.pdf [page 17], x 'p17-fam2' | `matlab:normal`, seed 42, value = `247.9506420245239 + 7.8582095508255625 * draw` | — | 5732–5776 | 0 of 44 |
| F4B19 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13517461.1/PMC13517461.1.pdf [page 17], x 'p17-fam2' | `matlab:normal`, seed 42, value = `283.67000839814654 + 7.858300115882502 * draw` | — | 6162–6206 | 0 of 45 |
| F4B20 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13517461.1/PMC13517461.1.pdf [page 17], x 'p17-fam2' | `matlab:normal`, seed 42, value = `307.4827316208946 + 7.85823129079978 * draw` | — | 6592–6636 | 0 of 43 |
| F4B21 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13517461.1/PMC13517461.1.pdf [page 17], y 'p17-fam2' | `matlab:normal`, seed 42, value = `465.0038743993044 + -7.8582795814081425 * draw` | — | 5347–5391 | 0 of 43 |
| F4B22 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13517461.1/PMC13517461.1.pdf [page 17], y 'p17-fam2' | `matlab:normal`, seed 42, value = `438.8097457105381 + -7.858203036683467 * draw` | — | 5777–5821 | 0 of 44 |
| F4B23 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13517461.1/PMC13517461.1.pdf [page 17], y 'p17-fam2' | `matlab:normal`, seed 42, value = `472.14769379023477 + -7.858165804536862 * draw` | — | 6207–6251 | 0 of 44 |
| F4B24 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13517461.1/PMC13517461.1.pdf [page 17], y 'p17-fam2' | `matlab:normal`, seed 42, value = `443.57225681059924 + -7.858193375723169 * draw` | — | 6637–6681 | 0 of 45 |

- **Stream positions** are 0-based draws after seeding. A block starting at position *k* takes
  the values that follow the first *k* draws; the code draws through the block's last position
  and keeps the block's slice (see `replay.py`).
- **Consecutive blocks.** Blocks under one seed whose positions follow on from each other are
  consistent with one run of the generator drawing them in order.
- **Normal draws** count standard-normal values (NumPy's legacy polar method, generated in pairs).
- **MATLAB.** `rng(seed); rand` gives the same stream as NumPy's `RandomState(seed).random_sample`;
  `rng('default')` is seed 5489. `replay.m` runs in MATLAB and in GNU Octave (Octave loads the
  MT19937 state file).
<!-- rngdetect-kit:end -->

## Files

| file | contents |
|---|---|
| `replay.py` | regenerates every dot with NumPy, writes `compare.csv`, exits non-zero on a mismatch |
| `replay.m`, `octave_rng.m`, `mt19937_seed42_state.txt` | the same recipe in MATLAB / GNU Octave |
| `checks.py` | the supporting observations |
| `extract_figure_points.py` | reads the dots and axis ticks from `sources/10.3390--v18080843.pdf` (not committed) |
| `make_overlays.py`, `overlays/` | overlay figures |
| `Viruses-2026-PMC13517461-10.3390--v18080843-influenza-antigenicity-scatter-dots.csv`, `axes.csv` | the extracted dots and the ticks used to calibrate them |
| `compare.csv` | published, generated and difference for every coordinate |
| `rngdetect_replay_kit/` | the `rngdetect` replay kit: `published_values.csv` (each matched value with its sheet and cell), `replay.py`, `replay.m` (MATLAB/Octave), and the `compare.csv` they write |

## Run

```
pip install -r requirements.txt
python replay.py
python checks.py
python make_overlays.py
octave --no-gui --quiet replay.m
cd rngdetect_replay_kit && python replay.py && octave --no-gui --quiet replay.m
```

**Funding stated** (Funding). "This research received no external funding."
