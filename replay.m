% Regenerate the plotted dots of Figures 4, 7 and 11 of Agarwal, Yogarayan & Sayeed, "FluEvoFormer: A
% Structure-Guided Generative Foundation Model for Prospective Influenza Antigenic Evolution and Vaccine
% Strain Selection", Viruses 18(8), 843 (2026), https://doi.org/10.3390/v18080843, from the Mersenne
% Twister stream seeded with 42 (rng(42); randn / rand).  Runs in MATLAB and in GNU Octave.
%
% Each figure is one program that starts with rng(42); the recipes are the same as in replay.py.
% MATLAB: rng(42) with MATLAB's own randn and rand.  Octave's randn is a different algorithm, so there the
% same Mersenne Twister state (mt19937_seed42_state.txt: 624 words, then a position line) feeds octave_rng.m,
% a re-implementation of MATLAB's ziggurat randn and of rand (two 32-bit words per double).
% Published values: the dot positions read from the article PDF (the CSV next to this script), compared in
% axis units with a tolerance of 0.01 pt (TOL below); skipw(k) discards k 32-bit words.

if exist('OCTAVE_VERSION', 'builtin')       % Octave: MATLAB's generator rebuilt in octave_rng.m
  start = @(s) octave_rng('start', s);  rn = @(n) octave_rng('randn', n);
  ru = @(n) octave_rng('rand', n);      skipw = @(k) octave_rng('skip', k);
else                                      % MATLAB: its own generator
  start = @(s) rng(s);  rn = @(n) randn(n, 1);  ru = @(n) rand(n, 1);  skipw = @(k) rand(k / 2, 1);
end

% ---------------------------------------------------------------- published values
csvfile = 'Viruses-2026-PMC13517461-10.3390--v18080843-influenza-antigenicity-scatter-dots.csv';
P = dlmread(csvfile, ',', 1, 4);          % dot, draw_order, x_pt, y_pt, x_value, y_value
if size(P, 1) ~= 5672, error('expected 5672 dots'); end
px = P(:, 5); py = P(:, 6);
% row ranges of the CSV (same order as extract_figure_points.py writes them)
r_h1 = 1:900; r_h3 = 901:1850; r_left = 1851:3191; r_mid = 3192:4532;
r_or = 4533:4622; r_ye = 4623:4742; r_re = 4743:4812;
r_hist = 4813:5232; r_gen = 5233:5492; r_obs = 5493:5672;
ok = 0; total = 0;
report = @(name, pub, gen, tol) fprintf('%s: %d of %d within tolerance (largest |diff| %.2e)\n', name, ...
                                        sum(abs(pub(:) - gen(:)) <= tol), numel(pub), max(abs(pub(:) - gen(:))));
count = @(pub, gen, tol) sum(abs(pub(:) - gen(:)) <= tol);

% ---------------------------------------------------------------- Figure 4
start(42);
tolx = 0.01 / 20.386;
cfg = {900, 0.9098, [-0.4677 0.7844 0.5622], r_h1, 'Figure 4 A/H1N1';
       950, 0.9478, [-0.4736 0.7738 0.6230], r_h3, 'Figure 4 A/H3N2'};
for i = 1:2
  n = cfg{i, 1}; sd = cfg{i, 2}; c = cfg{i, 3}; rows = cfg{i, 4};
  z1 = rn(n); z2 = rn(n);
  obs = -2.1 + sd * z1; pred = c(1) + c(2) * obs + c(3) * z2;
  x = min(max(obs, -4.8), 0.15); y = min(max(pred, -4.9), 0.25);
  report([cfg{i, 5} ' x'], px(rows), x, tolx); report([cfg{i, 5} ' y'], py(rows), y, tolx);
  ok = ok + count(px(rows), x, tolx) + count(py(rows), y, tolx); total = total + 2 * numel(rows);
end

% ---------------------------------------------------------------- Figure 7
start(42);
taxa = [430 + 180 * rn(360); 850 + 210 * rn(430); 1280 + 190 * rn(390); 600 + 430 * ru(180)];
ptime = [0.0148 + 0.001 * rn(360); 0.0152 + 0.0011 * rn(430); 0.0154 + 0.0012 * rn(390); 0.012 + 0.0038 * ru(180)];
keep = taxa >= 0 & taxa <= 1650;
for rows = {r_left, r_mid}
  rows = rows{1};
  report('Figure 7 left/middle panel x', px(rows), ptime(keep), 0.01 / 4765.8);
  report('Figure 7 left/middle panel y', py(rows), taxa(keep), 0.01 / 0.073605);
  ok = ok + count(px(rows), ptime(keep), 0.01 / 4765.8) + count(py(rows), taxa(keep), 0.01 / 0.073605);
  total = total + 2 * numel(rows);
end
skipw(10402);                              % 10,402 words (15958 - 5556) feed nothing that was matched
cfg = {90, [2019.5 0.18], [0.72 0.075], r_or, 'Figure 7 right panel orange';
       120, [2019.8 0.22], [0.40 0.07], r_ye, 'Figure 7 right panel yellow';
       70, [2019.7 0.20], [0.12 0.045], r_re, 'Figure 7 right panel red'};
for i = 1:3
  n = cfg{i, 1}; a = cfg{i, 2}; b = cfg{i, 3}; rows = cfg{i, 4};
  x = a(1) + a(2) * rn(n);
  y = (b(1) + b(2) * rn(n)) / 0.95;
  report([cfg{i, 5} ' x'], px(rows), x, 0.01 / 15.398); report([cfg{i, 5} ' y'], py(rows), y, 0.01 / 121.448 * 0.95);
  ok = ok + count(px(rows), x, 0.01 / 15.398) + count(py(rows), y, 0.01 / 121.448 * 0.95); total = total + 2 * numel(rows);
end

% ---------------------------------------------------------------- Figure 11
start(42);
rn(4962);
centres = [-2.0 0.5; -0.7 1.6; 0.8 0.2; 1.8 1.4];
grp = {105, 0.0, 0.0, 0.36, r_hist, 'Figure 11 historical observed';
       65, 0.32, 0.06, 0.39, r_gen, 'Figure 11 generated future-like';
       45, 0.47, 0.10, 0.33, r_obs, 'Figure 11 observed future'};
X = cell(1, 3); Y = cell(1, 3);
for c = 1:4
  for g = 1:3
    n = grp{g, 1};
    X{g} = [X{g}; centres(c, 1) + grp{g, 2} + grp{g, 4} * rn(n)];
    Y{g} = [Y{g}; centres(c, 2) + grp{g, 3} + grp{g, 4} * rn(n)];
  end
end
for g = 1:3
  tol = 0.01 / 23.8135;
  report([grp{g, 6} ' x'], px(grp{g, 5}), X{g}, tol); report([grp{g, 6} ' y'], py(grp{g, 5}), Y{g}, tol);
  ok = ok + count(px(grp{g, 5}), X{g}, tol) + count(py(grp{g, 5}), Y{g}, tol); total = total + 2 * numel(grp{g, 5});
end

fprintf('\n%d of %d plotted dot coordinates (Figures 4, 7 and 11) within 0.01 pt of rng(42) randn/rand draws\n', ok, total);
if ok ~= total, exit(1); end
