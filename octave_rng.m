function out = octave_rng(cmd, arg)
% MATLAB's rng(42), randn and rand rebuilt for GNU Octave (whose own randn is a different algorithm).
% The Mersenne Twister state of seed 42 is read from mt19937_seed42_state.txt (624 words, then a position
% line).  randn: Marsaglia-Tsang 256-layer ziggurat, two 32-bit words per attempt, 53-bit mantissa, as in
% MATLAB; rand: two 32-bit words per double.  Commands: 'start' (arg ignored), 'randn' (arg = n),
% 'rand' (arg = n), 'skip' (arg = number of 32-bit words), 'pos' (words used so far).
  persistent WORDS POS T
  out = [];
  switch cmd
    case 'start'
      st = load('mt19937_seed42_state.txt');
      WORDS = mt_words(uint64(st(1:624)), 40000); POS = 0; T = zig_tables();
    case 'skip'
      POS = POS + arg;
    case 'pos'
      out = POS;
    case 'rand'
      out = zeros(arg, 1);
      for j = 1:arg
        [out(j), POS] = u53(WORDS, POS);
      end
    case 'randn'
      out = zeros(arg, 1);
      w = T.w; k = T.k; f = T.f; R = T.R;
      for j = 1:arg
        while true
          a = double(WORDS(POS + 1)); b = double(WORDS(POS + 2)); POS = POS + 2;
          layer = mod(floor(b / 2^24) + 1, 256) + 1;
          q = (floor(a / 8) * 2^24 + mod(b, 2^24)) - 2^52;
          x = q * w(layer);
          if abs(q) < k(layer), break; end
          if layer == 1
            while true
              [u1, POS] = u53(WORDS, POS); [u2, POS] = u53(WORDS, POS);
              xx = -log(u1) / R; yy = -log(u2);
              if yy + yy >= xx * xx, break; end
            end
            if q > 0, x = R + xx; else, x = -(R + xx); end
            break
          end
          [u, POS] = u53(WORDS, POS);
          if f(layer) + u * (f(layer - 1) - f(layer)) < exp(-0.5 * x * x), break; end
        end
        out(j) = x;
      end
  end
end

function [u, pos] = u53(words, pos)
  a = floor(double(words(pos + 1)) / 32); b = floor(double(words(pos + 2)) / 64); pos = pos + 2;
  u = (a * 67108864 + b) / 9007199254740992;
end

function T = zig_tables()
  R = 3.6541528853610088; M = 2^52;
  v = R * exp(-R^2 / 2) + sqrt(pi / 2) * erfc(R / sqrt(2));
  w = zeros(1, 256); k = zeros(1, 256); f = zeros(1, 256);
  x1 = R; w(256) = x1 / M; f(256) = exp(-0.5 * x1 * x1);
  k(1) = floor(x1 * f(256) / v * M); w(1) = v / f(256) / M; f(1) = 1;
  for i = 255:-1:2
    x = sqrt(-2 * log(v / x1 + f(i + 1)));
    k(i + 1) = floor(x / x1 * M); w(i) = x / M; f(i) = exp(-0.5 * x * x);
    x1 = x;
  end
  k(2) = 0;
  T = struct('w', w, 'k', k, 'f', f, 'R', R);
end

function out = mt_words(mt, nwords)
  N = 624; Mo = 397; MASK = uint64(4294967295);
  out = zeros(nwords, 1); got = 0;
  while got < nwords
    for i = 1:N
      i1 = mod(i, N) + 1; im = mod(i + Mo - 1, N) + 1;
      y = bitor(bitand(mt(i), uint64(2147483648)), bitand(mt(i1), uint64(2147483647)));
      nxt = bitxor(mt(im), bitshift(y, -1));
      if bitand(y, uint64(1)), nxt = bitxor(nxt, uint64(2567483615)); end
      mt(i) = nxt;
    end
    for i = 1:N
      y = mt(i);
      y = bitxor(y, bitshift(y, -11));
      y = bitxor(y, bitand(bitand(bitshift(y, 7), MASK), uint64(2636928640)));
      y = bitxor(y, bitand(bitand(bitshift(y, 15), MASK), uint64(4022730752)));
      y = bitxor(y, bitshift(y, -18));
      got = got + 1;
      if got > nwords, break; end
      out(got) = double(y);
    end
  end
end
