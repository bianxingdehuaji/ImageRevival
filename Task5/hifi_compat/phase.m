function out=phase(x)
% The two calls in the batch fork pass scalar complex Fourier peaks.
assert(isscalar(x)); out=angle(x);
end
