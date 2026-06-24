function [dspx, dspz, cmap] = bst2dAbsXcorrCmap(rf, knlZ, knlX, schZ, schX, ensemb, lag)
%BST2DABSXCORRCMAP Two-dimensional complex-NCC speckle tracking.
%   [DSPX, DSPZ, CMAP] = BST2DABSXCORRCMAP(RF, KNLZ, KNLX, SCHZ,
%   SCHX, ENSEMB, LAG) tracks both lateral and axial displacement.
%
%   RF      : complex IQ data [numSmp, numLin, ensemb*numFrm]
%   KNLZ/X  : odd axial/lateral interrogation-window sizes
%   SCHZ/X  : axial/lateral integer search radii in pixels
%   ENSEMB  : number of frames in each independent ensemble
%   LAG     : frame lag
%
%   DSPX    : lateral displacement in pixels
%   DSPZ    : axial displacement in pixels (positive toward increasing row)
%   CMAP    : peak absolute zero-mean complex normalized correlation
%
%   Outputs have size [numSmp, numLin, ensemb-lag, numFrm], matching the
%   page convention of bstLat1d5AbsXcorrCmap.

validateInputs(rf, knlZ, knlX, schZ, schX, ensemb, lag);

inputSize = size(rf);
numSmp = inputSize(1);
numLin = inputSize(2);
numPages = prod(inputSize(3:end));
numFrm = numPages / ensemb;
numPairs = ensemb - lag;
rf = reshape(rf, numSmp, numLin, numPages);

outSize = [numSmp, numLin, numPairs, numFrm];
dspx = NaN(outSize);
dspz = NaN(outSize);
cmap = NaN(outSize);

halfZ = floor(knlZ / 2);
halfX = floor(knlX / 2);
validRows = (1 + halfZ + schZ):(numSmp - halfZ - schZ);
validCols = (1 + halfX + schX):(numLin - halfX - schX);
if isempty(validRows) || isempty(validCols)
    error('bst2dAbsXcorrCmap:WindowTooLarge', ...
        'Kernel plus search range does not fit inside the RF frame.');
end

window = ones(knlZ, knlX);
for frm = 1:numFrm
    firstPage = (frm - 1) * ensemb;
    for pair = 1:numPairs
        frame0 = double(rf(:, :, firstPage + pair));
        frame1 = double(rf(:, :, firstPage + pair + lag));
        [dx, dz, peak] = trackFramePair(frame0, frame1, window, ...
            schZ, schX, validRows, validCols);
        dspx(:, :, pair, frm) = dx;
        dspz(:, :, pair, frm) = dz;
        cmap(:, :, pair, frm) = peak;
    end
end
end

function [bestDx, bestDz, bestCorr] = trackFramePair( ...
    frame0, frame1, window, schZ, schX, validRows, validCols)

[numSmp, numLin] = size(frame0);
numZ = 2 * schZ + 1;
numX = 2 * schX + 1;
numSamples = sum(window(:));

sum0 = conv2(frame0, window, 'same');
power0 = conv2(abs(frame0).^2, window, 'same');
energy0 = max(real(power0 - abs(sum0).^2 ./ numSamples), 0);

corrVolume = NaN(numSmp, numLin, numZ, numX);
for iz = 1:numZ
    dz = iz - schZ - 1;
    for ix = 1:numX
        dx = ix - schX - 1;
        shifted = shiftWithoutWrap(frame1, dz, dx);

        sum1 = conv2(shifted, window, 'same');
        power1 = conv2(abs(shifted).^2, window, 'same');
        energy1 = max(real(power1 - abs(sum1).^2 ./ numSamples), 0);
        crossSum = conv2(frame0 .* conj(shifted), window, 'same');
        numerator = crossSum - sum0 .* conj(sum1) ./ numSamples;
        denominator = sqrt(energy0 .* energy1);

        corrMap = abs(numerator) ./ max(denominator, eps);
        corrMap = min(max(real(corrMap), 0), 1);
        corrVolume(validRows, validCols, iz, ix) = ...
            corrMap(validRows, validCols);
    end
end

corrFlat = reshape(corrVolume, numSmp, numLin, []);
[bestCorr, bestIndex] = max(corrFlat, [], 3);
[bestIz, bestIx] = ind2sub([numZ, numX], bestIndex);
bestDz = bestIz - schZ - 1;
bestDx = bestIx - schX - 1;

bestDz = bestDz + subpixelOffsets(corrVolume, bestIz, bestIx, 3);
bestDx = bestDx + subpixelOffsets(corrVolume, bestIz, bestIx, 4);

invalid = ~isfinite(bestCorr);
bestDx(invalid) = NaN;
bestDz(invalid) = NaN;
end

function offsets = subpixelOffsets(corrVolume, bestIz, bestIx, dim)
[numSmp, numLin, numZ, numX] = size(corrVolume);
offsets = zeros(numSmp, numLin);

if dim == 3
    for iz = 2:(numZ - 1)
        for ix = 1:numX
            mask = bestIz == iz & bestIx == ix;
            offsets(mask) = parabolaOffset( ...
                corrVolume(:, :, iz - 1, ix), ...
                corrVolume(:, :, iz, ix), ...
                corrVolume(:, :, iz + 1, ix), mask);
        end
    end
else
    for iz = 1:numZ
        for ix = 2:(numX - 1)
            mask = bestIz == iz & bestIx == ix;
            offsets(mask) = parabolaOffset( ...
                corrVolume(:, :, iz, ix - 1), ...
                corrVolume(:, :, iz, ix), ...
                corrVolume(:, :, iz, ix + 1), mask);
        end
    end
end
end

function values = parabolaOffset(left, center, right, mask)
denominator = left - 2 .* center + right;
candidate = 0.5 .* (left - right) ./ denominator;
candidate(~isfinite(candidate) | abs(denominator) < eps) = 0;
candidate = max(min(candidate, 1), -1);
values = candidate(mask);
end

function shifted = shiftWithoutWrap(frame, dz, dx)
[numSmp, numLin] = size(frame);
shifted = zeros(size(frame));

dstRows = max(1, 1 - dz):min(numSmp, numSmp - dz);
dstCols = max(1, 1 - dx):min(numLin, numLin - dx);
srcRows = dstRows + dz;
srcCols = dstCols + dx;
shifted(dstRows, dstCols) = frame(srcRows, srcCols);
end

function validateInputs(rf, knlZ, knlX, schZ, schX, ensemb, lag)
if ~isnumeric(rf) || ndims(rf) < 3
    error('bst2dAbsXcorrCmap:InvalidRF', ...
        'RF must be a numeric array with at least three dimensions.');
end
integerScalars = [knlZ, knlX, schZ, schX, ensemb, lag];
if any(~isfinite(integerScalars)) || any(integerScalars ~= fix(integerScalars))
    error('bst2dAbsXcorrCmap:InvalidParameter', ...
        'Kernel, search, ensemble, and lag values must be finite integers.');
end
if knlZ < 3 || knlX < 3 || mod(knlZ, 2) == 0 || mod(knlX, 2) == 0
    error('bst2dAbsXcorrCmap:InvalidKernel', ...
        'KNLZ and KNLX must be odd integers of at least 3.');
end
if schZ < 0 || schX < 0
    error('bst2dAbsXcorrCmap:InvalidSearch', ...
        'SCHZ and SCHX must be nonnegative.');
end
if ensemb < 2 || lag < 1 || lag >= ensemb
    error('bst2dAbsXcorrCmap:InvalidLag', ...
        'Require ENSEMB >= 2 and 1 <= LAG < ENSEMB.');
end
rfSize = size(rf);
numPages = prod(rfSize(3:end));
if mod(numPages, ensemb) ~= 0
    error('bst2dAbsXcorrCmap:InvalidEnsemble', ...
        'The number of RF pages (%d) must be divisible by ENSEMB (%d).', ...
        numPages, ensemb);
end
end
