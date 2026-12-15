// Match Pillow RGB bilinear resizing, including antialiasing on downsampling
// and rounding after each axis. Canvas drawImage uses browser-specific filters.
const unit = 1 << 22;
function coefficients(input, output) {
  const scale = input / output;
  const radius = Math.max(1, scale);
  return Array.from({length: output}, (_, i) => {
    const center = (i + 0.5) * scale;
    const first = Math.max(0, Math.floor(center - radius + 0.5));
    const end = Math.min(input, Math.floor(center + radius + 0.5));
    const weights = [];
    let sum = 0;
    for (let j = first; j < end; j++) {
      const value = Math.max(0, 1 - Math.abs(j + 0.5 - center) / radius);
      weights.push(value);
      sum += value;
    }
    return {first, weights: weights.map(w => Math.round(w / sum * unit))};
  });
}

function filterAxis(data, input, output, lines, step, inputStride, outputStride) {
  if (input === output) return data;
  const result = new Uint8ClampedArray(output * lines * 4);
  const taps = coefficients(input, output);
  for (let line = 0; line < lines; line++) {
    for (let i = 0; i < output; i++) {
      const {first, weights} = taps[i];
      let src = line * inputStride + first * step;
      let r = unit / 2, g = r, b = r;
      for (let j = 0; j < weights.length; j++, src += step) {
        r += weights[j] * data[src];
        g += weights[j] * data[src + 1];
        b += weights[j] * data[src + 2];
      }
      const dest = line * outputStride + i * step;
      result[dest] = r >> 22;
      result[dest + 1] = g >> 22;
      result[dest + 2] = b >> 22;
      result[dest + 3] = 255;
    }
  }
  return result;
}

export function resizeRGB(image, width, height) {
  const rows = filterAxis(image.data, image.width, width, image.height, 4, image.width * 4, width * 4);
  return filterAxis(rows, image.height, height, width, width * 4, 4, 4);
}
