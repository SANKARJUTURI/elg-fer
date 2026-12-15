export const detectorSize = 640;
const minimumScore = 0.80;

export function overlap(a, b) {
  const width = Math.max(0, Math.min(a.x + a.width, b.x + b.width) - Math.max(a.x, b.x));
  const height = Math.max(0, Math.min(a.y + a.height, b.y + b.height) - Math.max(a.y, b.y));
  const intersection = width * height;
  return intersection / (a.width * a.height + b.width * b.height - intersection);
}

function hasFaceLandmarks(values, index, column, row, stride, box, width, height) {
  const points = [];
  for (let point = 0; point < 5; point++) {
    const offset = index * 10 + point * 2;
    const x = (column + values[offset]) * stride;
    const y = (row + values[offset + 1]) * stride;
    if (!(x >= 0 && x < width && y >= 0 && y < height)) return false;
    points.push({x, y});
  }
  const [rightEye, leftEye, nose, rightMouth, leftMouth] = points;
  return leftEye.x - rightEye.x >= 0.18 * box.width
    && Math.abs(leftEye.y - rightEye.y) <= 0.25 * box.height
    && (rightEye.y + leftEye.y) / 2 < nose.y
    && nose.y < (rightMouth.y + leftMouth.y) / 2;
}

export function decodeFaces(outputs, width, height, originalWidth, originalHeight) {
  const candidates = [];
  const scaleX = originalWidth / width;
  const scaleY = originalHeight / height;
  for (const stride of [8, 16, 32]) {
    const classification = outputs[`cls_${stride}`].data;
    const objectness = outputs[`obj_${stride}`].data;
    const boxes = outputs[`bbox_${stride}`].data;
    const landmarks = outputs[`kps_${stride}`].data;
    const columns = detectorSize / stride;
    for (let index = 0; index < classification.length; index++) {
      const score = Math.sqrt(
        Math.max(0, Math.min(1, classification[index])) *
        Math.max(0, Math.min(1, objectness[index]))
      );
      if (!(score >= minimumScore)) continue;
      const column = index % columns;
      const row = Math.floor(index / columns);
      const offset = 4 * index;
      const boxWidth = Math.exp(boxes[offset + 2]) * stride;
      const boxHeight = Math.exp(boxes[offset + 3]) * stride;
      const x = (column + boxes[offset]) * stride - boxWidth / 2;
      const y = (row + boxes[offset + 1]) * stride - boxHeight / 2;
      const box = {x, y, width: boxWidth, height: boxHeight};
      if (!Object.values(box).every(Number.isFinite)
        || !hasFaceLandmarks(landmarks, index, column, row, stride, box, width, height)) continue;
      const left = Math.max(0, Math.round(x * scaleX));
      const top = Math.max(0, Math.round(y * scaleY));
      const right = Math.min(originalWidth, Math.round((x + boxWidth) * scaleX));
      const bottom = Math.min(originalHeight, Math.round((y + boxHeight) * scaleY));
      if (right - left >= 30 && bottom - top >= 30) {
        candidates.push({x: left, y: top, width: right - left, height: bottom - top, score});
      }
    }
  }
  candidates.sort((a, b) => b.score - a.score);
  const faces = [];
  for (const candidate of candidates) {
    if (faces.every(face => overlap(face, candidate) <= 0.30)) faces.push(candidate);
  }
  return faces;
}
