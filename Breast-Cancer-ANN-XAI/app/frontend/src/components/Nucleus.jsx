/**
 * Schematic nucleus drawn from the measurements: size from radius, indentations from concavity
 * and concave points, roughness from smoothness, elongation from symmetry, grain from texture.
 * It illustrates what the numbers mean; it is not a reconstruction of the microscope image.
 */
const clamp = (x, low, high) => Math.min(high, Math.max(low, x));

function pseudoRandom(seed) {
  const x = Math.sin(seed * 127.1 + 311.7) * 43758.5453;
  return x - Math.floor(x);
}

function contour(m, scale) {
  const base = clamp(m.radius, 4, 32) * scale;
  const dent = clamp(m.concavity, 0, 0.45) * 0.62;
  const lobes = 4 + Math.round(clamp(m.concave_points, 0, 0.2) * 25);
  const rough = clamp((m.smoothness - 0.05) / 0.12, 0, 1) * 0.022;
  const stretch = clamp((m.symmetry - 0.1) / 0.2, 0, 1) * 0.14;
  const points = [];
  const n = 144;
  for (let i = 0; i < n; i += 1) {
    const a = (2 * Math.PI * i) / n;
    const wave = Math.pow((1 + Math.cos(lobes * a + 0.8 * Math.sin(2 * a + 1))) / 2, 2.2);
    const uneven = 0.55 + 0.45 * Math.sin(a * 1 + 2.1);
    const r = base * (1 - dent * wave * uneven + rough * Math.sin(19 * a) + stretch * Math.cos(2 * a));
    points.push(`${(r * Math.cos(a)).toFixed(2)},${(r * Math.sin(a)).toFixed(2)}`);
  }
  return { path: `M${points.join("L")}Z`, base };
}

export default function Nucleus({ measurements, tone = "neutral", size = 220, extent = 30, label }) {
  const scale = 100 / extent;
  const { path, base } = contour(measurements, scale);
  const grain = Math.round(14 + clamp((measurements.texture - 9) / 30, 0, 1) * 46);
  const specks = Array.from({ length: grain }, (_, i) => {
    const angle = 2 * Math.PI * pseudoRandom(i + 1);
    const distance = 0.62 * base * Math.sqrt(pseudoRandom(i + 101));
    return { x: distance * Math.cos(angle), y: distance * Math.sin(angle), r: 0.9 + 2 * pseudoRandom(i + 201) };
  });
  return (
    <svg className={`nucleus nucleus-${tone}`} viewBox="-112 -112 224 224" width={size} height={size}
      role="img" aria-label={label}>
      <path d={path} className="nucleus-body" />
      {specks.map((s, i) => <circle key={i} cx={s.x} cy={s.y} r={s.r} className="nucleus-speck" />)}
    </svg>
  );
}

/** Pick one statistic ("mean", "worst") out of a flat {feature: value} object. */
export function measurementsFrom(values, statistic) {
  return Object.fromEntries(
    ["radius", "texture", "smoothness", "concavity", "concave_points", "symmetry"]
      .map((c) => [c, values[`${c}_${statistic}`]]),
  );
}
