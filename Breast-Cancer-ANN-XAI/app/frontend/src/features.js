export const CHARACTERISTICS = [
  { key: "radius", label: "Radius", help: "Mean distance from the centre to the contour" },
  { key: "texture", label: "Texture", help: "Spread of the grey levels" },
  { key: "perimeter", label: "Perimeter", help: "Length of the contour" },
  { key: "area", label: "Area", help: "Surface of the nucleus" },
  { key: "smoothness", label: "Smoothness", help: "Local variation of the radius" },
  { key: "compactness", label: "Compactness", help: "Perimeter² / area − 1" },
  { key: "concavity", label: "Concavity", help: "Depth of the indented parts" },
  { key: "concave_points", label: "Concave points", help: "Number of indented parts" },
  { key: "symmetry", label: "Symmetry", help: "Asymmetry of the nucleus" },
  { key: "fractal_dimension", label: "Fractal dimension", help: "Complexity of the contour" },
];

export const STATISTICS = [
  { key: "mean", label: "Mean" },
  { key: "se", label: "Standard error" },
  { key: "worst", label: "Worst" },
];

/** "concave_points_worst" -> "Concave points, worst" */
export function featureLabel(name) {
  const cut = name.lastIndexOf("_");
  const base = CHARACTERISTICS.find((c) => c.key === name.slice(0, cut));
  const stat = STATISTICS.find((s) => s.key === name.slice(cut + 1));
  return `${base.label}, ${stat.label.toLowerCase()}`;
}

/** "concave_points_worst" -> "concave points (worst)", for use inside a sentence. */
export function featureInSentence(name) {
  const [base, stat] = featureLabel(name).toLowerCase().split(", ");
  return `${base} (${stat})`;
}

/** Parse a typed value. A decimal comma is accepted. */
export function parseMeasurement(text) {
  const cleaned = String(text ?? "").trim().replace(",", ".");
  if (cleaned === "") return { error: "Enter a value" };
  if (!/^\d*\.?\d+(e[+-]?\d+)?$|^\d+\.$/i.test(cleaned)) {
    return { error: cleaned.startsWith("-") ? "Cannot be negative" : "Enter a number" };
  }
  const value = Number(cleaned);
  return Number.isFinite(value) ? { value } : { error: "Enter a number" };
}

export const percent = (p, digits = 1) => {
  const value = 100 * p;
  if (p > 0 && value < 0.1) return "<0.1%";
  if (p < 1 && value > 99.9) return ">99.9%";
  return `${value.toFixed(digits)}%`;
};

export const signed = (v) => `${v >= 0 ? "+" : "−"}${(100 * Math.abs(v)).toFixed(1)}`;
