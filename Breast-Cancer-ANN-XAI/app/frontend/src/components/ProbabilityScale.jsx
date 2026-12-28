import { percent } from "../features.js";

/** P(malignant) on a 0-100% scale, with the decision threshold marked. */
export default function ProbabilityScale({ probability, threshold }) {
  const malignant = probability >= threshold;
  return (
    <div className="scale" role="img"
      aria-label={`Malignant probability ${percent(probability)}, threshold ${percent(threshold, 0)}`}>
      <div className="scale-track">
        <div className="scale-zone-benign" style={{ width: `${100 * threshold}%` }} />
        <div className="scale-zone-malignant" style={{ width: `${100 * (1 - threshold)}%` }} />
        <div className={`scale-marker ${malignant ? "is-malignant" : "is-benign"}`}
          style={{ left: `${100 * probability}%` }} />
      </div>
      <div className="scale-threshold" style={{ left: `${100 * threshold}%` }}>
        Threshold {percent(threshold, 0)}
      </div>
    </div>
  );
}
