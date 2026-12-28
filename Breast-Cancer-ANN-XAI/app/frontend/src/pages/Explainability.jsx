import { useState } from "react";
import { featureInSentence, featureLabel, percent, signed } from "../features.js";

function GlobalImportance({ importance }) {
  const [all, setAll] = useState(false);
  const rows = all ? importance : importance.slice(0, 10);
  const largest = importance[0].mean_abs_shap;
  return (
    <>
      <ol className="bars">
        {rows.map((r) => (
          <li key={r.feature}>
            <span className="bar-label">{featureLabel(r.feature)}</span>
            <span className="bar-track"><span className="bar-fill" style={{ width: `${(100 * r.mean_abs_shap) / largest}%` }} /></span>
            <span className="bar-value">{(100 * r.mean_abs_shap).toFixed(1)}</span>
          </li>
        ))}
      </ol>
      <p className="axis-note">Average effect on the malignant probability, in percentage points</p>
      <button onClick={() => setAll(!all)} aria-expanded={all}>{all ? "Show the first 10" : "Show all 30"}</button>
    </>
  );
}

function LocalExplanation({ explanation }) {
  const shown = explanation.contributions.slice(0, 10);
  const rest = explanation.contributions.slice(10).reduce((sum, c) => sum + c.shap_value, 0);
  const rows = [
    ...shown.map((c) => ({ key: c.feature, label: featureLabel(c.feature), value: c.value, shap: c.shap_value })),
    { key: "rest", label: "20 other measurements", shap: rest },
  ];
  const largest = Math.max(...rows.map((r) => Math.abs(r.shap)));
  const p = explanation.probabilities.Malignant;
  const names = (direction) => shown.filter((c) => Math.sign(c.shap_value) === direction).slice(0, 3)
    .map((c) => featureInSentence(c.feature));
  const list = new Intl.ListFormat("en", { type: "conjunction" });
  const up = names(1), down = names(-1);
  return (
    <>
      <p className="measure">
        The model gives this sample a malignant probability of <strong>{percent(p)}</strong> and
        calls it <strong className={`text-${explanation.predicted_class.toLowerCase()}`}>{explanation.predicted_class.toLowerCase()}</strong>.
        {up.length > 0 && <> Pushing towards malignant: {list.format(up)}.</>}
        {down.length > 0 && <> Pushing towards benign: {list.format(down)}.</>}
      </p>
      <div className="equation">
        <span><b>{percent(explanation.base_value)}</b> average prediction</span>
        <span><b>{signed(p - explanation.base_value)}</b> points from the 30 measurements</span>
        <span><b>{percent(p)}</b> this sample</span>
      </div>
      <div className="diverging" role="table" aria-label="Contribution of each measurement">
        <div className="diverging-row diverging-head" role="row">
          <span role="columnheader">Measurement</span><span role="columnheader">Value</span>
          <span className="diverging-directions" role="columnheader"><span>Towards benign</span><span>Towards malignant</span></span>
          <span role="columnheader">Points</span>
        </div>
        {rows.map((r) => (
          <div className="diverging-row" role="row" key={r.key}>
            <span role="cell">{r.label}</span>
            <span role="cell" className="number">{r.value ?? ""}</span>
            <span role="cell" className="diverging-plot">
              <span className={r.shap >= 0 ? "push-malignant" : "push-benign"}
                style={{ width: `${(50 * Math.abs(r.shap)) / largest}%` }} />
            </span>
            <span role="cell" className="number">{signed(r.shap)}</span>
          </div>
        ))}
      </div>
    </>
  );
}

export default function Explainability({ importance, explanation, prediction, status, error, onExplain, go }) {
  return (
    <>
      <h1>What led to the answer</h1>
      <section>
        <h2>For your sample</h2>
        {status === "explaining" && <p role="status">Computing the explanation…</p>}
        {error && <p className="message-error" role="alert">{error}</p>}
        {explanation && <LocalExplanation explanation={explanation} />}
        {!explanation && status !== "explaining" && (
          <div className="empty">
            {prediction ? (
              <><p>Your last prediction has not been explained yet.</p>
                <button className="primary" onClick={onExplain}>Explain this prediction</button></>
            ) : (
              <><p>Classify a sample first. Its explanation will appear here.</p>
                <button className="primary" onClick={() => go("prediction")}>Classify a sample</button></>
            )}
          </div>
        )}
      </section>
      <div className="split">
        <section>
          <h2>Across all test samples</h2>
          <GlobalImportance importance={importance} />
        </section>
        <section>
          <h2>How to read this</h2>
          <p>
            The method is called SHAP. It starts from the model's average prediction and shares the
            difference with your sample's prediction among the 30 measurements. The shares add up
            exactly.
          </p>
          <p>
            A bar on the malignant side means that this value raised the probability for this
            sample. It does not mean that the measurement causes cancer: SHAP describes the
            model's behaviour, not biology.
          </p>
          <p>
            Radius, perimeter and area carry almost the same information, so credit is split
            between them. Read them together. No measurement dominates; the model combines many
            signals that agree.
          </p>
          <p>
            When large bars pull in opposite directions, or when a value lies outside the training
            range, treat the answer with extra caution.
          </p>
        </section>
      </div>
    </>
  );
}
