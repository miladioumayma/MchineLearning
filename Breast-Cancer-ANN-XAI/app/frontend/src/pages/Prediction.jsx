import { useMemo, useRef, useState } from "react";
import Nucleus, { measurementsFrom } from "../components/Nucleus.jsx";
import ProbabilityScale from "../components/ProbabilityScale.jsx";
import { CHARACTERISTICS, STATISTICS, featureInSentence, featureLabel, parseMeasurement, percent } from "../features.js";

function ReferenceStrip({ reference, value }) {
  const { min, max } = reference;
  const x = (v) => `${Math.min(100, Math.max(0, (100 * (v - min)) / (max - min)))}%`;
  const width = (group) => `${(100 * (group.q3 - group.q1)) / (max - min)}%`;
  return (
    <div className="strip" aria-hidden="true">
      <span className="strip-benign" style={{ left: x(reference.benign.q1), width: width(reference.benign) }} />
      <span className="strip-malignant" style={{ left: x(reference.malignant.q1), width: width(reference.malignant) }} />
      {value !== undefined && <span className="strip-value" style={{ left: x(value) }} />}
    </div>
  );
}

function Field({ name, label, text, error, reference, onChange }) {
  const { value } = parseMeasurement(text);
  const outside = value !== undefined && (value < reference.min || value > reference.max);
  const noteId = `${name}-note`;
  return (
    <div className="field">
      <input id={name} inputMode="decimal" autoComplete="off" value={text} aria-label={label}
        aria-invalid={Boolean(error)} aria-describedby={error || outside ? noteId : undefined}
        onChange={(event) => onChange(name, event.target.value)} />
      <ReferenceStrip reference={reference} value={value} />
      {error && <span id={noteId} className="field-error">{error}</span>}
      {!error && outside && <span id={noteId} className="field-note">Outside training range</span>}
    </div>
  );
}

export default function Prediction({ metadata, examples, form, setForm, prediction, status, error, onPredict, onClear, onExplain }) {
  const [errors, setErrors] = useState({});
  const formRef = useRef(null);
  const names = metadata.feature_names;
  const parsed = useMemo(
    () => Object.fromEntries(names.map((n) => [n, parseMeasurement(form.values[n]).value])), [form, names]);
  const drawing = measurementsFrom(parsed, "worst");
  const canDraw = Object.values(drawing).every((v) => v !== undefined);
  const invalid = Object.keys(errors).length;

  const change = (name, text) => {
    setForm({ values: { ...form.values, [name]: text }, example: null });
    if (errors[name]) setErrors(({ [name]: _, ...rest }) => rest);
  };
  const load = (example) => {
    setErrors({});
    setForm({
      values: Object.fromEntries(names.map((n) => [n, String(example.features[n])])),
      example: { label: example.label, actual: example.actual_class },
    });
  };
  const submit = (event) => {
    event.preventDefault();
    const found = Object.fromEntries(
      names.map((n) => [n, parseMeasurement(form.values[n]).error]).filter(([, e]) => e));
    setErrors(found);
    const first = names.find((n) => found[n]);
    if (first) formRef.current.querySelector(`#${first}`).focus();
    else onPredict(parsed);
  };

  return (
    <>
      <h1>Classify a sample</h1>
      <p className="measure">
        Enter the 30 measurements, or load a real sample from the test set. Under each box, the
        strip shows where the middle half of <span className="key key-benign">benign</span> and{" "}
        <span className="key key-malignant">malignant</span> training samples lie, and the dark
        line marks your value.
      </p>
      <div className="examples">
        <span id="examples-label">Load a test sample:</span>
        <div role="group" aria-labelledby="examples-label">
          {examples.map((example) => (
            <button key={example.row_id} type="button" aria-pressed={form.example?.label === example.label}
              onClick={() => load(example)}>{example.label.replace(" sample", "")}</button>
          ))}
        </div>
      </div>

      <form className="workbench" onSubmit={submit} noValidate ref={formRef}>
        <div className="measurements">
          <div className="measure-row measure-head" aria-hidden="true">
            <span>Characteristic</span>{STATISTICS.map((s) => <span key={s.key}>{s.label}</span>)}
          </div>
          {CHARACTERISTICS.map((c) => (
            <div className="measure-row" key={c.key} role="group" aria-label={c.label}>
              <div className="measure-name"><strong>{c.label}</strong><small>{c.help}</small></div>
              {STATISTICS.map((s) => {
                const name = `${c.key}_${s.key}`;
                return (
                  <div key={s.key} className="measure-cell">
                    <span className="cell-label" aria-hidden="true">{s.label}</span>
                    <Field name={name} label={featureLabel(name)} text={form.values[name] ?? ""}
                      error={errors[name]} reference={metadata.feature_reference[name]} onChange={change} />
                  </div>
                );
              })}
            </div>
          ))}
        </div>

        <aside className="result-panel">
          <div className="result-drawing">
            {canDraw
              ? <Nucleus measurements={drawing} size={180} extent={34}
                  tone={prediction ? prediction.predicted_class.toLowerCase() : "neutral"}
                  label="Schematic nucleus drawn from the worst values entered" />
              : <p className="placeholder">The nucleus is sketched here once the "worst" values are filled in.</p>}
          </div>
          <div className="actions">
            <button className="primary" type="submit" disabled={status === "predicting"}>
              {status === "predicting" ? "Predicting…" : "Predict"}
            </button>
            <button type="button" onClick={() => { setErrors({}); onClear(); }}>Clear</button>
          </div>
          <div aria-live="polite">
            {invalid > 0 && (
              <p className="message-error">{invalid} {invalid === 1 ? "value needs" : "values need"} correcting before predicting.</p>
            )}
            {error && <p className="message-error">{error}</p>}
            {prediction && (
              <div className="result">
                <p className={`verdict verdict-${prediction.predicted_class.toLowerCase()}`}>
                  {prediction.predicted_class}
                </p>
                <ProbabilityScale probability={prediction.probabilities.Malignant} threshold={prediction.decision_threshold} />
                <dl className="probabilities">
                  <div><dt>Malignant probability</dt><dd>{percent(prediction.probabilities.Malignant)}</dd></div>
                  <div><dt>Benign probability</dt><dd>{percent(prediction.probabilities.Benign)}</dd></div>
                </dl>
                {form.example && (
                  <p className="fact">Actual diagnosis of this sample: <strong>{form.example.actual.toLowerCase()}</strong>
                    {form.example.actual !== prediction.predicted_class && ". The model is wrong here"}.</p>
                )}
                {prediction.out_of_range_features.length > 0 && (
                  <p className="message-warning">
                    Outside the range seen in training: {prediction.out_of_range_features.map(featureInSentence).join(", ")}.
                    The prediction is less reliable.
                  </p>
                )}
                <button type="button" onClick={onExplain}>Explain this prediction</button>
              </div>
            )}
          </div>
          <p className="fineprint">Academic prototype. Not a diagnosis.</p>
        </aside>
      </form>
    </>
  );
}
