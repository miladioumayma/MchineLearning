import Nucleus, { measurementsFrom } from "../components/Nucleus.jsx";
import { percent } from "../features.js";

function medians(reference, group) {
  return Object.fromEntries(Object.entries(reference).map(([f, r]) => [f, r[group].median]));
}

export default function Home({ metadata, go }) {
  const benign = medians(metadata.feature_reference, "benign");
  const malignant = medians(metadata.feature_reference, "malignant");
  const cv = metadata.cross_validation_metrics;
  const test = metadata.test_metrics;
  const rows = [
    ["Radius", "radius_worst", 1],
    ["Concavity", "concavity_worst", 2],
    ["Concave points", "concave_points_worst", 3],
    ["Texture", "texture_worst", 1],
  ];
  return (
    <>
      <section className="hero">
        <div>
          <h1>Telling benign from malignant by the shape of cell nuclei</h1>
          <p className="lead">
            A neural network reads 30 measurements taken on the nuclei of a breast mass sample,
            estimates the probability that the mass is malignant, and shows which measurements
            led to its answer.
          </p>
          <div className="actions">
            <button className="primary" onClick={() => go("prediction")}>Classify a sample</button>
            <button onClick={() => go("explainability")}>See what the model looks at</button>
          </div>
        </div>
        <figure className="specimens">
          <div className="specimen-pair">
            <div>
              <Nucleus measurements={measurementsFrom(benign, "worst")} tone="benign" extent={24}
                label="Schematic nucleus with typical benign measurements" />
              <strong>Typical benign</strong>
            </div>
            <div>
              <Nucleus measurements={measurementsFrom(malignant, "worst")} tone="malignant" extent={24}
                label="Schematic nucleus with typical malignant measurements" />
              <strong>Typical malignant</strong>
            </div>
          </div>
          <table className="compact">
            <thead><tr><th>Median "worst" value</th><th>Benign</th><th>Malignant</th></tr></thead>
            <tbody>
              {rows.map(([name, feature, digits]) => (
                <tr key={feature}><td>{name}</td><td>{benign[feature].toFixed(digits)}</td>
                  <td>{malignant[feature].toFixed(digits)}</td></tr>
              ))}
            </tbody>
          </table>
          <figcaption>
            Schematic drawings at the same scale, generated from the median measurements of the
            training samples. They are not microscope images.
          </figcaption>
        </figure>
      </section>

      <section className="split">
        <div>
          <h2>The problem</h2>
          <p>
            Cells are taken from the mass with a fine needle and photographed under a microscope.
            Malignant nuclei tend to be larger, more irregular and more varied, but the two groups
            overlap. The model has to place each sample on one side.
          </p>
          <p>
            Its errors do not weigh the same. A false alarm leads to more examinations; a missed
            malignant sample delays treatment. The decision threshold is therefore set
            to {percent(metadata.decision_threshold, 0)} instead of the usual 50%.
          </p>
        </div>
        <div>
          <h2>What to expect from the model</h2>
          <p>
            In cross-validation it finds {percent(cv.recall)} of malignant samples and
            leaves {percent(cv.specificity)} of benign samples alone. About three malignant samples
            in a hundred are still missed.
          </p>
          <p>
            On the {metadata.partition_sizes.test} samples kept aside for the final test, it
            found {test.tp} of {test.tp + test.fn} malignant samples and
            raised {test.fp} false {test.fp === 1 ? "alarm" : "alarms"} among {test.tn + test.fp} benign
            ones. This is a small test set, so the cross-validation figures are the safer guide.
          </p>
        </div>
      </section>

      <section>
        <h2>The four networks compared</h2>
        <p className="measure">
          Each network has 30 inputs, hidden neurons, and 2 outputs. Cross-validation scores use a
          50% threshold. The differences are not statistically significant: the article's
          15-neuron network does as well as the improved versions.
        </p>
        <div className="table-scroll">
          <table>
            <thead><tr><th>Network</th><th>Layers</th><th>Malignant recall</th><th>F1-score</th>
              <th>ROC-AUC</th><th>Test accuracy</th></tr></thead>
            <tbody>
              {metadata.model_comparison.map((m) => (
                <tr key={m.name} className={m.selected ? "is-selected" : undefined}>
                  <td>{m.name}{m.selected && " (used by this application)"}</td>
                  <td>{m.architecture}</td><td>{m.cv_recall.toFixed(3)}</td><td>{m.cv_f1.toFixed(3)}</td>
                  <td>{m.cv_roc_auc.toFixed(3)}</td><td>{percent(m.test_accuracy)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </>
  );
}
