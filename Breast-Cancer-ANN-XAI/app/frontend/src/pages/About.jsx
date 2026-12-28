import { percent } from "../features.js";

export default function About({ metadata }) {
  const { config, partition_sizes: sizes } = metadata;
  return (
    <>
      <h1>About this project</h1>
      <div className="notice">
        <strong>This is an academic prototype.</strong> It has not been clinically validated, it is
        not a medical device, and it must not be used to make or delay a medical decision.
      </div>
      <div className="split">
        <section>
          <h2>Dataset</h2>
          <p>
            Wisconsin Diagnostic Breast Cancer: 569 samples (357 benign, 212 malignant), described
            by 30 measurements of cell nuclei. Wolberg, Mangasarian, Street and Street, UCI Machine
            Learning Repository, CC BY 4.0.
          </p>
          <p><a href="https://doi.org/10.24432/C5DW2B" target="_blank" rel="noreferrer">Dataset page at UCI</a></p>
          <p className="fineprint">Copy used for training: {metadata.data_source}.</p>
          <h2>Scientific reference</h2>
          <p>
            Rahman, M. A., Muniyandi, R. C., Albashish, D., Rahman, M. M., and Usman, O. L. (2021).
            Artificial neural network with Taguchi method for robust classification model to
            improve classification accuracy of breast cancer. PeerJ Computer Science, 7:e344.
          </p>
          <p><a href="https://doi.org/10.7717/peerj-cs.344" target="_blank" rel="noreferrer">Read the article</a></p>
        </section>
        <section>
          <h2>Method</h2>
          <ol className="steps">
            <li>The data are split once into {sizes.train} training, {sizes.validation} validation and {sizes.test} test samples, with the same share of malignant samples in each.</li>
            <li>Measurements are standardised with statistics from the training samples only.</li>
            <li>Four networks are trained: the article's, an optimised one, a regularised one, and a combination of the last two.</li>
            <li>The model and its {percent(metadata.decision_threshold, 0)} threshold are chosen by cross-validation. The test samples are used only afterwards.</li>
          </ol>
          <h2>Model in use</h2>
          <dl className="spec">
            <div><dt>Name</dt><dd>{metadata.display_name}</dd></div>
            <div><dt>Layers</dt><dd>{metadata.architecture}</dd></div>
            <div><dt>Hidden activation</dt><dd>{config.activation}</dd></div>
            <div><dt>Optimiser</dt><dd>{config.optimizer}, learning rate {config.learning_rate}</dd></div>
            <div><dt>Regularisation</dt><dd>{[config.patience && "early stopping", config.dropout > 0 && `dropout ${config.dropout}`, config.l2 > 0 && `L2 ${config.l2}`].filter(Boolean).join(", ") || "none"}</dd></div>
            <div><dt>Decision threshold</dt><dd>{percent(metadata.decision_threshold, 0)}</dd></div>
          </dl>
        </section>
      </div>
      <section>
        <h2>Known limits</h2>
        <ul className="measure">
          <li>The data come from a single source and a single measurement protocol.</li>
          <li>The test set holds only {metadata.test_metrics.tp + metadata.test_metrics.fn} malignant samples, so its scores are imprecise.</li>
          <li>37% of the samples are malignant, which is not the proportion met in screening.</li>
          <li>A plain logistic regression reaches a similar accuracy on this dataset.</li>
        </ul>
      </section>
    </>
  );
}
