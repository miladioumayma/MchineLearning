import { useEffect, useRef, useState } from "react";
import { api } from "./api.js";
import Home from "./pages/Home.jsx";
import Prediction from "./pages/Prediction.jsx";
import Explainability from "./pages/Explainability.jsx";
import About from "./pages/About.jsx";

const PAGES = { home: "Home", prediction: "Prediction", explainability: "Explainability", about: "About" };
const EMPTY_FORM = { values: {}, example: null };
const pageFromHash = () => {
  const name = window.location.hash.slice(2);
  return name in PAGES ? name : "home";
};

export default function App() {
  const [page, setPage] = useState(pageFromHash);
  const [data, setData] = useState(null);
  const [loadError, setLoadError] = useState(null);
  const [form, setFormState] = useState(EMPTY_FORM);
  const [sample, setSample] = useState(null);
  const [prediction, setPrediction] = useState(null);
  const [explanation, setExplanation] = useState(null);
  const [status, setStatus] = useState("idle");
  const [error, setError] = useState(null);
  const requestId = useRef(0);          // answers to outdated requests are ignored

  const load = () => {
    setLoadError(null);
    Promise.all([api.metadata(), api.importance(), api.examples()])
      .then(([metadata, importance, examples]) => setData({ metadata, importance, examples }))
      .catch((e) => setLoadError(e.message));
  };
  useEffect(load, []);
  useEffect(() => {
    const onHash = () => { setPage(pageFromHash()); window.scrollTo(0, 0); };
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);
  useEffect(() => { document.title = `${PAGES[page]} | Nuclear morphology classifier`; }, [page]);

  const go = (name) => { window.location.hash = `/${name}`; };

  // Any edit invalidates the displayed result: it no longer describes the values on screen.
  const reset = () => {
    requestId.current += 1;
    setSample(null); setPrediction(null); setExplanation(null); setError(null); setStatus("idle");
  };
  const setForm = (next) => { reset(); setFormState(next); };

  const run = async (kind, call, store) => {
    const id = ++requestId.current;
    setStatus(kind); setError(null);
    try {
      const answer = await call();
      if (id === requestId.current) store(answer);
    } catch (e) {
      if (id === requestId.current) setError(e.message);
    } finally {
      if (id === requestId.current) setStatus("idle");
    }
  };
  const predict = (features) => {
    setSample(features); setExplanation(null);
    run("predicting", () => api.predict(features), setPrediction);
  };
  const explain = () => {
    go("explainability");
    run("explaining", () => api.explain(sample), setExplanation);
  };

  return (
    <>
      <a className="skip" href="#content" onClick={(e) => { e.preventDefault(); document.getElementById("content").focus(); }}>Skip to content</a>
      <header>
        <a className="brand" href="#/home">Nuclear morphology classifier</a>
        <nav aria-label="Main">
          {Object.entries(PAGES).map(([key, label]) => (
            <a key={key} href={`#/${key}`} aria-current={page === key ? "page" : undefined}>{label}</a>
          ))}
        </nav>
      </header>
      <main id="content" tabIndex={-1}>
        {loadError && (
          <div className="empty" role="alert"><p>{loadError}</p><button className="primary" onClick={load}>Try again</button></div>
        )}
        {!data && !loadError && <p role="status">Loading the model…</p>}
        {data && page === "home" && <Home metadata={data.metadata} go={go} />}
        {data && page === "prediction" && (
          <Prediction metadata={data.metadata} examples={data.examples} form={form} setForm={setForm}
            prediction={prediction} status={status} error={error} onPredict={predict}
            onClear={() => setForm(EMPTY_FORM)} onExplain={explain} />
        )}
        {data && page === "explainability" && (
          <Explainability importance={data.importance} explanation={explanation} prediction={prediction}
            status={status} error={error} onExplain={explain} go={go} />
        )}
        {data && page === "about" && <About metadata={data.metadata} />}
      </main>
      <footer>Academic prototype. Not a medical device and not a diagnosis.</footer>
    </>
  );
}
