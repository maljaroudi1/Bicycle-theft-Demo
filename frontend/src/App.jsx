import { useEffect, useState } from "react";
import { getSample, getSchema, predict } from "./api.js";

const fmt = (x) => (typeof x === "number" ? Math.round(x * 100) / 100 : x);
const outcomeText = (v) => (v === 1 ? "Recovered" : v === 0 ? "Not recovered" : "-");

function Field({ field, value, onChange }) {
  if (field.kind === "number") {
    return (
      <label>
        {field.label}
        <input
          type="number"
          value={value ?? ""}
          min={field.min ?? undefined}
          max={field.max ?? undefined}
          step={field.step ?? undefined}
          placeholder="Unknown"
          onChange={(e) => onChange(field.key, e.target.value)}
        />
      </label>
    );
  }
  if (field.options.length > 0) {
    return (
      <label>
        {field.label}
        <select value={value ?? ""} onChange={(e) => onChange(field.key, e.target.value)}>
          <option value="">Unknown</option>
          {field.options.map((o) => (
            <option key={o} value={o}>{o}</option>
          ))}
        </select>
      </label>
    );
  }
  return (
    <label>
      {field.label}
      <input
        type="text"
        value={value ?? ""}
        placeholder="Unknown"
        onChange={(e) => onChange(field.key, e.target.value)}
      />
    </label>
  );
}

function Result({ result, actual }) {
  const pct = Math.min(100, Math.max(0, result.recovery_score * 100));
  return (
    <section className="card" aria-live="polite">
      <h2>Prediction</h2>
      <div className={"verdict " + (result.prediction ? "yes" : "no")}>{result.label}</div>
      <div className="bar" title="Model score; the dark line is the decision threshold">
        <div className="fill" style={{ width: pct + "%" }} />
        <div className="tick" style={{ left: result.threshold * 100 + "%" }} />
      </div>
      <p className="meta">
        Model score {result.recovery_score.toFixed(3)} · threshold {result.threshold.toFixed(3)} (scores
        at or above it are predicted recovered)
      </p>
      {actual !== null && (
        <p className="meta">
          Held-out test record · actual outcome: <b>{outcomeText(actual)}</b> ·{" "}
          {actual === result.prediction ? "model was correct" : "model was wrong"}
        </p>
      )}
    </section>
  );
}

export default function App() {
  const [schema, setSchema] = useState(null);
  const [values, setValues] = useState({});
  const [result, setResult] = useState(null);
  const [actual, setActual] = useState(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);
  const [history, setHistory] = useState([]);

  useEffect(() => {
    getSchema()
      .then(setSchema)
      .catch(() => setError("Could not reach the API. Is the Flask server (python app.py) running?"));
  }, []);

  const update = (key, v) => setValues((prev) => ({ ...prev, [key]: v }));

  async function runPrediction(payload, actualLabel) {
    setLoading(true);
    setError("");
    setResult(null);
    try {
      const data = await predict(payload);
      setResult(data);
      setActual(actualLabel);
      setHistory((h) => [{ id: Date.now(), input: payload, ...data, actual: actualLabel }, ...h].slice(0, 10));
    } catch (e) {
      setError(e.message || "Prediction failed. Please retry.");
    } finally {
      setLoading(false);
    }
  }

  function onSubmit(e) {
    e.preventDefault();
    const payload = {};
    schema.fields.forEach((f) => {
      payload[f.key] = values[f.key] ?? "";
    });
    runPrediction(payload, null);
  }

  async function loadSample(recoveredOnly) {
    setError("");
    try {
      const data = await getSample(recoveredOnly);
      const v = {};
      schema.fields.forEach((f) => {
        v[f.key] = fmt(data.features[f.key]) ?? "";
      });
      setValues(v);
      runPrediction(data.features, data.recovered);
    } catch (e) {
      setError(e.message || "Could not load a test record.");
    }
  }

  function clearForm() {
    setValues({});
    setResult(null);
    setActual(null);
    setError("");
  }

  const describe = (input) =>
    schema.fields
      .map((f) =>
        input[f.key] === null || input[f.key] === undefined || input[f.key] === ""
          ? null
          : `${f.label}: ${fmt(input[f.key])}`
      )
      .filter(Boolean)
      .join(" · ") || "All unknown";

  return (
    <main>
      <section className="card">
        <h1>Toronto Bicycle Recovery</h1>
        <p className="sub">
          Predicts whether a reported stolen bicycle is recorded as recovered (Decision Tree, Toronto
          Police data 2014-2018). Enter what you know, or load a record from the held-out test set.
        </p>
        {!schema && !error && <p>Loading form…</p>}
        {schema && (
          <form onSubmit={onSubmit}>
            {schema.fields.map((f) => (
              <Field key={f.key} field={f} value={values[f.key]} onChange={update} />
            ))}
            <div className="buttons">
              <button className="primary" disabled={loading}>
                {loading ? "Predicting…" : "Predict recovery outcome"}
              </button>
              {schema.has_samples && (
                <>
                  <button type="button" className="secondary" disabled={loading} onClick={() => loadSample(false)}>
                    Random test record
                  </button>
                  <button type="button" className="secondary" disabled={loading} onClick={() => loadSample(true)}>
                    Recovered test record
                  </button>
                </>
              )}
              <button type="button" className="secondary" onClick={clearForm}>
                Clear
              </button>
            </div>
          </form>
        )}
      </section>

      {error && (
        <section className="card">
          <div className="error">{error}</div>
        </section>
      )}

      {result && <Result result={result} actual={actual} />}

      {history.length > 0 && (
        <section className="card">
          <h2>Recent predictions</h2>
          <table>
            <thead>
              <tr>
                <th>Input</th>
                <th>Score</th>
                <th>Prediction</th>
                <th>Actual</th>
              </tr>
            </thead>
            <tbody>
              {history.map((h) => (
                <tr key={h.id}>
                  <td>{describe(h.input)}</td>
                  <td>{h.recovery_score.toFixed(3)}</td>
                  <td>{h.prediction ? "Recovered" : "Not recovered"}</td>
                  <td>{h.actual === null ? "-" : outcomeText(h.actual)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </section>
      )}

      <small>
        COMP309 Group 3 classroom demo. The score is not a calibrated real-world recovery probability; it
        predicts recorded recovery conditional on a reported theft.
      </small>
    </main>
  );
}
