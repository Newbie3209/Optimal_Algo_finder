import { useState } from "react";
import axios from "axios";
import "./App.css";

function App() {
  const [query, setQuery] = useState("");
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);

  const handleSubmit = async () => {
    if (!query) return;

    setLoading(true);
    setResult(null);

    try {
      const res = await axios.post(
        "http://localhost:8000/predict",
        null,
        {
          params: { problem_description: query },
        }
      );

      setResult(res.data);
    } catch (err) {
      console.error(err);
      alert("Backend error");
    }

    setLoading(false);
  };

  return (
    <div className="app">
      <h1>🧠 Algorithm Predictor</h1>

      <textarea
        placeholder="Enter problem description..."
        value={query}
        onChange={(e) => setQuery(e.target.value)}
      />

      <button onClick={handleSubmit}>
        {loading ? "Thinking..." : "Predict"}
      </button>

      {result && (
        <div className="result">
          <h2>📊 Result</h2>

          <p><b>Topics:</b> {result.structured_data.topics.join(", ")}</p>

          <p><b>Method:</b> {result.prediction.method}</p>

          <p><b>Time Complexity:</b> {result.prediction.complexity}</p>

          <p><b>Explanation:</b> {result.prediction.explanation}</p>

          {result.confidence && (
            <p><b>Confidence:</b> {result.confidence}</p>
          )}
        </div>
      )}
    </div>
  );
}

export default App;