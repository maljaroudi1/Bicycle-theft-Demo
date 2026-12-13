// All calls go to the Flask API on the same domain (/api/...).
// In dev, Vite proxies /api to http://127.0.0.1:5001 (see vite.config.js).

async function request(path, options) {
  const response = await fetch(path, options);
  let data;
  try {
    data = await response.json();
  } catch {
    throw new Error(`Unexpected response from ${path} (status ${response.status})`);
  }
  if (!response.ok) throw new Error(data.error || `Request failed (${response.status})`);
  return data;
}

export const getSchema = () => request("/api/schema");

export const getSample = (recoveredOnly) =>
  request("/api/sample" + (recoveredOnly ? "?recovered=1" : ""));

export const predict = (payload) =>
  request("/api/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
