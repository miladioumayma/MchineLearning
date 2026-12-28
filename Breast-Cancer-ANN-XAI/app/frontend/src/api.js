/** Thin client for the FastAPI service (same origin; proxied by Vite in development). */
async function request(path, body) {
  let response;
  try {
    response = await fetch(path, body && {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
  } catch {
    throw new Error("The API cannot be reached. Check that the server is running, then try again.");
  }
  const payload = await response.json().catch(() => null);
  if (!response.ok) {
    const detail = payload?.detail;
    const message = Array.isArray(detail) ? detail.map((d) => d.msg).join("; ") : detail;
    throw new Error(message || `The API answered with status ${response.status}.`);
  }
  return payload;
}

export const api = {
  metadata: () => request("/metadata"),
  importance: () => request("/importance"),
  examples: () => request("/examples"),
  predict: (features) => request("/predict", { features }),
  explain: (features) => request("/explain", { features }),
};
