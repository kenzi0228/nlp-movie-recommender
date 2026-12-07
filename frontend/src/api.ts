import type {
  ChatMessage, ChatProfile, ChatResponse, HealthInfo, LLMExplainResponse, Options, QuestionnaireAnswers,
  RecommendationResponse, SimilarResponse, SimilarityMapData,
} from "./types";

// En dev, Vite proxifie /api -> http://localhost:8000 (voir vite.config.ts).
const BASE = import.meta.env.VITE_API_URL ?? "/api";

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${BASE}${path}`, {
    headers: { "Content-Type": "application/json" },
    ...init,
  });
  if (!res.ok) {
    let detail = "Erreur serveur";
    try {
      const body = await res.json();
      detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
    } catch {
      /* corps non JSON */
    }
    throw new Error(detail);
  }
  return res.json() as Promise<T>;
}

export const api = {
  // Le serveur reste sans session : chaque tour transporte le profil et le contexte récent.
  chat: (message: string, history: ChatMessage[], answers: ChatProfile) =>
    request<ChatResponse>("/chat", {
      method: "POST",
      body: JSON.stringify({ message, history: history.slice(-12), answers }),
    }),
  options: () => request<Options>("/options"),
  health: () => request<HealthInfo>("/health"),
  // Exploration : carte 2D pré-calculée et voisins sémantiques d'un film.
  map: () => request<SimilarityMapData>("/map"),
  similar: (movieId: string, k = 10) =>
    request<SimilarResponse>(`/similar/${encodeURIComponent(movieId)}?k=${k}`),
  // Bonus A : le LLM reformule les résultats du moteur, qu'on lui renvoie tels quels.
  explainLLM: (description: string, result: RecommendationResponse) =>
    request<LLMExplainResponse>("/explain-llm", {
      method: "POST",
      body: JSON.stringify({ description, profile: result.profile, recommendations: result.recommendations }),
    }),
  recommend: (answers: QuestionnaireAnswers) => {
    // Les champs texte vides deviennent null pour respecter le schéma Pydantic.
    const payload = {
      ...answers,
      favorite_memory: answers.favorite_memory.trim() || null,
      desired_feeling: answers.desired_feeling.trim() || null,
    };
    return request<RecommendationResponse>("/recommend", {
      method: "POST",
      body: JSON.stringify(payload),
    });
  },
};
