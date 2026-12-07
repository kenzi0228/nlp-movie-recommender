// Types miroirs des schémas Pydantic du backend (app/schemas.py).

export type Era = "futur" | "contemporain" | "historique" | "intemporel" | "indifferent";
export type Mood = "leger" | "emouvant" | "sombre" | "intense" | "contemplatif" | "indifferent";

export interface QuestionnaireAnswers {
  description: string;
  favorite_memory: string;
  desired_feeling: string;
  genres: string[];
  themes: string[];
  excluded_genres: string[];
  era: Era;
  mood: Mood;
  importance_emotion: number;
  importance_rhythm: number;
  importance_atmosphere: number;
  openness_dark: number;
  wants_happy_ending: boolean | null;
  likes_twists: boolean | null;
  open_to_animation: boolean;
}

export interface Options {
  genres: string[];
  themes: string[];
  categories: string[];
}

export interface Movie {
  movie_id: string;
  title: string;
  year: number;
  category: string;
  genres: string[];
  era: string;
  synopsis: string;
  themes: string[];
  moods: string[];
  keywords: string[];
}

export interface Contribution {
  criterion: string;
  label: string;
  score: number;
  weight: number;
}

export interface Recommendation {
  rank: number;
  movie: Movie;
  final_score: number;
  semantic_score: number;
  structured_score: number;
  lexical_baseline: number;
  field_scores: Record<string, number>;
  matched_themes: string[];
  matched_genres: string[];
  contributions: Contribution[];
  explanation: string;
}

export interface CategoryScore {
  category: string;
  score: number;
  normalized: number;
}

export interface RecommendationResponse {
  profile: { summary: string; dominant_categories: string[]; key_expectations: string[] };
  category_scores: CategoryScore[];
  recommendations: Recommendation[];
  ranking: { movie_id: string; title: string; category: string; final_score: number; semantic_score: number; lexical_baseline: number }[];
  scoring_formula: string;
}

export interface HealthInfo {
  status: string;
  movies: number;
  model: string;
  llm: { provider: string; model: string | null; available: boolean };
}

export interface LLMExplainResponse {
  provider: string;
  model: string | null;
  profile_summary: string;
  explanations: { movie_id: string; text: string }[];
}

export const DEFAULT_ANSWERS: QuestionnaireAnswers = {
  description: "",
  favorite_memory: "",
  desired_feeling: "",
  genres: [],
  themes: [],
  excluded_genres: [],
  era: "indifferent",
  mood: "indifferent",
  importance_emotion: 3,
  importance_rhythm: 3,
  importance_atmosphere: 3,
  openness_dark: 3,
  wants_happy_ending: null,
  likes_twists: null,
  open_to_animation: true,
};

// --- Exploration : carte de similarité (GET /map) et films similaires (GET /similar/{id})

export interface MapPoint {
  movie_id: string;
  title: string;
  year: number;
  category: string;
  x: number; // coordonnées 2D (UMAP) normalisées dans [0, 1]
  y: number;
  cluster: number;
}

export interface MapCluster {
  id: number;
  name: string; // catégorie dominante · 2 thèmes les plus caractéristiques (c-TF-IDF)
  size: number;
  top_terms: string[];
  top_category: string;
  category_share: number;
  examples: string[];
}

export interface SimilarityMapData {
  meta: {
    n_movies: number;
    method: string;
    k: number;
    silhouette: number;
    model: string;
    trustworthiness: Record<string, number>;
  };
  clusters: MapCluster[];
  movies: MapPoint[];
}

export interface SimilarMovie {
  movie_id: string;
  title: string;
  year: number;
  category: string;
  genres: string[];
  score: number; // similarité cosinus des synopsis
}

export interface SimilarResponse {
  movie: Omit<SimilarMovie, "score"> & { synopsis: string };
  field: string;
  similar: SimilarMovie[];
}

// --- Mode conversation (POST /chat)

// Le serveur autorise null pour les deux textes facultatifs du profil.
export type ChatProfile = Omit<QuestionnaireAnswers, "favorite_memory" | "desired_feeling"> & {
  favorite_memory: string | null;
  desired_feeling: string | null;
};
export interface ChatMessage {
  role: "user" | "assistant";
  content: string;
}
export interface ChatResponse {
  reply: string;
  ready: boolean;
  mode: "llm" | "rules";
  answers: ChatProfile;
  recommendations: RecommendationResponse | null;
}
