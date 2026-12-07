import { useEffect, useState } from "react";
import {
  Bar, BarChart, CartesianGrid, Legend, PolarAngleAxis, PolarGrid, PolarRadiusAxis,
  Radar, RadarChart, ResponsiveContainer, Tooltip, XAxis, YAxis,
} from "recharts";
import { api } from "../api";
import SimilarityMap from "./SimilarityMap";
import type { HealthInfo, LLMExplainResponse, QuestionnaireAnswers, Recommendation, RecommendationResponse } from "../types";

interface Props {
  result: RecommendationResponse;
  answers: QuestionnaireAnswers;
  onReset: () => void;
}

const pct = (x: number) => `${Math.round(x * 100)} %`;

function RecommendationCard({ rec, llmText }: { rec: Recommendation; llmText?: string }) {
  const m = rec.movie;
  return (
    <div className="card reco">
      <div className="rank">#{rec.rank}</div>
      <div>
        <h3>
          {m.title} <span style={{ color: "var(--muted)", fontWeight: 400 }}>({m.year})</span>
        </h3>
        <div className="meta">
          {m.category} · {m.genres.join(", ")} · {m.era}
        </div>
        <div className="scorebar">
          <div style={{ width: pct(rec.final_score) }} />
        </div>
        <div className="kv">
          <div>Score final<b>{pct(rec.final_score)}</b></div>
          <div>Sémantique (SBERT)<b>{pct(rec.semantic_score)}</b></div>
          <div>Structuré<b>{pct(rec.structured_score)}</b></div>
          <div>Baseline lexicale (TF-IDF)<b>{pct(rec.lexical_baseline)}</b></div>
        </div>
        <div className="badges">
          {rec.matched_themes.map((t) => (
            <span key={t} className="badge">thème : {t}</span>
          ))}
          {rec.matched_genres.map((g) => (
            <span key={g} className="badge genre">genre : {g}</span>
          ))}
        </div>
        <p className="synopsis">{m.synopsis}</p>
        <div className="explanation">{rec.explanation}</div>
        {llmText && <div className="explanation llm">✨ {llmText}</div>}
        <details>
          <summary>Détail des critères contributifs</summary>
          <table className="ranking">
            <thead>
              <tr><th>Critère</th><th>Score</th><th>Poids</th><th>Contribution</th></tr>
            </thead>
            <tbody>
              {rec.contributions.map((c) => (
                <tr key={c.criterion}>
                  <td>{c.label}</td><td>{pct(c.score)}</td><td>{c.weight.toFixed(3)}</td><td>{(c.score * c.weight).toFixed(3)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </details>
      </div>
    </div>
  );
}

export default function Results({ result, answers, onReset }: Props) {
  // Bonus A : état du LLM (facultatif) et explications reformulées.
  const [health, setHealth] = useState<HealthInfo | null>(null);
  const [llm, setLlm] = useState<LLMExplainResponse | null>(null);
  const [llmLoading, setLlmLoading] = useState(false);
  const [llmError, setLlmError] = useState<string | null>(null);

  useEffect(() => {
    api.health().then(setHealth).catch(() => setHealth(null));
  }, []);

  async function askLLM() {
    setLlmLoading(true);
    setLlmError(null);
    try {
      setLlm(await api.explainLLM(answers.description, result));
    } catch (e) {
      setLlmError((e as Error).message);
    } finally {
      setLlmLoading(false);
    }
  }
  const llmAvailable = health?.llm.available ?? false;
  const llmByMovie = new Map((llm?.explanations ?? []).map((e) => [e.movie_id, e.text]));

  const radarData = result.category_scores.map((c) => ({ category: c.category, affinite: Math.round(c.score * 100) }));
  const barData = result.ranking.slice(0, 10).map((r) => ({
    title: r.title.length > 22 ? r.title.slice(0, 21) + "…" : r.title,
    "Score final": Math.round(r.final_score * 100),
    "Sémantique": Math.round(r.semantic_score * 100),
    "Lexical (TF-IDF)": Math.round(r.lexical_baseline * 100),
  }));

  return (
    <div>
      <div className="card">
        <h2>Votre profil</h2>
        <p>{result.profile.summary}</p>
        <ul>
          {result.profile.key_expectations.map((e) => (
            <li key={e}>{e}</li>
          ))}
        </ul>
        <details>
          <summary>Vos réponses libres</summary>
          <p className="synopsis">« {answers.description} »</p>
          {answers.desired_feeling && <p className="synopsis">Ressenti souhaité : « {answers.desired_feeling} »</p>}
        </details>
        {llm?.profile_summary && <div className="explanation llm">✨ {llm.profile_summary}</div>}
        <div className="llm-bar">
          <button type="button" className="ghost" disabled={!llmAvailable || llmLoading} onClick={askLLM}>
            {llmLoading && <span className="spinner" />}
            Reformuler avec l'IA (bonus)
          </button>
          <span className="hint">
            {health === null
              ? "État du LLM inconnu."
              : llmAvailable
                ? `LLM : ${health.llm.provider} / ${health.llm.model}. Il reformule les résultats du moteur sans les modifier ; en local sur CPU, comptez 1 à 2 minutes.`
                : "Aucun LLM configuré (LLM_PROVIDER dans backend/.env). Le moteur fonctionne sans."}
          </span>
        </div>
        {llmError && <p className="error">{llmError}</p>}
      </div>

      <div className="grid-2">
        <div className="card">
          <h2>Affinité par catégorie</h2>
          <p className="hint">Couverture sémantique de votre demande par bloc thématique (moyenne des 3 meilleurs films de chaque catégorie, 10 catégories les plus fortes).</p>
          <ResponsiveContainer width="100%" height={320}>
            <RadarChart data={radarData.slice(0, 10)} outerRadius="70%">
              <PolarGrid stroke="#2d3242" />
              <PolarAngleAxis dataKey="category" tick={{ fill: "#9aa3b5", fontSize: 11 }} />
              <PolarRadiusAxis angle={90} domain={[0, 100]} tick={{ fill: "#9aa3b5", fontSize: 10 }} />
              <Radar dataKey="affinite" name="Affinité %" stroke="#f5b942" fill="#f5b942" fillOpacity={0.35} />
              <Tooltip contentStyle={{ background: "#1f2330", border: "1px solid #2d3242" }} />
            </RadarChart>
          </ResponsiveContainer>
        </div>
        <div className="card">
          <h2>Top 10 : sémantique vs lexical</h2>
          <p className="hint">La baseline TF-IDF ne reconnaît que les mots communs ; SBERT capte le sens.</p>
          <ResponsiveContainer width="100%" height={320}>
            <BarChart data={barData} layout="vertical" margin={{ left: 10, right: 10 }}>
              <CartesianGrid stroke="#2d3242" horizontal={false} />
              <XAxis type="number" domain={[0, 100]} tick={{ fill: "#9aa3b5", fontSize: 10 }} />
              <YAxis type="category" dataKey="title" width={130} tick={{ fill: "#9aa3b5", fontSize: 10 }} />
              <Tooltip contentStyle={{ background: "#1f2330", border: "1px solid #2d3242" }} />
              <Legend wrapperStyle={{ fontSize: 11 }} />
              <Bar dataKey="Score final" fill="#f5b942" />
              <Bar dataKey="Sémantique" fill="#5ad1c2" />
              <Bar dataKey="Lexical (TF-IDF)" fill="#5c6478" />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      <h2 style={{ margin: "8px 0 12px" }}>Nos 3 recommandations</h2>
      {result.recommendations.map((rec) => (
        <RecommendationCard key={rec.movie.movie_id} rec={rec} llmText={llmByMovie.get(rec.movie.movie_id)} />
      ))}

      <div className="card">
        <h2>Vos recommandations sur la carte de similarité</h2>
        <p className="hint">
          Les 3 films recommandés (en doré) dans la carte sémantique du catalogue : un film absent de la carte ne fait
          pas partie des 3 000 plus votés. Cliquez sur un point pour voir ses films les plus proches.
        </p>
        <SimilarityMap highlightIds={result.recommendations.map((r) => r.movie.movie_id)} height={420} />
      </div>

      <div className="card">
        <h2>Comment le score est calculé</h2>
        <p className="formula">{result.scoring_formula}</p>
        <details>
          <summary>Classement détaillé (top {result.ranking.length})</summary>
          <table className="ranking">
            <thead>
              <tr><th>#</th><th>Film</th><th>Catégorie</th><th>Final</th><th>Sémantique</th><th>Lexical</th></tr>
            </thead>
            <tbody>
              {result.ranking.map((r, i) => (
                <tr key={r.movie_id}>
                  <td>{i + 1}</td><td>{r.title}</td><td>{r.category}</td><td>{pct(r.final_score)}</td><td>{pct(r.semantic_score)}</td><td>{pct(r.lexical_baseline)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </details>
      </div>

      <div className="actions">
        <button type="button" className="ghost" onClick={onReset}>Recommencer le questionnaire</button>
      </div>
    </div>
  );
}
