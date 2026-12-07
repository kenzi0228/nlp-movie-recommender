import { useEffect, useState } from "react";
import { api } from "./api";
import ChatAssistant from "./components/ChatAssistant";
import Questionnaire from "./components/Questionnaire";
import Results from "./components/Results";
import Explorer from "./components/Explorer";
import { DEFAULT_ANSWERS, type Options, type QuestionnaireAnswers, type RecommendationResponse } from "./types";

export default function App() {
  const [mode, setMode] = useState<"questionnaire" | "chat">("questionnaire");
  const [options, setOptions] = useState<Options | null>(null);
  const [answers, setAnswers] = useState<QuestionnaireAnswers>(DEFAULT_ANSWERS);
  const [result, setResult] = useState<RecommendationResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  // Onglet affiché : parcours de recommandation (questionnaire / résultats) ou exploration de la carte.
  const [view, setView] = useState<"recommend" | "explore">("recommend");

  useEffect(() => {
    api.options().then(setOptions).catch((e: Error) => setError(e.message));
  }, []);

  async function submit() {
    setLoading(true);
    setError(null);
    try {
      const res = await api.recommend(answers);
      setResult(res);
      window.scrollTo({ top: 0, behavior: "smooth" });
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setLoading(false);
    }
  }

  function reset() {
    setResult(null);
    setAnswers(DEFAULT_ANSWERS);
  }

  return (
    <div className="container">
      <header className="hero">
        <h1>
          Ciné<span>Sens</span>
        </h1>
        <p>Décrivez le film dont vous avez envie : l'analyse sémantique fait le reste.</p>
        <nav className="tabs">
          <button type="button" className={view === "recommend" ? "on" : ""} onClick={() => setView("recommend")}>
            Recommandation
          </button>
          <button type="button" className={view === "explore" ? "on" : ""} onClick={() => setView("explore")}>
            Explorer
          </button>
        </nav>
      </header>

      {error && <p className="error">{error}</p>}

      {/* Onglet Explorer (carte de similarité) ou onglet Recommandation, lui-même
          proposé en deux modes : questionnaire ou conversation. */}
      {view === "explore" ? (
        <Explorer />
      ) : (
        <>
          {/* Les deux parcours conservent leurs réponses pendant un changement de mode. */}
          <nav className="radio-row mode-switch" aria-label="Mode de recommandation">
            <button className={mode === "questionnaire" ? "on" : ""} aria-pressed={mode === "questionnaire"}
              onClick={() => setMode("questionnaire")}>Questionnaire</button>
            <button className={mode === "chat" ? "on" : ""} aria-pressed={mode === "chat"}
              onClick={() => setMode("chat")}>Mode conversation</button>
          </nav>
          <div hidden={mode !== "chat"}><ChatAssistant /></div>
          <div hidden={mode !== "questionnaire"}>
            {result ? (
              <Results result={result} answers={answers} onReset={reset} />
            ) : options ? (
              <Questionnaire options={options} answers={answers} onChange={setAnswers} onSubmit={submit} loading={loading} />
            ) : (
              <p>
                <span className="spinner" /> Chargement du questionnaire…
              </p>
            )}
          </div>
        </>
      )}
    </div>
  );
}
