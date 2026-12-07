import { useState, type FormEvent } from "react";
import { api } from "../api";
import { DEFAULT_ANSWERS, type ChatMessage, type ChatProfile, type ChatResponse } from "../types";
import Results from "./Results";

const initial: ChatMessage = { role: "assistant", content: "Quel genre d’histoire aimeriez-vous regarder ce soir ?" };

export default function ChatAssistant() {
  const [history, setHistory] = useState<ChatMessage[]>([initial]);
  const [answers, setAnswers] = useState<ChatProfile>(DEFAULT_ANSWERS);
  const [turn, setTurn] = useState<ChatResponse | null>(null);
  const [draft, setDraft] = useState("");
  const [pending, setPending] = useState("");
  const [error, setError] = useState("");

  async function send(event: FormEvent) {
    event.preventDefault();
    const message = draft.trim();
    if (!message || pending) return;
    setError("");
    setPending(message);
    try {
      const next = await api.chat(message, history, answers);
      // Valider le tour entier avant d'ajouter la réponse : un échec peut être retenté.
      setHistory([...history, { role: "user", content: message }, { role: "assistant", content: next.reply }]);
      setAnswers(next.answers);
      setTurn(next);
      setDraft("");
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setPending("");
    }
  }

  function reset() {
    setHistory([initial]);
    setAnswers(DEFAULT_ANSWERS);
    setTurn(null);
    setDraft("");
    setError("");
  }

  return <>
    <section className="card chat" aria-labelledby="chat-title">
      <h2 id="chat-title">Vos envies de cinéma</h2>
      <p className="hint">Vous pouvez préciser votre envie, changer d’avis ou demander des films à tout moment.</p>
      <div className="chat-log" role="log" aria-label="Conversation">
        {history.map((m, i) => <p className={`bubble ${m.role}`} key={i}>
          <strong>{m.role === "user" ? "Vous" : "CinéSens"}</strong>{m.content}
        </p>)}
        {pending && <p className="bubble user"><strong>Vous</strong>{pending}</p>}
      </div>
      <form onSubmit={send}>
        <label className="field"><span>Votre message</span>
          <input type="text" maxLength={2000} value={draft} disabled={!!pending}
            onChange={(e) => setDraft(e.target.value)} />
        </label>
        <div className="chat-actions">
          <button type="submit" className="primary" disabled={!draft.trim() || !!pending}>Envoyer</button>
          <small>Le modèle local peut prendre 15 à 30 secondes.</small>
        </div>
        {pending && <p role="status"><span className="spinner" /> Recherche en cours…</p>}
        {error && <p role="alert" className="error">{error}</p>}
      </form>
    </section>
    {/* Le composant du questionnaire affiche le même résultat et les explications du bonus A. */}
    {turn?.recommendations && !pending && <Results key={history.length} result={turn.recommendations}
      answers={{ ...answers, favorite_memory: answers.favorite_memory ?? "", desired_feeling: answers.desired_feeling ?? "" }}
      onReset={reset} />}
  </>;
}
