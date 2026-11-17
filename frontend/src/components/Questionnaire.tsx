import { useState } from "react";
import type { Era, Mood, Options, QuestionnaireAnswers } from "../types";

interface Props {
  options: Options;
  answers: QuestionnaireAnswers;
  onChange: (a: QuestionnaireAnswers) => void;
  onSubmit: () => void;
  loading: boolean;
}

const STEPS = ["Vos envies (texte libre)", "Genres et thèmes", "Préférences", "Questions guidées"];

const ERAS: { value: Era; label: string }[] = [
  { value: "indifferent", label: "Peu importe" },
  { value: "futur", label: "Futur" },
  { value: "contemporain", label: "De nos jours" },
  { value: "historique", label: "Époque passée" },
  { value: "intemporel", label: "Univers imaginaire" },
];

const MOODS: { value: Mood; label: string }[] = [
  { value: "indifferent", label: "Peu importe" },
  { value: "leger", label: "Légère" },
  { value: "emouvant", label: "Émouvante" },
  { value: "sombre", label: "Sombre" },
  { value: "intense", label: "Intense" },
  { value: "contemplatif", label: "Contemplative" },
];

/** Échelle de Likert 1-5 */
function Likert({ label, hint, value, onChange }: { label: string; hint: string; value: number; onChange: (v: number) => void }) {
  return (
    <div className="likert">
      <div>
        <strong>{label}</strong>
        <small style={{ display: "block", color: "var(--muted)" }}>{hint}</small>
      </div>
      <div className="scale">
        {[1, 2, 3, 4, 5].map((n) => (
          <button key={n} type="button" className={n === value ? "on" : ""} onClick={() => onChange(n)} aria-label={`${label} : ${n}`}>
            {n}
          </button>
        ))}
      </div>
    </div>
  );
}

/** Boutons radio (choix simple) */
function Radio<T extends string>({ options, value, onChange }: { options: { value: T; label: string }[]; value: T; onChange: (v: T) => void }) {
  return (
    <div className="radio-row">
      {options.map((o) => (
        <button key={o.value} type="button" className={o.value === value ? "on" : ""} onClick={() => onChange(o.value)}>
          {o.label}
        </button>
      ))}
    </div>
  );
}

/** Question guidée oui / non / sans avis */
function YesNo({ label, value, onChange }: { label: string; value: boolean | null; onChange: (v: boolean | null) => void }) {
  return (
    <label className="field">
      <span>{label}</span>
      <div className="radio-row">
        <button type="button" className={value === true ? "on" : ""} onClick={() => onChange(true)}>Oui</button>
        <button type="button" className={value === false ? "on" : ""} onClick={() => onChange(false)}>Non</button>
        <button type="button" className={value === null ? "on" : ""} onClick={() => onChange(null)}>Sans avis</button>
      </div>
    </label>
  );
}

function toggle(list: string[], item: string): string[] {
  return list.includes(item) ? list.filter((x) => x !== item) : [...list, item];
}

export default function Questionnaire({ options, answers, onChange, onSubmit, loading }: Props) {
  const [step, setStep] = useState(0);
  const set = <K extends keyof QuestionnaireAnswers>(key: K, value: QuestionnaireAnswers[K]) => onChange({ ...answers, [key]: value });

  const descriptionOk = answers.description.trim().length >= 10;
  const last = step === STEPS.length - 1;

  return (
    <div>
      <div className="stepper">
        {STEPS.map((s, i) => (
          <div key={s} className={`step ${i === step ? "active" : i < step ? "done" : ""}`}>
            {i + 1}. {s}
          </div>
        ))}
      </div>

      {step === 0 && (
        <div className="card">
          <h2>Décrivez le film que vous aimeriez voir</h2>
          <p className="hint">Ces réponses libres sont encodées par un modèle SBERT et comparées sémantiquement aux synopsis du catalogue.</p>
          <label className="field">
            <span>Votre envie du moment *</span>
            <small>Ex. : « J'aimerais un film de science-fiction émouvant qui explore l'IA et les relations humaines. »</small>
            <textarea rows={4} value={answers.description} onChange={(e) => set("description", e.target.value)} placeholder="Au moins une phrase…" />
          </label>
          <label className="field">
            <span>Un film qui vous a marqué, et pourquoi</span>
            <small>Optionnel. Aide à préciser votre profil.</small>
            <textarea rows={2} value={answers.favorite_memory} onChange={(e) => set("favorite_memory", e.target.value)} />
          </label>
          <label className="field">
            <span>Ce que vous voulez ressentir en sortant du film</span>
            <small>Optionnel. Comparé à l'atmosphère de chaque film.</small>
            <textarea rows={2} value={answers.desired_feeling} onChange={(e) => set("desired_feeling", e.target.value)} />
          </label>
        </div>
      )}

      {step === 1 && (
        <div className="card">
          <h2>Genres et thèmes</h2>
          <p className="hint">Cases à cocher. Les thèmes cochés sont aussi comparés sémantiquement aux thèmes des films.</p>
          <label className="field">
            <span>Genres souhaités</span>
            <div className="chips">
              {options.genres.map((g) => (
                <span key={g} className={`chip ${answers.genres.includes(g) ? "on" : ""}`} onClick={() => set("genres", toggle(answers.genres, g))}>
                  {g}
                </span>
              ))}
            </div>
          </label>
          <label className="field">
            <span>Thèmes qui vous attirent</span>
            <div className="chips">
              {options.themes.map((t) => (
                <span key={t} className={`chip ${answers.themes.includes(t) ? "on" : ""}`} onClick={() => set("themes", toggle(answers.themes, t))}>
                  {t}
                </span>
              ))}
            </div>
          </label>
          <label className="field">
            <span>Genres à éviter absolument</span>
            <small>Filtre dur : ces films sont retirés du classement.</small>
            <div className="chips">
              {options.categories.map((g) => (
                <span key={g} className={`chip ${answers.excluded_genres.includes(g) ? "off" : ""}`} onClick={() => set("excluded_genres", toggle(answers.excluded_genres, g))}>
                  {g}
                </span>
              ))}
            </div>
          </label>
        </div>
      )}

      {step === 2 && (
        <div className="card">
          <h2>Vos préférences</h2>
          <p className="hint">Échelles de Likert (1 = pas du tout, 5 = énormément) et choix simples.</p>
          <Likert label="Importance de l'émotion" hint="Un film qui vous touche" value={answers.importance_emotion} onChange={(v) => set("importance_emotion", v)} />
          <Likert label="Importance du rythme" hint="Action, tension, suspense" value={answers.importance_rhythm} onChange={(v) => set("importance_rhythm", v)} />
          <Likert label="Importance de l'atmosphère" hint="Pondère la comparaison des ambiances" value={answers.importance_atmosphere} onChange={(v) => set("importance_atmosphere", v)} />
          <Likert label="Tolérance aux contenus sombres" hint="Violence, horreur, sujets durs" value={answers.openness_dark} onChange={(v) => set("openness_dark", v)} />
          <label className="field">
            <span>Atmosphère recherchée</span>
            <Radio options={MOODS} value={answers.mood} onChange={(v) => set("mood", v)} />
          </label>
          <label className="field">
            <span>Cadre temporel</span>
            <Radio options={ERAS} value={answers.era} onChange={(v) => set("era", v)} />
          </label>
        </div>
      )}

      {step === 3 && (
        <div className="card">
          <h2>Quelques questions guidées</h2>
          <p className="hint">Ces réponses enrichissent votre profil textuel et ajustent les filtres.</p>
          <YesNo label="Souhaitez-vous une fin heureuse ?" value={answers.wants_happy_ending} onChange={(v) => set("wants_happy_ending", v)} />
          <YesNo label="Aimez-vous les retournements de situation ?" value={answers.likes_twists} onChange={(v) => set("likes_twists", v)} />
          <label className="field">
            <span>Êtes-vous ouvert aux films d'animation ?</span>
            <div className="radio-row">
              <button type="button" className={answers.open_to_animation ? "on" : ""} onClick={() => set("open_to_animation", true)}>Oui</button>
              <button type="button" className={!answers.open_to_animation ? "on" : ""} onClick={() => set("open_to_animation", false)}>Non</button>
            </div>
          </label>
        </div>
      )}

      <div className="actions">
        <button type="button" className="ghost" disabled={step === 0} onClick={() => setStep(step - 1)}>
          Précédent
        </button>
        {last ? (
          <button type="button" className="primary" disabled={!descriptionOk || loading} onClick={onSubmit}>
            {loading && <span className="spinner" />}
            Obtenir mes recommandations
          </button>
        ) : (
          <button type="button" className="primary" disabled={step === 0 && !descriptionOk} onClick={() => setStep(step + 1)}>
            Suivant
          </button>
        )}
      </div>
      {!descriptionOk && step === 0 && <p className="hint" style={{ marginTop: 8 }}>La description doit faire au moins 10 caractères.</p>}
    </div>
  );
}
