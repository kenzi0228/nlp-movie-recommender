/**
 * Vue « Explorer » : carte de similarité du catalogue et films similaires.
 * Indépendante du questionnaire : on peut l'ouvrir à tout moment depuis l'onglet.
 */
import SimilarityMap from "./SimilarityMap";

export default function Explorer() {
  return (
    <div className="card">
      <h2>Carte de similarité du catalogue</h2>
      <p className="hint">
        Chaque point est un film. Sa position vient de l'embedding SBERT de son synopsis, réduit en 2D par UMAP :
        les films voisins racontent des histoires de sens proche, même sans mot commun. Les couleurs sont les
        clusters sémantiques (KMeans), nommés d'après leurs thèmes TMDB les plus caractéristiques.
      </p>
      <SimilarityMap />
    </div>
  );
}
