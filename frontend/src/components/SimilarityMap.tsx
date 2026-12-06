/**
 * Carte de similarité sémantique du catalogue.
 *
 * Chaque point est un film (3 000 plus votés) placé par UMAP à partir de
 * l'embedding SBERT de son synopsis : deux films proches sur la carte ont des
 * synopsis de sens proche. La couleur (et la forme au-delà de 8 clusters)
 * indique le cluster KMeans, calculé dans l'espace d'origine à 384 dimensions.
 *
 * Interactions :
 *  - survol d'un point : titre, année, cluster ;
 *  - survol / clic sur la légende : met un cluster en avant (les autres s'estompent) ;
 *  - clic sur un film (ou recherche par titre) : panneau des 10 films les plus
 *    similaires (GET /similar), surlignés sur la carte s'ils y figurent.
 *  - `highlightIds` (optionnel) : films à mettre en évidence, par exemple les
 *    3 recommandations sur la page de résultats.
 */
import { useEffect, useMemo, useState } from "react";
import { ResponsiveContainer, Scatter, ScatterChart, Tooltip, XAxis, YAxis, ZAxis } from "recharts";
import { api } from "../api";
import type { MapCluster, MapPoint, SimilarResponse, SimilarityMapData } from "../types";

interface Props {
  /** Films à surligner (ex. recommandations). */
  highlightIds?: string[];
  /** Hauteur du graphique en pixels. */
  height?: number;
}

// Palette catégorielle validée pour fond sombre (ordre fixe, jamais recyclé
// en couleur générée). Au-delà de 8 clusters, la forme du marqueur change :
// l'identité d'un cluster est alors portée par le couple couleur + forme,
// et le numéro affiché au centre de chaque cluster sur la carte.
const PALETTE = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"];
const SHAPES = ["circle", "triangle", "diamond", "square"] as const;
const clusterColor = (id: number) => PALETTE[id % PALETTE.length];
const clusterShape = (id: number) => SHAPES[Math.floor(id / PALETTE.length) % SHAPES.length];

// La carte est statique : un seul chargement partagé par toutes les instances
// (vue Explorer et page de résultats).
let mapPromise: Promise<SimilarityMapData> | null = null;
function loadMap(): Promise<SimilarityMapData> {
  if (!mapPromise) mapPromise = api.map().catch((e) => { mapPromise = null; throw e; });
  return mapPromise;
}

/** Infobulle au survol d'un point. */
function PointTooltip({ active, payload, clusters }: {
  active?: boolean;
  payload?: { payload: MapPoint & { label?: string } }[];
  clusters: Map<number, MapCluster>;
}) {
  if (!active || !payload?.length) return null;
  const p = payload[0].payload;
  if (p.movie_id === undefined) return null; // étiquette de cluster, pas un film
  return (
    <div className="map-tooltip">
      <b>{p.title}</b> ({p.year})
      <div>{p.category}</div>
      <div className="muted">Cluster {p.cluster + 1} : {clusters.get(p.cluster)?.name}</div>
    </div>
  );
}

/** Marqueur texte : numéro du cluster affiché à son centre. */
function ClusterLabel(props: { cx?: number; cy?: number; payload?: { label: string } }) {
  const { cx = 0, cy = 0, payload } = props;
  return (
    <text x={cx} y={cy} textAnchor="middle" dominantBaseline="central" className="map-cluster-label">
      {payload?.label}
    </text>
  );
}

export default function SimilarityMap({ highlightIds = [], height = 520 }: Props) {
  const [data, setData] = useState<SimilarityMapData | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [focusCluster, setFocusCluster] = useState<number | null>(null); // fixé par clic sur la légende
  const [hoverCluster, setHoverCluster] = useState<number | null>(null); // survol de la légende
  const [selected, setSelected] = useState<string | null>(null);
  const [similar, setSimilar] = useState<SimilarResponse | null>(null);
  const [loadingSimilar, setLoadingSimilar] = useState(false);
  const [query, setQuery] = useState("");

  useEffect(() => {
    loadMap().then(setData).catch((e: Error) => setError(e.message));
  }, []);

  // Voisins du film sélectionné (appel API à chaque nouvelle sélection).
  useEffect(() => {
    if (!selected) return;
    let cancelled = false;
    setLoadingSimilar(true);
    api.similar(selected, 10)
      .then((r) => { if (!cancelled) setSimilar(r); })
      .catch((e: Error) => { if (!cancelled) setError(e.message); })
      .finally(() => { if (!cancelled) setLoadingSimilar(false); });
    return () => { cancelled = true; };
  }, [selected]);

  // Index et regroupements calculés une seule fois par chargement de la carte.
  const derived = useMemo(() => {
    if (!data) return null;
    const byId = new Map(data.movies.map((m) => [m.movie_id, m]));
    const clusters = new Map(data.clusters.map((c) => [c.id, c]));
    const groups = new Map<number, MapPoint[]>();
    for (const m of data.movies) {
      if (!groups.has(m.cluster)) groups.set(m.cluster, []);
      groups.get(m.cluster)!.push(m);
    }
    // Centre d'un cluster = médiane des coordonnées (robuste aux points isolés).
    const median = (v: number[]) => [...v].sort((a, b) => a - b)[Math.floor(v.length / 2)];
    const centers = data.clusters.map((c) => {
      const pts = groups.get(c.id) ?? [];
      return { x: median(pts.map((p) => p.x)), y: median(pts.map((p) => p.y)), label: String(c.id + 1) };
    });
    return { byId, clusters, groups, centers };
  }, [data]);

  if (error && !data) return <p className="error">Carte indisponible : {error}</p>;
  if (!data || !derived) return <p><span className="spinner" /> Chargement de la carte…</p>;

  const active = hoverCluster ?? focusCluster;
  // Points à surligner : recommandations, film sélectionné et ses voisins présents sur la carte.
  const selectedPoint = selected ? derived.byId.get(selected) : undefined;
  // Marqueurs dorés : recommandations (étiquette « #rang titre ») puis film sélectionné.
  // Deux points très proches auraient des étiquettes superposées : chaque étiquette
  // descend d'une ligne par point déjà placé à moins de 0,05 (coordonnées normalisées).
  const goldBase = [
    ...highlightIds.flatMap((id, i) => {
      const p = derived.byId.get(id);
      return p ? [{ ...p, label: `#${i + 1} ${p.title}` }] : [];
    }),
    ...(selectedPoint && !highlightIds.includes(selectedPoint.movie_id)
      ? [{ ...selectedPoint, label: selectedPoint.title }] : []),
  ];
  const gold = goldBase.map((p, i) => ({
    ...p,
    dy: 15 * goldBase.slice(0, i).filter((q) => Math.hypot(q.x - p.x, q.y - p.y) < 0.05).length,
  }));
  const neighbourPoints = (similar?.similar ?? [])
    .map((s) => derived.byId.get(s.movie_id))
    .filter(Boolean) as MapPoint[];

  // Recherche par titre (insensible à la casse) parmi les films de la carte.
  const matches = query.trim().length >= 2
    ? data.movies.filter((m) => m.title.toLowerCase().includes(query.trim().toLowerCase())).slice(0, 8)
    : [];

  const select = (id: string) => { setSelected(id); setQuery(""); };
  const onPointClick = (p: { payload?: MapPoint }) => { if (p?.payload?.movie_id) select(p.payload.movie_id); };

  return (
    <div className="simmap">
      <div className="simmap-main">
        <div className="simmap-search">
          <input
            type="text"
            placeholder="Chercher un film sur la carte (ex. Inception)…"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            aria-label="Chercher un film"
          />
          {matches.length > 0 && (
            <ul className="simmap-matches">
              {matches.map((m) => (
                <li key={m.movie_id}>
                  <button type="button" onClick={() => select(m.movie_id)}>{m.title} ({m.year})</button>
                </li>
              ))}
            </ul>
          )}
        </div>

        <ResponsiveContainer width="100%" height={height}>
          <ScatterChart margin={{ top: 10, right: 10, bottom: 10, left: 10 }}>
            {/* Axes masqués : les coordonnées UMAP n'ont pas d'unité, seules les distances comptent. */}
            <XAxis type="number" dataKey="x" domain={[-0.02, 1.02]} hide />
            <YAxis type="number" dataKey="y" domain={[-0.02, 1.02]} hide />
            <ZAxis range={[22, 22]} />
            <Tooltip
              content={<PointTooltip clusters={derived.clusters} />}
              cursor={false}
              isAnimationActive={false}
            />
            {/* Un nuage par cluster : couleur + forme propres, estompé si un autre cluster est mis en avant. */}
            {data.clusters.map((c) => (
              <Scatter
                key={c.id}
                name={c.name}
                data={derived.groups.get(c.id)}
                fill={clusterColor(c.id)}
                shape={clusterShape(c.id)}
                fillOpacity={active === null || active === c.id ? 0.75 : 0.08}
                isAnimationActive={false}
                onClick={onPointClick}
                style={{ cursor: "pointer" }}
              />
            ))}
            {/* Numéro de chaque cluster à son centre (identité lisible sans la couleur). */}
            <Scatter data={derived.centers} shape={<ClusterLabel />} isAnimationActive={false} />
            {/* Voisins du film sélectionné : anneau clair. */}
            <Scatter
              data={neighbourPoints}
              shape={(p: { cx?: number; cy?: number }) => (
                <circle cx={p.cx} cy={p.cy} r={6} fill="none" stroke="#e8eaf0" strokeWidth={2} />
              )}
              isAnimationActive={false}
              onClick={onPointClick}
            />
            {/* Films mis en évidence (recommandations) puis film sélectionné : gros marqueur doré. */}
            {gold.length > 0 && (
              <Scatter
                data={gold}
                shape={(p: { cx?: number; cy?: number }) => (
                  <circle cx={p.cx} cy={p.cy} r={9} fill="#f5b942" stroke="#171a21" strokeWidth={2} />
                )}
                isAnimationActive={false}
                onClick={onPointClick}
              />
            )}
            {/* Étiquettes dessinées après tous les marqueurs, pour qu'aucun cercle ne les masque. */}
            {gold.length > 0 && (
              <Scatter
                data={gold}
                shape={(p: { cx?: number; cy?: number; payload?: { label: string; dy: number } }) => (
                  <text x={(p.cx ?? 0) + 12} y={(p.cy ?? 0) + (p.payload?.dy ?? 0)} dominantBaseline="central"
                    className="map-point-label">
                    {p.payload?.label}
                  </text>
                )}
                isAnimationActive={false}
              />
            )}
          </ScatterChart>
        </ResponsiveContainer>

        {/* Légende : survol = aperçu, clic = mise en avant persistante (re-clic pour annuler). */}
        <ul className="simmap-legend">
          {data.clusters.map((c) => (
            <li key={c.id}>
              <button
                type="button"
                className={focusCluster === c.id ? "on" : ""}
                onMouseEnter={() => setHoverCluster(c.id)}
                onMouseLeave={() => setHoverCluster(null)}
                onClick={() => setFocusCluster(focusCluster === c.id ? null : c.id)}
                title={`Exemples : ${c.examples.join(", ")}`}
              >
                <svg width="12" height="12" aria-hidden="true">
                  <LegendMark id={c.id} />
                </svg>
                <span className="num">{c.id + 1}</span> {c.name} <span className="muted">({c.size})</span>
              </button>
            </li>
          ))}
        </ul>
        <p className="hint">
          {data.meta.n_movies} films les plus votés · projection {data.meta.method.toUpperCase()} des
          embeddings SBERT des synopsis · {data.meta.k} clusters KMeans (silhouette{" "}
          {data.meta.silhouette.toFixed(3)}). Deux films proches ont des synopsis de sens proche.
        </p>
      </div>

      <aside className="simmap-panel">
        {!selected && (
          <p className="hint">Cliquez sur un film de la carte (ou cherchez-le) pour voir ses 10 films les plus similaires.</p>
        )}
        {selected && (
          <>
            <div className="simmap-panel-head">
              <h3>{similar?.movie.title ?? selectedPoint?.title}</h3>
              <button type="button" className="ghost small" onClick={() => { setSelected(null); setSimilar(null); }}>
                Fermer
              </button>
            </div>
            {similar && (
              <>
                <div className="meta">
                  {similar.movie.year} · {similar.movie.genres.join(", ")}
                  {selectedPoint && <> · cluster {selectedPoint.cluster + 1}</>}
                </div>
                <p className="synopsis">{similar.movie.synopsis}</p>
              </>
            )}
            <h4>Films les plus similaires (cosinus des synopsis)</h4>
            {loadingSimilar && <p><span className="spinner" /> Calcul…</p>}
            <ol className="simmap-similar">
              {similar?.similar.map((s) => (
                <li key={s.movie_id}>
                  <button type="button" onClick={() => select(s.movie_id)} title="Voir ses voisins">
                    <span className="title">{s.title}</span> <span className="muted">({s.year})</span>
                  </button>
                  <div className="scorebar"><div style={{ width: `${Math.max(0, s.score) * 100}%` }} /></div>
                  <span className="score">{s.score.toFixed(2)}</span>
                  {!derived.byId.has(s.movie_id) && <span className="muted small"> hors carte</span>}
                </li>
              ))}
            </ol>
          </>
        )}
      </aside>
    </div>
  );
}

/** Pastille de légende reproduisant la couleur et la forme du cluster. */
function LegendMark({ id }: { id: number }) {
  const fill = clusterColor(id);
  switch (clusterShape(id)) {
    case "triangle":
      return <polygon points="6,1 11,11 1,11" fill={fill} />;
    case "diamond":
      return <polygon points="6,0 12,6 6,12 0,6" fill={fill} />;
    case "square":
      return <rect x="1" y="1" width="10" height="10" fill={fill} />;
    default:
      return <circle cx="6" cy="6" r="5" fill={fill} />;
  }
}
