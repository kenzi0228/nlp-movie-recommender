# -*- coding: utf-8 -*-
"""
Génère `movies.csv`, le jeu de données de référence du projet (58 films).

Chaque film est décrit par des champs textuels riches pour permettre une
comparaison sémantique (et non un simple matching de mots-clés) :
  - Synopsis : description en langage naturel (2-3 phrases)
  - Themes   : thèmes principaux séparés par ";"
  - Mood     : atmosphère émotionnelle séparée par ";"
  - Keywords : expressions descriptives séparées par ";"
  - Category : grande famille (bloc thématique) utilisée pour l'agrégation
  - Genre    : genres détaillés séparés par ";"
  - Era      : période / cadre temporel

Origine : dataset construit manuellement par l'équipe à partir de synopsis
reformulés (films largement connus), afin de garantir des textes homogènes,
en français, et couvrant 10 catégories équilibrées.

Usage : python build_dataset.py  -> écrit movies.csv à côté du script.
"""
import csv
from pathlib import Path

MOVIES: list[dict] = []


def add(title, year, cat, genre, era, synopsis, themes, mood, kw):
    MOVIES.append(dict(Title=title, Year=year, Category=cat, Genre=genre, Era=era,
                       Synopsis=synopsis, Themes=themes, Mood=mood, Keywords=kw))


# ---------------------------------------------------------------- Science-fiction
add("Her", 2013, "Science-fiction", "Science-fiction;Romance;Drame", "Futur proche",
    "Theodore, un écrivain solitaire fraîchement divorcé, fait l'acquisition d'un système d'exploitation doté d'une intelligence artificielle, Samantha. Au fil de leurs conversations, une relation amoureuse inattendue naît entre l'homme et le programme, interrogeant la nature de l'intimité, de la conscience et de la solitude dans une société hyperconnectée.",
    "intelligence artificielle;amour;solitude;technologie;conscience", "mélancolique;tendre;contemplatif", "IA;relation homme-machine;futur proche;romance;solitude urbaine")
add("Blade Runner 2049", 2017, "Science-fiction", "Science-fiction;Thriller;Néo-noir", "Futur",
    "Trente ans après les événements du premier film, l'agent K, un réplicant chargé de traquer ses semblables, découvre un secret enfoui qui pourrait bouleverser l'ordre de la société. Sa quête le mène vers Rick Deckard, disparu depuis des décennies, et vers des questions vertigineuses sur la mémoire, l'identité et ce qui rend un être humain.",
    "intelligence artificielle;identité;mémoire;humanité;dystopie", "sombre;contemplatif;mélancolique", "réplicants;cyberpunk;dystopie;quête d'identité;atmosphère visuelle")
add("Ex Machina", 2014, "Science-fiction", "Science-fiction;Thriller psychologique", "Contemporain",
    "Caleb, jeune programmeur, est invité par le PDG de son entreprise dans une résidence isolée pour évaluer Ava, un robot humanoïde doté d'une intelligence artificielle avancée. Les séances de test se transforment en un jeu de manipulation où chacun doute des intentions des autres, et où la conscience de la machine devient une question de survie.",
    "intelligence artificielle;manipulation;conscience;éthique;huis clos", "tendu;inquiétant;cérébral", "test de Turing;robot;huis clos;manipulation;éthique de l'IA")
add("Interstellar", 2014, "Science-fiction", "Science-fiction;Aventure;Drame", "Futur",
    "Alors que la Terre se meurt, un ancien pilote quitte sa famille pour une mission spatiale à travers un trou de ver, à la recherche d'une planète habitable. Entre relativité du temps, trous noirs et sacrifices, le film mêle vertige scientifique et amour d'un père pour sa fille qui transcende le temps et l'espace.",
    "exploration spatiale;famille;sacrifice;temps;survie de l'humanité", "émouvant;épique;vertigineux", "espace;trou noir;relativité;père et fille;voyage interstellaire")
add("Arrival", 2016, "Science-fiction", "Science-fiction;Drame", "Contemporain",
    "Lorsque douze vaisseaux extraterrestres se posent sur Terre, la linguiste Louise Banks est recrutée pour déchiffrer leur langage. En apprenant à communiquer avec les visiteurs, elle découvre que leur langue modifie sa perception du temps, et doit affronter un choix bouleversant concernant sa propre vie.",
    "langage;communication;temps;deuil;premier contact", "contemplatif;émouvant;mystérieux", "extraterrestres;linguistique;premier contact;perception du temps;choix")
add("Inception", 2010, "Science-fiction", "Science-fiction;Thriller;Action", "Contemporain",
    "Dom Cobb est un voleur spécialisé dans l'extraction de secrets enfouis dans le subconscient pendant le sommeil. Pour retrouver sa famille, il accepte une mission inverse : implanter une idée dans l'esprit d'un héritier. L'équipe plonge dans des rêves imbriqués où la frontière entre réalité et illusion s'efface.",
    "rêve;réalité;culpabilité;mémoire;braquage", "haletant;cérébral;vertigineux", "rêves imbriqués;casse mental;labyrinthe;architecture onirique;twist")
add("The Matrix", 1999, "Science-fiction", "Science-fiction;Action", "Futur",
    "Neo, un hacker, découvre que le monde qu'il connaît est une simulation créée par des machines pour asservir l'humanité. Guidé par Morpheus et Trinity, il doit choisir entre l'illusion confortable et une vérité brutale, et apprendre à maîtriser les règles de la Matrice pour libérer les humains.",
    "réalité simulée;libre arbitre;rébellion;intelligence artificielle;élu", "énergique;sombre;stylisé", "simulation;cyberpunk;kung-fu;pilule rouge;machines")
add("Gattaca", 1997, "Science-fiction", "Science-fiction;Drame;Thriller", "Futur proche",
    "Dans un futur où les enfants sont conçus génétiquement, Vincent, né naturellement et jugé imparfait, usurpe l'identité d'un homme au génome supérieur pour réaliser son rêve de voyager dans l'espace. Une enquête menace de révéler son secret alors qu'il approche du but.",
    "génétique;discrimination;déterminisme;ambition;identité", "froid;élégant;inspirant", "eugénisme;dystopie;usurpation d'identité;espace;volonté")
add("Dune", 2021, "Science-fiction", "Science-fiction;Aventure;Épique", "Futur lointain",
    "Paul Atreides, héritier d'une maison noble, accompagne sa famille sur Arrakis, planète désertique et seule source de l'épice la plus précieuse de l'univers. Trahi par ses rivaux, il doit survivre dans le désert aux côtés des Fremen et accepter un destin plus grand que lui.",
    "destin;pouvoir;écologie;religion;colonialisme", "épique;grandiose;sombre", "désert;épice;vers des sables;prophétie;space opera")
add("Children of Men", 2006, "Science-fiction", "Science-fiction;Thriller;Drame", "Futur proche",
    "En 2027, l'humanité est devenue stérile et le monde sombre dans le chaos. Theo, un fonctionnaire désabusé, se voit confier la protection d'une jeune femme miraculeusement enceinte, qu'il doit conduire en lieu sûr à travers un pays en guerre civile.",
    "espoir;dystopie;survie;immigration;humanité", "sombre;tendu;poignant", "stérilité;plan-séquence;dystopie;réfugiés;espoir")
add("Moon", 2009, "Science-fiction", "Science-fiction;Drame", "Futur proche",
    "Sam Bell termine un contrat de trois ans, seul sur une base lunaire, avec pour unique compagnie une intelligence artificielle nommée GERTY. À quelques semaines de son retour, un accident lui fait découvrir une vérité troublante sur son identité et sur l'entreprise qui l'emploie.",
    "solitude;identité;clonage;intelligence artificielle;exploitation", "mélancolique;claustrophobique;intime", "Lune;isolement;clone;IA bienveillante;huis clos spatial")

# ---------------------------------------------------------------- Drame
add("The Shawshank Redemption", 1994, "Drame", "Drame", "Historique",
    "Condamné à perpétuité pour un double meurtre qu'il nie avoir commis, Andy Dufresne arrive au pénitencier de Shawshank. Au fil des années, grâce à son intelligence et à son amitié avec Red, il conserve son humanité et sa détermination, jusqu'à un dénouement inoubliable.",
    "amitié;espoir;injustice;liberté;résilience", "émouvant;inspirant;lent", "prison;amitié;évasion;espoir;injustice")
add("Forrest Gump", 1994, "Drame", "Drame;Comédie;Romance", "Historique",
    "Forrest Gump, homme simple au grand cœur, traverse sans le vouloir les grands événements de l'histoire américaine, de la guerre du Vietnam à la course à pied à travers le pays, tout en gardant intact son amour pour Jenny, son amie d'enfance.",
    "destin;innocence;amour;histoire américaine;persévérance", "émouvant;drôle;nostalgique", "innocence;Amérique;amour d'enfance;épopée personnelle;feel-good")
add("Manchester by the Sea", 2016, "Drame", "Drame", "Contemporain",
    "Lee, homme à tout faire taciturne, doit retourner dans sa ville natale après la mort de son frère pour s'occuper de son neveu adolescent. Ce retour le confronte à une tragédie passée qu'il n'a jamais surmontée, dans un portrait bouleversant du deuil et de la culpabilité.",
    "deuil;culpabilité;famille;rédemption;traumatisme", "poignant;sobre;mélancolique", "deuil;famille;petite ville;Nouvelle-Angleterre;drame intimiste")
add("Whiplash", 2014, "Drame", "Drame;Musical", "Contemporain",
    "Andrew, jeune batteur de jazz ambitieux, intègre la classe du redoutable professeur Fletcher, dont les méthodes humiliantes poussent ses élèves jusqu'à la rupture. Leur affrontement explore le prix de l'excellence et les limites entre pédagogie et cruauté.",
    "ambition;excellence;abus;musique;obsession", "intense;nerveux;électrisant", "jazz;batterie;mentor tyrannique;perfectionnisme;conservatoire")
add("The Pursuit of Happyness", 2006, "Drame", "Drame;Biographie", "Historique",
    "Chris Gardner, vendeur sans le sou, se retrouve à la rue avec son fils de cinq ans. Il accepte un stage non rémunéré dans une société de courtage et se bat chaque jour pour nourrir son enfant tout en décrochant le poste qui changera leur vie.",
    "persévérance;paternité;pauvreté;rêve américain;résilience", "inspirant;émouvant;chaleureux", "père et fils;sans-abri;réussite;histoire vraie;détermination")
add("Good Will Hunting", 1997, "Drame", "Drame", "Contemporain",
    "Will, génie des mathématiques qui gagne sa vie comme agent d'entretien au MIT, est pris en charge par un psychologue après une bagarre. Leurs séances l'obligent à affronter ses blessures d'enfance et à choisir entre la peur de l'engagement et l'avenir qu'il mérite.",
    "génie;traumatisme;amitié;mentorat;choix de vie", "émouvant;chaleureux;intelligent", "mathématiques;thérapie;Boston;mentor;classe ouvrière")
add("The Social Network", 2010, "Drame", "Drame;Biographie", "Contemporain",
    "Le film retrace la création de Facebook par Mark Zuckerberg à Harvard, et les procès qui ont suivi avec son meilleur ami et les jumeaux Winklevoss. Un portrait acide de l'ambition, de la trahison et de la solitude à l'ère des réseaux sociaux.",
    "ambition;trahison;technologie;amitié;réseaux sociaux", "nerveux;cynique;brillant", "Facebook;Harvard;start-up;procès;dialogues rapides")
add("Nomadland", 2020, "Drame", "Drame", "Contemporain",
    "Après avoir tout perdu lors de la crise économique, Fern, la soixantaine, prend la route dans son van et rejoint la communauté des nomades modernes de l'Ouest américain. Un road movie contemplatif sur la liberté, le deuil et la dignité des oubliés.",
    "liberté;deuil;précarité;communauté;nature", "contemplatif;mélancolique;apaisant", "van;nomades;Ouest américain;paysages;réalisme")

# ---------------------------------------------------------------- Thriller
add("Se7en", 1995, "Thriller", "Thriller;Policier;Horreur", "Contemporain",
    "Deux inspecteurs, l'un sur le point de prendre sa retraite, l'autre fraîchement arrivé, traquent un tueur en série qui met en scène ses meurtres selon les sept péchés capitaux. L'enquête les entraîne dans une spirale de noirceur jusqu'à un final glaçant.",
    "mal;justice;tueur en série;péché;désespoir", "sombre;oppressant;glaçant", "tueur en série;enquête;pluie;sept péchés capitaux;final choc")
add("Gone Girl", 2014, "Thriller", "Thriller;Drame;Mystère", "Contemporain",
    "Le jour de leur cinquième anniversaire de mariage, Amy disparaît et son mari Nick devient le principal suspect aux yeux des médias et de la police. Le récit alterne les points de vue et révèle peu à peu les mensonges d'un couple en apparence parfait.",
    "mariage;manipulation;médias;mensonge;apparences", "tendu;cynique;imprévisible", "disparition;couple toxique;narration non fiable;médias;twist")
add("Prisoners", 2013, "Thriller", "Thriller;Policier;Drame", "Contemporain",
    "Lorsque sa fille et son amie disparaissent, Keller Dover, père désespéré, décide de faire justice lui-même en séquestrant le principal suspect, tandis que l'inspecteur Loki mène une enquête méthodique. Un thriller moral sur les limites que l'on franchit par amour.",
    "enlèvement;justice;morale;paternité;violence", "sombre;angoissant;pesant", "enlèvement d'enfant;vengeance;enquête;dilemme moral;hiver")
add("The Silence of the Lambs", 1991, "Thriller", "Thriller;Horreur;Policier", "Contemporain",
    "La jeune agente du FBI Clarice Starling sollicite l'aide d'Hannibal Lecter, psychiatre cannibale emprisonné, pour capturer un autre tueur en série. Leurs entretiens, tendus et fascinants, deviennent un jeu psychologique dont elle ne sort pas indemne.",
    "psychologie;mal;tueur en série;manipulation;courage", "glaçant;tendu;fascinant", "Hannibal Lecter;FBI;profilage;cannibale;duel psychologique")
add("Zodiac", 2007, "Thriller", "Thriller;Policier;Drame", "Historique",
    "Dans la San Francisco des années 1970, un dessinateur de presse, un journaliste et un inspecteur se consument dans la traque d'un tueur qui nargue la police par des lettres codées. Une enquête obsessionnelle qui s'étire sur des années sans certitude.",
    "obsession;enquête;journalisme;vérité;temps", "lent;obsessionnel;inquiétant", "tueur du Zodiaque;codes;années 70;journalisme;enquête sans fin")
add("No Country for Old Men", 2007, "Thriller", "Thriller;Western;Policier", "Historique",
    "Un chasseur tombe sur une valise de deux millions de dollars au milieu d'un règlement de comptes et s'enfuit, poursuivi par Anton Chigurh, tueur implacable, tandis qu'un vieux shérif contemple, impuissant, la violence d'un monde qu'il ne comprend plus.",
    "violence;destin;hasard;vieillesse;mal", "tendu;aride;fataliste", "Texas;tueur à gages;valise d'argent;western moderne;silence")

# ---------------------------------------------------------------- Comédie
add("The Grand Budapest Hotel", 2014, "Comédie", "Comédie;Aventure;Drame", "Historique",
    "Gustave H., concierge légendaire d'un palace de l'Europe de l'entre-deux-guerres, et son jeune protégé Zero se retrouvent mêlés au vol d'un tableau inestimable et à une querelle d'héritage, dans une course-poursuite burlesque et nostalgique.",
    "amitié;nostalgie;loyauté;Europe;art", "léger;excentrique;nostalgique", "Wes Anderson;hôtel;esthétique symétrique;farce;entre-deux-guerres")
add("Amélie", 2001, "Comédie", "Comédie;Romance", "Contemporain",
    "Amélie Poulain, jeune serveuse à Montmartre, décide secrètement de faire le bien autour d'elle en orchestrant de petits miracles dans la vie des autres, tout en n'osant pas aborder l'homme étrange dont elle est tombée amoureuse.",
    "bonheur;solitude;amour;imagination;bienveillance", "poétique;léger;chaleureux", "Paris;Montmartre;fantaisie;romance timide;feel-good")
add("Intouchables", 2011, "Comédie", "Comédie;Drame", "Contemporain",
    "Philippe, riche aristocrate devenu tétraplégique, engage Driss, jeune de banlieue tout juste sorti de prison, comme auxiliaire de vie. Leur rencontre improbable donne naissance à une amitié joyeuse qui bouscule les préjugés de chacun.",
    "amitié;handicap;différences sociales;humour;liberté", "drôle;chaleureux;émouvant", "histoire vraie;amitié improbable;handicap;banlieue;feel-good")
add("Little Miss Sunshine", 2006, "Comédie", "Comédie;Drame;Road movie", "Contemporain",
    "Une famille dysfonctionnelle traverse les États-Unis dans un vieux van jaune pour emmener la petite Olive à un concours de beauté. Entre pannes, deuils et crises, chacun se révèle, dans une comédie douce-amère sur l'échec et l'acceptation.",
    "famille;échec;acceptation;voyage;différence", "drôle;tendre;douce-amer", "road trip;famille dysfonctionnelle;van;concours;comédie indépendante")
add("The Truman Show", 1998, "Comédie", "Comédie;Drame;Science-fiction", "Contemporain",
    "Truman Burbank mène une vie paisible sans savoir qu'il est, depuis sa naissance, la vedette d'une émission de téléréalité diffusée en continu dans le monde entier. Des détails étranges le poussent à douter de sa réalité et à chercher la sortie.",
    "réalité;liberté;médias;manipulation;identité", "doux-amer;ironique;émouvant", "téléréalité;monde factice;libre arbitre;satire;évasion")
add("Groundhog Day", 1993, "Comédie", "Comédie;Romance;Fantastique", "Contemporain",
    "Phil, présentateur météo cynique, se retrouve coincé à revivre indéfiniment la même journée dans une petite ville. D'abord désespéré, il finit par utiliser cette boucle pour devenir meilleur et conquérir le cœur de sa collègue Rita.",
    "boucle temporelle;rédemption;amour;sens de la vie;changement", "drôle;léger;réconfortant", "jour sans fin;boucle temporelle;comédie romantique;petite ville;seconde chance")

# ---------------------------------------------------------------- Animation
add("Spirited Away", 2001, "Animation", "Animation;Fantastique;Aventure", "Intemporel",
    "Chihiro, dix ans, se retrouve piégée dans un monde d'esprits après que ses parents ont été transformés en cochons. Employée dans un établissement de bains pour divinités, elle doit faire preuve de courage et de bonté pour retrouver sa liberté et sauver sa famille.",
    "passage à l'âge adulte;courage;monde des esprits;famille;identité", "merveilleux;onirique;envoûtant", "Miyazaki;bains des esprits;Japon;monde parallèle;enfance")
add("Inside Out", 2015, "Animation", "Animation;Comédie;Famille", "Contemporain",
    "Dans la tête de Riley, onze ans, cinq émotions personnifiées pilotent ses réactions. Lorsque Joie et Tristesse se perdent loin du quartier général après un déménagement, l'équilibre émotionnel de la fillette vacille, révélant l'importance de la tristesse.",
    "émotions;grandir;famille;tristesse;mémoire", "tendre;drôle;émouvant", "Pixar;émotions personnifiées;enfance;déménagement;psychologie")
add("Coco", 2017, "Animation", "Animation;Musical;Famille", "Contemporain",
    "Miguel, jeune Mexicain passionné de musique malgré l'interdit familial, se retrouve au pays des morts le jour de la fête des Morts. Pour revenir, il doit obtenir la bénédiction d'un ancêtre et découvre la vérité sur l'histoire de sa famille.",
    "famille;mémoire;mort;musique;traditions", "chaleureux;coloré;émouvant", "Día de los Muertos;Mexique;guitare;ancêtres;Pixar")
add("Your Name", 2016, "Animation", "Animation;Romance;Fantastique", "Contemporain",
    "Mitsuha, lycéenne d'un village de montagne, et Taki, lycéen de Tokyo, se réveillent régulièrement dans le corps de l'autre sans explication. Lorsqu'ils cherchent à se rencontrer, ils découvrent qu'un drame les sépare et tentent de le conjurer.",
    "amour;destin;temps;mémoire;catastrophe", "poétique;émouvant;lumineux", "échange de corps;comète;Japon;romance adolescente;animation japonaise")
add("Toy Story", 1995, "Animation", "Animation;Comédie;Aventure", "Contemporain",
    "Woody, cow-boy jouet préféré du petit Andy, voit sa place menacée par l'arrivée de Buzz l'Éclair, figurine spatiale convaincue d'être un vrai ranger de l'espace. Leur rivalité se transforme en amitié lorsqu'ils doivent rentrer à la maison ensemble.",
    "amitié;jalousie;loyauté;enfance;identité", "drôle;chaleureux;aventureux", "jouets vivants;Pixar;Buzz l'Éclair;amitié;premier film en images de synthèse")
add("Wall-E", 2008, "Animation", "Animation;Science-fiction;Romance", "Futur",
    "Sur une Terre abandonnée et couverte de déchets, le petit robot Wall-E poursuit inlassablement sa mission de nettoyage, jusqu'à l'arrivée d'Eve, une sonde moderne dont il tombe amoureux. Leur voyage les mène jusqu'aux derniers humains, devenus passifs, et rappelle la valeur de la curiosité et de la tendresse.",
    "écologie;amour;robots;consumérisme;solitude", "tendre;poétique;drôle", "robot;Terre abandonnée;écologie;romance muette;Pixar")

# ---------------------------------------------------------------- Horreur
add("Get Out", 2017, "Horreur", "Horreur;Thriller;Satire", "Contemporain",
    "Chris, jeune photographe afro-américain, accompagne sa petite amie blanche chez ses parents pour un week-end. L'accueil chaleureux cache un malaise grandissant, puis une horreur méthodique qui fait du racisme ordinaire la matière d'un cauchemar.",
    "racisme;manipulation;famille;peur;identité", "angoissant;satirique;dérangeant", "horreur sociale;hypnose;banlieue riche;satire raciale;twist")
add("Hereditary", 2018, "Horreur", "Horreur;Drame", "Contemporain",
    "Après la mort de la grand-mère, la famille Graham est frappée par une série de tragédies et de phénomènes inexplicables. Annie, la mère, découvre que des secrets anciens pèsent sur leur lignée, dans une descente aux enfers où le deuil se mêle à l'occulte.",
    "deuil;famille;occulte;hérédité;folie", "terrifiant;oppressant;désespéré", "possession;secte;drame familial;horreur psychologique;malaise")
add("The Shining", 1980, "Horreur", "Horreur;Thriller psychologique", "Historique",
    "Jack Torrance accepte le poste de gardien d'hiver d'un hôtel isolé dans les montagnes, où il s'installe avec sa femme et son fils doté d'un don de voyance. L'isolement et les forces maléfiques de l'hôtel le font sombrer dans la folie meurtrière.",
    "folie;isolement;famille;surnaturel;alcoolisme", "angoissant;glacial;hypnotique", "hôtel hanté;Kubrick;labyrinthe;hiver;folie")
add("A Quiet Place", 2018, "Horreur", "Horreur;Science-fiction;Thriller", "Futur proche",
    "Dans un monde envahi par des créatures qui chassent au moindre son, une famille survit en silence absolu, communiquant en langue des signes. L'arrivée imminente d'un bébé met leur fragile équilibre en péril.",
    "survie;famille;silence;sacrifice;parentalité", "tendu;oppressant;émouvant", "créatures;silence;post-apocalyptique;langue des signes;survie familiale")

# ---------------------------------------------------------------- Action
add("Mad Max: Fury Road", 2015, "Action", "Action;Science-fiction;Aventure", "Futur",
    "Dans un désert post-apocalyptique, Furiosa s'enfuit avec les épouses du tyran Immortan Joe à bord d'un camion de guerre, bientôt rejointe par Max. Une course-poursuite ininterrompue et visuellement démente à travers les terres désolées.",
    "survie;liberté;féminisme;tyrannie;rédemption", "frénétique;spectaculaire;brutal", "post-apocalyptique;course-poursuite;désert;véhicules;action non-stop")
add("John Wick", 2014, "Action", "Action;Thriller", "Contemporain",
    "John Wick, ancien tueur à gages à la retraite, reprend les armes après que des gangsters ont tué le chiot que sa femme défunte lui avait offert. Sa vengeance l'entraîne dans un monde souterrain d'assassins aux règles codifiées.",
    "vengeance;deuil;honneur;violence;monde souterrain", "nerveux;stylisé;violent", "tueur à gages;vengeance;gun-fu;chorégraphie;chien")
add("The Dark Knight", 2008, "Action", "Action;Thriller;Super-héros", "Contemporain",
    "Batman, le lieutenant Gordon et le procureur Harvey Dent unissent leurs forces contre le crime de Gotham, jusqu'à ce que le Joker, anarchiste imprévisible, sème le chaos et pousse chacun à révéler sa part d'ombre.",
    "chaos;justice;morale;héroïsme;corruption", "sombre;intense;grandiose", "Batman;Joker;Gotham;dilemme moral;super-héros réaliste")
add("Mission: Impossible - Fallout", 2018, "Action", "Action;Espionnage;Thriller", "Contemporain",
    "Ethan Hunt et son équipe doivent récupérer du plutonium volé avant qu'un groupe terroriste ne l'utilise, dans une course contre la montre qui les mène de Paris au Cachemire, avec des cascades spectaculaires exécutées sans trucage.",
    "espionnage;loyauté;sacrifice;course contre la montre;terrorisme", "haletant;spectaculaire;divertissant", "espionnage;cascades;Tom Cruise;hélicoptère;mission")
add("Gladiator", 2000, "Action", "Action;Historique;Drame", "Antiquité",
    "Maximus, général romain trahi par l'héritier de l'empereur et réduit en esclavage, devient gladiateur pour venger sa famille assassinée et affronter l'usurpateur dans l'arène du Colisée.",
    "vengeance;honneur;pouvoir;loyauté;liberté", "épique;tragique;puissant", "Rome antique;gladiateur;Colisée;vengeance;péplum")

# ---------------------------------------------------------------- Aventure
add("The Lord of the Rings: The Fellowship of the Ring", 2001, "Aventure", "Aventure;Fantasy;Épique", "Intemporel",
    "Le jeune hobbit Frodon hérite d'un anneau maléfique et doit le détruire dans les flammes de la Montagne du Destin. Accompagné d'une communauté de neuf compagnons, il entame un périple à travers la Terre du Milieu, poursuivi par les forces de Sauron.",
    "amitié;courage;pouvoir;sacrifice;bien contre mal", "épique;merveilleux;émouvant", "Terre du Milieu;anneau;hobbit;fantasy;quête")
add("Indiana Jones: Raiders of the Lost Ark", 1981, "Aventure", "Aventure;Action", "Historique",
    "L'archéologue aventurier Indiana Jones fait la course contre les nazis pour retrouver l'Arche d'Alliance, un artefact biblique aux pouvoirs redoutables, du Népal à l'Égypte, entre pièges, serpents et trahisons.",
    "aventure;archéologie;nazis;mythe;courage", "divertissant;énergique;classique", "archéologue;fouet;Arche d'Alliance;années 30;film d'aventure")
add("Life of Pi", 2012, "Aventure", "Aventure;Drame;Fantastique", "Historique",
    "Après le naufrage du cargo qui transportait sa famille et leur zoo, Pi, jeune Indien, dérive sur l'océan Pacifique dans un canot avec un tigre du Bengale. Un récit de survie spirituel et visuellement somptueux sur la foi et le pouvoir des histoires.",
    "survie;foi;nature;récit;solitude", "contemplatif;merveilleux;spirituel", "naufrage;tigre;océan;survie;spiritualité")
add("Into the Wild", 2007, "Aventure", "Aventure;Drame;Biographie", "Historique",
    "Christopher McCandless, jeune diplômé brillant, abandonne tout, brûle son argent et part sur les routes vers l'Alaska, à la recherche d'une vie authentique loin de la société. Son voyage initiatique le mène à une solitude absolue.",
    "liberté;nature;solitude;société;quête de sens", "contemplatif;mélancolique;inspirant", "Alaska;road trip;histoire vraie;nature sauvage;quête de soi")

# ---------------------------------------------------------------- Romance
add("Eternal Sunshine of the Spotless Mind", 2004, "Romance", "Romance;Drame;Science-fiction", "Contemporain",
    "Après une rupture douloureuse, Joel apprend que Clementine a fait effacer tous ses souvenirs de leur relation. Il décide d'en faire autant, mais pendant la procédure, revivant leur histoire à rebours, il réalise qu'il veut garder ces souvenirs, même les plus douloureux.",
    "mémoire;amour;rupture;regret;identité", "mélancolique;onirique;tendre", "effacement de mémoire;histoire d'amour;souvenirs;rupture;inventif")
add("Before Sunrise", 1995, "Romance", "Romance;Drame", "Contemporain",
    "Jesse, jeune Américain, et Céline, étudiante française, se rencontrent dans un train et décident de passer la nuit à marcher dans Vienne, à parler d'amour, de mort et de vie, sachant qu'ils devront se séparer à l'aube.",
    "amour;rencontre;conversation;temps;jeunesse", "tendre;intime;bavard", "Vienne;une nuit;dialogues;romance réaliste;rencontre")
add("La La Land", 2016, "Romance", "Romance;Musical;Drame", "Contemporain",
    "À Los Angeles, Mia, actrice en devenir, et Sebastian, pianiste de jazz, tombent amoureux et se soutiennent dans leurs ambitions. Mais le succès de l'un et les compromis de l'autre mettent leur couple à l'épreuve, dans une comédie musicale douce-amère.",
    "ambition;amour;rêves;sacrifice;nostalgie", "lumineux;douce-amer;enchanteur", "comédie musicale;jazz;Los Angeles;rêves;danse")
add("Call Me by Your Name", 2017, "Romance", "Romance;Drame", "Historique",
    "Durant l'été 1983 dans le nord de l'Italie, Elio, dix-sept ans, voit arriver Oliver, doctorant américain invité par son père. Entre baignades et lectures, naît un premier amour intense et éphémère qui marquera Elio à jamais.",
    "premier amour;été;désir;adolescence;mémoire", "sensuel;solaire;mélancolique", "Italie;été 1983;premier amour;coming of age;villa")
add("Titanic", 1997, "Romance", "Romance;Drame;Catastrophe", "Historique",
    "À bord du paquebot réputé insubmersible, Rose, jeune aristocrate promise à un homme qu'elle n'aime pas, rencontre Jack, artiste sans le sou. Leur passion se heurte aux classes sociales, puis au naufrage du navire dans l'Atlantique glacial.",
    "amour;classes sociales;catastrophe;sacrifice;liberté", "romantique;tragique;grandiose", "naufrage;paquebot;romance tragique;1912;épopée")

# ---------------------------------------------------------------- Historique
add("Schindler's List", 1993, "Historique", "Historique;Drame;Guerre", "Seconde Guerre mondiale",
    "Oskar Schindler, industriel allemand opportuniste, emploie des Juifs dans son usine de Cracovie pour profiter d'une main-d'œuvre bon marché, puis, confronté à l'horreur de la Shoah, dépense sa fortune pour sauver plus d'un millier de vies.",
    "Shoah;rédemption;courage;humanité;guerre", "bouleversant;sobre;grave", "Holocauste;noir et blanc;histoire vraie;Cracovie;sauvetage")
add("1917", 2019, "Historique", "Historique;Guerre;Drame", "Première Guerre mondiale",
    "Deux jeunes soldats britanniques reçoivent l'ordre de traverser les lignes ennemies pour délivrer un message qui empêchera un bataillon de tomber dans un piège mortel. Filmé en un faux plan-séquence, le film plonge le spectateur dans l'urgence des tranchées.",
    "guerre;courage;fraternité;temps;survie", "haletant;immersif;poignant", "tranchées;plan-séquence;mission;Première Guerre mondiale;course contre la montre")
add("The King's Speech", 2010, "Historique", "Historique;Drame;Biographie", "Historique",
    "Le prince Albert, futur roi George VI, souffre d'un bégaiement qui le paralyse en public. Avec l'aide de Lionel Logue, orthophoniste australien aux méthodes peu orthodoxes, il apprend à maîtriser sa voix à l'aube de la Seconde Guerre mondiale.",
    "amitié;handicap;devoir;courage;monarchie", "chaleureux;élégant;inspirant", "roi George VI;bégaiement;orthophoniste;Angleterre;histoire vraie")
add("Oppenheimer", 2023, "Historique", "Historique;Drame;Biographie", "Seconde Guerre mondiale",
    "Le physicien J. Robert Oppenheimer dirige le projet Manhattan qui aboutit à la première bombe atomique, avant d'être rattrapé par la culpabilité et par la chasse aux sorcières politique de l'après-guerre.",
    "science;responsabilité;culpabilité;pouvoir;guerre", "intense;cérébral;grave", "bombe atomique;projet Manhattan;physique;biographie;Nolan")
add("Amadeus", 1984, "Historique", "Historique;Drame;Musical", "XVIIIe siècle",
    "Le compositeur Antonio Salieri, dévoré de jalousie face au génie insolent et vulgaire de Mozart, raconte depuis son asile comment il a cherché à détruire son rival, tout en vénérant sa musique.",
    "jalousie;génie;musique;envie;Dieu", "grandiose;tragique;ironique", "Mozart;Vienne;musique classique;rivalité;XVIIIe siècle")


def main() -> None:
    out = Path(__file__).with_name("movies.csv")
    fields = ["MovieID", "Title", "Year", "Category", "Genre", "Era",
              "Synopsis", "Themes", "Mood", "Keywords"]
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for i, movie in enumerate(MOVIES, 1):
            writer.writerow({"MovieID": f"M{i:03d}", **movie})
    print(f"{len(MOVIES)} films écrits dans {out}")


if __name__ == "__main__":
    main()
