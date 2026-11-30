# Planning P162_T1 : de la réunion n°2 (02/12/2026) à la réunion n°3

Rédigé par Jennifer (coordination). À mettre à jour chaque semaine sur le chat Teams de l'équipe.

**Hypothèse :** la réunion n°3 a lieu vers le **16 ou 17 décembre 2026**. La date est à fixer avec le tuteur le 2 décembre. Si elle tombe plus tard, la semaine S7 sert de marge.
**Base :** 10 h par étudiant et par semaine (demande du tuteur), donc 50 h par semaine pour l'équipe.

## 1. Planning par semaine

| Semaine | Jennifer | Mathias | Alexis | Ilyasse | Rayan | Jalon de fin de semaine |
|---|---|---|---|---|---|---|
| **S5** (2-8 déc) | Réunion n°2 et son compte rendu ; fusion de toutes les PR sur `main` ; export Bloomberg complet (10 ans, indices + actions) si pas encore fait | Corrections après revue ; version pondérée (`weighted=True`) testée | Monte Carlo complet (N = 500, 2000, 5000 ; 200 répétitions) avec les vrais estimateurs de Mathias | ACF/PACF et Ljung-Box sur toutes les séries Bloomberg | Fin de R/S, Lo, GPH, DFA ; début des ondelettes | Tout le code est sur `main` et `pytest` passe |
| **S6** (9-15 déc) | Export intraday Bloomberg (barres 5 min, quelques mois) ; chargeur pour les fichiers LOBSTER (format message + orderbook) testé sur les fichiers d'exemple gratuits du site LOBSTER | Estimation de H sur fenêtres glissantes (stabilité dans le temps) | Variance asymptotique de a2 ; comparaison écart-type empirique / théorique | Régression log-log de l'ACF de \|r\| et r² (exposant de décroissance) | Tableau comparatif de tous les estimateurs (fBm puis Bloomberg) | Premier tableau « H par série et par méthode » |
| **S7** (16-22 déc) | Compte rendu n°3, envoyé quelques jours avant la réunion ; mise à jour des heures | Partie estimateurs du compte rendu | Figures finales (biais, RMSE, QQ-plot) | Partie ACF du compte rendu ; interprétation prudente | Partie comparaison du compte rendu | Réunion n°3 |

Chacun garde aussi environ **1 h par semaine pour relire une PR** d'un collègue, en tournant : Jennifer relit Mathias, Mathias relit Alexis, Alexis relit Rayan, Rayan relit Ilyasse, Ilyasse relit Jennifer.

## 2. Risques et plans B

| Risque | Probabilité | Impact | Ce qu'on fait pour l'éviter | Plan B si ça arrive |
|---|---|---|---|---|
| **Données LOBSTER pas reçues** (annoncées pour novembre) | Élevée | Élevé : le sujet porte sur le carnet d'ordres | Le tuteur relance De Vinci ; on code déjà tout sur des données journalières | Utiliser les **fichiers d'exemple gratuits** de LOBSTER (quelques titres sur une journée) pour écrire le chargeur, et les **barres intraday Bloomberg** pour étudier les hautes fréquences |
| **Accès à Bloomberg** (salle occupée, identifiants génériques, limites d'export) | Moyenne | Moyen | Faire l'export tôt dans la semaine, à deux personnes, en notant la procédure (tickers, champs, dates) dans le README | Réutiliser les exports déjà faits ; décaler l'intraday à S7 |
| **Conflits Git** / code qui casse celui des autres | Moyenne | Moyen | Un fichier par personne, une branche par personne, PR obligatoire, `tests/test_structure.py` qui vérifie le contrat d'interface | Jennifer résout les conflits à la fusion ; on peut revenir à un commit précédent |
| **Disponibilité** (alternance, partiels de décembre, vacances) | Élevée | Moyen | Heures notées chaque semaine, point rapide sur Teams le lundi | Redistribuer les tâches d'un membre absent sur le reste de l'équipe ; prévenir le tuteur tôt |
| **Estimateurs instables** (filtre a1 non valable si H > 3/4, queues lourdes, non-stationnarité) | Moyenne | Moyen | Toujours comparer a1 et a2 et les méthodes de Rayan ; fenêtres glissantes | Ne présenter que les résultats validés sur fBm simulé et signaler clairement les limites |
| **Accès aux articles scientifiques** | Faible | Faible | Aller à la documentation de l'école en précisant que c'est pour un PI² encadré par M. Pu | Faire un retour au tuteur si ça ne marche pas |
| **Retard sur le compte rendu** (le tuteur veut le document quelques jours avant) | Moyenne | Élevé (note) | Chaque membre remplit `reports/contrib/<prenom>.md` au fil de l'eau, pas la veille | Jennifer envoie une version partielle à J-2 plutôt qu'une version complète en retard |

## 3. Communication

- **Avec le tuteur** : chat Teams de l'équipe (les notifications du canal ne fonctionnent pas chez lui). Un message dès que le compte rendu est à jour, au moins 2 jours avant chaque réunion.
- **Interne** : chat Teams pour l'organisation, GitHub (issues + PR) pour tout ce qui touche au code.
- **Demande d'aide** : d'abord entre nous, puis le tuteur ou le partenaire (Thomas Verrier) pour les questions de méthode (conventions de H et C, choix des données).
