# Malaza — sites à fossés, eau et territoire

Travail réalisé par Ounass et Amance.

Projet de Master 1 Géomatique et Modélisation Spatiale (Aix-Marseille Université) : détecter les sites à fossés de Malaza (Hautes Terres, Madagascar) et étudier les liens entre eau, riz, relief et peuplement.

**Hypothèse :** qui contrôle l'eau contrôle l'agriculture, donc la population qui peut vivre là.

**Page du projet :** `docs/index.html` (GitHub Pages). Elle contient une exploration de 8 couches, un laboratoire NDVI interactif, un curseur saison sèche / fin des pluies, un registre de décisions et un simulateur de capacité d'accueil (valeurs d'exemple).

## Les trois parties
| Partie | Question | État |
|---|---|---|
| 1. Détection | Où sont les fossés et les surfaces en eau ? | indices, pansharpening, ACP faits ; classification et validation en cours |
| 2. Analyse | Comment relief, eau, riz et sites s'articulent-ils ? | MNT et hydrologie faits ; croisements à venir |
| 3. Fusion | Que gagne-t-on à croiser les sources ? | à venir |

## Données
- Sentinel-2 L2A (T38KQE) : 30 juin 2025 et 27 mars 2026
- Sentinel-1 GRD (VV, VH) : 3 décembre 2026, non calibré
- Copernicus GLO-30 (modèle numérique de surface, 30 m)
- Pléiades 1A : usage restreint, **non publié dans ce dépôt**

Les données lourdes ne sont pas versionnées.

## Nommage
`capteur_date_bande_résolution_nom[_pansharp]`, par exemple `S2_20260327_B04_10m_rouge`, en GeoTIFF et en TerrSet.

## Publier la page
Dans *Settings → Pages*, choisir la branche `main` et le dossier `/docs`.

## Crédits
Contient des données Copernicus Sentinel modifiées, 2025-2026. Produced using Copernicus WorldDEM-30 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved.
