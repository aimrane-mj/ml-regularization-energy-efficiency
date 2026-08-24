# Notes d'amélioration — Version V2

Cette version développe le mini-projet sans changer son thème principal : **l'effet de la régularisation sur le surapprentissage et la généralisation**.

## Corrections méthodologiques

- Prétraitement placé dans des `Pipeline` scikit-learn pour éviter les fuites de données.
- Suppression des métriques codées en dur : tous les tableaux sont calculés automatiquement.
- Ajout de MAE, RMSE, MSE, R² et écart de généralisation.
- Ajout d'une validation croisée répétée pour réduire la dépendance à un seul split 80/20.
- Le jeu de test n'est pas utilisé comme jeu de validation pendant l'entraînement.

## Nouvelles analyses

- Stabilité de la sélection de variables Lasso sur 120 échantillons bootstrap.
- Étude d'ablation : 13 variables interprétables vs 23 variables incluant les 10 variables de bruit.
- Diagnostic des résidus et graphique réel vs prédit.
- Comparaison avec Random Forest comme benchmark contextuel.
- Courbe d'apprentissage pour visualiser l'effet de la taille du jeu de données.

## Extension ROC/AUC

ROC/AUC n'est pas une métrique de régression. Pour respecter correctement cette partie du sujet, une extension séparée transforme la cible en trois catégories (Low / Medium / High) puis utilise une régression logistique régularisée et ROC-AUC One-vs-Rest.

Résultat obtenu dans la version générée : **macro ROC-AUC ≈ 0,903**.

## Déploiement

Un modèle Lasso destiné à la démonstration a été entraîné sans les 10 variables de bruit artificielles, puis sauvegardé avec `joblib`. Une application `Streamlit` permet de saisir les caractéristiques d'un bâtiment et d'obtenir une estimation du score d'efficacité énergétique.

Sur le split de test fixe de cette version : **R² ≈ 0,875** et **RMSE ≈ 5,82** pour le modèle de déploiement.

## Point important découvert

La nouvelle analyse montre qu'avec seulement 200 observations, certaines variables de bruit peuvent encore être sélectionnées par Lasso sur certains rééchantillonnages. La conclusion est donc plus solide et plus réaliste : **la régularisation réduit l'influence du bruit, mais une sélection observée sur un seul split ne suffit pas à prouver qu'une variable est réellement pertinente ou non.**
