# 🤖 Exercice : Mon Premier Transformer
**Module 3 : L'écosystème Open Source & Transformers**

---

## 📋 Contexte
Dans le sillage de la révolution Open Source, la startup **TalentIA** souhaite réduire sa dépendance aux API propriétaires (*Closed Source*) afin de garantir une souveraineté absolue sur les données textuelles de ses clients. En tant que développeur IA, votre mission est de concevoir un script de génération de texte autonome capable d'exécuter un modèle de langage (LLM) directement sur nos infrastructures locales. 

Vous allez manipuler pour la première fois l'architecture d'un Transformer à l'aide de l'écosystème Hugging Face, explorer le fonctionnement intime d'un Tokenizer, et configurer les hyperparamètres qui gouvernent la créativité et la logique de l'IA.

---

## 🎯 Objectifs Pédagogiques
* **Exploitation de l'écosystème open-source** : Manipuler des bibliothèques et charger des modèles pré-entraînés depuis la plateforme Hugging Face.
* **Tokenization & Encodage** : Maîtriser le cycle de transformation du texte humain en identifiants numériques (tempseurs), puis effectuer l'opération inverse (décodage).
* **Contrôle de la génération** : Ajustement technique de la créativité et du déterminisme d'un modèle causal de langage grâce aux hyperparamètres.
* **Souveraineté & Sensibilisation** : Comprendre l'intérêt d'exécuter un pipeline d'inférence local pour protéger la confidentialité des données d'entreprise.

---

## 🛠️ Énoncé de l'exercice

### Partie 1 : Préparation de l'environnement
1. Installez les bibliothèques requises dans votre environnement virtuel :
   ```bash
   pip install transformers torch
   ```
2. Importez les classes AutoTokenizer et AutoModelForCausalLN depuis le module transformers.

3. Chargez localement le modèle causal léger open-source distilgpt2 ainsi que le tokenizer qui lui est spécifiquement associé.

### Partie 2 : Tokenization manuelle (Le voyage de la donnée)

1.  Définissez une phrase d'amorce (_prompt_) en anglais liée à notre thématique de veille, par exemple : "The future of open source artificial intelligence is".
    
2.  Utilisez votre tokenizer pour découper le texte en jetons intermédiaires grâce à la méthode .tokenize().
    
3.  Convertissez ce prompt textuel en identifiants numériques (tenseurs PyTorch) à l'aide de la méthode .encode() avec l'argument return\_tensors="pt".
    
4.  Affichez dans la console les jetons générés ainsi que la liste de leurs IDs numériques correspondants afin d'auditer l'entrée.
    

### Partie 3 : Inférence et Stratégies de Génération (Inference Client)

Soumettez vos IDs numériques à la méthode .generate() du modèle pour prédire les tokens suivants à travers deux scénarios distincts :

*   **Scénario A — "Prudent & Déterministe"** : Configurez le modèle pour générer jusqu'à 40 nouveaux tokens (max\_new\_tokens=40) de manière strictement probabiliste stable en désactivant l'échantillonnage (do\_sample=False).
    
*   **Scénario B — "Créatif & Original"** : Configurez le modèle avec max\_new\_tokens=40, activez l'échantillonnage probabiliste (do\_sample=True) et fixez une température élevée (temperature=1.3).
    

Pour chaque scénario, appliquez la méthode .decode() pour reconvertir la suite d'IDs générés en texte humain lisible, en prenant soin d'exclure les jetons spéciaux (skip\_special\_tokens=True).

### Partie 4 : Bonus "Rapport d'Audit Technique"

1.  Créez un fichier texte nommé rapport\_souverainete.txt.
    
2.  Rédigez-y une courte analyse comparative (5 à 10 lignes) expliquant la différence de comportement (cohérence, répétitions, hallucinations) observée entre vos scénarios A et B.
    
3.  En vous appuyant sur vos recherches lors de la veille sur la révolution Open Source, concluez en expliquant pourquoi le déploiement local de ce type de script (plutôt que l'utilisation d'une API propriétaire tierce) représente un atout stratégique pour la confidentialité des données de TalentIA.
    

📊 Critères d'évaluation
------------------------

*   **Efficacité du pipeline** : L'apprenant a-t-il correctement orchestré la chaîne complète : **Texte** → **Tokens** → **IDs** → **Modèle** → **Décodage** ?
    
*   **Régulation des hyperparamètres** : Les deux scénarios (déterministe et créatif) sont-ils implémentés avec les bons arguments et produisent-ils les variations attendues ?
    
*   **Propreté & Pratiques Pro** : Utilisation de fichiers de configuration ou variables d'environnement si nécessaire, code lisible, commenté, et absence de plantages lors du processus d'inférence locale.
    
*   **Compréhension métier** : Le rapport bonus démontre-t-il une bonne assimilation des notions d'hallucinations, de température et de souveraineté des données ?
