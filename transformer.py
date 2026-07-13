import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

def main():
    
    # PARTIE 1 : Préparation de l'environnement
  
    print("--- Partie 1 : Préparation de l'environnement ---")
    model_name = "distilgpt2"
    
    # Importation et chargement local du tokenizer et du modèle causal
    print(f"Téléchargement et initialisation du tokenizer pour {model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    print(f"Téléchargement et configuration du modèle {model_name}...")
    model = AutoModelForCausalLM.from_pretrained(model_name)
    print("Configuration de l'environnement terminée avec succès.\n")

    # PARTIE 2 : Tokenization manuelle (Le voyage de la donnée)

    print("--- Partie 2 : Tokenization manuelle ---")
    # Définition du prompt d'amorce lié à la thématique de veille
    prompt = "The future of open source artificial intelligence is"
    
    # 1. Découpage du texte brut en jetons intermédiaires (mots ou sous-mots)
    tokens = tokenizer.tokenize(prompt)
    
    # 2. Encodage du prompt textuel en identifiants numériques (tenseurs PyTorch)
    input_ids = tokenizer.encode(prompt, return_tensors="pt")
    
    # Affichage des éléments d'audit dans la console
    print(f"Prompt d'origine : '{prompt}'")
    print(f"Jetons intermédiaires obtenus : {tokens}")
    print(f"Liste des IDs numériques associés : {input_ids.tolist()[0]}\n")

    # PARTIE 3 : Inférence et Stratégies de Génération

    print("--- Partie 3 : Inférence et stratégies de génération ---")
    
    # Alignement du token de padding sur le token de fin de phrase pour éviter les alertes de configuration
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    # --- Scénario A : Prudent & Déterministe ---
    print("\n[Scénario A — Prudent & Déterministe]")
    output_a = model.generate(
        input_ids, 
        max_new_tokens=40, 
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id
    )
    # Décodage en texte humain et exclusion des jetons spéciaux
    text_a = tokenizer.decode(output_a[0], skip_special_tokens=True)
    print(f"Texte produit :\n{text_a}\n")

    # --- Scénario B : Créatif & Original ---
    print("[Scénario B — Créatif & Original]")
    # Fixation d'une graine aléatoire pour assurer la reproductibilité lors de tes analyses
    torch.manual_seed(42) 
    
    output_b = model.generate(
        input_ids, 
        max_new_tokens=40, 
        do_sample=True, 
        temperature=1.3,
        pad_token_id=tokenizer.eos_token_id
    )
    # Décodage en texte humain et exclusion des jetons spéciaux
    text_b = tokenizer.decode(output_b[0], skip_special_tokens=True)
    print(f"Texte produit :\n{text_b}\n")

if __name__ == "__main__":
    main()