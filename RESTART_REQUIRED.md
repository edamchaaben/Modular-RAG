# 🔄 REDÉMARRAGE NÉCESSAIRE

## Pourquoi ?

J'ai ajouté de nouveaux endpoints (`/graph/stats` et `/graph/visualize` amélioré) mais le serveur utilise encore l'ancien code.

## Comment redémarrer :

### Méthode Rapide :

1. **Fermez les 2 fenêtres noires** (RAG API + RAG Frontend)
2. **Double-cliquez** sur `START.bat`
3. **Attendez 30-60 secondes**

### Après le redémarrage :

- Le graphe se construira **AUTOMATIQUEMENT** quand vous uploadez des documents
- L'endpoint `/graph/stats` fonctionnera
- La visualisation du graphe affichera les entités extraites

## Note Importante :

Le graphe SE CONSTRUIT DÉJÀ automatiquement lors de l'upload !
Le code à la ligne 254-258 de `main.py` le fait :

```python
if components['graph_rag']['instance']:
    components['graph_rag']['instance'].add_document_to_graph(
        doc_id=doc.doc_id, chunks=chunks, embeddings=embeddings, metadata=doc.metadata
    )
    components['graph_rag']['instance'].save()
```

Le problème est juste que :

1. spaCy pourrait ne pas être chargé correctement
2. Le serveur doit redémarrer pour les nouveaux endpoints

**Redémarrez maintenant et testez `/graph/stats` !** 🚀
