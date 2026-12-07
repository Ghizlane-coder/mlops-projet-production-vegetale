"""Transforme le XLSX data.gov.ma (production vegetale) en tableau long :
une ligne = un produit agricole x une annee (annee, produit, superficie, production).
Gere la forme LONGUE (une colonne annee) et la forme LARGE (une colonne par annee)."""
import re
import unicodedata
import pandas as pd

# colonne cible -> mots recherches dans les titres du fichier (sans accents)
MOTS_CLES = {
    'annee': ['annee', 'occurrence', 'campagne', 'year'],
    'indicateur': ['indicateur'],
    'valeur': ['valeur'],
    'produit': ['produit', 'culture', 'speculation', 'filiere', 'denomination', 'libelle'],
    'superficie': ['superficie', 'surface', 'area'],
    'production': ['production', 'quantite'],
}
PREMIERE, DERNIERE = 2010, 2022


def norm(texte):
    t = unicodedata.normalize('NFKD', str(texte)).encode('ascii', 'ignore').decode()
    return re.sub(r'[^a-z0-9 ]', ' ', t.lower())


def nombre(serie):
    """Convertit en nombres : retire espaces (dont insecables), virgule -> point."""
    t = serie.astype(str).str.replace(r'[\s\u00a0\u202f]', '', regex=True)
    return pd.to_numeric(t.str.replace(',', '.', regex=False), errors='coerce')


def noms_colonnes(df):
    """Titres de colonnes en texte ; si l'en-tete a plusieurs lignes, on les assemble
    (les titres fusionnes sont propages vers la droite)."""
    if not isinstance(df.columns, pd.MultiIndex):
        return [str(c) for c in df.columns]
    niveaux = [['' if str(x).startswith('Unnamed') else str(x)
                for x in df.columns.get_level_values(i)]
               for i in range(df.columns.nlevels)]
    for niv in niveaux[:-1]:
        for i in range(1, len(niv)):
            if not niv[i]:
                niv[i] = niv[i - 1]
    return [' '.join(p for p in parts if p).strip() for parts in zip(*niveaux)]


def trouver(noms, cible):
    """Position de la premiere colonne dont le titre contient un mot-cle."""
    for k in MOTS_CLES[cible]:                    # ordre des mots-cles = ordre de priorite
        for i, n in enumerate(noms):
            if re.search(r'\b' + k, norm(n)):
                return i
    return None


def harmoniser(fichier, feuille=0, entete=0):
    df = pd.read_excel(fichier, sheet_name=feuille, header=entete)
    noms = noms_colonnes(df)
    i_prod = trouver(noms, 'produit')
    if i_prod is None:
        i_prod = 0
        print('colonne produit non reconnue : on utilise la 1re colonne ->', noms[0])
    i_annee = trouver(noms, 'annee')
    i_ind, i_val = trouver(noms, 'indicateur'), trouver(noms, 'valeur')

    if i_ind is not None and i_val is not None and i_annee is not None:   # forme INDICATEUR
        lib = df.iloc[:, i_ind].astype(str).map(norm)
        print('forme indicateur : annee =', noms[i_annee], '| produit =', noms[i_prod],
              '| indicateurs trouves :', sorted(df.iloc[:, i_ind].astype(str).unique())[:12])
        cible = pd.Series(None, index=df.index, dtype=object)
        cible[lib.str.contains(r'\b(?:superficie|surface)')] = 'superficie'
        cible[lib.str.contains(r'\bproduction') & cible.isna()] = 'production'
        long = pd.DataFrame({
            'annee': pd.to_numeric(df.iloc[:, i_annee].astype(str).str.extract(r'(20\d\d)')[0],
                                   errors='coerce'),
            'produit': df.iloc[:, i_prod], 'cible': cible, 'valeur': nombre(df.iloc[:, i_val])})
        long = long.dropna(subset=['annee', 'produit', 'cible'])
        if long.empty:
            raise SystemExit('indicateurs superficie/production introuvables : '
                             + str(sorted(df.iloc[:, i_ind].astype(str).unique())))
        long = long.drop_duplicates(['annee', 'produit', 'cible'])
        out = long.pivot(index=['annee', 'produit'], columns='cible', values='valeur')
        out = out.reset_index()
        if 'superficie' not in out or 'production' not in out:
            raise SystemExit('il manque superficie ou production parmi les indicateurs')
    elif i_annee is not None:                     # forme LONGUE
        i_sup, i_pro = trouver(noms, 'superficie'), trouver(noms, 'production')
        if i_sup is None or i_pro is None:
            raise SystemExit(f'{fichier} : colonnes superficie/production introuvables. '
                             f'Titres lus : {noms}. Adaptez MOTS_CLES ou entete.')
        print('forme longue :', {'annee': noms[i_annee], 'produit': noms[i_prod],
                                 'superficie': noms[i_sup], 'production': noms[i_pro]})
        out = pd.DataFrame({'annee': df.iloc[:, i_annee], 'produit': df.iloc[:, i_prod],
                            'superficie': df.iloc[:, i_sup], 'production': df.iloc[:, i_pro]})
        out['annee'] = pd.to_numeric(
            out['annee'].astype(str).str.extract(r'(20\d\d)')[0], errors='coerce')
    else:                                         # forme LARGE : une colonne par annee
        blocs = {}                                # annee -> {'superficie': i, 'production': i}
        for i, n in enumerate(noms):
            m = re.search(r'\b(20[12]\d)\b', norm(n))
            if not m or i == i_prod:
                continue
            for cible in ('superficie', 'production'):
                if any(re.search(r'\b' + k, norm(n)) for k in MOTS_CLES[cible]):
                    blocs.setdefault(int(m.group(1)), {}).setdefault(cible, i)
        blocs = {a: b for a, b in blocs.items() if len(b) == 2}
        if not blocs:
            raise SystemExit(f'{fichier} : aucune paire superficie/production par annee. '
                             f'Titres lus : {noms}. Adaptez MOTS_CLES ou entete '
                             '(en-tete sur 2 lignes : entete=[0, 1]).')
        print('forme large :', len(blocs), 'annees', min(blocs), '->', max(blocs),
              '| exemple', {k: noms[v] for k, v in blocs[min(blocs)].items()},
              '| produit :', noms[i_prod])
        morceaux = []
        for a, b in sorted(blocs.items()):
            morceaux.append(pd.DataFrame({'annee': a, 'produit': df.iloc[:, i_prod],
                                          'superficie': df.iloc[:, b['superficie']],
                                          'production': df.iloc[:, b['production']]}))
        out = pd.concat(morceaux, ignore_index=True)

    out = out.dropna(subset=['produit', 'annee'])
    out['produit'] = out['produit'].astype(str).str.strip()
    out = out[~out['produit'].map(norm).str.contains(r'\btotal')]   # lignes de total
    for c in ('superficie', 'production'):
        out[c] = nombre(out[c])
    out = out.dropna()
    out = out[(out['superficie'] > 0) & (out['production'] >= 0)]
    out = out[out['annee'].between(PREMIERE, DERNIERE)].copy()
    out['annee'] = out['annee'].astype(int)
    doublons = int(out.duplicated(['annee', 'produit']).sum())
    if doublons:
        print(f'ATTENTION : {doublons} doublons (annee, produit) ; on garde le premier. '
              'Le fichier contient peut-etre plusieurs niveaux (region, famille...) : '
              'voir Annexe A.')
        out = out.drop_duplicates(['annee', 'produit'])
    return out[['annee', 'produit', 'superficie', 'production']].reset_index(drop=True)
