"""Affiche la structure du fichier XLSX telecharge depuis data.gov.ma."""
import glob
import pandas as pd
pd.set_option('display.width', 250)
pd.set_option('display.max_columns', 40)
pd.set_option('display.max_colwidth', 28)
for f in sorted(glob.glob('donnees/brut/*.xlsx')):
    xl = pd.ExcelFile(f)
    print('=====', f, '| feuilles :', xl.sheet_names)
    for feuille in xl.sheet_names:
        apercu = xl.parse(feuille, header=None, nrows=10)
        print('--- feuille', feuille, '| apercu (10 lignes) :', apercu.shape)
        print(apercu.to_string())