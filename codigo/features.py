"""Construcción del dataset y de las features (compartido por entrenar.py y predecir.py)."""
import pandas as pd

CSV = 'findex_microdata_2025_labelled_update112425.csv'
PARTICION = 'particion.csv'


def cargar_datos(csv=CSV):
    """Personas de LatAm (no ingreso alto) con respuesta Sí/No a crédito formal (fin22a)."""
    raw = pd.read_csv(csv, low_memory=False)
    la = raw[raw.regionwb.str.startswith('Latin America') & raw.fin22a.isin([1, 2])].copy()
    la['y'] = (la.fin22a == 1).astype(int)
    return la


def construir_features(la):
    m12 = lambda s: s.map({1: 1, 2: 0})
    X = pd.DataFrame(index=la.index)
    X['pais'] = la.economy
    X['mujer'] = m12(la.female)
    X['edad'] = la.age
    X['educ'] = la.educ
    X['quintil_ingreso'] = la.inc_q
    X['trabaja'] = m12(la.emp_in)
    X['urbano'] = la.urbanicity.map({1: 0, 2: 1})
    X['tiene_cuenta'] = la.account
    X['tiene_celular'] = m12(la.con1)
    X['smartphone'] = la.con9.map({1: 1, 2: 0}).where(la.con1 == 1, 0)
    X['usa_internet'] = la.internet_use
    X['internet_diario'] = (la.con26 == 1).astype(int)
    for c, n in [('receive_wages', 'salario'), ('receive_transfers', 'plan_social'),
                 ('receive_pensions', 'jubilacion'), ('receive_agriculture', 'venta_agro')]:
        X[f'cobra_{n}'] = la[c].isin([1, 2, 3]).astype(int)
        X[f'cobra_{n}_en_cuenta'] = (la[c] == 1).astype(int)
    act = {'con30a': 'audio', 'con30b': 'foto', 'con30c': 'redes', 'con30d': 'noticias',
           'con30e': 'educ_online', 'con30f': 'gana_plata_online', 'con30g': 'tramites_gob',
           'con30h': 'busca_trabajo'}
    for c, n in act.items():
        X[f'online_{n}'] = (la[c] == 1).astype(int)
    X['n_actividades_online'] = X[[f'online_{n}' for n in act.values()]].sum(axis=1)
    return X


def separar(la, conjunto, particion=PARTICION):
    """Devuelve (X, y, ids) del conjunto 'train' o 'test' según particion.csv."""
    part = pd.read_csv(particion).set_index('wpid_random').reindex(la.wpid_random)
    m = (part.set.values == conjunto)
    sub = la[m]
    return construir_features(sub).reset_index(drop=True), sub.y.reset_index(drop=True), sub.wpid_random.reset_index(drop=True)
