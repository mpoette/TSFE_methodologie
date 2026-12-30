# /// script
# requires-python = ">=3.10"
# dependencies = ["polars>=1.0", "numpy"]
# ///
"""Refait la table de l'article TSFE en coupant à H24 AVANT l'imputation.

  uv run corriger_h24.py --essai                               # données fictives, rien d'autre n'est lu
  uv run corriger_h24.py --avant TABLE --donnees DOSSIER --sortie NOUVEAU_DOSSIER

--avant   : table horaire avant imputation (dynamic_no_imputation.parquet ou df_with_calculated_features.parquet)
--donnees : dossier utilisé pour l'article (contient merged_static_ano_and_dynamic.parquet)
--sortie  : nouveau dossier, à passer ensuite à --dataset-path. Rien n'est modifié dans --donnees.

Mêmes règles d'imputation que l'ancien prétraitement ; seule change la partie du séjour qu'elles voient.
Les lignes, leur ordre et les autres colonnes sont conservés, donc le tirage apprentissage / test aussi.
La médiane, pour un examen jamais mesuré avant H24, est calculée sur les 24 premières heures de toute la table,
comme avant (apprentissage et test confondus). Les lignes à partir de H24 ne sont pas corrigées : le pipeline
« 24h début réanimation » les retire. Ne pas utiliser la sortie pour une autre fenêtre.
"""
import argparse, sys, tempfile
from pathlib import Path
import numpy as np
import polars as pl

ID, H, FEN = "encounterId", "delta_hour", 24
MERGED = "merged_static_ano_and_dynamic.parquet"
# Copie de json/imputation_helper.json : (variables, méthodes dans l'ordre, valeur finale)
REGLES = [
    (["fr"], ["ecart", "interp"], 0.0),
    (["fio2_corr"], ["ecart", "interp"], 0.21),
    (["spo2", "temp", "heart_rate", "pas", "pad", "pam"], ["interp", "ffill", "bfill"], 0.0),
    (["dobu_dose_poids", "nad_dose_poids"], ["ffill"], 0.0),
    (["urine_rate"], ["ecart", "interp", "ffill"], 0.0),
    (["glyc_cap", "tp", "bili_tot", "num_plq", "leucocytes", "hemoglobine", "ph", "pao2", "hco3", "creat",
      "sodium", "potassium", "blood_urea"], ["interp", "ffill", "bfill"], "mediane"),
]
VARS = [v for g, _, _ in REGLES for v in g]


def imputer(d):
    d = d.sort([ID, H]).with_columns(pl.col(H).diff().over(ID).alias("_ecart"))
    ex = []
    for noms, methodes, defaut in REGLES:
        for v in [n for n in noms if n in d.columns]:
            e = pl.col(v)
            for m in methodes:
                if m == "ecart":
                    e = pl.when((pl.col("_ecart") <= 6) | pl.col("_ecart").is_null()).then(e)
                else:
                    e = {"interp": e.interpolate(), "ffill": e.forward_fill(), "bfill": e.backward_fill()}[m].over(ID)
            ex.append(e.fill_null(e.median() if defaut == "mediane" else defaut).alias(v))
    return d.with_columns(ex).drop("_ecart")


def diurese(d):
    """urine_rate recalculée avec les seuls recueils présents dans d (déjà coupée à H24)."""
    mes = pl.when(pl.col("urine_output").is_not_null()).then(pl.col(H))
    d = d.sort([ID, H]).with_columns(
        _v=pl.col("urine_output").backward_fill().over(ID), _s=mes.backward_fill().over(ID),
        _p=mes.forward_fill().shift(1).over(ID), _d=pl.col(H).min().over(ID))
    duree = pl.col("_s") - pl.coalesce("_p", "_d")
    return d.with_columns(urine_rate=pl.col("_v") / pl.when(duree <= 0).then(1.0).otherwise(duree)).drop("_v", "_s", "_p", "_d")


def couper(b):
    """Première partie du séjour. Sans volumes bruts, retire le dernier palier de diurèse s'il se prolonge après H24."""
    if "urine_output" in b.columns:
        return diurese(b.filter(pl.col(H) < FEN))
    if "urine_rate" not in b.columns:
        return b.filter(pl.col(H) < FEN)
    suite = b.filter(pl.col(H) == FEN).select(ID, _q=pl.col("urine_rate"))
    c = b.filter(pl.col(H) < FEN).join(suite, on=ID, how="left").sort([ID, H])
    egal = (pl.col("urine_rate") == pl.col("_q")).fill_null(False)
    palier = egal.reverse().cast(pl.Int8).cum_min().reverse().over(ID) == 1
    return c.with_columns(urine_rate=pl.when(palier).then(None).otherwise(pl.col("urine_rate"))).drop("_q")


def corriger(avant, donnees, sortie):
    donnees, sortie = Path(donnees), Path(sortie)
    if sortie.exists() and any(sortie.iterdir()):
        sys.exit(f"{sortie} n'est pas vide : choisis un nouveau dossier.")
    M = pl.read_parquet(donnees / MERGED).with_row_index("_ligne")
    cols = pl.read_parquet_schema(avant)
    v = [c for c in VARS if c in cols and c in M.columns]
    absentes = [c for c in VARS if c not in v]
    if absentes: print("ATTENTION, non corrigées car absentes d'une des tables :", ", ".join(absentes))
    if not v: sys.exit("Aucune variable commune aux deux tables.")
    ids = M.select(pl.col(ID).cast(pl.Int64)).unique()
    B = (pl.scan_parquet(avant).select([ID, H] + v + (["urine_output"] if "urine_output" in cols and "urine_rate" in v else []))
         .with_columns(pl.col(ID).cast(pl.Int64), pl.col(H).cast(pl.Int64), pl.col(v).cast(pl.Float64))
         .join(ids.lazy(), on=ID, how="semi").collect().sort([ID, H]))
    if B.select(ID, H).is_duplicated().any(): sys.exit("La table avant imputation a plusieurs lignes pour une même heure.")
    A = (M.select("_ligne", pl.col(ID).cast(pl.Int64), pl.col(H).cast(pl.Int64), pl.col(v).cast(pl.Float64))
         .filter(pl.col(H) < FEN))
    cle = A.select("_ligne", ID, H)
    manque = cle.join(B, on=[ID, H], how="anti").height
    if manque: sys.exit(f"{manque} heures de la table de l'article sont absentes de --avant : ce n'est pas la bonne table.")
    C = couper(B)
    N = cle.join(imputer(C).select([ID, H] + v), on=[ID, H], how="left").sort("_ligne")
    O = cle.join(imputer(B).select([ID, H] + v), on=[ID, H], how="left").sort("_ligne")
    A = A.sort("_ligne"); proche = lambda x, y: np.isclose(x, y, rtol=1e-5, atol=1e-6, equal_nan=True)
    futur = B.filter(pl.col(H) >= FEN); sid = A[ID].to_numpy(); n = len(np.unique(sid)); R = []
    for c in v:
        a, o, x = (T[c].to_numpy() for T in (A, O, N)); chg = ~proche(a, x) & (A[H].to_numpy() >= 0)
        jamais = C.group_by(ID).agg(pl.col(c).is_not_null().any().alias("m")).filter(~pl.col("m")).select(ID)
        tard = futur.filter(pl.col(c).is_not_null()).select(ID).unique()
        # séjours sans aucune mesure : remplis par une médiane de cohorte, non comparable, donc hors du contrôle
        vus = np.isin(sid, B.filter(pl.col(c).is_not_null())[ID].unique().to_numpy())
        R.append({"variable": c, "ancienne_table_reproduite_%": 100 * proche(a, o)[vus].mean() if vus.any() else 100.0,
                  "heures_modifiees_%": 100 * chg.sum() / max((A[H].to_numpy() >= 0).sum(), 1),
                  "sejours_modifies_%": 100 * len(np.unique(sid[chg])) / n,
                  "jamais_mesuree_avant_H24_mais_apres_%": 100 * jamais.join(tard, on=ID).height / n,
                  "ecart_absolu_median_si_modifiee": float(np.nanmedian(np.abs(a - x)[chg])) if chg.any() else 0.0})
    R = pl.DataFrame(R).with_columns(pl.selectors.float().round(3))
    sortie.mkdir(parents=True, exist_ok=True)
    neuf = N.select(["_ligne"] + [pl.col(c).cast(M.schema[c]).alias(c + "_n") for c in v])
    F = M.join(neuf, on="_ligne", how="left").sort("_ligne").with_columns(
        [pl.when(pl.col(H) < FEN).then(pl.col(c + "_n")).otherwise(pl.col(c)).alias(c) for c in v]
    ).select([c for c in M.columns if c != "_ligne"])
    assert F.height == M.height and F[ID].equals(M[ID]) and F[H].equals(M[H])
    F.write_parquet(sortie / MERGED)
    for f in donnees.glob("*.parquet"):
        if f.name != MERGED: (sortie / f.name).symlink_to(f.resolve())
    R.write_csv(sortie / "rapport_h24.csv")
    with pl.Config(tbl_rows=-1, tbl_cols=-1, tbl_width_chars=200): print(f"{n} séjours\n", R)
    faible = R.filter((pl.col("ancienne_table_reproduite_%") < 99))["variable"].to_list()
    if faible: print("ATTENTION : l'ancienne table n'est pas reproduite pour", ", ".join(faible),
                     "\nLe fichier --avant ou les règles diffèrent de ceux de l'article. À comprendre avant de relancer.")
    else: print("L'ancienne table est reproduite : l'imputation sur tout le séjour, donc la fuite, est confirmée.")
    print("Table corrigée :", sortie / MERGED)
    return R, F


def essai():
    rng = np.random.default_rng(0); L = []
    for i in range(1, 61):
        n = int(rng.integers(24, 90))
        for h in range(-2, n):
            r = {ID: i, H: h, "is_ventilated": True}
            for c in VARS:
                p = 0.9 if c in ("heart_rate", "pam", "pas", "pad", "spo2", "fr") else 0.08
                r[c] = float(rng.normal(50, 10)) if rng.random() < p else None
            if i % 4 == 0 and h < 30 or i % 10 == 0: r["tp"] = None
            r["fio2_corr"] = 21.0; r["urine_output"] = float(rng.integers(50, 400)) if rng.random() < 0.4 else None
            L.append(r)
    brut = pl.DataFrame(L, infer_schema_length=None)
    def monter(d, brute, volumes):
        d.mkdir(); t = diurese(brute)
        (t if volumes else t.drop("urine_output")).write_parquet(d / "avant.parquet")
        m = imputer(t).drop("urine_output").with_columns(pl.lit(1.0).alias("age"), pl.when(pl.col(ID) % 10 == 0).then(99.0).otherwise(pl.col("tp")).alias("tp"), pl.col(ID).cast(pl.Int32)).sort([ID, H], descending=[True, False])
        (d / "d").mkdir(); m.write_parquet(d / "d" / MERGED); pl.DataFrame({ID: [1]}).write_parquet(d / "d" / "df_static_full_clean.parquet")
        return corriger(d / "avant.parquet", d / "d", d / "s")
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        # mêmes 24 premières heures, valeurs très différentes ensuite
        autre = brut.with_columns([pl.when(pl.col(H) >= FEN).then(pl.col(c) * 7 + 100).otherwise(pl.col(c)).alias(c)
                                   for c in VARS + ["urine_output"] if c != "fio2_corr"])
        for volumes in (True, False):
            R, F = monter(t / f"a{volumes}", brut, volumes); R2, G = monter(t / f"b{volumes}", autre, volumes)
            f, g = F.filter(pl.col(H) < FEN), G.filter(pl.col(H) < FEN)
            for c in VARS:
                assert np.allclose(f[c].to_numpy(), g[c].to_numpy()), f"{c} dépend encore de l'après-H24"
            assert R["ancienne_table_reproduite_%"].min() == 100
            assert R.filter(pl.col("variable") == "tp")["jamais_mesuree_avant_H24_mais_apres_%"][0] > 0
            assert F.filter(pl.col(H) < FEN).select(VARS).null_count().sum_horizontal()[0] == 0
            assert (t / f"a{volumes}" / "s" / "df_static_full_clean.parquet").exists()
    print("\nESSAI RÉUSSI : plus aucune valeur avant H24 ne dépend de ce qui suit.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--essai", action="store_true"); p.add_argument("--avant"); p.add_argument("--donnees"); p.add_argument("--sortie")
    a = p.parse_args()
    if a.essai: essai()
    elif a.avant and a.donnees and a.sortie: corriger(a.avant, a.donnees, a.sortie)
    else: p.error("--essai, ou bien --avant, --donnees et --sortie")
